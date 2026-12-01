import os
import logging
from torchvision.datasets.utils import download_url
import torch
import torchvision.models as torchvision_models
import timm
import math
import warnings


logger = logging.getLogger(__name__)


def load_latest_checkpoint(checkpoint_dir):
    """
    Return the newest loadable checkpoint dict in checkpoint_dir, or None if
    the directory holds no loadable checkpoints (auto-resume for preempted
    jobs). A checkpoint whose write was interrupted (e.g. by a spot-partition
    preemption) fails to load and is skipped in favor of the next older one.
    """
    if not os.path.isdir(checkpoint_dir):
        return None
    steps = sorted((int(f[:-3]) for f in os.listdir(checkpoint_dir)
                    if f.endswith('.pt') and f[:-3].isdigit()), reverse=True)
    for step in steps:
        path = os.path.join(checkpoint_dir, f'{step:07d}.pt')
        try:
            ckpt = torch.load(path, map_location='cpu')
            logger.info(f"Auto-resume: loading latest checkpoint {path}")
            return ckpt
        except Exception as e:
            logger.warning(f"Auto-resume: skipping unloadable checkpoint {path} ({e})")
    return None


# code from SiT repository
pretrained_models = {'last.pt'}

def download_model(model_name):
    """
    Downloads a pre-trained SiT model from the web.
    """
    assert model_name in pretrained_models
    local_path = f'pretrained_models/{model_name}'
    if not os.path.isfile(local_path):
        os.makedirs('pretrained_models', exist_ok=True)
        web_path = f'https://www.dl.dropboxusercontent.com/scl/fi/cxedbs4da5ugjq5wg3zrg/last.pt?rlkey=8otgrdkno0nd89po3dpwngwcc&st=apcc645o&dl=0'
        download_url(web_path, 'pretrained_models', filename=model_name)
    model = torch.load(local_path, map_location=lambda storage, loc: storage)
    return model

class SigLIPWrapper(torch.nn.Module):
    """
    SigLIP has no cls token; its global representation is the output of the
    attention-pooling (MAP) head. forward_features returns both, mirroring
    the dict interface of DINOv2.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.embed_dim = model.embed_dim
        # pos_embed has no cls slot (class_token=False), so its length is
        # exactly the patch-token count; train.py reads this instead of
        # doing pos_embed.shape[1] - 1
        self.num_patch_tokens = model.pos_embed.shape[1]

    def forward_features(self, x):
        tokens = self.model.forward_features(x)
        pooled = self.model.forward_head(tokens, pre_logits=True)
        return {'patch_tokens': tokens, 'global_token': pooled}


def load_encoders(enc_type, device, resolution=256):
    assert (resolution == 256) or (resolution == 512)

    enc_names = enc_type.split(',')
    encoders, architectures, encoder_types = [], [], []
    for enc_name in enc_names:
        encoder_type, architecture, model_config = enc_name.split('-')
        # Currently, we only support 512x512 experiments with DINOv2 encoders.
        if resolution == 512:
            if encoder_type != 'dinov2':
                raise NotImplementedError(
                    "Currently, we only support 512x512 experiments with DINOv2 encoders."
                    )

        architectures.append(architecture)
        encoder_types.append(encoder_type)
        if 'dinov2' in encoder_type:
            import timm
            dinov2_repo_dir = os.path.join(torch.hub.get_dir(), 'facebookresearch_dinov2_main')
            if 'reg' in encoder_type:
                try:
                    encoder = torch.hub.load(dinov2_repo_dir,
                                            f'dinov2_vit{model_config}14_reg', source='local')
                except:
                    encoder = torch.hub.load('facebookresearch/dinov2', f'dinov2_vit{model_config}14_reg')
            else:
                try:
                    encoder = torch.hub.load(dinov2_repo_dir,
                                             f'dinov2_vit{model_config}14', source='local')
                except:
                    encoder = torch.hub.load('facebookresearch/dinov2', f'dinov2_vit{model_config}14')

            logger.info(f"Now you are using the {enc_name} as the aligning model")
            del encoder.head
            patch_resolution = 16 * (resolution // 256)
            encoder.pos_embed.data = timm.layers.pos_embed.resample_abs_pos_embed(
                encoder.pos_embed.data, [patch_resolution, patch_resolution],
            )
            encoder.head = torch.nn.Identity()
            encoder = encoder.to(device)
            encoder.eval()
        
        elif encoder_type == 'siglip':
            import timm
            # 256-res SigLIP variants: patch 16 -> 16x16 tokens, same grid as
            # the other encoders at 256; weights come from the HF hub via timm
            siglip_names = {'b': 'vit_base_patch16_siglip_256', 'l': 'vit_large_patch16_siglip_256'}
            encoder = timm.create_model(siglip_names[model_config], pretrained=True)
            encoder = SigLIPWrapper(encoder).to(device)
            encoder.eval()

        encoders.append(encoder)
    
    return encoders, encoder_types, architectures


def split_encoder_tokens(z, encoder_type):
    """
    Split the raw forward_features output of an encoder loaded by
    load_encoders into (patch_tokens [B, N, D], cls_token [B, D]).

    DINOv2 and SigLIP return dicts (SigLIP's global token is its attention-
    pooled output).
    """
    if 'dinov2' in encoder_type:
        return z['x_norm_patchtokens'], z['x_norm_clstoken']
    if 'siglip' in encoder_type:
        return z['patch_tokens'], z['global_token']
    raise NotImplementedError(f"Unknown encoder type: {encoder_type}")


def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    # Cut & paste from PyTorch official master until it's in a few official releases - RW
    # Method based on https://people.sc.fsu.edu/~jburkardt/presentations/truncated_normal.pdf
    def norm_cdf(x):
        # Computes standard normal cumulative distribution function
        return (1. + math.erf(x / math.sqrt(2.))) / 2.

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn("mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
                      "The distribution of values may be incorrect.",
                      stacklevel=2)

    with torch.no_grad():
        # Values are generated by using a truncated uniform distribution and
        # then using the inverse CDF for the normal distribution.
        # Get upper and lower cdf values
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)

        # Uniformly fill tensor with values from [l, u], then translate to
        # [2l-1, 2u-1].
        tensor.uniform_(2 * l - 1, 2 * u - 1)

        # Use inverse cdf transform for normal distribution to get truncated
        # standard normal
        tensor.erfinv_()

        # Transform to proper mean, std
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)

        # Clamp to ensure it's in the proper range
        tensor.clamp_(min=a, max=b)
        return tensor


def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)


def load_legacy_checkpoints(state_dict, encoder_depth):
    new_state_dict = dict()
    for key, value in state_dict.items():
        if 'decoder_blocks' in key:
            parts =key.split('.')
            new_idx = int(parts[1]) + encoder_depth
            parts[0] = 'blocks'
            parts[1] = str(new_idx)
            new_key = '.'.join(parts)
            new_state_dict[new_key] = value
        else:
            new_state_dict[key] = value
    return new_state_dict
