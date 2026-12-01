from copy import deepcopy
import logging
import os
import threading
from pathlib import Path
from collections import OrderedDict

import hydra
from omegaconf import DictConfig, OmegaConf

import torch
from tqdm.auto import tqdm
from torch.utils.data import DataLoader

from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import ProjectConfiguration, TorchDynamoPlugin, set_seed

from models.sit import SiT_models  # importing also registers the SiT variants
import loss  # noqa: F401 -- imported for its side effect of populating the losses registry
from registry import build_module, get_module
from utils import load_encoders, load_latest_checkpoint, split_encoder_tokens
from dataset import CustomDataset

from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torchvision.transforms import Normalize

SIGLIP_DEFAULT_MEAN = (0.5, 0.5, 0.5)
SIGLIP_DEFAULT_STD = (0.5, 0.5, 0.5)


def preprocess_raw_image(x, enc_type):
    resolution = x.shape[-1]
    if 'dinov2' in enc_type:
        x = x / 255.
        x = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(x)
        x = torch.nn.functional.interpolate(x, 224 * (resolution // 256), mode='bicubic')
    elif 'siglip' in enc_type:
        # SigLIP-256 models take the 256x256 image directly, scaled to [-1, 1]
        x = x / 255.
        x = Normalize(SIGLIP_DEFAULT_MEAN, SIGLIP_DEFAULT_STD)(x)

    return x


@torch.no_grad()
def sample_posterior(moments, latents_scale=1., latents_bias=0.):
    mean, std = torch.chunk(moments, 2, dim=1)
    z = mean + std * torch.randn_like(mean)
    z = (z * latents_scale + latents_bias) 
    return z 


@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    Step the EMA model towards the current model. Multi-tensor (_foreach_)
    ops: the per-parameter loop costs ~2 kernel launches per tensor per step,
    which is pure CPU dispatch overhead at SiT-B scale (~300 launches).
    """
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())

    targets, sources = [], []
    for name, param in model_params.items():
        name = name.replace("module.", "").replace("_orig_mod.", "")
        # TODO: Consider applying only to params that require_grad to avoid small numerical changes of pos_embed
        targets.append(ema_params[name])
        sources.append(param.data)
    torch._foreach_mul_(targets, decay)
    torch._foreach_add_(targets, sources, alpha=1 - decay)


def create_logger(logging_dir):
    """
    Create a logger that writes to a log file and stdout.
    """
    logging.basicConfig(
        level=logging.INFO,
        format='[\033[34m%(asctime)s\033[0m] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")],
        force=True,  # win over any handler installed by imports before main() runs
    )
    logger = logging.getLogger(__name__)
    return logger


def requires_grad(model, flag=True):
    """
    Set requires_grad flag for all parameters in a model.
    """
    for p in model.parameters():
        p.requires_grad = flag


def flatten_cfg(cfg_dict, prefix=""):
    """
    Flatten a nested config dict into dotted scalar keys
    (tensorboard's hparams logger rejects dicts/None values).
    """
    flat = {}
    for k, v in cfg_dict.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            flat.update(flatten_cfg(v, key))
        elif isinstance(v, (int, float, str, bool)):
            flat[key] = v
        else:
            flat[key] = str(v)
    return flat


#################################################################################
#                                  Training Loop                                #
#################################################################################

def unwrap_to_base(model):
    """Strip the torch.compile (OptimizedModule._orig_mod) and DDP (.module)
    wrappers added by accelerator.prepare and return the plain module.
    (accelerator.unwrap_model keeps the compile wrapper on purpose.)"""
    from torch.nn.parallel import DistributedDataParallel as DDP
    while True:
        if hasattr(model, "_orig_mod"):
            model = model._orig_mod
        elif isinstance(model, DDP):
            model = model.module
        else:
            return model


@hydra.main(config_path="configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    # Setup accelerator
    logging_dir = Path(cfg.output_dir, cfg.logging_dir)
    accelerator_project_config = ProjectConfiguration(
        project_dir=cfg.output_dir, logging_dir=logging_dir
    )

    # torch.compile (inductor) is applied by accelerator.prepare after the DDP
    # wrap ("compile last"), so dynamo's DDP optimizer can keep the all-reduce
    # overlapped with the backward; training.compile=false runs eager.
    # compile_mode_model=reduce-overhead replays the compiled regions as CUDA
    # graphs, removing the remaining per-kernel launch overhead on Grace; when
    # inductor can't capture (watch for "skipping cudagraphs" in the log) it
    # degrades to default-mode behavior rather than failing.
    dynamo_plugin = (
        TorchDynamoPlugin(backend="inductor", mode=str(cfg.training.compile_mode_model))
        if cfg.training.compile else None
    )
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        mixed_precision=cfg.training.mixed_precision,
        log_with=cfg.logging.report_to,
        project_config=accelerator_project_config,
        dynamo_plugin=dynamo_plugin,
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=False)]  # There are no unused params
    )

    # Setup logging and result dirs
    if accelerator.is_main_process:
        os.makedirs(cfg.output_dir, exist_ok=True)  # Make results folder (holds all experiment subfolders)
        save_dir = os.path.join(cfg.output_dir, cfg.exp_name)
        os.makedirs(save_dir, exist_ok=True)
        # Save the fully-resolved config alongside the experiment
        OmegaConf.save(OmegaConf.to_container(cfg, resolve=True), os.path.join(save_dir, "config.yaml"))
        checkpoint_dir = f"{save_dir}/checkpoints"  # Stores saved model checkpoints
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(save_dir)
        logger.info(f"Experiment directory created at {save_dir}")
        logger.info(f"Config:\n{OmegaConf.to_yaml(cfg, resolve=True)}")
    else:
        # Only rank 0 logs; silence INFO logs (model/loss init, per-step logs) elsewhere
        logging.getLogger().setLevel(logging.WARNING)
    device = accelerator.device
    if torch.backends.mps.is_available():
        accelerator.native_amp = False
    if cfg.seed is not None:
        set_seed(cfg.seed + accelerator.process_index)

    # Create Encoders
    assert cfg.data.resolution % 8 == 0, "Image size must be divisible by 8 (for the VAE encoder)."
    latent_size = cfg.data.resolution // 8
    # Serialize the first load: on a cold torch.hub/HF cache, concurrent ranks
    # race the download+extract and corrupt the cache. Main process fetches,
    # the rest wait and then read the warm cache.
    if accelerator.is_main_process:
        encoders, encoder_types, architectures = load_encoders(
            cfg.encoder.enc_type, device, cfg.data.resolution
        )
    accelerator.wait_for_everyone()
    if not accelerator.is_main_process:
        encoders, encoder_types, architectures = load_encoders(
            cfg.encoder.enc_type, device, cfg.data.resolution
        )
    # The frozen alignment encoders run inside the step loop; eager per-op
    # dispatch of a full ViT forward leaves the GPU idle between kernels
    # (measured ~60% SM util on GH200), so compile them alongside the model.
    if cfg.training.compile:
        for encoder in encoders:
            encoder.forward_features = torch.compile(
                encoder.forward_features, mode=str(cfg.training.compile_mode)
            )
    # SigLIP has no cls token (its global token is the MAP-pooled head
    # output), so variants that train on the encoder cls token can't use it
    if any('siglip' in et for et in encoder_types) and cfg.loss.name == 'REG':
        raise NotImplementedError(
            f"{cfg.loss.name} trains on the encoder cls token; SigLIP has none. "
            "Use a cls-token encoder (e.g. dinov2-vit-b) or a non-CLS variant."
        )
    z_dims = [encoder.embed_dim for encoder in encoders]

    # Create SiT denoisers
    block_kwargs = {"fused_attn": cfg.model.fused_attn, "qk_norm": cfg.model.qk_norm}
    if cfg.model.variant.startswith("RAD"):
        # RAD_v1-specific architecture options live in the method (loss) config
        block_kwargs.update(
            combine_scheme=cfg.loss.combine_scheme,
            sample_dist=cfg.loss.sample_dist,
            beta=cfg.loss.beta,  # policy std; sample_ut must match the training-time sample_controls
            num_control_tokens=cfg.loss.num_control_tokens,
            # controls are the encoder patch tokens (no cls); the encoder pos_embed is
            # resampled to the training resolution in load_encoders and includes the
            # cls slot, so subtract it. Encoders without a cls token (SigLIP)
            # expose their patch-token count directly instead.
            num_encoder_tokens=(
                encoders[0].num_patch_tokens
                if hasattr(encoders[0], 'num_patch_tokens')
                else encoders[0].pos_embed.shape[1] - 1
            ),
            path_type=cfg.loss.path_type,  # sample_ut noises controls with the same interpolant
        )
        if cfg.model.variant == "RAD_CN_MOD_FLOW":
            # control-normalization strength (SiT_RAD_CN.process_controls)
            block_kwargs.update(gamma=cfg.loss.gamma)
        if cfg.model.variant in ("RAD_FLOW", "RAD_CN_MOD_FLOW"):
            # coupling-flow policy architecture (SiT_RAD_Flow / ControlFlow)
            block_kwargs.update(
                flow_depth=cfg.loss.flow_depth,
                flow_hidden=cfg.loss.flow_hidden,
                flow_ctx_dim=cfg.loss.flow_ctx_dim,
                flow_type=cfg.loss.flow_type,
            )

    model = SiT_models[cfg.model.name](
        model_cls=get_module("sit_variants", cfg.model.variant),
        input_size=latent_size,
        num_classes=cfg.model.num_classes,
        use_cfg=(cfg.loss.cfg_prob > 0),
        class_dropout_prob=cfg.loss.cfg_prob,
        z_dims=z_dims,
        encoder_depth=cfg.model.encoder_depth,
        **block_kwargs
    )

    model = model.to(device)
    raw_model = model  # the plain SiT module (no DDP / compile wrappers): EMA source + checkpoint state
    ema = deepcopy(model).to(device)  # Create an EMA of the model for use after training
    requires_grad(ema, False)
    
    latents_scale = torch.tensor(
        [0.18215, 0.18215, 0.18215, 0.18215]
    ).view(1, 4, 1, 1).to(device)
    latents_bias = torch.tensor(
        [0., 0., 0., 0.]
    ).view(1, 4, 1, 1).to(device)

    # Create the loss function: cfg.loss entries matching the registered
    # class's constructor kwargs are passed automatically, so a new loss only
    # needs a decorated class in loss.py and a config in configs/loss.
    loss_fn = build_module("losses", cfg.loss.name, cfg.loss)
    if accelerator.is_main_process:
        logger.info(f"SiT Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Setup optimizer (we used default Adam betas=(0.9, 0.999) and a constant learning rate of 1e-4 in our paper):
    if cfg.training.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.optim.learning_rate,
        betas=(cfg.optim.beta1, cfg.optim.beta2),
        weight_decay=cfg.optim.weight_decay,
        eps=cfg.optim.epsilon,
        # single fused kernel instead of one multi-tensor op per adam term
        fused=(bool(cfg.optim.get("fused", False)) and device.type == "cuda"),
    )

    # Setup data:
    train_dataset = CustomDataset(cfg.data.data_dir, use_packed_latents=cfg.data.use_packed_latents)
    local_batch_size = int(cfg.loader.batch_size // accelerator.num_processes)
    # persistent_workers/prefetch_factor are only valid with worker processes
    worker_kwargs = dict(
        persistent_workers=cfg.loader.persistent_workers,
        prefetch_factor=cfg.loader.prefetch_factor,
    ) if cfg.loader.num_workers > 0 else {}
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=local_batch_size,
        shuffle=cfg.loader.shuffle,
        num_workers=cfg.loader.num_workers,
        pin_memory=cfg.loader.pin_memory,
        drop_last=cfg.loader.drop_last,
        **worker_kwargs
    )
    if accelerator.is_main_process:
        logger.info(f"Dataset contains {len(train_dataset):,} images ({cfg.data.data_dir})")
    
    # Prepare models for training:
    update_ema(ema, model, decay=0)  # Ensure EMA is initialized with synced weights
    model.train()  # important! This enables embedding dropout for classifier-free guidance
    ema.eval()  # EMA model should always be in eval mode
    
    # resume: a positive resume_step loads that exact checkpoint (hard error
    # if missing); -1 auto-resumes from the newest loadable checkpoint so a
    # preempted-and-requeued job continues instead of restarting from scratch
    # (falls through to training from scratch when none exist); 0 trains from
    # scratch
    global_step = 0
    ckpt = None
    if cfg.resume_step == -1:
        ckpt = load_latest_checkpoint(
            f'{os.path.join(cfg.output_dir, cfg.exp_name)}/checkpoints'
            )
    elif cfg.resume_step > 0:
        ckpt_name = str(cfg.resume_step).zfill(7) +'.pt'
        ckpt = torch.load(
            f'{os.path.join(cfg.output_dir, cfg.exp_name)}/checkpoints/{ckpt_name}',
            map_location='cpu',
            )
    if ckpt is not None:
        raw_model.load_state_dict(ckpt['model'])
        ema.load_state_dict(ckpt['ema'])
        optimizer.load_state_dict(ckpt['opt'])
        global_step = ckpt['steps']

    model, optimizer, train_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader
    )
    # prepare may have wrapped the model in DDP and torch.compile; the raw
    # module (shared parameters) stays the source of truth for EMA/checkpoints
    assert unwrap_to_base(model) is raw_model, f"unexpected model wrapping: {type(model).__name__}"
    # The RAD_FLOW NLL runs the coupling flow outside the compiled model
    # forward (loss.control_nll), ~50 small eager fp32 ops per step; compile
    # it too. Instance attribute only — state_dict/EMA are unaffected.
    if cfg.training.compile and hasattr(raw_model, "control_flow"):
        raw_model.control_flow.nll = torch.compile(
            raw_model.control_flow.nll, mode=str(cfg.training.compile_mode)
        )
    if accelerator.is_main_process:
        logger.info(f"Model wrappers: {type(model).__name__}, compile={cfg.training.compile}, "
                    f"compile_mode={cfg.training.compile_mode_model} (model) / "
                    f"{cfg.training.compile_mode} (encoders+flow-nll), "
                    f"mixed_precision={cfg.training.mixed_precision}")

    if accelerator.is_main_process:
        tracker_config = flatten_cfg(OmegaConf.to_container(cfg, resolve=True))
        accelerator.init_trackers(
            project_name=cfg.logging.wandb_project,
            config=tracker_config,
            init_kwargs={
                "wandb": {"name": f"{cfg.exp_name}", "entity": cfg.logging.wandb_entity}
            },
        )


    progress_bar = tqdm(
        range(0, cfg.training.max_train_steps),
        initial=global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )

    # Checkpoints are written by a background thread: a synchronous torch.save
    # of the ~2.3GB checkpoint to a slow/parallel filesystem stalls every GPU
    # for the duration (minutes per save on a slow network filesystem). The state is
    # deep-copied to CPU synchronously (~2s) so the thread sees a frozen
    # snapshot while training keeps mutating the live tensors.
    ckpt_thread = None

    def _to_cpu(obj):
        if torch.is_tensor(obj):
            return obj.detach().to("cpu", copy=True)
        if isinstance(obj, dict):
            return {k: _to_cpu(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_to_cpu(v) for v in obj]
        return obj

    log_every = max(int(cfg.training.log_every), 1)
    # With several compiled functions per step (encoder -> model -> flow NLL),
    # CUDA-graph trees mis-infer the step boundary and a replay can overwrite a
    # prior graph's still-referenced output ("accessing tensor output of
    # CUDAGraphs that has been overwritten by a subsequent run"); an explicit
    # generation mark at the top of each step keeps same-step accesses valid.
    mark_cudagraph_step = cfg.training.compile and "reduce-overhead" in (
        str(cfg.training.compile_mode), str(cfg.training.compile_mode_model)
    )
    for epoch in range(cfg.training.epochs):
        model.train()
        for raw_image, x, y in train_dataloader:
            if mark_cudagraph_step:
                torch.compiler.cudagraph_mark_step_begin()
            # pinned-memory H2D copies can overlap with kernel dispatch
            raw_image = raw_image.to(device, non_blocking=True)
            x = x.squeeze(dim=1).to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            # CFG label dropping happens inside the model's LabelEmbedder (rate: loss.cfg_prob)
            labels = y
            with torch.no_grad():
                x = sample_posterior(x, latents_scale=latents_scale, latents_bias=latents_bias)
                zs = []
                with accelerator.autocast():
                    for encoder, encoder_type in zip(encoders, encoder_types):
                        raw_image_ = preprocess_raw_image(raw_image, encoder_type)
                        z = encoder.forward_features(raw_image_)
                        dense_z, cls_token = split_encoder_tokens(z, encoder_type)
                        if cfg.loss.name == 'REG':
                            # REG denoises the cls token jointly, so it is
                            # prepended to the alignment targets as well
                            dense_z = torch.cat([cls_token.unsqueeze(1), dense_z], dim=1)
                        zs.append(dense_z)

            with accelerator.accumulate(model):
                model_kwargs = dict(y=labels)
                if cfg.loss.name == 'REG':
                    loss, loss_logs = loss_fn(model, x, model_kwargs, zs=zs, cls_token=cls_token)
                else:
                    loss, loss_logs = loss_fn(model, x, model_kwargs, zs=zs)

                ## optimization
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(model.parameters(), cfg.optim.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                if accelerator.sync_gradients:
                    update_ema(ema, raw_model)

            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1                
            if global_step % cfg.training.checkpointing_steps == 0 and global_step > 0:
                if accelerator.is_main_process:
                    if ckpt_thread is not None:
                        ckpt_thread.join()  # at most one save in flight
                    checkpoint = {
                        "model": _to_cpu(raw_model.state_dict()),
                        "ema": _to_cpu(ema.state_dict()),
                        "opt": _to_cpu(optimizer.state_dict()),
                        "cfg": OmegaConf.to_container(cfg, resolve=True),
                        "steps": global_step,
                    }
                    checkpoint_path = f"{checkpoint_dir}/{global_step:07d}.pt"

                    def _save(ckpt=checkpoint, path=checkpoint_path):
                        torch.save(ckpt, path)
                        logger.info(f"Saved checkpoint to {path}")

                    ckpt_thread = threading.Thread(target=_save, daemon=False)
                    ckpt_thread.start()

            # Metrics are gathered across ranks and pulled to the host (a sync
            # point) only every log_every steps and at the final step
            if accelerator.sync_gradients and (
                    global_step % log_every == 0 or global_step >= cfg.training.max_train_steps):
                logs = {"loss_final": loss.detach(), **loss_logs, "grad_norm": grad_norm}
                logs = {key: accelerator.gather(value).mean().detach().item()
                        for key, value in logs.items()}

                log_message = ", ".join(f"{key}: {value:.6f}" for key, value in logs.items())
                logging.info(f"Step: {global_step}, Training Logs: {log_message}")

                progress_bar.set_postfix(**logs)
                accelerator.log(logs, step=global_step)

            if global_step >= cfg.training.max_train_steps:
                break
        if global_step >= cfg.training.max_train_steps:
            break

    # Don't exit with a checkpoint write still in flight
    if accelerator.is_main_process and ckpt_thread is not None:
        ckpt_thread.join()

    model.eval()  # important! This disables randomized embedding dropout
    # do any sampling/FID calculation/etc. with ema (or model) in eval mode ...
    
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        logger.info("Done!")
    accelerator.end_training()

if __name__ == "__main__":
    main()
