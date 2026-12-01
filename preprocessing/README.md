# Preprocessing

ImageNet is converted once into 256x256 center-cropped images and Stable Diffusion VAE
latents. The code follows [EDM2](https://github.com/NVlabs/edm2), reduced to the dataset
tools. Run the commands from the repository root; `<imagenet>` is the directory of the
ILSVRC 2012 download, with one sub-folder per class in `train/` and `val/`.

## Training set

```bash
# 1. Center-crop and resize the images to 256x256 (CPU)
python preprocessing/dataset_tools.py convert \
    --source=<imagenet>/train \
    --dest=data/imagenet_vae/imagenet_256_vae \
    --resolution=256x256 --transform=center-crop-dhariwal

# 2. Encode the images with the SD-VAE (GPU)
python preprocessing/dataset_tools.py encode \
    --source=data/imagenet_vae/imagenet_256_vae \
    --dest=data/imagenet_vae/vae-sd

# 3. Optional: pack the per-image latents into one array
python preprocessing/pack_latents.py \
    --source data/imagenet_vae/vae-sd --dest data/imagenet_vae
```

Step 2 has a multi-GPU version that writes the same files (equal up to small
floating-point differences from batching) and can be resumed:

```bash
python preprocessing/encode_multigpu.py \
    --source data/imagenet_vae/imagenet_256_vae --dest data/imagenet_vae/vae-sd \
    --repo-preprocessing preprocessing
```

Step 3 writes `latents.npy`, `latents_fnames.json` and `labels.npy` next to `vae-sd/`.
Training reads them with `--use-packed-latents true`, which avoids opening one file per
image and helps on network filesystems. Linear probing requires them.

`convert` and `encode` need an empty destination; delete a partial output before
re-running them.

## Validation set (linear probing only)

Repeat the three steps with `<imagenet>/val` as the source and `data/imagenet_vae_val`
as the destination. The validation images must be sorted into one sub-folder per class,
as in the training set, so that both splits use the same class indices.

## License

`dataset_tools.py`, `encoders.py`, `dnnlib/` and
`torch_utils/` derive from EDM2 and keep its license (CC BY-NC-SA 4.0, see the file
headers).
