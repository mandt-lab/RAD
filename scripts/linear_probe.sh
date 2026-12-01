#!/bin/bash
# Linear-probe one or more train.py checkpoints (REPA / SRA protocol, see
# linear_probe.py). Each run's results go to <exp_dir>/probe/linear_probe.csv.
#   bash scripts/linear_probe.sh --exp-dir <run dir> --steps "[100000, 400000]" [--num-gpus 4]
#   bash scripts/linear_probe.sh --ckpt <a>.pt [--ckpt <b>.pt ...]
# Any other flag is forwarded to linear_probe.py, e.g. --timesteps 0.25 0.5,
# --layers 4 8 12, --epochs 80 --batch-size 4096 (SRA), --beta 0.8.
set -e

# Run from the repository root, wherever the script is called from
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

CKPTS=(); STEPS=(); EXP_DIR=""; EXTRA=()
num_gpus=4
TRAIN_DIR="data/imagenet_vae"      # packed ImageNet-train latents (preprocessing/pack_latents.py); override with --train-dir
VAL_DIR="data/imagenet_vae_val"    # packed ImageNet-val latents (same format); override with --val-dir

while [[ $# -gt 0 ]]; do
    case $1 in
        --ckpt)      shift; while [[ $# -gt 0 && "$1" != --* ]]; do CKPTS+=("$1"); shift; done ;;
        --steps)     shift; while [[ $# -gt 0 && "$1" != --* ]]; do STEPS+=(${1//[\[\],]/ }); shift; done ;;
        --exp-dir)   EXP_DIR="$2"; shift 2 ;;
        --num-gpus)  num_gpus="$2"; shift 2 ;;
        --train-dir) TRAIN_DIR="$2"; shift 2 ;;
        --val-dir)   VAL_DIR="$2"; shift 2 ;;
        *)           EXTRA+=("$1"); shift ;;
    esac
done

for step in "${STEPS[@]}"; do
    [[ -n "$EXP_DIR" ]] || { echo "Error: --steps requires --exp-dir" >&2; exit 1; }
    CKPTS+=("$EXP_DIR/checkpoints/$(printf '%07d' "$((10#$step))").pt")
done
[[ ${#CKPTS[@]} -gt 0 ]] || { echo "Usage: $0 (--ckpt CKPT... | --exp-dir DIR --steps LIST) [--num-gpus N] [linear_probe.py flags]" >&2; exit 1; }
for ckpt in "${CKPTS[@]}"; do
    [[ -f "$ckpt" ]] || { echo "Error: checkpoint not found: $ckpt" >&2; exit 1; }
done

for ckpt in "${CKPTS[@]}"; do
    echo "Probing $ckpt (train $TRAIN_DIR, val $VAL_DIR, ${EXTRA[*]})"
    torchrun --nproc_per_node "$num_gpus" --master_port $((8000 + RANDOM % 1000)) linear_probe.py \
        --ckpt "$ckpt" --train-dir "$TRAIN_DIR" --val-dir "$VAL_DIR" "${EXTRA[@]}" \
        || echo "Warning: probing failed for $ckpt"
done
echo "Probing finished on $(date)"
