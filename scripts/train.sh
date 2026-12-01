#!/bin/bash
# Train a model with train.py on one node (all GPUs through `accelerate launch`).
#
#   bash scripts/train.sh --dataset-root data/imagenet_vae --output-root exps --model sit-b-2
#
# The defaults train RAD as in the paper (loss rad_cn_mod_flow, p = 1, RAD-B/2
# injecting after block 2, RAD-L/2 and RAD-XL/2 after block 8).
#
# Every flag below maps to one Hydra override of configs/config.yaml; any extra
# argument of the form key=value is forwarded to train.py unchanged, e.g.
#   bash scripts/train.sh ... loss.cfg_prob=0.1 seed=1
# Run `bash scripts/train.sh --help` for the full list.
set -e

# Run from the repository root, wherever the script is called from
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

# Paths
OUTPUT_ROOT="exps"                 # experiment folders are created under this directory
DATASET_ROOT="data/imagenet_vae"   # preprocessed ImageNet (see preprocessing/README.md)

# Model
model=sit-b-2             # backbone config (configs/model): sit-b-2 | sit-l-2 | sit-xl-2
encoder=dinov2-vit-b      # alignment encoder config (configs/encoder): dinov2-vit-b | dinov2-vit-l | siglip-vit-l
loss=rad_cn_mod_flow      # method config (configs/loss): rad_cn_mod_flow | rad_flow | rad_v1 | repa | reg
encoder_depth=""          # SiT block aligned to the encoder (and, for RAD, where the controls are injected); empty: 2 for
                          # --loss rad_cn_mod_flow on sit-b-2 (the paper's RAD-B/2), otherwise configs/model/<model>.yaml

# Method knobs. Empty values follow the loss config; the control-policy and
# flow knobs only exist for the rad_* configs and are ignored otherwise.
proj_coeff=0.5            # weight of the alignment (projection) loss
proj_p=""                 # adaptive alignment-loss weighting power p: w = 1 / (err + proj_c)^p; 0 disables;
                          # empty follows the loss config (1.0 for rad_cn_mod_flow, 0.0 otherwise)
proj_c=1e-3               # small constant in the adaptive-weight denominator
beta=1.0                  # policy scale during training
sample_dist=normal        # policy distribution
combine_scheme=""         # how the controls enter the backbone
num_control_tokens=1      # M: the controls are compressed to M tokens; null keeps all
gamma=0.6                 # rad_cn_mod_flow only: mean-removal strength of the control normalization
flow_coeff=1.0            # flow policies only: weight of the flow likelihood term
flow_depth=4              # flow policies only: number of coupling layers
flow_hidden=512           # flow policies only: hidden width of the coupling networks
flow_ctx_dim=256          # flow policies only: context dimension
flow_type=affine          # flow policies only: coupling transform
sigma_min=1e-3            # flow policies only: clamp on beta * sigma_t in the whitened residual

# Run control
num_gpus=4
batch_size=256            # GLOBAL batch size; train.py divides it by the number of GPUs
n_workers=4               # dataloader workers per GPU process
use_packed_latents=false  # read latents from the packed latents.npy (preprocessing/pack_latents.py) instead of per-image .npy files
max_train_steps=400000
checkpointing_steps=10000 # save a checkpoint every N steps
resume_step=-1            # resume from <exp_dir>/checkpoints/<step>.pt; -1 resumes from the latest checkpoint if one exists; 0 trains from scratch
logging=tensorboard       # tensorboard | wandb (wandb needs `wandb login` or WANDB_API_KEY)
compile=true              # torch.compile the model; false = eager (same numerics either way)
compile_mode=default      # default | reduce-overhead | max-autotune
compile_mode_model=""     # compile mode of the DDP-wrapped model only; empty follows --compile-mode
log_every=50              # log the training metrics every N steps

EXTRA_OVERRIDES=()        # key=value arguments forwarded to train.py

usage() {
    echo "Usage: $0 [options] [key=value ...]"
    echo ""
    echo "Paths:"
    echo "  --dataset-root DIR          Preprocessed dataset directory (default: $DATASET_ROOT)"
    echo "  --output-root DIR           Experiment root directory (default: $OUTPUT_ROOT)"
    echo "Model:"
    echo "  --model MODEL               sit-b-2 | sit-l-2 | sit-xl-2 (default: $model)"
    echo "  --encoder ENC               dinov2-vit-b | dinov2-vit-l | siglip-vit-l (default: $encoder)"
    echo "  --loss LOSS                 rad_cn_mod_flow | rad_flow | rad_v1 | repa | reg (default: $loss)"
    echo "  --encoder-depth N           SiT block aligned to the encoder. Default: 2 for --loss rad_cn_mod_flow"
    echo "                              on sit-b-2; otherwise the model config (sit-b-2: 4, sit-l-2 / sit-xl-2: 8)"
    echo "Method:"
    echo "  --proj-coeff C              Weight of the alignment loss (default: $proj_coeff)"
    echo "  --proj-p P                  Adaptive alignment-loss weighting power; 0 disables (default: from the"
    echo "                              loss config, 1.0 for rad_cn_mod_flow and 0.0 otherwise)"
    echo "  --proj-c C                  Constant in the adaptive-weight denominator (default: $proj_c)"
    echo "  --beta BETA                 Policy scale during training (default: $beta)"
    echo "  --sample-dist DIST          Policy distribution (default: $sample_dist)"
    echo "  --combine-scheme SCHEME     How the controls enter the backbone (default: from the loss config)"
    echo "  --num-control-tokens M      Number of control tokens; null keeps all (default: $num_control_tokens)"
    echo "  --gamma GAMMA               Control-normalization mean-removal strength (default: $gamma)"
    echo "  --flow-coeff C              Weight of the flow likelihood term (default: $flow_coeff)"
    echo "  --flow-depth D              Number of coupling layers (default: $flow_depth)"
    echo "  --flow-hidden H             Hidden width of the coupling networks (default: $flow_hidden)"
    echo "  --flow-ctx-dim C            Context dimension of the flow (default: $flow_ctx_dim)"
    echo "  --flow-type T               Coupling transform (default: $flow_type)"
    echo "  --sigma-min S               Clamp on beta * sigma_t in the whitened residual (default: $sigma_min)"
    echo "Run control:"
    echo "  --num-gpus N                Number of GPUs (default: $num_gpus)"
    echo "  --batch-size B              Global batch size, split across the GPUs (default: $batch_size)"
    echo "  --num-workers N             Dataloader workers per GPU process (default: $n_workers)"
    echo "  --use-packed-latents BOOL   Read the packed latents.npy (default: $use_packed_latents)"
    echo "  --max-train-steps STEPS     Number of training steps (default: $max_train_steps)"
    echo "  --checkpointing-steps N     Save a checkpoint every N steps (default: $checkpointing_steps)"
    echo "  --resume-step STEP          Checkpoint step to resume from; -1 = latest, 0 = from scratch (default: $resume_step)"
    echo "  --logging TRACKER           tensorboard | wandb (default: $logging)"
    echo "  --compile BOOL              torch.compile the model (default: $compile)"
    echo "  --compile-mode MODE         default | reduce-overhead | max-autotune (default: $compile_mode)"
    echo "  --compile-mode-model MODE   Compile mode of the DDP-wrapped model only (default: follows --compile-mode)"
    echo "  --log-every N               Log the training metrics every N steps (default: $log_every)"
    echo "  -h, --help                  Show this help message"
    echo ""
    echo "Any other argument of the form key=value is passed to train.py as a Hydra override."
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --output-root)          OUTPUT_ROOT="$2"; shift 2 ;;
        --dataset-root)         DATASET_ROOT="$2"; shift 2 ;;
        --model)                model="$2"; shift 2 ;;
        --encoder)              encoder="$2"; shift 2 ;;
        --loss)                 loss="$2"; shift 2 ;;
        --encoder-depth)        encoder_depth="$2"; shift 2 ;;
        --proj-coeff)           proj_coeff="$2"; shift 2 ;;
        --proj-p)               proj_p="$2"; shift 2 ;;
        --proj-c)               proj_c="$2"; shift 2 ;;
        --beta)                 beta="$2"; shift 2 ;;
        --sample-dist)          sample_dist="$2"; shift 2 ;;
        --combine-scheme)       combine_scheme="$2"; shift 2 ;;
        --num-control-tokens)   num_control_tokens="$2"; shift 2 ;;
        --gamma)                gamma="$2"; shift 2 ;;
        --flow-coeff)           flow_coeff="$2"; shift 2 ;;
        --flow-depth)           flow_depth="$2"; shift 2 ;;
        --flow-hidden)          flow_hidden="$2"; shift 2 ;;
        --flow-ctx-dim)         flow_ctx_dim="$2"; shift 2 ;;
        --flow-type)            flow_type="$2"; shift 2 ;;
        --sigma-min)            sigma_min="$2"; shift 2 ;;
        --num-gpus)             num_gpus="$2"; shift 2 ;;
        --batch-size)           batch_size="$2"; shift 2 ;;
        --num-workers)          n_workers="$2"; shift 2 ;;
        --use-packed-latents)   use_packed_latents="$2"; shift 2 ;;
        --max-train-steps)      max_train_steps="$2"; shift 2 ;;
        --checkpointing-steps)  checkpointing_steps="$2"; shift 2 ;;
        --resume-step)          resume_step="$2"; shift 2 ;;
        --logging)              logging="$2"; shift 2 ;;
        --compile)              compile="$2"; shift 2 ;;
        --compile-mode)         compile_mode="$2"; shift 2 ;;
        --compile-mode-model)   compile_mode_model="$2"; shift 2 ;;
        --log-every)            log_every="$2"; shift 2 ;;
        -h|--help)              usage; exit 0 ;;
        *=*)                    EXTRA_OVERRIDES+=("$1"); shift ;;
        *)                      echo "Unknown argument: $1"; usage; exit 1 ;;
    esac
done

if [[ ! -f "configs/loss/$loss.yaml" ]]; then
    echo "Error: unknown --loss '$loss' (no configs/loss/$loss.yaml)"
    exit 1
fi
if [[ ! -f "configs/model/$model.yaml" ]]; then
    echo "Error: unknown --model '$model' (no configs/model/$model.yaml)"
    exit 1
fi
if [[ "$logging" != tensorboard && "$logging" != wandb ]]; then
    echo "Error: --logging must be tensorboard or wandb (got '$logging')"
    exit 1
fi
if [[ ! -d "$DATASET_ROOT" ]]; then
    echo "Error: dataset directory not found: $DATASET_ROOT (see preprocessing/README.md)"
    exit 1
fi
# The global batch must split evenly across the GPUs (train.py divides it)
if (( batch_size % num_gpus != 0 )); then
    echo "Error: --batch-size $batch_size is not divisible by --num-gpus $num_gpus"
    exit 1
fi

# Keys that only exist in some loss configs: overriding a key that a config
# does not define makes Hydra fail, so add them per method
method_overrides=()
if [[ "$loss" == rad_* ]]; then
    method_overrides+=("loss.sample_dist=$sample_dist" "loss.beta=$beta"
                       "loss.num_control_tokens=$num_control_tokens")
    if [[ -n "$combine_scheme" ]]; then
        method_overrides+=("loss.combine_scheme=$combine_scheme")
    fi
fi
if [[ "$loss" == rad_cn_mod_flow ]]; then
    method_overrides+=("loss.gamma=$gamma")
fi
if [[ "$loss" == rad_flow || "$loss" == rad_cn_mod_flow ]]; then
    method_overrides+=("loss.flow_coeff=$flow_coeff" "loss.flow_depth=$flow_depth"
                       "loss.flow_hidden=$flow_hidden" "loss.flow_ctx_dim=$flow_ctx_dim"
                       "loss.flow_type=$flow_type" "loss.sigma_min=$sigma_min")
fi
# Without --encoder-depth: the paper's RAD-B/2 injects after block 2; every
# other combination follows configs/model/<model>.yaml
if [[ -z "$encoder_depth" && "$loss" == rad_cn_mod_flow && "$model" == sit-b-2 ]]; then
    encoder_depth=2
fi
if [[ -n "$encoder_depth" ]]; then
    method_overrides+=("model.encoder_depth=$encoder_depth")
fi
# Without --proj-p the weighting power follows the loss config
if [[ -n "$proj_p" ]]; then
    method_overrides+=("loss.proj_p=$proj_p")
fi
# training.compile_mode_model follows training.compile_mode unless it is set
if [[ -n "$compile_mode_model" ]]; then
    method_overrides+=("training.compile_mode_model=$compile_mode_model")
fi

TRAIN_ARGS=(
    model=$model
    encoder=$encoder
    loss=$loss
    logging=$logging
    training.mixed_precision=fp16
    training.compile=$compile
    training.compile_mode=$compile_mode
    training.log_every=$log_every
    training.checkpointing_steps=$checkpointing_steps
    training.max_train_steps=$max_train_steps
    loader.batch_size=$batch_size
    loader.num_workers=$n_workers
    data.use_packed_latents=$use_packed_latents
    data.data_dir="$DATASET_ROOT"
    output_dir="$OUTPUT_ROOT"
    loss.proj_coeff=$proj_coeff
    loss.proj_c=$proj_c
    resume_step=$resume_step
    "${method_overrides[@]}"
    "${EXTRA_OVERRIDES[@]}"
)

echo "======================================================"
echo "Training $loss on $model ($num_gpus GPUs, global batch $batch_size)"
echo "  dataset: $DATASET_ROOT"
echo "  output : $OUTPUT_ROOT"
echo "  train.py ${TRAIN_ARGS[*]}"
echo "======================================================"

MAIN_PORT=$((8000 + RANDOM % 1000))
accelerate launch --num_processes "$num_gpus" --main_process_port "$MAIN_PORT" train.py "${TRAIN_ARGS[@]}"

echo "Training finished on $(date)"
