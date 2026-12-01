#!/bin/bash
# Sample from one or more train.py checkpoints with generate.py and evaluate
# every batch (FID, sFID, IS, precision, recall) with the ADM evaluator.
#
#   bash scripts/generate.sh --exp-dir <run dir> --steps "[400000]" --num-gpus 4 \
#       --mode sde --num-steps "[250]" --betas "[0.7]" --num-fid-samples 50000 \
#       --ref-batch data/VIRTUAL_imagenet256_labeled.npz
#
# Results are appended to <run dir>/samples/metrics.csv, one row per batch.
# Run `bash scripts/generate.sh --help` for the full list of options.
set -e

# Run from the repository root, wherever the script is called from
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

# Python used for the ADM evaluator (evaluations/eval_samples.py). Default: the
# active environment's python, i.e. the one that samples. Set EVAL_PYTHON to the
# python of a separate TensorFlow environment (e.g. one built with
# "pip install tensorflow[and-cuda]") if TensorFlow cannot see the GPU in the
# sampling environment: the pip TensorFlow build loads a fixed cuDNN major
# version and silently evaluates on the CPU when PyTorch ships a different one.
EVAL_PYTHON="${EVAL_PYTHON:-python}"
# The pip TensorFlow build only sees the GPU if the CUDA runtime/cuDNN libs are
# on LD_LIBRARY_PATH (it does not locate its own nvidia-* pip packages); list
# the lib dirs of the nvidia-* packages installed next to the evaluator python
NVIDIA_LIB_DIRS="$("$EVAL_PYTHON" -c "import glob, os, nvidia; root = os.path.dirname(nvidia.__file__); print(':'.join(sorted(glob.glob(os.path.join(root, '*', 'lib')))))" 2>/dev/null || true)"
EVAL_ENV=()               # per-command environment for the evaluator
if [[ "$EVAL_PYTHON" == python ]]; then
    # Same env for sampling and evaluation: reuse the nvidia-* pip packages
    # that ship with torch, for every python in this script
    if [[ -n "$NVIDIA_LIB_DIRS" ]]; then
        export LD_LIBRARY_PATH="${NVIDIA_LIB_DIRS}:${LD_LIBRARY_PATH:-}"
    fi
else
    # Dedicated evaluator env: put its libs on LD_LIBRARY_PATH for the
    # evaluator command only, so the sampling env's torch keeps its own CUDA libs
    echo "Evaluator python: $EVAL_PYTHON"
    if [[ -n "$NVIDIA_LIB_DIRS" ]]; then
        EVAL_ENV=(env "LD_LIBRARY_PATH=${NVIDIA_LIB_DIRS}:${LD_LIBRARY_PATH:-}")
    fi
fi

# Script Default Arguments
CKPTS=()                  # one or more checkpoints to sample from
STEPS=()                  # alternatively: training steps, resolved against --exp-dir
EXP_DIR=""                # experiment dir of the run (required with --steps)
SAMPLE_DIR=""             # defaults to <exp_dir>/samples next to each checkpoint
REF_BATCH="data/VIRTUAL_imagenet256_labeled.npz"   # ADM ImageNet 256x256 reference batch (see README)
BETAS=()                  # RAD only: controller-policy beta values to sweep (empty = training value)
GAMMAS=()                 # RAD_CN_MOD_FLOW only: control-normalization gamma values to sweep (empty = training value)
num_gpus=2
num_fid_samples=10000     # number of samples generated per run (FID-10K by default; use 50000 for FID-50K)
mode=sde                  # solver: sde (Euler-Maruyama) | ode (Euler) | unipc (UniPC multistep predictor-corrector)
unipc_order=2             # unipc only: multistep order
unipc_variant=bh2         # unipc only: B(h) variant, bh1 | bh2
NUM_STEPS=()              # diffusion (sampler) steps to sweep (empty = 250)
remove=true               # true: delete each batch's samples once its evaluation succeeded (metrics.csv stays)
control_noise=fresh       # RAD only: fresh | fixed policy noise for the sampled controls (generate.py --control-noise)
control_mode=sample       # RAD flow variants: sample | mean control draw per sampler step (generate.py --control-mode)
control_k=1               # draws averaged per step for mean
CFG_SCALES=()             # classifier-free guidance scales to sweep (empty = 1.0, which disables CFG)
cls_cfg_scale=1.0         # REG checkpoints only; ignored otherwise
guidance_low=0.0          # CFG is applied for t in [guidance_low, guidance_high]
guidance_high=1.0
cfg_controls=shared       # RAD only, with cfg_scale > 1: shared | independent controls for a CFG pair (generate.py --cfg-controls)
control_rho=0.0           # RAD only, ode/sde: cross-token correlation of the policy noise (generate.py --control-rho)
guide_ckpt=""             # ode/sde: autoguidance weak model checkpoint (generate.py --guide-ckpt); empty = no autoguidance
guide_scale=1.0           # autoguidance scale w
guide_beta=""             # policy std of a RAD weak model (empty = the main model's beta)
balanced_labels=false     # true: class-balanced labels, sample g gets class g mod num_classes (generate.py --balanced-labels)
global_seed=0             # generate.py --global-seed (rank r of W GPUs uses seed global_seed * W + r)

# Parse command-line arguments
usage() {
    echo "Usage: $0 --ckpt CKPT [--ckpt CKPT ...] [--sample-dir SAMPLE_DIR]"
    echo "       $0 --exp-dir EXP_DIR --steps \"[50000, 100000, 250000]\" [--sample-dir SAMPLE_DIR]"
    echo "Options:"
    echo "  --ckpt CKPT               Path to a checkpoint (.pt) from train.py; repeat the"
    echo "                            flag (or pass a glob, e.g. --ckpt 'exp/checkpoints/*.pt')"
    echo "                            to sample from several checkpoints in sequence"
    echo "  --exp-dir EXP_DIR         Experiment dir of a run; used with --steps"
    echo "  --steps LIST              Training steps to sample, resolved to"
    echo "                            EXP_DIR/checkpoints/<step>.pt (brackets/commas optional)"
    echo "  --sample-dir SAMPLE_DIR   Where to write samples (default: <exp_dir>/samples per checkpoint)"
    echo "  --ref-batch REF_BATCH     ADM reference batch .npz used to evaluate each run"
    echo "                            (default: $REF_BATCH)"
    echo "  --betas LIST              RAD only: controller-policy beta values to sweep, e.g."
    echo "                            \"[0.5, 1.0, 1.5]\" (brackets/commas optional); each"
    echo "                            checkpoint is sampled once per beta. Default: a single"
    echo "                            run with the training-time beta from the checkpoint."
    echo "  --gammas LIST             RAD_CN_MOD_FLOW only: control-normalization gamma values to"
    echo "                            sweep (same syntax as --betas); every beta x gamma"
    echo "                            combination is sampled. Default: the training-time gamma."
    echo "  --mode sde|ode|unipc      Solver (default: $mode): sde = Euler-Maruyama, ode = Euler on"
    echo "                            the probability-flow ODE, unipc = UniPC multistep"
    echo "                            predictor-corrector on the same ODE (arXiv 2302.04867)"
    echo "  --num-steps LIST          Solver steps (= model evaluations, NFE) to sweep, e.g."
    echo "                            \"[50, 100, 250]\" (same syntax as --betas); every checkpoint"
    echo "                            x beta x gamma combination is sampled once per value. Not to"
    echo "                            be confused with the training steps of --steps. Default: 250."
    echo "  --unipc-order N           unipc only: multistep order (default: $unipc_order)"
    echo "  --unipc-variant bh1|bh2   unipc only: B(h) = h (bh1) or exp(h)-1 (bh2; default: $unipc_variant)"
    echo "  --control-noise fresh|fixed"
    echo "                            RAD only: fresh (default) draws new policy noise for the"
    echo "                            controls at every sampler step; fixed draws it once per"
    echo "                            sample and reuses it at every step of the trajectory."
    echo "                            fixed adds -ctrlfixed to the batch names, so fresh and"
    echo "                            fixed batches of the same settings never get mixed up."
    echo "  --control-mode MODE       RAD flow variants: sample | mean control draw per sampler step."
    echo "                            mean: plain average of the velocities over K policy draws (K"
    echo "                            denoiser calls per step). Composes with --control-noise fixed (K"
    echo "                            noises per sample) and the CFG control modes. Adds -ctrlmean<K>"
    echo "                            (before -beta) to the batch names."
    echo "                            Default: $control_mode"
    echo "  --control-k K             Draws averaged per step for mean (>= 2; default: $control_k)"
    echo "  --cfg-scale LIST          Classifier-free guidance scales to sweep, e.g. \"[1.5, 2.0]\""
    echo "                            (same syntax as --betas; one value is fine). Default: 1.0,"
    echo "                            which disables CFG."
    echo "  --guidance-low T          CFG is applied for t in [guidance-low, guidance-high]"
    echo "  --guidance-high T         (defaults: $guidance_low, $guidance_high)"
    echo "  --cls-cfg-scale S         REG only: CFG scale of the cls token (default: $cls_cfg_scale)"
    echo "  --cfg-controls shared|independent"
    echo "                            RAD only, with --cfg-scale > 1: shared (default) samples the"
    echo "                            controls once from the conditional policy and uses them for"
    echo "                            both the conditional and the unconditional prediction;"
    echo "                            independent lets each half sample its own controls and adds"
    echo "                            -cfgctrlindependent to the batch names."
    echo "  --control-rho R           RAD only, ode/sde: cross-token correlation of the policy noise,"
    echo "                            eps_i = R g + sqrt(1 - R^2) e_i with g shared by all tokens"
    echo "                            (default $control_rho = iid); a value != 0 adds -rho<R> to the batch names"
    echo "  --guide-ckpt CKPT         ode/sde: autoguidance weak model (e.g. an early checkpoint of"
    echo "                            the same run), applied on the CFG window [guidance-low,"
    echo "                            guidance-high] and on top of CFG; adds -ag<w>-g<ckpt name>"
    echo "  --guide-scale W           Autoguidance scale (default: $guide_scale)"
    echo "  --guide-beta B            Policy std of a RAD weak model (default: the main model's beta)"
    echo "  --balanced-labels [true|false]"
    echo "                            Class-balanced labels (sample g gets class g mod 1000; the"
    echo "                            VAR/MAR FID protocol) instead of random ones; adds -bal"
    echo "  --global-seed N           Sampling seed (default: $global_seed); a value != 0 changes the"
    echo "                            -seed<N> segment of the batch names"
    echo "  --num-gpus N              Number of GPUs to sample on (default: $num_gpus). The noise"
    echo "                            streams depend on it (one seed per rank, 128 samples per GPU"
    echo "                            per batch), so reproducing a batch needs the same GPU count."
    echo "  --num-fid-samples N       Number of samples to generate per checkpoint/beta"
    echo "                            (default: $num_fid_samples; use 50000 for FID-50K)"
    echo "  --remove [true|false]     Delete each batch's .png folder and .npz right after its"
    echo "                            metrics are written to metrics.csv (bare --remove means"
    echo "                            true; --remove false keeps the samples). Batches whose"
    echo "                            evaluation failed or was skipped are kept. Default: $remove"
    echo "  -h, --help            Show this help message"
    echo ""
    echo "Works for any method (RAD | REPA | REG): the model/method configuration"
    echo "is read from each checkpoint. The solver is chosen with --mode/--num-steps"
    echo "(plus --unipc-order/--unipc-variant for unipc, and, for RAD, --control-noise"
    echo "and --control-mode/--control-k), CFG"
    echo "with --cfg-scale/--guidance-low/--guidance-high"
    echo "(and --cfg-controls for RAD, --cls-cfg-scale for REG), the seed with"
    echo "--global-seed."
    echo "After each run the samples are evaluated (FID, sFID, IS, precision, recall)"
    echo "and appended with their metadata to <sample_dir>/metrics.csv; if the"
    echo "reference batch is missing, evaluation is skipped."
    echo "Re-runs: steps with an existing sample .npz skip generation (delete the"
    echo ".npz to force regeneration), but evaluation is always re-run; a batch that"
    echo "already has a row in metrics.csv gets that row replaced with the new metrics."
    echo "With --remove (the default) the .npz is gone after evaluation, so a re-run"
    echo "samples the batch again and replaces its row."
}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --ckpt)
            shift
            # consume every following value up to the next --flag, so both
            # repeated flags and an (expanded) glob after one flag work
            while [[ $# -gt 0 && "$1" != --* ]]; do
                CKPTS+=("$1")
                shift
            done
            ;;
        --exp-dir)
            EXP_DIR="$2"
            shift 2
            ;;
        --steps)
            shift
            # accept "[50000, 100000]", "50000,100000", or plain space-separated
            # values; strip brackets/commas and keep the numbers
            while [[ $# -gt 0 && "$1" != --* ]]; do
                for step in ${1//[\[\],]/ }; do
                    STEPS+=("$step")
                done
                shift
            done
            ;;
        --sample-dir)
            SAMPLE_DIR="$2"
            shift 2
            ;;
        --ref-batch)
            REF_BATCH="$2"
            shift 2
            ;;
        --betas)
            shift
            # same list syntax as --steps: "[0.5, 1.0]", "0.5,1.0", or space-separated
            while [[ $# -gt 0 && "$1" != --* ]]; do
                for beta in ${1//[\[\],]/ }; do
                    BETAS+=("$beta")
                done
                shift
            done
            ;;
        --gammas)
            shift
            while [[ $# -gt 0 && "$1" != --* ]]; do
                for gamma in ${1//[\[\],]/ }; do
                    GAMMAS+=("$gamma")
                done
                shift
            done
            ;;
        --mode)
            mode="$2"
            shift 2
            ;;
        --unipc-order)
            unipc_order="$2"
            shift 2
            ;;
        --unipc-variant)
            unipc_variant="$2"
            shift 2
            ;;
        --num-steps)
            shift
            while [[ $# -gt 0 && "$1" != --* ]]; do
                for n in ${1//[\[\],]/ }; do
                    NUM_STEPS+=("$n")
                done
                shift
            done
            ;;
        --control-noise)
            control_noise="$2"
            shift 2
            ;;
        --control-mode)
            control_mode="$2"
            shift 2
            ;;
        --control-k)
            control_k="$2"
            shift 2
            ;;
        --cfg-scale)
            shift
            while [[ $# -gt 0 && "$1" != --* ]]; do
                for scale in ${1//[\[\],]/ }; do
                    CFG_SCALES+=("$scale")
                done
                shift
            done
            ;;
        --cls-cfg-scale)
            cls_cfg_scale="$2"
            shift 2
            ;;
        --guidance-low)
            guidance_low="$2"
            shift 2
            ;;
        --guidance-high)
            guidance_high="$2"
            shift 2
            ;;
        --cfg-controls)
            cfg_controls="$2"
            shift 2
            ;;
        --control-rho)
            control_rho="$2"
            shift 2
            ;;
        --guide-ckpt)
            guide_ckpt="$2"
            shift 2
            ;;
        --guide-scale)
            guide_scale="$2"
            shift 2
            ;;
        --guide-beta)
            guide_beta="$2"
            shift 2
            ;;
        --balanced-labels)
            # bare flag, or an explicit true/false value
            if [[ "${2:-}" =~ ^(true|false)$ ]]; then
                balanced_labels="$2"
                shift 2
            else
                balanced_labels=true
                shift
            fi
            ;;
        --global-seed)
            global_seed="$2"
            shift 2
            ;;
        --num-gpus)
            num_gpus="$2"
            shift 2
            ;;
        --num-fid-samples)
            num_fid_samples="$2"
            shift 2
            ;;
        --remove)
            # bare flag, or an explicit true/false value
            if [[ "${2:-}" =~ ^(true|false)$ ]]; then
                remove="$2"
                shift 2
            else
                remove=true
                shift
            fi
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1"
            usage
            exit 1
            ;;
    esac
done

if [[ "$mode" != "sde" && "$mode" != "ode" && "$mode" != "unipc" ]]; then
    echo "Error: --mode must be sde, ode or unipc (got '$mode')"
    usage
    exit 1
fi
if [[ ! "$control_noise" =~ ^(fresh|fixed)$ ]]; then
    echo "Error: --control-noise must be fresh or fixed (got '$control_noise')"
    usage
    exit 1
fi
if [[ ! "$unipc_order" =~ ^[1-9]$ ]]; then
    echo "Error: --unipc-order must be a small positive integer (got '$unipc_order')"
    exit 1
fi
if [[ "$unipc_variant" != "bh1" && "$unipc_variant" != "bh2" ]]; then
    echo "Error: --unipc-variant must be bh1 or bh2 (got '$unipc_variant')"
    exit 1
fi
if [[ ! "$cfg_controls" =~ ^(shared|independent)$ ]]; then
    echo "Error: --cfg-controls must be shared or independent (got '$cfg_controls')"
    usage
    exit 1
fi
# generate.py writes these floats into the batch names the way python prints
# them (2 -> 2.0, 1.50 -> 1.5): normalize so find_npz looks for the same text
norm_float() {
    python -c "import sys; print(float(sys.argv[1]))" "$2" 2>/dev/null \
        || { echo "Error: $1 must be a number (got '$2')" >&2; return 1; }
}
cls_cfg_scale="$(norm_float --cls-cfg-scale "$cls_cfg_scale")" || exit 1
guidance_low="$(norm_float --guidance-low "$guidance_low")" || exit 1
guidance_high="$(norm_float --guidance-high "$guidance_high")" || exit 1
control_rho="$(norm_float --control-rho "$control_rho")" || exit 1
guide_scale="$(norm_float --guide-scale "$guide_scale")" || exit 1
if [[ -n "$guide_beta" ]]; then
    guide_beta="$(norm_float --guide-beta "$guide_beta")" || exit 1
fi
if ! awk -v r="$control_rho" 'BEGIN {exit !(0.0 <= r && r <= 1.0)}'; then
    echo "Error: --control-rho must be in [0, 1] (got $control_rho)"
    exit 1
fi
if [[ -n "$guide_ckpt" && ! -f "$guide_ckpt" ]]; then
    echo "Error: --guide-ckpt not found: $guide_ckpt"
    exit 1
fi
if [[ "$mode" == unipc && ( "$control_rho" != 0.0 || -n "$guide_ckpt" ) ]]; then
    echo "Error: --control-rho / --guide-ckpt apply to the Euler samplers (--mode ode | sde), not unipc"
    exit 1
fi
if [[ ! "$balanced_labels" =~ ^(true|false)$ ]]; then
    echo "Error: --balanced-labels must be true or false (got '$balanced_labels')"
    exit 1
fi
if [[ ! "$global_seed" =~ ^[0-9]+$ ]]; then
    echo "Error: --global-seed must be a non-negative integer (got '$global_seed')"
    exit 1
fi
if [[ ! "$control_mode" =~ ^(sample|mean)$ ]]; then
    echo "Error: --control-mode must be sample or mean (got '$control_mode')"
    usage
    exit 1
fi
if [[ ! "$control_k" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: --control-k must be a positive integer (got '$control_k')"
    exit 1
fi
if [[ "$control_mode" != sample && "$control_k" -lt 2 ]]; then
    echo "Error: --control-mode $control_mode needs --control-k >= 2 (got $control_k); K=1 is plain sampling"
    exit 1
fi
# RAD flow variants: control averaging per sampler step. The suffix generate.py
# adds is -ctrlmean<K>, placed before -beta/-gamma
ctrl_tag=""
if [[ "$control_mode" != sample ]]; then
    ctrl_tag="-ctrl${control_mode}${control_k}"
fi
if [[ ${#CFG_SCALES[@]} -eq 0 ]]; then
    CFG_SCALES=(1.0)
fi
for i in "${!CFG_SCALES[@]}"; do
    CFG_SCALES[i]="$(norm_float --cfg-scale "${CFG_SCALES[i]}")" || exit 1
done
if [[ ${#NUM_STEPS[@]} -eq 0 ]]; then
    NUM_STEPS=(250)
fi
for n in "${NUM_STEPS[@]}"; do
    if [[ ! "$n" =~ ^[1-9][0-9]*$ ]]; then
        echo "Error: --num-steps values must be positive integers (got '$n')"
        exit 1
    fi
done

# Resolve --steps to checkpoint paths (train.py saves them 7-digit zero-padded)
if [[ ${#STEPS[@]} -gt 0 ]]; then
    if [[ -z "$EXP_DIR" ]]; then
        echo "Error: --steps requires --exp-dir"
        usage
        exit 1
    fi
    for step in "${STEPS[@]}"; do
        CKPTS+=("$EXP_DIR/checkpoints/$(printf '%07d' "$((10#$step))").pt")
    done
fi

if [[ ${#CKPTS[@]} -eq 0 ]]; then
    echo "Error: provide checkpoint path(s) via --ckpt, or --exp-dir with --steps"
    usage
    exit 1
fi
for ckpt in "${CKPTS[@]}"; do
    if [[ ! -f "$ckpt" ]]; then
        echo "Error: checkpoint not found: $ckpt"
        exit 1
    fi
done

echo "======================================================"
echo "Launching sampling with the following parameters:"
echo "======================================================="

echo "Checkpoints (${#CKPTS[@]}): ${CKPTS[*]}"
echo "Sample dir: ${SAMPLE_DIR:-<exp_dir>/samples per checkpoint}"
echo "Betas: ${BETAS[*]:-<training-time value>}"
echo "Gammas: ${GAMMAS[*]:-<training-time value>}"
echo "Solver: $mode"
if [[ "$mode" == unipc ]]; then
    echo "UniPC order / variant: $unipc_order / $unipc_variant"
fi
echo "Control noise: $control_noise"
if [[ "$control_mode" != sample ]]; then
    echo "Control averaging: $control_mode (K=$control_k)"
fi
echo "CFG scales: ${CFG_SCALES[*]} (t in [$guidance_low, $guidance_high]; cls $cls_cfg_scale; controls $cfg_controls)"
if [[ "$control_rho" != 0.0 ]]; then
    echo "Control-noise correlation rho: $control_rho"
fi
if [[ -n "$guide_ckpt" ]]; then
    echo "Autoguidance: $guide_ckpt, scale $guide_scale, beta ${guide_beta:-<main beta>}"
fi
echo "Labels: $([[ "$balanced_labels" == true ]] && echo class-balanced || echo random); seed $global_seed"
echo "Solver steps (NFE): ${NUM_STEPS[*]}"
echo "Num FID samples: $num_fid_samples"
echo "Remove samples after evaluation: $remove"

# An empty beta/gamma means "don't pass --beta/--gamma" (use the checkpoint's value)
if [[ ${#BETAS[@]} -eq 0 ]]; then
    BETAS=("")
fi
if [[ ${#GAMMAS[@]} -eq 0 ]]; then
    GAMMAS=("")
fi

# GPU parameters
per_proc_batch_size=128

# Sampling parameters (sampler, CFG settings and the seed come from the command line)

# Arguments, batch-name suffix and metrics columns of the correlated policy
# noise, autoguidance and balanced labels; generate.py appends -rho<r>,
# -ag<w>-g<guide ckpt name> and -bal in this order, after -cfgctrl...
extra_args=()
extra_tag=""
extra_meta=()
if [[ "$control_rho" != 0.0 ]]; then
    extra_args+=(--control-rho "$control_rho")
    extra_tag+="-rho${control_rho}"
    extra_meta+=(--meta control_rho="$control_rho")
fi
if [[ -n "$guide_ckpt" ]]; then
    extra_args+=(--guide-ckpt "$guide_ckpt" --guide-scale "$guide_scale")
    guide_name="$(basename "$guide_ckpt")"
    extra_tag+="-ag${guide_scale}-g${guide_name%.*}"
    extra_meta+=(--meta guide_ckpt="$guide_ckpt" --meta guide_scale="$guide_scale")
    if [[ -n "$guide_beta" ]]; then
        extra_args+=(--guide-beta "$guide_beta")
        extra_meta+=(--meta guide_beta="$guide_beta")
    fi
fi
if [[ "$balanced_labels" == true ]]; then
    extra_args+=(--balanced-labels)
    extra_tag+="-bal"
    extra_meta+=(--meta balanced_labels=true)
fi

if [[ ! -f "$REF_BATCH" ]]; then
    echo "Reference batch not found ($REF_BATCH); evaluation will be skipped"
fi

# List existing sample batches for a step, restricted to one sampler and one
# override combination. `sampler` is the <mode><num_steps> segment generate.py
# puts right after -step<step> in the folder name (e.g. sde250), so batches
# drawn with a different sampler/step count never count as existing; the CFG
# segment (-cfg<s>-g<low>-<high>-seed<seed>, and -clscfg<s> on REG batches)
# must match the settings in effect too. `tag` is the suffix generate.py
# appends for the overrides in effect
# (-beta<b>-gamma<g>-ctrl<control_noise>-cfgctrl<cfg_controls>
# -rho<r>-ag<w>-g<guide ckpt name>-bal, each part only when set / not the default). With a tag, only batches ending in exactly that
# tag; without one, only batches generated with no override at all (no
# -beta/-gamma/-ctrl/-cfgctrl in the name)
# True if metrics.csv records a row for the given .npz name (eval_samples.py
# writes CRLF line endings: drop the trailing CR before comparing fields)
has_metrics_row() {
    local csv="$1" name="$2"
    [[ -f "$csv" ]] && awk -F, -v n="$name" '{sub(/\r$/, ""); for (i = 1; i <= NF; i++) if ($i == n) {f = 1; exit}} END {exit !f}' "$csv"
}

find_npz() {
    local sample_dir="$1" step="$2" sampler="$3" tag="$4" marker matches m kept=""
    local cfg_seg="-cfg${cfg_scale}-g${guidance_low}-${guidance_high}-seed${global_seed}"
    matches="$(ls -t "$sample_dir"/*step"${step}"-"${sampler}""${cfg_seg}"*"${tag}".npz 2>/dev/null)"
    # REG batches also carry -clscfg<s>: keep only the ones with this cls scale
    while IFS= read -r m; do
        if [[ -n "$m" && ( "$m" != *-clscfg* || "$m" == *"-clscfg${cls_cfg_scale}-"* || "$m" == *"-clscfg${cls_cfg_scale}.npz" ) ]]; then
            kept+="$m"$'\n'
        fi
    done <<<"$matches"
    matches="${kept%$'\n'}"
    # drop batches carrying an override that is not part of this tag (e.g. a
    # -beta<b>-gamma<g> batch when only a gamma override is in effect, or a
    # -ctrlfixed batch when sampling with fresh control noise). The -ctrl*
    # markers are spelled out: -ctrlfixed and -ctrlmean<K> share the -ctrl prefix
    for marker in -beta -gamma -ctrlfixed -ctrlmean -cfgctrl -rho -ag -bal; do
        [[ "$tag" == *"$marker"* ]] || matches="$(grep -v -- "$marker" <<<"$matches")"
    done
    head -1 <<<"$matches"
}

for ckpt in "${CKPTS[@]}"; do
    # Checkpoints live in <exp_dir>/checkpoints/<step>.pt; default samples to <exp_dir>/samples
    sample_dir="${SAMPLE_DIR:-$(dirname "$(dirname "$ckpt")")/samples}"
    step="$(basename "$ckpt" .pt)"

    for num_steps in "${NUM_STEPS[@]}"; do
    # <mode><num_steps> segment generate.py puts in the batch name; unipc
    # batches also carry their order/variant so different orders never alias
    sampler="${mode}${num_steps}"
    solver_args=()
    solver_meta=()
    if [[ "$mode" == unipc ]]; then
        sampler="${sampler}-o${unipc_order}${unipc_variant}"
        solver_args=(--unipc-order "$unipc_order" --unipc-variant "$unipc_variant")
        solver_meta=(--meta unipc_order="$unipc_order" --meta unipc_variant="$unipc_variant")
    fi
    for cfg_scale in "${CFG_SCALES[@]}"; do
    # CFG is active (generate.py: cfg_scale > 1.0)
    cfg_on="$(awk -v s="$cfg_scale" 'BEGIN {print (s > 1.0) ? 1 : 0}')"
    for beta in "${BETAS[@]}"; do
    for gamma in "${GAMMAS[@]}"; do
        # --beta/--gamma overrides for generate.py, the matching sample-name
        # suffix, and a label for the log
        override_args=()
        tag=""
        beta_label="step $step $sampler${ctrl_tag:+ ctrl $control_mode$control_k}"
        if [[ -n "$gamma" ]]; then
            override_args=(--gamma "$gamma" "${override_args[@]}")
            tag="-gamma${gamma}${tag}"
            beta_label="$beta_label gamma $gamma"
        fi
        if [[ -n "$beta" ]]; then
            override_args=(--beta "$beta" "${override_args[@]}")
            tag="-beta${beta}${tag}"
            beta_label="$beta_label beta $beta"
        fi
        # generate.py puts the control-averaging suffix before -beta/-gamma
        tag="${ctrl_tag}${tag}"
        if [[ "$control_noise" != fresh ]]; then
            tag="${tag}-ctrl${control_noise}"
            beta_label="$beta_label ctrl $control_noise"
        fi
        if [[ "$cfg_on" == 1 ]]; then
            beta_label="$beta_label cfg $cfg_scale"
            if [[ "$cfg_controls" != shared ]]; then
                tag="${tag}-cfgctrl${cfg_controls}"
                beta_label="$beta_label cfgctrl $cfg_controls"
            fi
        fi
        if [[ -n "$extra_tag" ]]; then
            tag="${tag}${extra_tag}"
            beta_label="$beta_label ${extra_tag#-}"
        fi

        # Reuse an existing sample batch for this step/override combination;
        # only generate what's missing
        npz="$(find_npz "$sample_dir" "$step" "$sampler" "$tag")"
        if [[ -n "$npz" ]]; then
            echo "$beta_label: sample batch exists ($(basename "$npz")), skipping generation"
        else
            RANDOM_PORT=$((8000 + RANDOM % 1000))
            echo "Sampling from $ckpt (${beta_label#step $step }) (port $RANDOM_PORT) -> $sample_dir"

            # a failed generation only costs this checkpoint/beta its samples/metrics row
            torchrun --nproc_per_node $num_gpus --master_port $RANDOM_PORT generate.py \
                --ckpt "$ckpt" \
                --sample-dir "$sample_dir" \
                --global-seed $global_seed \
                --per-proc-batch-size $per_proc_batch_size \
                --num-fid-samples $num_fid_samples \
                --mode $mode \
                --num-steps $num_steps \
                --cfg-scale $cfg_scale \
                --cls-cfg-scale $cls_cfg_scale \
                --guidance-low $guidance_low \
                --guidance-high $guidance_high \
                "${solver_args[@]}" \
                --control-noise $control_noise \
                --control-mode $control_mode \
                --control-k $control_k \
                --cfg-controls $cfg_controls \
                "${override_args[@]}" \
                "${extra_args[@]}" \
                || { echo "Warning: generation failed for $beta_label; skipping it"; continue; }

            npz="$(find_npz "$sample_dir" "$step" "$sampler" "$tag")"
            if [[ -z "$npz" ]]; then
                echo "No sample .npz found for $beta_label in $sample_dir; skipping its evaluation"
                continue
            fi
        fi

        # Always (re)evaluate: a batch already recorded in metrics.csv gets its
        # row replaced by eval_samples.py rather than skipped
        if [[ ! -f "$REF_BATCH" ]]; then
            continue
        fi

        # Evaluate this run before moving on to the next one; the reference
        # statistics are disk-cached by eval_samples.py, so only the first
        # evaluation pays the cost of computing them
        beta_meta=()
        if [[ -n "$beta" ]]; then
            beta_meta+=(--meta beta="$beta")
        fi
        if [[ -n "$gamma" ]]; then
            beta_meta+=(--meta gamma="$gamma")
        fi
        if [[ "$control_mode" != sample ]]; then
            beta_meta+=(--meta control_mode="$control_mode" --meta control_k="$control_k")
        fi
        echo "Evaluating $npz -> $sample_dir/metrics.csv"
        if ! "${EVAL_ENV[@]}" "$EVAL_PYTHON" evaluations/eval_samples.py \
            --sample-batch "$npz" \
            --ref-batch "$REF_BATCH" \
            --csv "$sample_dir/metrics.csv" \
            --meta mode=$mode \
            --meta sampling_steps=$num_steps \
            --meta cfg_scale=$cfg_scale \
            --meta cls_cfg_scale=$cls_cfg_scale \
            --meta guidance_low=$guidance_low \
            --meta guidance_high=$guidance_high \
            --meta seed=$global_seed \
            "${solver_meta[@]}" \
            --meta control_noise=$control_noise \
            --meta cfg_controls=$cfg_controls \
            "${beta_meta[@]}" \
            "${extra_meta[@]}"; then
            echo "Warning: evaluation failed for $beta_label"
            continue
        fi

        # --remove: the batch's metrics are recorded, so drop its samples
        # (the .png folder and the .npz); metrics.csv stays
        if [[ "$remove" == true ]]; then
            if [[ "$npz" == *.npz ]] && has_metrics_row "$sample_dir/metrics.csv" "$(basename "$npz")"; then
                echo "Removing samples of $beta_label: $(basename "$npz") and its .png folder"
                rm -rf -- "${npz%.npz}" "$npz"
            else
                echo "Warning: no metrics row found for $(basename "$npz"); keeping its samples"
            fi
        fi
    done
    done
    done
    done
done

echo "Sampling finished on $(date)"
