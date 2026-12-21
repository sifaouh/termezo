#!/bin/bash
# Usage:
#   ALLOWED_GPUS="0 1" ./scripts/terMeZO_instruct_tmux.sh 

source "${TERMEZO_SCRIPT_DIR:-$(dirname "${BASH_SOURCE[0]}")}/_runtime_env_tmux.sh"

LOG_DIR="${LOG_DIR:-./logs_terMeZO_instruct}"
SAVE_DIR="${SAVE_DIR:-./checkpoints/terMeZO_instruct/}"
mkdir -p "$LOG_DIR"
mkdir -p "$SAVE_DIR"

if [[ -n "${MODEL_IDS:-}" ]]; then
    read -r -a MODEL_IDS <<< "$MODEL_IDS"
else
MODEL_IDS=(
    "tiiuae/Falcon-E-1B-Base"
    "tiiuae/Falcon-E-3B-Base"
)
fi
declare -A MODEL_BY_TAG=()
for _mid in "${MODEL_IDS[@]}"; do MODEL_BY_TAG["${_mid##*/}"]="$_mid"; done

TRAIN="${NUM_TRAIN:-0}"
DEV="${NUM_DEV:-500}"
EVAL="${NUM_EVAL:-0}"

NUM_PERTURB=5
PERTURB_TYPE="Gaussian"
MAX_STEPS="${STEPS:-0}"

EPSILON="${EPSILON:-1e-3}"

QUZO_EPS_TER="${QUZO_EPS_TER:-1e-2}"

declare -A TER_BS=(      [GSM8K]=16   [OpenCodeInstruct]=8   [MagicoderEvolInstruct]=16   [OpenHermes]=8 [TuluIF]=16 [CountdownQwen]=16 [FinQAQwen]=16 [PubMedQABal]=8 )
declare -A GRAD_ACCUM=(  [GSM8K]=1    [OpenCodeInstruct]=1   [MagicoderEvolInstruct]=1   [OpenHermes]=1 [TuluIF]=1 [CountdownQwen]=1 [FinQAQwen]=1 [PubMedQABal]=2 )
declare -A TER_EPOCHS=(  [GSM8K]=30   [OpenCodeInstruct]=6   [MagicoderEvolInstruct]=3   [OpenHermes]=6 [TuluIF]=2 [CountdownQwen]=2 [FinQAQwen]=10 [PubMedQABal]=3 )
declare -A MAX_LEN=(     [GSM8K]=2048 [OpenCodeInstruct]=2048 [MagicoderEvolInstruct]=2048 [OpenHermes]=2048 [TuluIF]=1536 [CountdownQwen]=768 [FinQAQwen]=2048 [PubMedQABal]=1024 )
declare -A EVAL_INTERVAL=([GSM8K]=300 [OpenCodeInstruct]=300 [MagicoderEvolInstruct]=300 [OpenHermes]=300 [TuluIF]=300 [CountdownQwen]=300 [FinQAQwen]=300 [PubMedQABal]=250 )
declare -A WARMUP_LR=(   [GSM8K]=5e-4 [OpenCodeInstruct]=5e-4 [MagicoderEvolInstruct]=5e-4 [OpenHermes]=5e-4 [TuluIF]=5e-4 [CountdownQwen]=5e-4 [FinQAQwen]=5e-4 [PubMedQABal]=5e-4 )
declare -A WARMUP_STEPS=([GSM8K]=0    [OpenCodeInstruct]=0   [MagicoderEvolInstruct]=0   [OpenHermes]=0 [TuluIF]=0 [CountdownQwen]=0 [FinQAQwen]=0 [PubMedQABal]=0 )
declare -A TER_LR=(      [GSM8K]=5e-6 [OpenCodeInstruct]=5e-6 [MagicoderEvolInstruct]=5e-6 [OpenHermes]=5e-6 [TuluIF]=5e-6 [CountdownQwen]=1e-5 [FinQAQwen]=5e-6 [PubMedQABal]=1e-6 )

declare -A SWEEP_LR=(
    [GSM8K]="${SWEEP_LR_GSM8K:-1e-4 5e-5}"
    [MagicoderEvolInstruct]="${SWEEP_LR_MAGICODER:-1e-4 5e-5}"
    [OpenCodeInstruct]="${SWEEP_LR_OPENCODE:-1e-5 5e-6 1e-6}"
    [OpenHermes]="${SWEEP_LR_OPENHERMES:-1e-5 5e-6 1e-6}"
    [TuluIF]="${SWEEP_LR_TULUIF:-1e-5 5e-6}"
    [CountdownQwen]="${SWEEP_LR_COUNTDOWNQWEN:-1e-5}"
    [FinQAQwen]="${SWEEP_LR_FINQA:-1e-5 5e-6}"
    [PubMedQABal]="${SWEEP_LR_PUBMEDQA:-1e-6 5e-6}"
)
# Classification tasks score every candidate (a batch of B questions is B * NUM_LABELS sequences); others use 1.
declare -A NUM_LABELS=( [PubMedQABal]=3 )

if [[ -n "${TASKS:-}" ]]; then read -r -a TASKS <<< "$TASKS"; else TASKS=(MagicoderEvolInstruct); fi
if [[ -n "${RUN_TYPES:-}" ]]; then read -r -a RUN_TYPES <<< "$RUN_TYPES"; else RUN_TYPES=("SMeZOmin" "SMeZOmax"); fi

# Usage: RUN_BASELINE=1 ./scripts/terMeZO_instruct_tmux.sh
RUN_BASELINE="${RUN_BASELINE:-0}"

TASK_EVAL_LIMIT="${TASK_EVAL_LIMIT:-}"

WEIGHT_FRACTION="${WEIGHT_FRACTION:-}"

JOBS=()
contains() { local e; for e in "${@:2}"; do [[ "$e" == "$1" ]] && return 0; done; return 1; }

if [[ "$RUN_BASELINE" == "1" ]]; then
    for MTAG in "${!MODEL_BY_TAG[@]}"; do
        for TASK in "${TASKS[@]}"; do JOBS+=("$MTAG:$TASK:Baseline:0"); done
    done
fi

for MTAG in "${!MODEL_BY_TAG[@]}"; do
    for MODE in "${RUN_TYPES[@]}"; do
        [[ "$MODE" == "none" ]] && continue   # RUN_TYPES=none RUN_BASELINE=1: base-model evals only
        for TASK in "${TASKS[@]}"; do
            for LR in $(pick_lrs "${SWEEP_LR[$TASK]:-}" "${TER_LR[$TASK]}"); do JOBS+=("$MTAG:$TASK:$MODE:$LR"); done
        done
    done
done

run_job() {
    local job_spec="$1"
    local mtag task mode lr
    IFS=':' read -r mtag task mode lr <<< "$job_spec"
    local MODEL_ID="${MODEL_BY_TAG[$mtag]}"
    local logfile="$LOG_DIR/ft_${mode,,}_${task,,}_${mtag,,}_lr_${lr}.log"
    local tag="[GPU ${TERMEZO_GPU:-$CUDA_VISIBLE_DEVICES}]"

    local common_args=(
        --model_id "$MODEL_ID"
        --task_name "$task"
        --num_labels "${NUM_LABELS[$task]:-1}"
        --ft_lr "$lr"
        --ft_batch_size "${TER_BS[$task]}"
        --grad_accum_steps "${GRAD_ACCUM[$task]}"
        --ft_epochs "${EPOCHS:-${TER_EPOCHS[$task]}}"
        --max_steps "$MAX_STEPS"
        --num_perturb "$NUM_PERTURB"
        --num_train "$TRAIN" --num_dev "$DEV" --num_eval "$EVAL"
        --warmup_lr "${WARMUP_LR[$task]}"
        --warmup_steps "${WARMUP_STEPS[$task]}"
        --eval_interval "${EVAL_EVERY:-${EVAL_INTERVAL[$task]}}"
        --perturbation_type "$PERTURB_TYPE"
        --epsilon "$EPSILON"
        --max_len "${MAX_LEN[$task]}"
        --save_model
        --save_folder "$SAVE_DIR"
    )
    [[ -n "$TASK_EVAL_LIMIT" ]] && common_args+=(--task_eval_limit "$TASK_EVAL_LIMIT")
    [[ -n "$WEIGHT_FRACTION" ]] && common_args+=(--weight_fraction "$WEIGHT_FRACTION")
    [[ -n "${CKPT_DIR:-}" ]] && common_args+=(--ckpt_dir "$CKPT_DIR")
    # e.g. ZO_EXTRA_ARGS="--log_flip_stats"
    [[ -n "${ZO_EXTRA_ARGS:-}" ]] && { read -r -a _zx <<< "$ZO_EXTRA_ARGS"; common_args+=("${_zx[@]}"); }

    if [[ "$mode" == "Baseline" ]]; then
        logfile="$LOG_DIR/ft_baseline_${task,,}_${mtag,,}.log"
        echo "$tag Running base-model eval $task → $logfile"
        python -u -m termezo.main \
            --config configs/falcon_e_instruct_mezo.yaml \
            "${common_args[@]}" \
            --eval_baseline_only \
            2>&1 | tee "$logfile"
    elif [[ "$mode" == "MeZOFull" ]]; then
        echo "$tag Running MeZOFull $task (lr=$lr) → $logfile"
        python -u -m termezo.main \
            --config configs/falcon_e_instruct_mezo.yaml \
            "${common_args[@]}" \
            2>&1 | tee "$logfile"
    elif [[ "$mode" == "TerMeZO" ]]; then
        echo "$tag Running TerMeZO $task (lr=$lr) → $logfile"
        python -u -m termezo.main \
            --config configs/falcon_e_instruct_termezo.yaml \
            "${common_args[@]}" \
            2>&1 | tee "$logfile"
    elif [[ "$mode" == "FPOnly" ]]; then
        # Ablation, rho = 0: ternary latents frozen (no gammas), only FP params trained.
        echo "$tag Running FP-only ablation $task (lr=$lr) → $logfile"
        python -u -m termezo.main \
            --config configs/falcon_e_instruct_termezo.yaml \
            "${common_args[@]}" \
            --freeze_ternary_weights --weight_fraction 0 \
            2>&1 | tee "$logfile"
    elif [[ "$mode" == "TernaryOnly" ]]; then
        # Ablation: TerMeZO P∪Q updates with every FP param frozen.
        echo "$tag Running ternary-only ablation $task (lr=$lr) → $logfile"
        python -u -m termezo.main \
            --config configs/falcon_e_instruct_termezo.yaml \
            "${common_args[@]}" \
            --freeze_fp_params \
            2>&1 | tee "$logfile"
    elif [[ "$mode" == "MeZOTernaryOnly" ]]; then
        # Ablation counterpart of TernaryOnly: dense MeZO over all quantized latents, every FP param frozen.
        echo "$tag Running dense ternary-only MeZO $task (lr=$lr) → $logfile"
        python -u -m termezo.main \
            --config configs/falcon_e_instruct_mezo.yaml \
            "${common_args[@]}" \
            --freeze_fp_params \
            2>&1 | tee "$logfile"
    elif [[ "$mode" == "QALoRA" ]]; then
        echo "$tag Running QALoRA $task (lr=$lr) → $logfile"
        python -u -m termezo.main \
            --config configs/falcon_e_instruct_qalora.yaml \
            "${common_args[@]}" \
            2>&1 | tee "$logfile"
    elif [[ "$mode" == "FIM" ]]; then
        echo "$tag Running FIMMeZO $task (lr=$lr) → $logfile"
        python -u -m termezo.main \
            --config configs/falcon_e_instruct_termezo.yaml \
            --training_mode FIMMeZO \
            "${common_args[@]}" \
            2>&1 | tee "$logfile"
    elif [[ "$mode" == "QuZO" ]]; then
        echo "$tag Running QuZO (latent-free SR, dense, eps_fp=$EPSILON eps_ter=$QUZO_EPS_TER) $task (lr=$lr) → $logfile"
        python -u -m termezo.main \
            --config configs/falcon_e_instruct_termezo.yaml \
            --training_mode QuZO \
            --quzo_ternary_epsilon "$QUZO_EPS_TER" \
            "${common_args[@]}" \
            2>&1 | tee "$logfile"
    elif [[ "$mode" == "SMeZOmin" || "$mode" == "SMeZOmax" || "$mode" == "SMeZOrandom" ]]; then
        local sel="${mode#SMeZO}"
        echo "$tag Running SMeZO ($sel) $task (lr=$lr) → $logfile"
        python -u -m termezo.main \
            --config configs/falcon_e_instruct_termezo.yaml \
            --training_mode SMeZO \
            --smezo_selection "$sel" \
            "${common_args[@]}" \
            2>&1 | tee "$logfile"
    else
        echo "$tag Running QZO $task (lr=$lr) → $logfile"
        python -u -m termezo.main \
            --config configs/falcon_e_instruct_qzo.yaml \
            "${common_args[@]}" \
            2>&1 | tee "$logfile"
    fi

    local rc=${PIPESTATUS[0]}
    if [[ $rc -ne 0 ]]; then
        echo "$tag WARNING: $mode $task (lr=$lr) exited with code $rc"
    else
        echo "$tag Done: $mode $task (lr=$lr)"
    fi
    return $rc
}

if [[ -n "${TERMEZO_WORKER:-}" ]]; then
    activate_conda_env
    run_job "$1"
    exit $?
fi

if [[ -n "${TERMEZO_DISPATCH:-}" ]]; then
    dispatch_queue "${BASH_SOURCE[0]}" "${JOBS[@]}"
    exit 0
fi

echo "========================================"
echo "  MeZO — Falcon-E instruction/response tasks (tmux/local-GPU)"
echo "  Jobs: ${#JOBS[@]} total"
for i in "${!JOBS[@]}"; do echo "    [$i] ${JOBS[$i]}"; done
echo "========================================"

launch_dispatcher "${BASH_SOURCE[0]}" "$LOG_DIR"
