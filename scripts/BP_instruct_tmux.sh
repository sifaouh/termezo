#!/bin/bash
# Usage:
#   ALLOWED_GPUS="6" ./scripts/BP_instruct_tmux.sh
#   ALLOWED_GPUS="0" ./scripts/BP_instruct_tmux.sh

source "${TERMEZO_SCRIPT_DIR:-$(dirname "${BASH_SOURCE[0]}")}/_runtime_env_tmux.sh"

LOG_DIR="${LOG_DIR:-./logs_BP_instruct}"
SAVE_DIR="${SAVE_DIR:-./checkpoints/BP_instruct/}"
mkdir -p "$LOG_DIR"
mkdir -p "$SAVE_DIR"

if [[ -n "${MODEL_IDS:-}" ]]; then
    read -r -a MODEL_IDS <<< "$MODEL_IDS"
else
MODEL_IDS=(
    "tiiuae/Falcon-E-3B-Instruct"
)
fi
declare -A MODEL_BY_TAG=()
for _mid in "${MODEL_IDS[@]}"; do MODEL_BY_TAG["${_mid##*/}"]="$_mid"; done

export COUNTDOWN_TRAIN_POOL="${COUNTDOWN_TRAIN_POOL:-20000}"
export COUNTDOWN_TRACE_STYLE="${COUNTDOWN_TRACE_STYLE:-solution}"

TRAIN="${NUM_TRAIN:-0}"
DEV="${NUM_DEV:-500}"
EVAL="${NUM_EVAL:-0}"

MAX_STEPS="${STEPS:-0}"

declare -A BP_BS=(      [GSM8K]=8    [OpenCodeInstruct]=4   [MagicoderEvolInstruct]=8   [OpenHermes]=4 [Countdown]=16 [TuluIF]=4 [CountdownQwen]=16 [FinQAQwen]=2 [PubMedQABal]=2 )
declare -A BP_EPOCHS=(  [GSM8K]=10   [OpenCodeInstruct]=3   [MagicoderEvolInstruct]=6   [OpenHermes]=3 [Countdown]=3 [TuluIF]=1 [CountdownQwen]=1 [FinQAQwen]=3 [PubMedQABal]=1 )
declare -A GRAD_ACCUM=( [GSM8K]=1    [OpenCodeInstruct]=1   [MagicoderEvolInstruct]=1   [OpenHermes]=1 [Countdown]=1 [TuluIF]=4 [CountdownQwen]=1 [FinQAQwen]=8 [PubMedQABal]=8 )
declare -A MAX_LEN=(    [GSM8K]=2048 [OpenCodeInstruct]=2048 [MagicoderEvolInstruct]=2048 [OpenHermes]=2048 [Countdown]=768 [TuluIF]=1536 [CountdownQwen]=768 [FinQAQwen]=2048 [PubMedQABal]=1024 )
declare -A EVAL_INTERVAL=([GSM8K]=300 [OpenCodeInstruct]=300 [MagicoderEvolInstruct]=300 [OpenHermes]=300 [Countdown]=300 [TuluIF]=300 [CountdownQwen]=300 [FinQAQwen]=300 [PubMedQABal]=500 )

declare -A MIN_LR=(      [GSM8K]=5e-6 [OpenCodeInstruct]=2.5e-6 [MagicoderEvolInstruct]=5e-6 [OpenHermes]=2.5e-6 [Countdown]=5e-6 [TuluIF]=1e-6 [CountdownQwen]=1e-6 [FinQAQwen]=1e-6 [PubMedQABal]=1e-6 )
declare -A WARMUP_RATIO=([GSM8K]=0.03 [OpenCodeInstruct]=0.03  [MagicoderEvolInstruct]=0.03 [OpenHermes]=0.03 [Countdown]=0.03 [TuluIF]=0.03 [CountdownQwen]=0.03 [FinQAQwen]=0.03 [PubMedQABal]=0.03 )

declare -A MAX_GRAD_NORM=( [Countdown]=1.0 )
# Classification tasks score every candidate; generation tasks use 1.
declare -A NUM_LABELS=( [PubMedQABal]=3 )

declare -A SWEEP_LR=([GSM8K]="1e-4" [OpenCodeInstruct]="1e-4 5e-5 1e-5" [MagicoderEvolInstruct]="1e-4 5e-5 1e-5" [OpenHermes]="1e-4 5e-5 1e-5" [Countdown]="1e-4" [TuluIF]="${SWEEP_LR_TULUIF:-1e-5}" [CountdownQwen]="${SWEEP_LR_COUNTDOWNQWEN:-1e-5}" [FinQAQwen]="${SWEEP_LR_FINQA:-1e-5}" [PubMedQABal]="${SWEEP_LR_PUBMEDQA:-1e-5}" )

if [[ -n "${TASKS:-}" ]]; then read -r -a TASKS <<< "$TASKS"; else TASKS=(Countdown); fi
if [[ -n "${RUN_TYPES:-}" ]]; then read -r -a RUN_TYPES <<< "$RUN_TYPES"; else RUN_TYPES=(BPFull); fi

RUN_BASELINE="${RUN_BASELINE:-1}"

TASK_EVAL_LIMIT="${TASK_EVAL_LIMIT:-1000}"

JOBS=()

if [[ "$RUN_BASELINE" == "1" ]]; then
    for MTAG in "${!MODEL_BY_TAG[@]}"; do
        for TASK in "${TASKS[@]}"; do JOBS+=("$MTAG:$TASK:Baseline:0"); done
    done
fi

for MTAG in "${!MODEL_BY_TAG[@]}"; do
    for MODE in "${RUN_TYPES[@]}"; do
        for TASK in "${TASKS[@]}"; do
            for LR in $(pick_lrs "${SWEEP_LR[$TASK]:-}" "1e-4"); do JOBS+=("$MTAG:$TASK:$MODE:$LR"); done
        done
    done
done

run_job() {
    local job_spec="$1"
    local mtag task mode lr
    IFS=':' read -r mtag task mode lr <<< "$job_spec"
    local MODEL_ID="${MODEL_BY_TAG[$mtag]}"
    local style_tag=""
    [[ "$task" == "Countdown" ]] && style_tag="_${COUNTDOWN_TRACE_STYLE}"
    local logfile="$LOG_DIR/bp_${mode,,}_${task,,}${style_tag}_${mtag,,}_lr_${lr}.log"
    local tag="[GPU ${TERMEZO_GPU:-$CUDA_VISIBLE_DEVICES}]"

    local common_args=(
        --config configs/falcon_e_instruct_bp.yaml
        --model_id "$MODEL_ID"
        --task_name "$task"
        --num_labels "${NUM_LABELS[$task]:-1}"
        --ft_batch_size "${BP_BS[$task]}"
        --num_train "$TRAIN" --num_dev "$DEV" --num_eval "$EVAL"
        --eval_interval "${EVAL_EVERY:-${EVAL_INTERVAL[$task]}}"
        --max_len "${MAX_LEN[$task]}"
        --save_folder "$SAVE_DIR"
        --log_task_samples
    )
    [[ -n "$TASK_EVAL_LIMIT" ]] && common_args+=(--task_eval_limit "$TASK_EVAL_LIMIT")

    if [[ "$mode" == "Baseline" ]]; then
        logfile="$LOG_DIR/bp_baseline_${task,,}${style_tag}_${mtag,,}.log"
        echo "$tag Running base-model eval $task → $logfile"
        python -u -m termezo.main \
            "${common_args[@]}" \
            --eval_baseline_only \
            ${BASELINE_EXTRA_ARGS:-} \
            2>&1 | tee "$logfile"
    else
        local train_args=(
            --ft_lr "$lr"
            --grad_accum_steps "${GRAD_ACCUM[$task]}"
            --ft_epochs "${EPOCHS:-${BP_EPOCHS[$task]}}"
            --max_steps "$MAX_STEPS"
            --optimizer "${BP_OPTIMIZER:-adamw}"
            --lr_scheduler_type cosine
            --min_lr "${MIN_LR[$task]}"
            --warmup_ratio "${WARMUP_RATIO[$task]}"
            --save_model
            --keep_checkpoint
        )
        [[ -n "${MAX_GRAD_NORM[$task]:-}" ]] && train_args+=(--max_grad_norm "${MAX_GRAD_NORM[$task]}")
        # e.g. BP_EXTRA_ARGS="--gradient_checkpointing --weight_precision float32 --freeze_embed" (8B BP-STE on one GPU)
        [[ -n "${BP_EXTRA_ARGS:-}" ]] && { read -r -a _extra <<< "$BP_EXTRA_ARGS"; train_args+=("${_extra[@]}"); }
        [[ -n "${CKPT_DIR:-}" ]] && train_args+=(--ckpt_dir "$CKPT_DIR")
        echo "$tag Running BP-Full $task (lr=$lr) → $logfile"
        python -u -m termezo.main \
            "${common_args[@]}" "${train_args[@]}" \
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
echo "  BP — Falcon-E instruction/response tasks (tmux/local-GPU)"
echo "  Jobs: ${#JOBS[@]} total | train pool: $COUNTDOWN_TRAIN_POOL"
for i in "${!JOBS[@]}"; do echo "    [$i] ${JOBS[$i]}"; done
echo "========================================"

launch_dispatcher "${BASH_SOURCE[0]}" "$LOG_DIR"
