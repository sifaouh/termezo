#!/bin/bash
# Usage:
#   ALLOWED_GPUS="0 1" ./scripts/bp_bitnet_ms.sh
#   TASKS="RTE" EPOCHS=1 STEPS=0 ALLOWED_GPUS="0 1" ./scripts/bp_bitnet_ms.sh


source "${TERMEZO_SCRIPT_DIR:-$(dirname "${BASH_SOURCE[0]}")}/_runtime_env_tmux.sh"

LOG_DIR="${LOG_DIR:-./logs_bp_bitnet_ms}"
SAVE_DIR="${SAVE_DIR:-./checkpoints/glue_checkpoints/}"
mkdir -p "$LOG_DIR"
mkdir -p "$SAVE_DIR"

TRAIN="${NUM_TRAIN:-0}"
DEV="${NUM_DEV:-500}"
EVAL="${NUM_EVAL:-0}"
Max_STEPS=2000
declare -A MAX_STEPS=(  [SST2]=$Max_STEPS      [SST5]=$Max_STEPS      [RTE]=$Max_STEPS  [MNLI]=$Max_STEPS  [Copa]=$Max_STEPS  [BoolQ]=$Max_STEPS  [MultiRC]=$Max_STEPS  [CB]=$Max_STEPS  [PubMedQA]=$Max_STEPS  [DROP]=$Max_STEPS  [TOFU]=$Max_STEPS  [GSM8K]=$Max_STEPS  [OpenCodeInstruct]=$Max_STEPS  [MagicoderEvolInstruct]=$Max_STEPS  [OpenHermes]=$Max_STEPS )

declare -A NUM_LABELS=( [SST2]=2        [SST5]=5        [RTE]=2     [MNLI]=3        [Copa]=2        [BoolQ]=2       [MultiRC]=2         [CB]=3      [PubMedQA]=3         [DROP]=1        [TOFU]=1  [GSM8K]=1  [OpenCodeInstruct]=1  [MagicoderEvolInstruct]=1  [OpenHermes]=1 )

declare -A BP_BS=(      [SST2]=8        [SST5]=8        [RTE]=4     [MNLI]=4        [Copa]=8        [BoolQ]=8      [MultiRC]=8        [CB]=8      [PubMedQA]=1        [DROP]=2        [TOFU]=2  [GSM8K]=8  [OpenCodeInstruct]=8  [MagicoderEvolInstruct]=8  [OpenHermes]=8 )
declare -A BP_EPOCHS=(  [SST2]=5        [SST5]=6        [RTE]=20    [MNLI]=3        [Copa]=80       [BoolQ]=15      [MultiRC]=15        [CB]=20     [PubMedQA]=2        [DROP]=3        [TOFU]=3  [GSM8K]=5  [OpenCodeInstruct]=3  [MagicoderEvolInstruct]=6  [OpenHermes]=3 )
declare -A BP_LR=(      [SST2]=9e-4     [SST5]=5e-6     [RTE]=5e-5  [MNLI]=3e-5     [Copa]=1e-4     [BoolQ]=1e-4    [MultiRC]=1e-4      [CB]=1e-4   [PubMedQA]=1e-4     [DROP]=1e-3     [TOFU]=1e-3  [GSM8K]=1e-4  [OpenCodeInstruct]=5e-5  [MagicoderEvolInstruct]=5e-5  [OpenHermes]=5e-5 )
declare -A GRAD_ACCUM=( [SST2]=1        [SST5]=1        [RTE]=1     [MNLI]=1        [Copa]=1        [BoolQ]=1       [MultiRC]=1         [CB]=1      [PubMedQA]=1        [DROP]=4        [TOFU]=4  [GSM8K]=1  [OpenCodeInstruct]=1  [MagicoderEvolInstruct]=1  [OpenHermes]=1 )
declare -A MAX_LEN=(    [SST2]=128      [SST5]=128      [RTE]=1024  [MNLI]=256      [Copa]=512     [BoolQ]=512     [MultiRC]=1024      [CB]=1024    [PubMedQA]=768      [DROP]=2048     [TOFU]=1024  [GSM8K]=2048  [OpenCodeInstruct]=2048  [MagicoderEvolInstruct]=2048  [OpenHermes]=2048 )

TASK_EVAL_LIMIT="${TASK_EVAL_LIMIT:-}"
SKIP_TASK_EVAL="${SKIP_TASK_EVAL:-}"

declare -A SWEEP_LR=( [MultiRC]="5e-5 1e-4 1e-5" [DROP]="2e-4 1e-3" [TOFU]="2e-4 1e-3" [Copa]="5e-5 1e-4 1e-5" [CB]="5e-5 1e-4 1e-5" [RTE]="3e-4" [BoolQ]="5e-5 1e-4 1e-5")

if [[ -n "${TASKS:-}" ]]; then read -r -a TASKS <<< "$TASKS"; else TASKS=(BoolQ); fi
if [[ -n "${RUN_TYPES:-}" ]]; then read -r -a RUN_TYPES <<< "$RUN_TYPES"; else RUN_TYPES=(BPFull); fi

JOBS=()
for MODE in "${RUN_TYPES[@]}"; do
    for TASK in "${TASKS[@]}"; do
        for LR in $(pick_lrs "${SWEEP_LR[$TASK]:-}" "${BP_LR[$TASK]}"); do JOBS+=("$TASK:$MODE:$LR"); done
    done
done

INSTRUCTION_RESPONSE_TASKS=(GSM8K OpenCodeInstruct MagicoderEvolInstruct OpenHermes)
contains() { local e; for e in "${@:2}"; do [[ "$e" == "$1" ]] && return 0; done; return 1; }
is_instruction_response_task() { contains "$1" "${INSTRUCTION_RESPONSE_TASKS[@]}"; }

run_job() {
    local job_spec="$1"
    local task mode lr
    IFS=':' read -r task mode lr <<< "$job_spec"
    local tag="[GPU ${TERMEZO_GPU:-$CUDA_VISIBLE_DEVICES}]"

    local config_file="configs/bitnet_ms_glue_bp.yaml"
    is_instruction_response_task "$task" && config_file="configs/bitnet_ms_instruct_bp.yaml"

    local common_args=(
        --config "$config_file"
        --task_name "$task"
        --num_labels "${NUM_LABELS[$task]}"
        --ft_lr "$lr"
        --ft_batch_size "${BP_BS[$task]}"
        --ft_epochs "${EPOCHS:-${BP_EPOCHS[$task]}}"
        --max_steps "${STEPS:-${MAX_STEPS[$task]:-0}}"
        --num_train "$TRAIN" --num_dev "$DEV" --num_eval "$EVAL"
        --weight_precision bfloat16
        --eval_interval "${EVAL_EVERY:-50}"
        --grad_accum_steps "${GRAD_ACCUM[$task]}"
        --max_len "${MAX_LEN[$task]}"
        --optimizer adamw
        --lr_scheduler_type cosine
        --save_model
        --save_folder "$SAVE_DIR"
    )
    [[ -n "$TASK_EVAL_LIMIT" ]] && common_args+=(--task_eval_limit "$TASK_EVAL_LIMIT")
    [[ -n "$SKIP_TASK_EVAL" ]] && common_args+=(--skip_task_eval)

    local logfile extra=()
    case "$mode" in
        BPFull)           logfile="$LOG_DIR/bp_full_${task,,}_lr${lr}.log" ;;
        BPSparse)         logfile="$LOG_DIR/bp_sparse_${task,,}_lr${lr}.log"
                          extra=(--sparse_bp --weight_fraction 0.00) ;;
        BPNonTernaryOnly) logfile="$LOG_DIR/bp_nonternary_${task,,}_lr${lr}.log"
                          extra=(--no_ternary) ;;
        *) echo "$tag Unknown mode '$mode'"; return 1 ;;
    esac

    echo "$tag Running $mode $task (lr=$lr) → $logfile"
    python -u -m termezo.main \
        "${common_args[@]}" \
        "${extra[@]}" \
        2>&1 | tee "$logfile"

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
echo "  BP-Full / BP-Sparse / BP-NonTernaryOnly — BitNet MS GLUE (tmux/local-GPU)"
echo "  Jobs: ${#JOBS[@]} total"
for i in "${!JOBS[@]}"; do echo "    [$i] ${JOBS[$i]}"; done
echo "========================================"

launch_dispatcher "${BASH_SOURCE[0]}" "$LOG_DIR"
