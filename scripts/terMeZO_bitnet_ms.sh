#!/bin/bash
# Usage:
#   ALLOWED_GPUS="0 1" ./scripts/terMeZO_bitnet_ms.sh
#   TASKS="RTE" RUN_TYPES="MeZOFull TerMeZO QZO" EPOCHS=1 ALLOWED_GPUS="0 1" ./scripts/terMeZO_bitnet_ms.sh
# RUN_TYPES: MeZOFull TerMeZO QZO QALoRA FIM SMeZOmin SMeZOmax SMeZOrandom

source "${TERMEZO_SCRIPT_DIR:-$(dirname "${BASH_SOURCE[0]}")}/_runtime_env_tmux.sh"

LOG_DIR="${LOG_DIR:-./logs_bitnet_ms}"
SAVE_DIR="${SAVE_DIR:-./checkpoints/glue_checkpoints/}"
mkdir -p "$LOG_DIR"
mkdir -p "$SAVE_DIR"

TRAIN="${NUM_TRAIN:-0}"
DEV="${NUM_DEV:-500}"
EVAL="${NUM_EVAL:-0}"
NUM_PERTURB=5
PERTURB_TYPE="Gaussian"
BASE_STEPS=0
MAX_STEPS="${STEPS:-$(( BASE_STEPS > 0 ? (BASE_STEPS + NUM_PERTURB - 1) / NUM_PERTURB : 0 ))}"

declare -A NUM_LABELS=(  [SST2]=2    [SST5]=5    [RTE]=2     [MNLI]=3    [Copa]=2    [CB]=3    [BoolQ]=2    [MultiRC]=2   [PubMedQA]=3   )
declare -A TER_BS=(      [SST2]=32   [SST5]=16   [RTE]=16    [MNLI]=16   [Copa]=16   [CB]=16   [BoolQ]=16  [MultiRC]=16  [PubMedQA]=16  )
declare -A TER_EPOCHS=(  [SST2]=8    [SST5]=12   [RTE]=30    [MNLI]=6    [Copa]=80   [CB]=80   [BoolQ]=20   [MultiRC]=14  [PubMedQA]=2  )
declare -A TER_LR=(      [SST2]=1e-5 [SST5]=2e-5 [RTE]=1e-5  [MNLI]=5e-6 [Copa]=1e-5 [CB]=3e-5 [BoolQ]=1e-5 [MultiRC]=1e-5 [PubMedQA]=5e-5 )
declare -A WARMUP_LR=(   [SST2]=5e-4 [SST5]=5e-4 [RTE]=5e-4  [MNLI]=5e-5 [Copa]=5e-4 [CB]=5e-4 [BoolQ]=5e-4 [MultiRC]=5e-4 [PubMedQA]=5e-4 )
declare -A WARMUP_STEPS=([SST2]=000  [SST5]=100  [RTE]=000   [MNLI]=100  [Copa]=000  [CB]=000  [BoolQ]=100  [MultiRC]=100  [PubMedQA]=100  )
declare -A EVAL_INTERVAL=([SST2]=100  [SST5]=100 [RTE]=25   [MNLI]=100   [Copa]=25  [CB]=50    [BoolQ]=100     [MultiRC]=100   [PubMedQA]=50   )
declare -A MAX_LEN=(      [SST2]=128  [SST5]=128  [Copa]=128  [CB]=256    [RTE]=1024   [MNLI]=256  [BoolQ]=512 [MultiRC]=1024   [PubMedQA]=768  )

declare -A SWEEP_LR=([RTE]="1e-6" [MultiRC]="1e-5 5e-6 1e-6" [BoolQ]="1e-5 5e-6 1e-6" [SST2]="1e-5 5e-6 1e-6" [CB]="1e-5 5e-6 1e-6" [Copa]="1e-5 5e-6 1e-6" )

if [[ -n "${TASKS:-}" ]]; then read -r -a TASKS <<< "$TASKS"; else TASKS=(SST2 Copa CB MultiRC BoolQ); fi
if [[ -n "${RUN_TYPES:-}" ]]; then read -r -a RUN_TYPES <<< "$RUN_TYPES"; else RUN_TYPES=(QALoRA); fi
TASK_EVAL_LIMIT="${TASK_EVAL_LIMIT:-}"

JOBS=()
for MODE in "${RUN_TYPES[@]}"; do
    for TASK in "${TASKS[@]}"; do
        for LR in $(pick_lrs "${SWEEP_LR[$TASK]:-}" "${TER_LR[$TASK]}"); do JOBS+=("$TASK:$MODE:$LR"); done
    done
done

run_job() {
    local job_spec="$1"
    local task mode lr
    IFS=':' read -r task mode lr <<< "$job_spec"
    local logfile="$LOG_DIR/ft_${mode,,}_${task,,}_lr_${lr}.log"
    local tag="[GPU ${TERMEZO_GPU:-$CUDA_VISIBLE_DEVICES}]"

    local common_args=(
        --task_name     "$task"
        --num_labels    "${NUM_LABELS[$task]}"
        --ft_lr         "$lr"
        --ft_batch_size "${TER_BS[$task]}"
        --ft_epochs     "${EPOCHS:-${TER_EPOCHS[$task]}}"
        --max_steps     "$MAX_STEPS"
        --num_perturb   "$NUM_PERTURB"
        --num_train "$TRAIN" --num_dev "$DEV" --num_eval "$EVAL"
        --warmup_lr     "${WARMUP_LR[$task]}"
        --warmup_steps  "${WARMUP_STEPS[$task]}"
        --eval_interval "${EVAL_EVERY:-${EVAL_INTERVAL[$task]}}"
        --perturbation_type "$PERTURB_TYPE"
        --max_len "${MAX_LEN[$task]}"
        --save_model
        --save_folder "$SAVE_DIR"
    )
    [[ -n "$TASK_EVAL_LIMIT" ]] && common_args+=(--task_eval_limit "$TASK_EVAL_LIMIT")

    local cfg extra=()
    case "$mode" in
        MeZOFull) cfg="configs/bitnet_ms_glue_mezo.yaml"    ;;
        TerMeZO)  cfg="configs/bitnet_ms_glue_termezo.yaml" ;;
        QZO)      cfg="configs/bitnet_ms_glue_qzo.yaml"     ;;
        QALoRA)   cfg="configs/bitnet_ms_glue_qalora.yaml"  ;;
        FIM)      cfg="configs/bitnet_ms_glue_fimmezo.yaml" ;;
        SMeZOmin|SMeZOmax|SMeZOrandom)
            cfg="configs/bitnet_ms_glue_termezo.yaml"
            extra=(--training_mode SMeZO --smezo_selection "${mode#SMeZO}") ;;
        *) echo "$tag Unknown mode '$mode'"; return 1 ;;
    esac

    echo "$tag Running $mode $task (lr=$lr) → $logfile"
    python -u -m termezo.main \
        --config "$cfg" \
        "${extra[@]}" \
        "${common_args[@]}" \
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
echo "  ZO schemes — BitNet MS GLUE (tmux/local-GPU)"
echo "  Jobs: ${#JOBS[@]} total"
for i in "${!JOBS[@]}"; do echo "    [$i] ${JOBS[$i]}"; done
echo "========================================"

launch_dispatcher "${BASH_SOURCE[0]}" "$LOG_DIR"
