#!/bin/bash
# Usage in a launcher (see terMeZO_instruct_tmux.sh):

CONDA_ENV="${CONDA_ENV:-mezo_env}"
CONDA_SH="${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"

EXCLUDED_GPUS="${EXCLUDED_GPUS-}"
ALLOWED_GPUS="${ALLOWED_GPUS:-}"
GPU_MEM_THRESHOLD_MIB="${GPU_MEM_THRESHOLD_MIB:-1000}"
GPU_UTIL_THRESHOLD_PCT="${GPU_UTIL_THRESHOLD_PCT:-5}"
POLL_INTERVAL_SEC="${POLL_INTERVAL_SEC:-30}"

activate_conda_env() {
    set +u
    source "$CONDA_SH"
    conda activate "$CONDA_ENV"
    set -u
}

# LRs for one task: $LRS (applies to every task) > the task's sweep list > its default.
pick_lrs() {
    if [[ -n "${LRS:-}" ]]; then echo "$LRS"
    elif [[ -n "$1" ]]; then echo "$1"
    else echo "$2"; fi
}

_is_excluded_gpu() {
    local gpu="$1" e
    for e in $EXCLUDED_GPUS; do [[ "$e" == "$gpu" ]] && return 0; done
    return 1
}

available_gpu_indices() {
    if [[ -n "$ALLOWED_GPUS" ]]; then
        local idx
        for idx in ${ALLOWED_GPUS//,/ }; do
            _is_excluded_gpu "$idx" || echo "$idx"
        done
        return
    fi
    nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ' | while read -r idx; do
        [[ -n "$idx" ]] || continue
        _is_excluded_gpu "$idx" || echo "$idx"
    done
}

_gpu_has_worker_session() {
    tmux list-sessions -F '#{session_name}' 2>/dev/null | grep -q "^termezo_gpu$1_"
}

is_gpu_free() {
    local gpu="$1" line mem util
    line=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits -i "$gpu" 2>/dev/null) || return 1
    mem=$(echo "$line" | cut -d',' -f1 | tr -d ' ')
    util=$(echo "$line" | cut -d',' -f2 | tr -d ' ')
    [[ -n "$mem" && -n "$util" ]] || return 1
    [[ "$mem" -lt "$GPU_MEM_THRESHOLD_MIB" && "$util" -lt "$GPU_UTIL_THRESHOLD_PCT" ]]
}

dispatch_queue() {
    local script
    script="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
    shift
    local -a queue=("$@")
    local -A gpu_session=()
    local -A gpu_job=()
    local repo_dir
    repo_dir="$(cd "$(dirname "$script")/.." && pwd)"
    # Shared lock: several dispatchers may target the same GPUs; the check-then-launch
    # below must be atomic or two jobs can land on one GPU.
    local lockfd
    exec {lockfd}>"/tmp/termezo_dispatch_${USER:-$(id -u)}.lock"

    echo "========================================"
    echo "  tmux GPU-queue dispatcher — $(basename "$script")"
    echo "  Jobs: ${#queue[@]} total | allowed GPUs: ${ALLOWED_GPUS:-all} | excluded GPUs: $EXCLUDED_GPUS | poll: ${POLL_INTERVAL_SEC}s"
    for i in "${!queue[@]}"; do echo "    [$i] ${queue[$i]}"; done
    echo "========================================"

    while true; do
        for gpu in "${!gpu_session[@]}"; do
            if ! tmux has-session -t "${gpu_session[$gpu]}" 2>/dev/null; then
                echo "[dispatcher] $(date '+%F %T') GPU $gpu freed (finished: ${gpu_job[$gpu]})"
                unset "gpu_session[$gpu]"
                unset "gpu_job[$gpu]"
            fi
        done

        if [[ ${#queue[@]} -eq 0 && ${#gpu_session[@]} -eq 0 ]]; then
            echo "[dispatcher] $(date '+%F %T') All jobs complete."
            break
        fi

        if [[ ${#queue[@]} -gt 0 ]]; then
            flock -x "$lockfd"
            while IFS= read -r gpu; do
                [[ -z "$gpu" ]] && continue
                [[ ${#queue[@]} -eq 0 ]] && break
                [[ -n "${gpu_session[$gpu]:-}" ]] && continue
                _gpu_has_worker_session "$gpu" && continue
                is_gpu_free "$gpu" || continue

                local job_spec="${queue[0]}"
                queue=("${queue[@]:1}")
                local session_name="termezo_gpu${gpu}_$$_${RANDOM}"
                echo "[dispatcher] $(date '+%F %T') GPU $gpu -> $job_spec (tmux: $session_name)"
                tmux new-session -d -s "$session_name" -c "$repo_dir" \
                    "CUDA_VISIBLE_DEVICES=$gpu TERMEZO_WORKER=1 TERMEZO_GPU=$gpu CONDA_ENV='${CONDA_ENV:-}' $(_termezo_env_prefix)'$script' '$job_spec'; ec=\$?; echo \"[tmux $session_name] job '$job_spec' exited with code \$ec\"; sleep 10"
                gpu_session[$gpu]="$session_name"
                gpu_job[$gpu]="$job_spec"
            done < <(available_gpu_indices)
            flock -u "$lockfd"
        fi

        local running_gpus="${!gpu_session[*]}"
        echo "[dispatcher] $(date '+%F %T') queued=${#queue[@]} running=${#gpu_session[@]} (gpus: ${running_gpus:-none})"
        sleep "$POLL_INTERVAL_SEC"
    done
}

TERMEZO_ENV_VARS="${TERMEZO_ENV_VARS:-LOG_DIR SAVE_DIR EPSILON WEIGHT_FRACTION MODEL_IDS TASKS RUN_TYPES LRS EPOCHS STEPS NUM_TRAIN NUM_DEV NUM_EVAL EVAL_EVERY SWEEP_LR_GSM8K SWEEP_LR_MAGICODER SWEEP_LR_OPENCODE SWEEP_LR_OPENHERMES SWEEP_LR_TULUIF SWEEP_LR_COUNTDOWNQWEN SWEEP_LR_FINQA SWEEP_LR_PUBMEDQA BP_OPTIMIZER BP_EXTRA_ARGS BASELINE_EXTRA_ARGS ZO_EXTRA_ARGS QUZO_EPS_TER RUN_BASELINE TASK_EVAL_LIMIT SKIP_TASK_EVAL CKPT_DIR HF_HUB_CACHE PYTORCH_CUDA_ALLOC_CONF}"

_termezo_env_prefix() {
    local out="" unset_args="" name val
    for name in $TERMEZO_ENV_VARS; do
        # Launchers turn MODEL_IDS/TASKS/RUN_TYPES into arrays; ${!name} would pass only element 0.
        if [[ "$(declare -p "$name" 2>/dev/null)" == "declare -a"* ]]; then
            eval "val=\"\${$name[*]}\""
        else
            val="${!name:-}"
        fi
        if [[ -n "$val" ]]; then out+="$name='$val' "; else unset_args+="-u $name "; fi
    done
    # Unset the vars this launch left empty: tmux sessions start from the tmux server's global
    # environment, which keeps whatever the launch that started the server exported (a stale
    # WEIGHT_FRACTION=0.01 silently overrode the yaml's 0.05 this way).
    printf '%s' "${out}${unset_args:+env $unset_args}"
}

launch_dispatcher() {
    # DRY_RUN=1: print the job list (already echoed by the launcher) and stop.
    if [[ -n "${DRY_RUN:-}" ]]; then echo "DRY_RUN set — nothing launched."; return 0; fi
    local script log_dir
    script="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
    mkdir -p "$2"
    log_dir="$(cd "$2" && pwd)"

    local base stamp suffix session log_name n
    base="termezo_dispatcher_$(basename "$script" .sh)"
    stamp="$(date +%Y%m%d_%H%M%S)"
    suffix="${stamp}${DISPATCH_TAG:+_$DISPATCH_TAG}"
    n=2
    while tmux has-session -t "${base}_${suffix}" 2>/dev/null; do
        suffix="${stamp}_${n}${DISPATCH_TAG:+_$DISPATCH_TAG}"
        n=$((n + 1))
    done
    session="${base}_${suffix}"
    log_name="dispatcher_${suffix}.log"

    local repo_dir
    repo_dir="$(cd "$(dirname "$script")/.." && pwd)"

    tmux new-session -d -s "$session" -c "$repo_dir" \
        "TERMEZO_DISPATCH=1 DISPATCH_TAG='${DISPATCH_TAG:-}' ALLOWED_GPUS='${ALLOWED_GPUS:-}' EXCLUDED_GPUS='${EXCLUDED_GPUS:-}' CONDA_ENV='${CONDA_ENV:-}' GPU_MEM_THRESHOLD_MIB='${GPU_MEM_THRESHOLD_MIB:-}' GPU_UTIL_THRESHOLD_PCT='${GPU_UTIL_THRESHOLD_PCT:-}' POLL_INTERVAL_SEC='${POLL_INTERVAL_SEC:-}' $(_termezo_env_prefix)'$script' 2>&1 | tee -a '$log_dir/$log_name'"

    echo "Dispatcher launched in tmux session '$session'."
    echo "  Attach:   tmux attach -t $session"
    echo "  Detach:   Ctrl-b d"
    echo "  Logs:     $log_dir/$log_name"
    echo "  Per-job tmux sessions are named termezo_gpu<idx>_<pid>_<rand>; list with: tmux ls"
}
