#!/bin/bash
#SBATCH --job-name=flx_dimsweep
#SBATCH --partition=gpu_h200,gpu_b200,gpu_h100
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH -o out/%x_%A/output-%x_%A_%a.txt
#SBATCH -e err/%x_%A/errors-%x_%A_%a.txt
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=girish.kumbhar@yale.edu
#
# =========================================================================================
# Fluxonium Floquet branch analysis vs Hilbert-space truncation, on Bouchet GPUs.
#
# USAGE (from anywhere; edit fluxonium_dim_sweep_config.sh first, at least RUN_NAME):
#     bash fluxonium_dim_sweep.sh --dry-run  # print the plan (array size, output size, ...)
#     bash fluxonium_dim_sweep.sh            # submit itself as a SLURM array
# Extra sbatch options can follow, e.g.  bash fluxonium_dim_sweep.sh --time=06:00:00
#
# At submission the resolved parameters are frozen into
#     $SAVE_ROOT/$RUN_NAME/submissions/<date>_config.sh   (job id appended at its end)
# and the jobs read that snapshot, so the config file can be edited (for the next run)
# while these jobs are still queued.
#
# Logs: out/<job name>_<array job id>/output-..._<task>.txt and err/<same>/errors-..._<task>.txt
# next to this script. SLURM does not create these folders, and their name contains the job
# id, so the array is submitted on hold, the folders are made, then the array is released.
#
# Partitions: only H100/H200/B200 have fast float64 (the whole solver runs in double
# precision); the other Bouchet GPUs (L40S, A40, RTX Ada/Pro 6000, A5000) are ~30-60x
# slower in FP64, so they are not requested. For preemptable extra capacity use
#     bash fluxonium_dim_sweep.sh --partition=scavenge_gpu --requeue \
#          --constraint="gpu:h100|gpu:h200|gpu:b200"
# (completed dims are skipped on restart, so requeued tasks resume where they stopped).
#
# Each array task = (flux value, slice of the dims); see fluxonium_dim_sweep_config.sh.
# =========================================================================================
set -euo pipefail

# "0:0.5:0.1,0.25" -> one value per line (inclusive ranges, sorted, unique, 10 significant
# digits: the same rules as parse_float_spec in fluxonium_dim_sweep.py)
expand_spec() {
    echo "$1" | tr -d ' ' | tr ',' '\n' | awk -F: '
        NF == 3 { if ($3 <= 0 || $2 < $1) { print "bad range: " $0 > "/dev/stderr"; exit 1 }
                  n = int(($2 - $1) / $3 + 1e-9)
                  for (i = 0; i <= n; i++) printf "%.10g\n", $1 + i * $3; next }
        NF == 1 && $1 != "" { printf "%.10g\n", $1; next }
        NF > 1 { print "bad entry: " $0 > "/dev/stderr"; exit 1 }' | sort -g -u
}

# every parameter of the config file (frozen into the submission snapshot)
CONFIG_VARS=(RUN_NAME SAVE_ROOT EJ EC EL FLUX_VALUES CUTOFF CUTOFF_CHECK TIDY_TOL DIMS
             OMEGA_D_VALUES OMEGA_D_REFERENCE DRIVE ETA_START ETA_END ETA_NUM ATOL RTOL
             MAX_STEPS AMP_CHUNK FREQ_CHUNK TRACKED_BRANCHES SAVE_ALL_MODES
             SAVE_ALL_MODES_MAX_DIM MODES_DTYPE NUM_TASKS ENV_MODE CONDA_ENV)

# ------------------------------------------------------------------ submit mode ----------
if [ -z "${SLURM_JOB_ID:-}" ]; then
    cd "$(dirname "$(readlink -f "$0")")"
    source fluxonium_dim_sweep_config.sh
    DRY=0
    if [ "${1:-}" = "--dry-run" ]; then DRY=1; shift; fi

    for SPEC in "$FLUX_VALUES" "$DIMS" "$OMEGA_D_VALUES"; do
        expand_spec "$SPEC" > /dev/null || { echo "cannot parse '$SPEC'" >&2; exit 1; }
    done
    mapfile -t FLUXES < <(expand_spec "$FLUX_VALUES")
    mapfile -t DIM_LIST < <(expand_spec "$DIMS")
    mapfile -t FREQS < <(expand_spec "$OMEGA_D_VALUES")
    [ "${#FLUXES[@]}" -gt 0 ] && [ "${#DIM_LIST[@]}" -gt 0 ] && [ "${#FREQS[@]}" -gt 0 ] || {
        echo "empty FLUX_VALUES / DIMS / OMEGA_D_VALUES" >&2; exit 1; }
    # the folder names keep 3 decimals of the flux: refuse values that would share a folder
    DUP=$(for f in "${FLUXES[@]}"; do printf "%.3f\n" "$f"; done | sort | uniq -d)
    [ -z "$DUP" ] || { echo "flux values closer than 0.001 map to the same folder: $DUP" >&2; exit 1; }

    N_ARRAY=$(( NUM_TASKS * ${#FLUXES[@]} ))
    ITEM=$([ "$MODES_DTYPE" = complex128 ] && echo 16 || echo 8)
    MODES_BYTES=$(printf "%s\n" "${DIM_LIST[@]}" | awk -v on="$SAVE_ALL_MODES" \
        -v maxd="$SAVE_ALL_MODES_MAX_DIM" -v ne="$ETA_NUM" -v nf="${#FREQS[@]}" \
        -v nfl="${#FLUXES[@]}" -v it="$ITEM" '
        { if ((on == "true" || on == "1" || on == "yes") && (maxd <= 0 || $1 <= maxd)) s += $1 * $1 }
        END { printf "%.1f GB", s * ne * nf * nfl * it / 1e9 }')
    RUN_DIR="$SAVE_ROOT/$RUN_NAME"

    echo "run '$RUN_NAME' -> $RUN_DIR"
    echo "  flux values (${#FLUXES[@]}): ${FLUXES[*]}"
    echo "  drive frequencies (${#FREQS[@]}, units $OMEGA_D_REFERENCE): ${FREQS[*]}"
    echo "  dims (${#DIM_LIST[@]}): ${DIM_LIST[0]} .. ${DIM_LIST[-1]}"
    echo "  eta $ETA_START..$ETA_END ($ETA_NUM pts), drive $DRIVE, atol/rtol $ATOL/$RTOL"
    echo "  all_modes: SAVE_ALL_MODES=$SAVE_ALL_MODES (max dim $SAVE_ALL_MODES_MAX_DIM, $MODES_DTYPE) -> ~$MODES_BYTES"
    echo "  array: ${#FLUXES[@]} flux x $NUM_TASKS tasks = $N_ARRAY GPU jobs; env: $ENV_MODE ${CONDA_ENV}"
    if [ -d "$RUN_DIR" ]; then
        echo "  NOTE: $RUN_DIR exists; finished dims are skipped (resume). Different physics"
        echo "        parameters than its existing files -> the jobs refuse; use a new RUN_NAME."
    fi
    if [ "$DRY" -eq 1 ]; then
        echo "dry run: sbatch --array=0-$(( N_ARRAY - 1 )) $* $(basename "$0")"
        exit 0
    fi

    mkdir -p "$RUN_DIR/submissions"
    SNAP="$RUN_DIR/submissions/$(date +%Y%m%d_%H%M%S)_config.sh"
    {
        echo "# fluxonium_dim_sweep submission snapshot, $(date), user ${USER:-?}, host $(hostname)"
        echo "# code: $PWD   sbatch extra args: $*"
        echo "# resolved values (config file + environment overrides); the jobs source this file"
        for v in "${CONFIG_VARS[@]}"; do printf '%s=%q\n' "$v" "${!v}"; done
        echo
        echo "# ---- fluxonium_dim_sweep_config.sh at submission (for reference) ----"
        sed 's/^/# /' fluxonium_dim_sweep_config.sh
    } > "$SNAP"
    # sbatch exports the environment (default --export=ALL) incl. FLX_CONFIG_SNAPSHOT.
    # --hold: no task may start before its log folders exist (made below, once the id is known)
    JOB=$(FLX_CONFIG_SNAPSHOT="$SNAP" sbatch --parsable --hold \
                 --array=0-$(( N_ARRAY - 1 )) "$@" "$(basename "$0")")
    JOB=${JOB%%;*}
    # %x = job name: the #SBATCH default unless --job-name/-J was passed above
    NAME=$(squeue -h -r -j "$JOB" -o %j 2>/dev/null | head -n 1 || true)
    NAME=${NAME:-flx_dimsweep}
    LOG_OUT="out/${NAME}_${JOB}"
    LOG_ERR="err/${NAME}_${JOB}"
    if ! mkdir -p "$LOG_OUT" "$LOG_ERR"; then
        scancel "$JOB"
        echo "could not create $LOG_OUT / $LOG_ERR; array job $JOB cancelled" >&2
        exit 1
    fi
    if ! scontrol release "$JOB"; then
        echo "WARNING: array job $JOB is still held; release it with: scontrol release $JOB" >&2
    fi
    echo "# submitted as array job $JOB" >> "$SNAP"
    echo "submitted array job $JOB ($N_ARRAY tasks); parameters frozen in $SNAP"
    echo "logs: $PWD/$LOG_OUT/output-${NAME}_${JOB}_<task>.txt"
    echo "      $PWD/$LOG_ERR/errors-${NAME}_${JOB}_<task>.txt"
    exit 0
fi

# ------------------------------------------------------------------ job mode -------------
# SLURM starts in the submit directory (= this script's directory, see submit mode).
cd "$SLURM_SUBMIT_DIR"
if [ -n "${FLX_CONFIG_SNAPSHOT:-}" ]; then
    source "$FLX_CONFIG_SNAPSHOT"          # parameters frozen at submission
else
    source fluxonium_dim_sweep_config.sh   # submitted with plain sbatch
fi

mapfile -t FLUXES < <(expand_spec "$FLUX_VALUES")
TASK=${SLURM_ARRAY_TASK_ID:-0}
FLUX_IDX=$(( TASK / NUM_TASKS ))
SUB_TASK=$(( TASK % NUM_TASKS ))
if [ "$FLUX_IDX" -ge "${#FLUXES[@]}" ]; then
    echo "array index $TASK exceeds NUM_TASKS * n_flux - 1" >&2; exit 1
fi
FLUX=${FLUXES[$FLUX_IDX]}

DEVICE_TAG=$(printf "EL%.3f_EJ%.3f_EC%.3f_F%.3f" "$EL" "$EJ" "$EC" "$FLUX")
OUT_DIR="$SAVE_ROOT/$RUN_NAME/$DEVICE_TAG"
mkdir -p "$OUT_DIR"

echo "----------------------------------------------------------------------"
echo "job ${SLURM_JOB_NAME} ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${TASK} on $(hostname)"
echo "partition ${SLURM_JOB_PARTITION:-?}, flux[$FLUX_IDX]=$FLUX, sub-task $SUB_TASK/$NUM_TASKS"
echo "parameters: ${FLX_CONFIG_SNAPSHOT:-fluxonium_dim_sweep_config.sh}"
echo "output: $OUT_DIR"
SUBMIT_T=$( (scontrol show job "$SLURM_JOB_ID" | awk -F= '/SubmitTime/ {print $2}' | awk '{print $1}') 2>/dev/null || true)
START_T=$( (scontrol show job "$SLURM_JOB_ID" | awk -F= '/StartTime/ {print $2}' | awk '{print $1}') 2>/dev/null || true)
if [ -n "$SUBMIT_T" ] && [ -n "$START_T" ]; then
    Q=$(( $(date -d "$START_T" +%s) - $(date -d "$SUBMIT_T" +%s) ))
    printf "queued for %02dh:%02dm:%02ds\n" $((Q/3600)) $(((Q%3600)/60)) $((Q%60))
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
echo "----------------------------------------------------------------------"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

ARGS=(
  --EJ="$EJ" --EC="$EC" --EL="$EL" --flux="$FLUX"
  --cutoff="$CUTOFF" --cutoff_check="$CUTOFF_CHECK" --tidy_tol="$TIDY_TOL"
  --dims="$DIMS" --task_id="$SUB_TASK" --num_tasks="$NUM_TASKS"
  --omega_d_values="$OMEGA_D_VALUES" --omega_d_reference="$OMEGA_D_REFERENCE" --drive="$DRIVE"
  --eta_start="$ETA_START" --eta_end="$ETA_END" --eta_num="$ETA_NUM"
  --atol="$ATOL" --rtol="$RTOL" --max_steps="$MAX_STEPS"
  --amp_chunk="$AMP_CHUNK" --freq_chunk="$FREQ_CHUNK"
  --tracked_branches="$TRACKED_BRANCHES" --save_all_modes="$SAVE_ALL_MODES"
  --save_all_modes_max_dim="$SAVE_ALL_MODES_MAX_DIM" --modes_dtype="$MODES_DTYPE"
  --out_dir="$OUT_DIR"
)

case "$ENV_MODE" in
  conda)
    module reset
    module load miniconda
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
    PY=(python)
    ;;
  uv)
    module load uv
    # pyproject.toml / uv.lock of floquet_gpu-tmon (parent dir) define the environment
    PY=(uv run --frozen --project .. python)
    ;;
  *)
    echo "unknown ENV_MODE=$ENV_MODE" >&2; exit 1 ;;
esac

# fail fast (seconds, not hours) if the environment cannot run the sweep on this GPU
"${PY[@]}" check_env.py --require-gpu || {
    echo "check_env.py failed: fix the environment ($ENV_MODE ${CONDA_ENV:-}), see README" >&2
    exit 3; }

"${PY[@]}" fluxonium_dim_sweep.py "${ARGS[@]}"
echo "done: $(date)"
