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
# USAGE (from anywhere; edit fluxonium_dim_sweep_config.sh first):
#     bash fluxonium_dim_sweep.sh --dry-run                 # print the plan, submit nothing
#     bash fluxonium_dim_sweep.sh [sbatch options]          # submit a new sweep
#     bash fluxonium_dim_sweep.sh --resume <data folder> [sbatch options]
#                                  # finish a sweep (after a timeout / preemption / failure)
# e.g. bash fluxonium_dim_sweep.sh --time=1-00:00:00 --job-name=flx_test
# Do not `sbatch` this file directly: the submission steps below would be skipped.
#
# Every submission gets its own DATA FOLDER, named after the SLURM job name and array job id:
#     $SAVE_ROOT/$RUN_NAME/<job name>_<array job id>/
#         sweep_info.json      the whole sweep: device, flux / frequency / dim lists, solver,
#                              array layout, job id, code version (read by the notebook)
#         config.sh            the parameters, frozen at submission (the jobs source it)
#         code/                copy of the code the jobs run (floquet/ + fluxonium_dim_sweep/),
#                              with git_info.txt and SHA256SUMS
#         submissions.log      one line per submission / resume
#         EL.._EJ.._EC.._F<flux>/dim_XXXX[_fpartKKKofNNN].h5, run_manifest.json
# So re-running the same parameters (e.g. after a code change) never mixes with an older run,
# the config and the code can be edited while jobs are queued, and the notebook needs only
# the data folder path. The job name is the #SBATCH --job-name above, or --job-name / -J.
#
# Logs: out/<job name>_<array job id>/output-..._<task>.txt and err/<same>/errors-..._<task>.txt
# next to this script. SLURM does not create these folders and their name contains the job
# id, so the array is submitted on hold, the folders are made, then the array is released.
#
# Array layout: task = (flux_idx * FREQ_TASKS + freq_task) * DIM_TASKS + dim_task, i.e. every
# flux value is split into FREQ_TASKS parts of the drive frequencies x DIM_TASKS groups of dims.
#
# Partitions: only H100/H200/B200 have fast float64 (the whole solver runs in double
# precision); the other Bouchet GPUs (L40S, A40, RTX Ada/Pro 6000, A5000) are ~30-60x
# slower in FP64, so they are not requested. For preemptable extra capacity use
#     bash fluxonium_dim_sweep.sh --partition=scavenge_gpu --requeue \
#          --constraint="gpu:h100|gpu:h200|gpu:b200"
# (completed dims are skipped on restart, so requeued tasks resume where they stopped).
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

device_tag() {  # folder name of one flux point
    printf "EL%.3f_EJ%.3f_EC%.3f_F%.3f" "$EL" "$EJ" "$EC" "$1"
}

# every parameter of the config file (frozen into the data folder's config.sh)
CONFIG_VARS=(RUN_NAME SAVE_ROOT EJ EC EL FLUX_VALUES CUTOFF CUTOFF_CHECK TIDY_TOL DIMS
             OMEGA_D_VALUES OMEGA_D_REFERENCE DRIVE ETA_START ETA_END ETA_NUM ATOL RTOL
             MAX_STEPS AMP_CHUNK FREQ_CHUNK TRACKED_BRANCHES SAVE_ALL_MODES
             SAVE_ALL_MODES_MAX_DIM MODES_DTYPE DIM_TASKS FREQ_TASKS ENV_MODE CONDA_ENV)

# ------------------------------------------------------------------ submit mode ----------
if [ -z "${SLURM_JOB_ID:-}" ]; then
    SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
    REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"      # floquet_gpu-tmon (holds floquet/)
    cd "$SCRIPT_DIR"

    MODE=new
    RESUME_DIR=""
    case "${1:-}" in
      --dry-run) MODE=dry; shift ;;
      --resume)
        [ -n "${2:-}" ] && [ -f "$2/config.sh" ] && [ -d "$2/code" ] || {
            echo "usage: bash $(basename "$0") --resume <data folder>  (a folder with" \
                 "config.sh and code/, made by an earlier submission)" >&2; exit 1; }
        MODE=resume; RESUME_DIR="$(cd "$2" && pwd)"; shift 2 ;;
    esac

    # the job name names the data and log folders: take it out of the sbatch options
    NAME=""
    SB_ARGS=()
    while [ $# -gt 0 ]; do
        case "$1" in
          --job-name=*) NAME="${1#--job-name=}" ;;
          --job-name|-J) NAME="${2:-}"; shift ;;
          -J?*) NAME="${1#-J}" ;;
          *) SB_ARGS+=("$1") ;;
        esac
        shift
    done
    if [ -z "$NAME" ]; then
        if [ "$MODE" = resume ]; then
            BASE="$(basename "$RESUME_DIR")"; NAME="${BASE%_*}"
        else
            NAME="$(sed -n 's/^#SBATCH --job-name=//p' "$SCRIPT_DIR/$(basename "$0")" | head -n 1)"
        fi
    fi
    [[ "$NAME" =~ ^[A-Za-z0-9._-]+$ ]] || {
        echo "job name '$NAME' must be letters, digits, '.', '_' or '-' (it names folders)" >&2; exit 1; }

    if [ "$MODE" = resume ]; then
        source "$RESUME_DIR/config.sh"            # the parameters frozen at the first submission
    else
        source fluxonium_dim_sweep_config.sh
    fi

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
    for V in DIM_TASKS FREQ_TASKS; do
        [[ "${!V}" =~ ^[1-9][0-9]*$ ]] || { echo "$V must be a positive integer" >&2; exit 1; }
    done
    [ "$FREQ_TASKS" -le "${#FREQS[@]}" ] || {
        echo "FREQ_TASKS=$FREQ_TASKS exceeds the ${#FREQS[@]} drive frequencies" >&2; exit 1; }

    N_ARRAY=$(( DIM_TASKS * FREQ_TASKS * ${#FLUXES[@]} ))
    ITEM=$([ "$MODES_DTYPE" = complex128 ] && echo 16 || echo 8)
    MODES_BYTES=$(printf "%s\n" "${DIM_LIST[@]}" | awk -v on="$SAVE_ALL_MODES" \
        -v maxd="$SAVE_ALL_MODES_MAX_DIM" -v ne="$ETA_NUM" -v nf="${#FREQS[@]}" \
        -v nfl="${#FLUXES[@]}" -v it="$ITEM" '
        { if ((on == "true" || on == "1" || on == "yes") && (maxd <= 0 || $1 <= maxd)) s += $1 * $1 }
        END { printf "%.1f GB", s * ne * nf * nfl * it / 1e9 }')
    RUN_ROOT="$SAVE_ROOT/$RUN_NAME"

    if [ "$MODE" = resume ]; then
        echo "RESUME $RESUME_DIR (finished dims are skipped; the code in its code/ folder is used)"
    else
        echo "run '$RUN_NAME': new data folder $RUN_ROOT/${NAME}_<array job id>"
    fi
    echo "  flux values (${#FLUXES[@]}): ${FLUXES[*]}"
    echo "  drive frequencies (${#FREQS[@]}, units $OMEGA_D_REFERENCE): ${FREQS[*]}"
    echo "  dims (${#DIM_LIST[@]}): ${DIM_LIST[0]} .. ${DIM_LIST[-1]}"
    echo "  eta $ETA_START..$ETA_END ($ETA_NUM pts), drive $DRIVE, atol/rtol $ATOL/$RTOL"
    echo "  all_modes: SAVE_ALL_MODES=$SAVE_ALL_MODES (max dim $SAVE_ALL_MODES_MAX_DIM, $MODES_DTYPE) -> ~$MODES_BYTES"
    echo "  array: ${#FLUXES[@]} flux x $FREQ_TASKS frequency parts x $DIM_TASKS dim groups" \
         "= $N_ARRAY GPU jobs; job name $NAME; env: $ENV_MODE ${CONDA_ENV}"
    if [ "$MODE" = dry ]; then
        echo "dry run: sbatch --hold --job-name=$NAME --array=0-$(( N_ARRAY - 1 ))" \
             "${SB_ARGS[*]-} $(basename "$0")"
        exit 0
    fi

    if [ "$MODE" = resume ]; then
        SCRIPT_TO_SUBMIT="$RESUME_DIR/code/fluxonium_dim_sweep/fluxonium_dim_sweep.sh"
        export FLX_DATA_DIR="$RESUME_DIR"
    else
        SCRIPT_TO_SUBMIT="$SCRIPT_DIR/$(basename "$0")"
        mkdir -p "$RUN_ROOT"
        export FLX_RUN_ROOT="$RUN_ROOT"        # the job adds <job name>_<array job id>
    fi
    # sbatch exports the environment (default --export=ALL) incl. FLX_RUN_ROOT / FLX_DATA_DIR.
    # --hold: no task may start before its data and log folders exist (made below)
    JOB=$(sbatch --parsable --hold --job-name="$NAME" --array=0-$(( N_ARRAY - 1 )) \
                 ${SB_ARGS[@]+"${SB_ARGS[@]}"} "$SCRIPT_TO_SUBMIT")
    JOB=${JOB%%;*}
    abort() { scancel "$JOB" || true; echo "ERROR: $1; array job $JOB cancelled" >&2; exit 1; }

    LOG_OUT="out/${NAME}_${JOB}"
    LOG_ERR="err/${NAME}_${JOB}"
    mkdir -p "$LOG_OUT" "$LOG_ERR" || abort "cannot create $LOG_OUT / $LOG_ERR"

    if [ "$MODE" = resume ]; then
        DATA_DIR="$RESUME_DIR"
    else
        DATA_DIR="$RUN_ROOT/${NAME}_${JOB}"
        mkdir "$DATA_DIR" || abort "cannot create $DATA_DIR"

        # ---- the code the jobs will run ----
        CODE_DIR="$DATA_DIR/code"
        mkdir -p "$CODE_DIR/fluxonium_dim_sweep" || abort "cannot create $CODE_DIR"
        cp -r "$REPO_DIR/floquet" "$CODE_DIR/" || abort "cannot copy $REPO_DIR/floquet"
        for f in "$SCRIPT_DIR"/*.py "$SCRIPT_DIR"/*.sh "$SCRIPT_DIR"/*.ipynb "$SCRIPT_DIR"/*.md; do
            if [ -e "$f" ]; then cp "$f" "$CODE_DIR/fluxonium_dim_sweep/"; fi
        done
        find "$CODE_DIR" -name __pycache__ -type d -prune -exec rm -rf {} +
        (cd "$CODE_DIR" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS) \
            || abort "cannot checksum the code"
        CODE_SHA=$(sha256sum < "$CODE_DIR/SHA256SUMS" | cut -c1-12)
        CODE_GIT="n/a"
        if command -v git > /dev/null && git -C "$REPO_DIR" rev-parse HEAD > /dev/null 2>&1; then
            CHANGES=$(git -C "$REPO_DIR" status --porcelain -- floquet fluxonium_dim_sweep)
            CODE_GIT="$(git -C "$REPO_DIR" rev-parse --short HEAD)${CHANGES:+-modified}"
            { echo "commit $(git -C "$REPO_DIR" rev-parse HEAD)  ($CODE_GIT)"
              echo "--- git status of floquet/ and fluxonium_dim_sweep/ at submission:"
              echo "$CHANGES"
              echo "--- diff of tracked files vs the commit:"
              git -C "$REPO_DIR" diff HEAD -- floquet fluxonium_dim_sweep
            } > "$CODE_DIR/git_info.txt"
        fi
        CODE_ID="sha256:$CODE_SHA git:$CODE_GIT"

        # ---- frozen parameters (sourced by the jobs) ----
        {
            echo "# fluxonium_dim_sweep parameters of array job $JOB ($NAME), $(date)"
            echo "# user ${USER:-?}, host $(hostname); code copied from $SCRIPT_DIR"
            echo "# sbatch options: ${SB_ARGS[*]-}"
            echo "# resolved values (config file + environment overrides); the jobs source this file"
            for v in "${CONFIG_VARS[@]}"; do printf '%s=%q\n' "$v" "${!v}"; done
            printf 'SOURCE_REPO=%q\n' "$REPO_DIR"
            printf 'CODE_ID=%q\n' "$CODE_ID"
            echo
            echo "# ---- fluxonium_dim_sweep_config.sh at submission (for reference) ----"
            sed 's/^/# /' fluxonium_dim_sweep_config.sh
        } > "$DATA_DIR/config.sh" || abort "cannot write $DATA_DIR/config.sh"

        # ---- sweep_info.json: everything the analysis needs to know about this sweep ----
        jstr() { local s=${1//\\/\\\\}; s=${s//\"/\\\"}; printf '"%s"' "$s"; }
        jnum_list() { local IFS=,; printf '[%s]' "$*"; }
        {
            echo "{"
            echo "  \"format\": \"fluxonium_dim_sweep data folder 1\","
            echo "  \"run_name\": $(jstr "$RUN_NAME"),"
            echo "  \"job_name\": $(jstr "$NAME"),"
            echo "  \"array_job_id\": $(jstr "$JOB"),"
            echo "  \"data_dir\": $(jstr "$DATA_DIR"),"
            echo "  \"submitted\": $(jstr "$(date -Iseconds)"),"
            echo "  \"user\": $(jstr "${USER:-?}"), \"host\": $(jstr "$(hostname)"),"
            echo "  \"sbatch_args\": $(jstr "${SB_ARGS[*]-}"),"
            echo "  \"parameters\": {"
            for i in "${!CONFIG_VARS[@]}"; do
                v=${CONFIG_VARS[$i]}; sep=$([ "$i" -lt $(( ${#CONFIG_VARS[@]} - 1 )) ] && echo , || true)
                echo "    $(jstr "$v"): $(jstr "${!v}")$sep"
            done
            echo "  },"
            echo "  \"flux_values\": $(jnum_list "${FLUXES[@]}"),"
            echo "  \"dims\": $(jnum_list "${DIM_LIST[@]}"),"
            echo "  \"omega_d_values\": $(jnum_list "${FREQS[@]}"),"
            echo "  \"omega_d_reference\": $(jstr "$OMEGA_D_REFERENCE"),"
            echo "  \"flux_folders\": {"
            for i in "${!FLUXES[@]}"; do
                sep=$([ "$i" -lt $(( ${#FLUXES[@]} - 1 )) ] && echo , || true)
                echo "    $(jstr "${FLUXES[$i]}"): $(jstr "$(device_tag "${FLUXES[$i]}")")$sep"
            done
            echo "  },"
            echo "  \"array\": {\"n_tasks\": $N_ARRAY, \"n_flux\": ${#FLUXES[@]}, \"freq_tasks\": $FREQ_TASKS,"
            echo "            \"dim_tasks\": $DIM_TASKS, \"index\": \"(flux_idx * freq_tasks + freq_task) * dim_tasks + dim_task\"},"
            echo "  \"all_modes_estimate\": $(jstr "$MODES_BYTES"),"
            echo "  \"code\": {\"dir\": \"code\", \"id\": $(jstr "$CODE_ID"), \"copied_from\": $(jstr "$SCRIPT_DIR")},"
            echo "  \"logs\": {\"out\": $(jstr "$SCRIPT_DIR/$LOG_OUT"), \"err\": $(jstr "$SCRIPT_DIR/$LOG_ERR")}"
            echo "}"
        } > "$DATA_DIR/sweep_info.json" || abort "cannot write $DATA_DIR/sweep_info.json"
    fi

    echo "$(date -Iseconds)  array job $JOB ($MODE, $N_ARRAY tasks, job name $NAME)" \
         "sbatch options: ${SB_ARGS[*]-}; logs $SCRIPT_DIR/$LOG_OUT" >> "$DATA_DIR/submissions.log" \
         || abort "cannot write $DATA_DIR/submissions.log"
    if ! scontrol release "$JOB"; then
        echo "WARNING: array job $JOB is still held; release it with: scontrol release $JOB" >&2
    fi
    echo "submitted array job $JOB ($N_ARRAY tasks)"
    echo "DATA FOLDER (give this to the notebook): $DATA_DIR"
    echo "logs: $SCRIPT_DIR/$LOG_OUT/output-${NAME}_${JOB}_<task>.txt"
    echo "      $SCRIPT_DIR/$LOG_ERR/errors-${NAME}_${JOB}_<task>.txt"
    exit 0
fi

# ------------------------------------------------------------------ job mode -------------
if [ -n "${FLX_DATA_DIR:-}" ]; then
    DATA_DIR="$FLX_DATA_DIR"                                                    # --resume
elif [ -n "${FLX_RUN_ROOT:-}" ]; then
    DATA_DIR="$FLX_RUN_ROOT/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}"  # new sweep
else
    echo "submit with 'bash fluxonium_dim_sweep.sh', not with sbatch directly" >&2; exit 1
fi
[ -f "$DATA_DIR/config.sh" ] || { echo "missing $DATA_DIR/config.sh" >&2; exit 1; }
source "$DATA_DIR/config.sh"                  # parameters frozen at submission
CODE_DIR="$DATA_DIR/code/fluxonium_dim_sweep"  # code frozen at submission
cd "$CODE_DIR"
export FLX_DATA_DIR="$DATA_DIR" FLX_CODE_GIT="${CODE_ID:-}"

mapfile -t FLUXES < <(expand_spec "$FLUX_VALUES")
TASK=${SLURM_ARRAY_TASK_ID:-0}
PER_FLUX=$(( DIM_TASKS * FREQ_TASKS ))
FLUX_IDX=$(( TASK / PER_FLUX ))
FREQ_TASK=$(( (TASK % PER_FLUX) / DIM_TASKS ))
DIM_TASK=$(( TASK % DIM_TASKS ))
if [ "$FLUX_IDX" -ge "${#FLUXES[@]}" ]; then
    echo "array index $TASK exceeds DIM_TASKS * FREQ_TASKS * n_flux - 1" >&2; exit 1
fi
FLUX=${FLUXES[$FLUX_IDX]}
OUT_DIR="$DATA_DIR/$(device_tag "$FLUX")"
mkdir -p "$OUT_DIR"

echo "----------------------------------------------------------------------"
echo "job ${SLURM_JOB_NAME} ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${TASK} on $(hostname)"
echo "partition ${SLURM_JOB_PARTITION:-?}, flux[$FLUX_IDX]=$FLUX, frequency part $FREQ_TASK/$FREQ_TASKS," \
     "dim group $DIM_TASK/$DIM_TASKS"
echo "data folder: $DATA_DIR  (code ${CODE_ID:-?})"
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
  --dims="$DIMS" --task_id="$DIM_TASK" --num_tasks="$DIM_TASKS"
  --omega_d_values="$OMEGA_D_VALUES" --omega_d_reference="$OMEGA_D_REFERENCE" --drive="$DRIVE"
  --freq_task_id="$FREQ_TASK" --freq_tasks="$FREQ_TASKS"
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
    # pyproject.toml / uv.lock of the floquet_gpu-tmon checkout the sweep was submitted from
    PY=(uv run --frozen --project "$SOURCE_REPO" python)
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
