#!/bin/bash
#SBATCH --job-name=flx_gbsweep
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
# Fluxonium Floquet branch analysis on a (omega_0, gamma_0, beta, flux) grid of devices,
# vs Hilbert-space truncation, on Bouchet GPUs (m050_fluxonium_gamma_beta_sweep.py).
#
# USAGE (from anywhere; edit c050_fluxonium_gamma_beta_sweep_config.sh first):
#     bash s050_fluxonium_gamma_beta_sweep.sh --dry-run              # print the plan, submit nothing
#     bash s050_fluxonium_gamma_beta_sweep.sh [sbatch options]       # add the new points to the collection
#     bash s050_fluxonium_gamma_beta_sweep.sh --recompute [sbatch options]
#                       # also recompute points that the collection already has (e.g. after a
#                       # code change; the notebook then uses the newest submission of a point)
#     bash s050_fluxonium_gamma_beta_sweep.sh --resume <submission folder> [sbatch options]
#                       # finish a submission (after a timeout / preemption / failure)
# e.g. BETA_VALUES="1,1.5" bash s050_fluxonium_gamma_beta_sweep.sh --time=1-00:00:00
# Do not `sbatch` this file directly: the submission steps below would be skipped.
#
# Data layout (the notebook needs only the collection folder $SAVE_ROOT/$RUN_NAME):
#   $SAVE_ROOT/$RUN_NAME/                      the COLLECTION; grows with every submission
#       collection_settings.sh                 settings every submission must share (written by
#                                              the first one; a submission that differs is refused)
#       collection.log                         one line per submission
#       <job name>_<array job id>/             one SUBMISSION
#           sweep_info.json, points.txt        what it computes (read by the notebook)
#           config.sh                          the parameters, frozen (the jobs source it)
#           code/                              the code the jobs run, with git_info.txt, SHA256SUMS
#           submissions.log                    one line per submission / resume
#           OM<omega0>_G<gamma0>_B<beta>_F<flux>/dim_XXXX[_fpartKKKofNNN].h5, point_info.json
# A new submission computes only the grid points that no earlier submission of the collection
# has (unless --recompute), so the grid can be filled in over several submissions.
#
# Logs: out/<job name>_<array job id>/output-..._<task>.txt and err/<same>/errors-..._<task>.txt
# next to this script (the array is submitted on hold, the folders are made, then released).
#
# Array layout: task = (group * FREQ_TASKS + freq_task) * DIM_TASKS + dim_task, where point
# group k runs points k, k + n_groups, ... of points.txt one after another.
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

join_by_comma() { local IFS=,; echo "$*"; }

# every parameter of the config file (frozen into the submission's config.sh)
CONFIG_VARS=(RUN_NAME SAVE_ROOT OMEGA0_VALUES GAMMA0_VALUES BETA_VALUES FLUX_VALUES
             CUTOFF CUTOFF_CHECK TIDY_TOL DIMS OMEGA_D_VALUES OMEGA_D_REFERENCE DRIVE
             ETA_UNITS ETA_START ETA_END ETA_NUM ATOL RTOL MAX_STEPS AMP_CHUNK FREQ_CHUNK
             TRACKED_BRANCHES SAVE_ALL_MODES SAVE_ALL_MODES_MAX_DIM MODES_DTYPE
             POINTS_PER_TASK FREQ_TASKS DIM_TASKS ENV_MODE CONDA_ENV)

# the settings every submission of a collection must share, in a canonical form
shared_settings() {
    echo "CUTOFF=$CUTOFF"
    echo "CUTOFF_CHECK=$CUTOFF_CHECK"
    printf 'TIDY_TOL=%.10g\n' "$TIDY_TOL"
    echo "OMEGA_D_VALUES=$(join_by_comma $(expand_spec "$OMEGA_D_VALUES"))"
    echo "OMEGA_D_REFERENCE=$OMEGA_D_REFERENCE"
    echo "DRIVE=$DRIVE"
    # (no line for "absolute", so collections made before ETA_UNITS existed still match)
    if [ "$ETA_UNITS" != absolute ]; then echo "ETA_UNITS=$ETA_UNITS"; fi
    printf 'ETA_START=%.10g\nETA_END=%.10g\n' "$ETA_START" "$ETA_END"
    echo "ETA_NUM=$ETA_NUM"
    printf 'ATOL=%.10g\nRTOL=%.10g\n' "$ATOL" "$RTOL"
    echo "TRACKED_BRANCHES=$(echo "$TRACKED_BRANCHES" | tr -d ' ')"
}

# ------------------------------------------------------------------ submit mode ----------
if [ -z "${SLURM_JOB_ID:-}" ]; then
    SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
    REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"      # floquet_gpu-tmon (holds floquet/)
    SELF="$(basename "$0")"
    cd "$SCRIPT_DIR"

    MODE=new          # new | resume
    DRY=0
    RESUME_DIR=""
    RECOMPUTE=0
    while [ $# -gt 0 ]; do
        case "$1" in
          --dry-run) DRY=1; shift ;;
          --recompute) RECOMPUTE=1; shift ;;
          --resume)
            [ -n "${2:-}" ] && [ -f "$2/config.sh" ] && [ -f "$2/points.txt" ] && [ -d "$2/code" ] || {
                echo "usage: bash $SELF --resume <submission folder>  (a folder with config.sh," \
                     "points.txt and code/, made by an earlier submission)" >&2; exit 1; }
            MODE=resume; RESUME_DIR="$(cd "$2" && pwd)"; shift 2 ;;
          *) break ;;
        esac
    done
    [ "$MODE" = new ] || [ "$RECOMPUTE" = 0 ] || {
        echo "--recompute cannot be combined with --resume" >&2; exit 1; }

    # the job name names the submission and log folders: take it out of the sbatch options
    NAME=""
    SB_ARGS=()
    while [ $# -gt 0 ]; do
        case "$1" in
          --job-name=*) NAME="${1#--job-name=}" ;;
          --job-name|-J) NAME="${2:-}"; shift ;;
          -J?*) NAME="${1#-J}" ;;
          --array*|-a) echo "the array is set by this script; do not pass $1" >&2; exit 1 ;;
          *) SB_ARGS+=("$1") ;;
        esac
        shift
    done
    if [ -z "$NAME" ]; then
        if [ "$MODE" = resume ]; then
            BASE="$(basename "$RESUME_DIR")"; NAME="${BASE%_*}"
        else
            NAME="$(sed -n 's/^#SBATCH --job-name=//p' "$SCRIPT_DIR/$SELF" | head -n 1)"
        fi
    fi
    [[ "$NAME" =~ ^[A-Za-z0-9._-]+$ ]] || {
        echo "job name '$NAME' must be letters, digits, '.', '_' or '-' (it names folders)" >&2; exit 1; }

    if [ "$MODE" = resume ]; then
        source "$RESUME_DIR/config.sh"        # the parameters frozen at the first submission
        # the jobs run the submission's own copy of this script, under the name it had then
        # (SUBMIT_SCRIPT; older submissions: the one *gamma_beta_sweep.sh in code/)
        RCODE="$RESUME_DIR/code/fluxonium_dim_sweep"
        SCRIPT_TO_SUBMIT="$RCODE/${SUBMIT_SCRIPT:-$SELF}"
        if [ ! -f "$SCRIPT_TO_SUBMIT" ]; then
            CAND=("$RCODE"/*gamma_beta_sweep.sh)
            [ "${#CAND[@]}" -eq 1 ] && [ -f "${CAND[0]}" ] || {
                echo "cannot find the submission script in $RCODE" >&2; exit 1; }
            SCRIPT_TO_SUBMIT="${CAND[0]}"
        fi
    else
        source c050_fluxonium_gamma_beta_sweep_config.sh
    fi
    ETA_UNITS="${ETA_UNITS:-absolute}"        # submissions made before ETA_UNITS existed
    RUN_ROOT="$SAVE_ROOT/$RUN_NAME"

    for SPEC in "$OMEGA0_VALUES" "$GAMMA0_VALUES" "$BETA_VALUES" "$FLUX_VALUES" "$DIMS" "$OMEGA_D_VALUES"; do
        expand_spec "$SPEC" > /dev/null || { echo "cannot parse '$SPEC'" >&2; exit 1; }
    done
    mapfile -t W0S < <(expand_spec "$OMEGA0_VALUES")
    mapfile -t G0S < <(expand_spec "$GAMMA0_VALUES")
    mapfile -t BETAS < <(expand_spec "$BETA_VALUES")
    mapfile -t FLUXES < <(expand_spec "$FLUX_VALUES")
    mapfile -t DIM_LIST < <(expand_spec "$DIMS")
    mapfile -t FREQS < <(expand_spec "$OMEGA_D_VALUES")
    for V in W0S G0S BETAS FLUXES DIM_LIST FREQS; do
        eval "N_V=\${#$V[@]}"
        [ "$N_V" -gt 0 ] || { echo "empty list ($V)" >&2; exit 1; }
    done
    BAD=$(printf "%s\n" "${W0S[@]}" "${G0S[@]}" | awk '$1 <= 0'; printf "%s\n" "${BETAS[@]}" | awk '$1 < 0')
    [ -z "$BAD" ] || { echo "need omega_0 > 0, gamma_0 > 0, beta >= 0; bad: $BAD" >&2; exit 1; }
    for V in POINTS_PER_TASK DIM_TASKS FREQ_TASKS CUTOFF ETA_NUM; do
        [[ "${!V}" =~ ^[1-9][0-9]*$ ]] || { echo "$V must be a positive integer" >&2; exit 1; }
    done
    case "$ETA_UNITS" in
      absolute|n_zpf) ;;
      *) echo "ETA_UNITS must be 'absolute' or 'n_zpf' (got '$ETA_UNITS')" >&2; exit 1 ;;
    esac
    awk -v a="$ETA_START" -v b="$ETA_END" 'BEGIN {
            num = "^[+]?([0-9]+[.]?[0-9]*|[.][0-9]+)([eE][-+]?[0-9]+)?$"
            exit !(a ~ num && b ~ num && b + 0 > a + 0) }' || {
        echo "need 0 <= ETA_START < ETA_END (got $ETA_START, $ETA_END)" >&2; exit 1; }
    [ "${DIM_LIST[-1]}" -le "$CUTOFF" ] || {
        echo "largest dim ${DIM_LIST[-1]} exceeds CUTOFF=$CUTOFF" >&2; exit 1; }
    [ "$FREQ_TASKS" -le "${#FREQS[@]}" ] || {
        echo "FREQ_TASKS=$FREQ_TASKS exceeds the ${#FREQS[@]} drive frequencies" >&2; exit 1; }

    # ---- the device points ----
    # points.txt lines: tag omega0 gamma0 beta flux
    GRID=()
    for w in "${W0S[@]}"; do for g in "${G0S[@]}"; do for b in "${BETAS[@]}"; do for f in "${FLUXES[@]}"; do
        GRID+=("OM${w}_G${g}_B${b}_F${f} $w $g $b $f")
    done; done; done; done
    if [ "$MODE" = resume ]; then
        mapfile -t POINTS < <(grep -v '^#' "$RESUME_DIR/points.txt")
        N_SKIP=0
    else
        # points that earlier submissions of this collection already have: "tag submission"
        mapfile -t HAVE < <(for p in "$RUN_ROOT"/*/points.txt; do
                                [ -f "$p" ] || continue
                                awk -v s="$(basename "$(dirname "$p")")" '!/^#/ && NF {print $1, s}' "$p"
                            done)
        declare -A OWNER=()
        for h in ${HAVE[@]+"${HAVE[@]}"}; do OWNER[${h%% *}]="${OWNER[${h%% *}]:+${OWNER[${h%% *}]},}${h#* }"; done
        POINTS=(); N_SKIP=0; N_HAVE=0
        for p in "${GRID[@]}"; do
            if [ -n "${OWNER[${p%% *}]:-}" ]; then N_HAVE=$((N_HAVE + 1)); fi
            if [ "$RECOMPUTE" = 0 ] && [ -n "${OWNER[${p%% *}]:-}" ]; then
                N_SKIP=$((N_SKIP + 1))
            else
                POINTS+=("$p")
            fi
        done
    fi
    N_POINTS=${#POINTS[@]}

    # ---- the collection's shared settings ----
    SHARED="$(shared_settings)"
    if [ "$MODE" != resume ] && [ -f "$RUN_ROOT/collection_settings.sh" ]; then
        if ! DIFF=$(diff <(grep -v '^#' "$RUN_ROOT/collection_settings.sh") <(echo "$SHARED")); then
            echo "ERROR: these settings differ from the collection $RUN_ROOT" >&2
            echo "(< collection_settings.sh, > your config):" >&2
            echo "$DIFF" >&2
            echo "Every submission of a collection must use the same values so that all its points" >&2
            echo "can be compared. Use a new RUN_NAME, or change them back." >&2
            exit 1
        fi
    fi

    N_GROUPS=$(( (N_POINTS + POINTS_PER_TASK - 1) / POINTS_PER_TASK ))
    if [ "$MODE" = resume ]; then
        N_GROUPS=${N_POINT_GROUPS:?config.sh of $RESUME_DIR has no N_POINT_GROUPS}
    fi
    N_ARRAY=$(( N_GROUPS * FREQ_TASKS * DIM_TASKS ))
    ITEM=$([ "$MODES_DTYPE" = complex128 ] && echo 16 || echo 8)
    MODES_BYTES=$(printf "%s\n" "${DIM_LIST[@]}" | awk -v on="$SAVE_ALL_MODES" \
        -v maxd="$SAVE_ALL_MODES_MAX_DIM" -v ne="$ETA_NUM" -v nf="${#FREQS[@]}" \
        -v npt="$N_POINTS" -v it="$ITEM" '
        { if ((on == "true" || on == "1" || on == "yes") && (maxd <= 0 || $1 <= maxd)) s += $1 * $1 }
        END { printf "%.1f GB", s * ne * nf * npt * it / 1e9 }')

    if [ "$MODE" = resume ]; then
        echo "RESUME $RESUME_DIR (finished dims are skipped; the code in its code/ folder is used)"
    else
        echo "collection $RUN_ROOT $([ -f "$RUN_ROOT/collection_settings.sh" ] && echo "(exists)" || echo "(new)")"
        echo "  new submission folder: $RUN_ROOT/${NAME}_<array job id>"
    fi
    echo "  grid: omega_0 [GHz] (${#W0S[@]}): ${W0S[*]}"
    echo "        gamma_0 (${#G0S[@]}): ${G0S[*]}"
    echo "        beta (${#BETAS[@]}): ${BETAS[*]}"
    echo "        flux (${#FLUXES[@]}): ${FLUXES[*]}"
    if [ "$MODE" != resume ]; then
        echo "  ${#GRID[@]} grid points: $N_HAVE already in the collection$([ "$RECOMPUTE" = 1 ] && echo " (computed again: --recompute)" || echo " (skipped)"), $N_POINTS to compute"
        if [ "$DRY" = 1 ]; then
            for p in "${GRID[@]}"; do
                t=${p%% *}; o=${OWNER[$t]:-}
                if [ -z "$o" ]; then echo "      $t  new"
                elif [ "$RECOMPUTE" = 1 ]; then echo "      $t  recompute (in $o)"
                else echo "      $t  skip (in $o)"; fi
            done
        fi
    else
        echo "  $N_POINTS points (from its points.txt)"
    fi
    echo "  drive frequencies (${#FREQS[@]}, units $OMEGA_D_REFERENCE at each point's flux): ${FREQS[*]}"
    echo "  dims (${#DIM_LIST[@]}): ${DIM_LIST[0]} .. ${DIM_LIST[-1]}"
    echo "  eta $ETA_START..$ETA_END ($ETA_NUM pts) $([ "$ETA_UNITS" = n_zpf ] && echo "x n_zpf of each point" || echo "(absolute, same for all points)"), drive $DRIVE, atol/rtol $ATOL/$RTOL, cutoff $CUTOFF"
    echo "  all_modes: SAVE_ALL_MODES=$SAVE_ALL_MODES (max dim $SAVE_ALL_MODES_MAX_DIM, $MODES_DTYPE) -> ~$MODES_BYTES"
    echo "  array: $N_GROUPS point groups (<= $POINTS_PER_TASK points each) x $FREQ_TASKS frequency" \
         "parts x $DIM_TASKS dim groups = $N_ARRAY GPU jobs; job name $NAME; env: $ENV_MODE ${CONDA_ENV}"
    if [ "$N_POINTS" -eq 0 ]; then
        echo "nothing to compute: every grid point is already in the collection (use --recompute" \
             "to compute them again, or --resume <submission folder> to finish one)"
        exit 0
    fi
    if [ "$DRY" = 1 ]; then
        echo "dry run: sbatch --hold --job-name=$NAME --array=0-$(( N_ARRAY - 1 ))" \
             "${SB_ARGS[*]-} $SELF"
        exit 0
    fi

    if [ "$MODE" = resume ]; then
        export FLX_DATA_DIR="$RESUME_DIR"
    else
        SCRIPT_TO_SUBMIT="$SCRIPT_DIR/$SELF"
        mkdir -p "$RUN_ROOT"
        export FLX_RUN_ROOT="$RUN_ROOT"        # the job adds <job name>_<array job id>
    fi
    # sbatch exports the environment (default --export=ALL) incl. FLX_RUN_ROOT / FLX_DATA_DIR.
    # --hold: no task may start before its folders and files exist (made below)
    JOB=$(sbatch --parsable --hold --job-name="$NAME" --array=0-$(( N_ARRAY - 1 )) \
                 ${SB_ARGS[@]+"${SB_ARGS[@]}"} "$SCRIPT_TO_SUBMIT")
    JOB=${JOB%%;*}
    CREATED=""
    abort() {
        scancel "$JOB" || true
        # a half-made submission folder must not claim its points for the collection
        if [ -n "$CREATED" ]; then rm -rf "$CREATED"; fi
        echo "ERROR: $1; array job $JOB cancelled" >&2; exit 1
    }

    LOG_OUT="out/${NAME}_${JOB}"
    LOG_ERR="err/${NAME}_${JOB}"
    mkdir -p "$LOG_OUT" "$LOG_ERR" || abort "cannot create $LOG_OUT / $LOG_ERR"

    if [ "$MODE" = resume ]; then
        DATA_DIR="$RESUME_DIR"
    else
        DATA_DIR="$RUN_ROOT/${NAME}_${JOB}"
        mkdir "$DATA_DIR" || abort "cannot create $DATA_DIR"
        CREATED="$DATA_DIR"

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
            echo "# fluxonium_gamma_beta_sweep parameters of array job $JOB ($NAME), $(date)"
            echo "# user ${USER:-?}, host $(hostname); code copied from $SCRIPT_DIR"
            echo "# sbatch options: ${SB_ARGS[*]-}"
            echo "# resolved values (config file + environment overrides); the jobs source this file"
            for v in "${CONFIG_VARS[@]}"; do printf '%s=%q\n' "$v" "${!v}"; done
            printf 'N_POINTS=%q\nN_POINT_GROUPS=%q\n' "$N_POINTS" "$N_GROUPS"
            printf 'SUBMIT_SCRIPT=%q\n' "$SELF"
            printf 'SOURCE_REPO=%q\n' "$REPO_DIR"
            printf 'CODE_ID=%q\n' "$CODE_ID"
            echo
            echo "# ---- c050_fluxonium_gamma_beta_sweep_config.sh at submission (for reference) ----"
            sed 's/^/# /' c050_fluxonium_gamma_beta_sweep_config.sh
        } > "$DATA_DIR/config.sh" || abort "cannot write $DATA_DIR/config.sh"

        # ---- sweep_info.json: what the analysis needs to know about this submission ----
        jstr() { local s=${1//\\/\\\\}; s=${s//\"/\\\"}; printf '"%s"' "$s"; }
        jnum_list() { local IFS=,; printf '[%s]' "$*"; }
        {
            echo "{"
            echo "  \"format\": \"fluxonium_gamma_beta_sweep submission 1\","
            echo "  \"run_name\": $(jstr "$RUN_NAME"),"
            echo "  \"collection\": $(jstr "$RUN_ROOT"),"
            echo "  \"job_name\": $(jstr "$NAME"),"
            echo "  \"array_job_id\": $(jstr "$JOB"),"
            echo "  \"data_dir\": $(jstr "$DATA_DIR"),"
            echo "  \"submitted\": $(jstr "$(date -Iseconds)"),"
            echo "  \"user\": $(jstr "${USER:-?}"), \"host\": $(jstr "$(hostname)"),"
            echo "  \"sbatch_args\": $(jstr "${SB_ARGS[*]-}"),"
            echo "  \"recompute\": $([ "$RECOMPUTE" = 1 ] && echo true || echo false),"
            echo "  \"parameters\": {"
            for i in "${!CONFIG_VARS[@]}"; do
                v=${CONFIG_VARS[$i]}; sep=$([ "$i" -lt $(( ${#CONFIG_VARS[@]} - 1 )) ] && echo , || true)
                echo "    $(jstr "$v"): $(jstr "${!v}")$sep"
            done
            echo "  },"
            echo "  \"grid\": {\"omega0_GHz\": $(jnum_list "${W0S[@]}"), \"gamma0\": $(jnum_list "${G0S[@]}"),"
            echo "           \"beta\": $(jnum_list "${BETAS[@]}"), \"flux\": $(jnum_list "${FLUXES[@]}")},"
            echo "  \"n_grid_points\": ${#GRID[@]}, \"n_points\": $N_POINTS, \"n_skipped\": $N_SKIP,"
            echo "  \"points_file\": \"points.txt\","
            echo "  \"dims\": $(jnum_list "${DIM_LIST[@]}"),"
            echo "  \"omega_d_values\": $(jnum_list "${FREQS[@]}"),"
            echo "  \"omega_d_reference\": $(jstr "$OMEGA_D_REFERENCE"),"
            echo "  \"array\": {\"n_tasks\": $N_ARRAY, \"n_point_groups\": $N_GROUPS, \"points_per_task\": $POINTS_PER_TASK,"
            echo "            \"freq_tasks\": $FREQ_TASKS, \"dim_tasks\": $DIM_TASKS,"
            echo "            \"index\": \"(group * freq_tasks + freq_task) * dim_tasks + dim_task; group k runs points k, k + n_point_groups, ...\"},"
            echo "  \"all_modes_estimate\": $(jstr "$MODES_BYTES"),"
            echo "  \"code\": {\"dir\": \"code\", \"id\": $(jstr "$CODE_ID"), \"copied_from\": $(jstr "$SCRIPT_DIR")},"
            echo "  \"logs\": {\"out\": $(jstr "$SCRIPT_DIR/$LOG_OUT"), \"err\": $(jstr "$SCRIPT_DIR/$LOG_ERR")}"
            echo "}"
        } > "$DATA_DIR/sweep_info.json" || abort "cannot write $DATA_DIR/sweep_info.json"

        # ---- the points (written last: their presence claims the points for the collection) ----
        {
            echo "# device points of array job $JOB: tag omega0_GHz gamma0 beta flux"
            printf "%s\n" "${POINTS[@]}"
        } > "$DATA_DIR/points.txt" || abort "cannot write $DATA_DIR/points.txt"
        if [ ! -f "$RUN_ROOT/collection_settings.sh" ]; then
            { echo "# shared by every submission of the collection $RUN_NAME (written by array job $JOB, $(date))"
              echo "$SHARED"
            } > "$RUN_ROOT/collection_settings.sh" || abort "cannot write $RUN_ROOT/collection_settings.sh"
        fi
    fi

    echo "$(date -Iseconds)  array job $JOB ($MODE, $N_POINTS points, $N_ARRAY tasks, job name $NAME)" \
         "sbatch options: ${SB_ARGS[*]-}; logs $SCRIPT_DIR/$LOG_OUT" >> "$DATA_DIR/submissions.log" \
         || abort "cannot write $DATA_DIR/submissions.log"
    echo "$(date -Iseconds)  $(basename "$DATA_DIR"): $MODE, $N_POINTS points, array job $JOB" \
         >> "$RUN_ROOT/collection.log" || true
    if ! scontrol release "$JOB"; then
        echo "WARNING: array job $JOB is still held; release it with: scontrol release $JOB" >&2
    fi
    echo "submitted array job $JOB ($N_ARRAY tasks, $N_POINTS device points)"
    echo "submission folder: $DATA_DIR"
    echo "COLLECTION (give this to the notebook): $RUN_ROOT"
    echo "logs: $SCRIPT_DIR/$LOG_OUT/output-${NAME}_${JOB}_<task>.txt"
    echo "      $SCRIPT_DIR/$LOG_ERR/errors-${NAME}_${JOB}_<task>.txt"
    exit 0
fi

# ------------------------------------------------------------------ job mode -------------
if [ -n "${FLX_DATA_DIR:-}" ]; then
    DATA_DIR="$FLX_DATA_DIR"                                                    # --resume
elif [ -n "${FLX_RUN_ROOT:-}" ]; then
    DATA_DIR="$FLX_RUN_ROOT/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}"  # new submission
else
    echo "submit with 'bash s050_fluxonium_gamma_beta_sweep.sh', not with sbatch directly" >&2; exit 1
fi
[ -f "$DATA_DIR/config.sh" ] && [ -f "$DATA_DIR/points.txt" ] || {
    echo "missing $DATA_DIR/config.sh or points.txt" >&2; exit 1; }
source "$DATA_DIR/config.sh"                  # parameters frozen at submission
CODE_DIR="$DATA_DIR/code/fluxonium_dim_sweep"  # code frozen at submission
cd "$CODE_DIR"
export FLX_DATA_DIR="$DATA_DIR" FLX_CODE_GIT="${CODE_ID:-}"

TASK=${SLURM_ARRAY_TASK_ID:-0}
PER_GROUP=$(( DIM_TASKS * FREQ_TASKS ))
GROUP=$(( TASK / PER_GROUP ))
FREQ_TASK=$(( (TASK % PER_GROUP) / DIM_TASKS ))
DIM_TASK=$(( TASK % DIM_TASKS ))
if [ "$GROUP" -ge "$N_POINT_GROUPS" ]; then
    echo "array index $TASK exceeds N_POINT_GROUPS * FREQ_TASKS * DIM_TASKS - 1" >&2; exit 1
fi

echo "----------------------------------------------------------------------"
echo "job ${SLURM_JOB_NAME} ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${TASK} on $(hostname)"
echo "partition ${SLURM_JOB_PARTITION:-?}, point group $GROUP/$N_POINT_GROUPS, frequency part" \
     "$FREQ_TASK/$FREQ_TASKS, dim group $DIM_TASK/$DIM_TASKS"
echo "points: $(grep -v '^#' "$DATA_DIR/points.txt" | awk -v k="$GROUP" -v n="$N_POINT_GROUPS" \
                 '(NR - 1) % n == k {printf "%s ", $1}')"
echo "submission folder: $DATA_DIR  (code ${CODE_ID:-?})"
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
  --points_file="$DATA_DIR/points.txt" --point_group="$GROUP" --point_groups="$N_POINT_GROUPS"
  --data_dir="$DATA_DIR"
  --cutoff="$CUTOFF" --cutoff_check="$CUTOFF_CHECK" --tidy_tol="$TIDY_TOL"
  --dims="$DIMS" --task_id="$DIM_TASK" --num_tasks="$DIM_TASKS"
  --omega_d_values="$OMEGA_D_VALUES" --omega_d_reference="$OMEGA_D_REFERENCE" --drive="$DRIVE"
  --freq_task_id="$FREQ_TASK" --freq_tasks="$FREQ_TASKS"
  --eta_units="${ETA_UNITS:-absolute}" --eta_start="$ETA_START" --eta_end="$ETA_END" --eta_num="$ETA_NUM"
  --atol="$ATOL" --rtol="$RTOL" --max_steps="$MAX_STEPS"
  --amp_chunk="$AMP_CHUNK" --freq_chunk="$FREQ_CHUNK"
  --tracked_branches="$TRACKED_BRANCHES" --save_all_modes="$SAVE_ALL_MODES"
  --save_all_modes_max_dim="$SAVE_ALL_MODES_MAX_DIM" --modes_dtype="$MODES_DTYPE"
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
    PY=(uv run --frozen --project "$SOURCE_REPO" python)
    ;;
  *)
    echo "unknown ENV_MODE=$ENV_MODE" >&2; exit 1 ;;
esac

# fail fast (seconds, not hours) if the environment cannot run the sweep on this GPU
"${PY[@]}" check_env.py --require-gpu || {
    echo "check_env.py failed: fix the environment ($ENV_MODE ${CONDA_ENV:-}), see README" >&2
    exit 3; }

"${PY[@]}" m050_fluxonium_gamma_beta_sweep.py "${ARGS[@]}"
echo "done: $(date)"
