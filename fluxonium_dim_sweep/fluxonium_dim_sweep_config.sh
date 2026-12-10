#!/bin/bash
# =========================================================================================
# Parameters for fluxonium_dim_sweep.sh  (sourced by it; edit here, not in the .sh)
# All energies in GHz WITHOUT the 2*pi (the Python script multiplies by 2*pi).
#
# List syntax ("spec") used by DIMS, FLUX_VALUES and OMEGA_D_VALUES:
#   comma-separated numbers and inclusive start:stop:step ranges, e.g.
#   "0.0"   "0.0,0.25,0.5"   "0:0.5:0.05"   "0.30:0.40:0.01,0.45"
#   (sorted, duplicates removed, float ranges rounded to 10 significant digits)
#
# Values written as ${VAR:-default} can be overridden from the environment, e.g.
#   RUN_NAME=test DIMS="10,50" NUM_TASKS=1 bash fluxonium_dim_sweep.sh --partition=gpu_devel
# =========================================================================================

# ---- run name: a new folder floquet_gpu-tmon/output_data/<RUN_NAME>/ --------------------
# Results go to $SAVE_ROOT/$RUN_NAME/EL<EL>_EJ<EJ>_EC<EC>_F<flux>/dim_XXXX.h5 (one folder per
# flux value). Re-using a RUN_NAME resumes it (finished dims are skipped); a RUN_NAME whose
# existing files were made with different physics parameters is refused, so give every new
# parameter set a new name.
RUN_NAME="${RUN_NAME:-dimsweep_v1}"
SAVE_ROOT="${SAVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/output_data}"

# ---- fluxonium (same device as simple_floquet/code/rf_squid_trial.ipynb) ----
EJ=6.0
EC=0.2
EL=8.0
# external flux / Phi_0 (spec). One sub-sweep (= NUM_TASKS array tasks) per value.
FLUX_VALUES="${FLUX_VALUES:-0.0}"
CUTOFF=1000          # oscillator basis of the full diagonalization (> largest dim)
CUTOFF_CHECK=0       # 0 -> CUTOFF + max(200, CUTOFF/4) for the convergence check; -1 skips
TIDY_TOL=1e-8        # as misc_func.tidy; 0 disables

# ---- truncation sizes (spec, integers) ----
DIMS="${DIMS:-5:150:5,160:300:10,325:600:25}"

# ---- drive: H1 = eps * n * sin(omega_d t) ----
# Drive frequencies (spec) in units of OMEGA_D_REFERENCE:
#   omega_q : omega_d = value * (E1 - E0)        e.g. "0.35" or "0.2:0.5:0.01"
#   omega_p : omega_d = value * sqrt(8 EC V'')
#   GHz     : omega_d = 2 pi * value, value = f_d in GHz   e.g. "1.0:2.0:0.05"
# All frequencies of a flux point are computed in the same job (in batches on the GPU);
# the cost grows ~linearly with their number.
OMEGA_D_VALUES="${OMEGA_D_VALUES:-0.35}"
OMEGA_D_REFERENCE="${OMEGA_D_REFERENCE:-omega_q}"
DRIVE="sin"                    # sin (as in get_floquet_overlaps) or cos (floquet.Model)
ETA_START=0.0
ETA_END=4.0
ETA_NUM=201

# ---- solver ----
ATOL=1e-8
RTOL=1e-8
MAX_STEPS=30000      # floor; raised automatically from a step probe at the largest drive
AMP_CHUNK=0          # amplitudes solved simultaneously on the GPU; 0 = auto
FREQ_CHUNK=0         # drive frequencies solved simultaneously;      0 = auto
                     # auto: AMP_CHUNK * FREQ_CHUNK ~ 32*600^2/dim^2 propagators at a time

# ---- output ----
TRACKED_BRANCHES="0,1"         # branches whose Floquet modes are saved in results/tracked_modes
# Save the Floquet modes of ALL branches (results/all_modes, [freq, eta, branch, level]):
SAVE_ALL_MODES="${SAVE_ALL_MODES:-true}"   # true / false
SAVE_ALL_MODES_MAX_DIM=0       # ... only for dims <= this; 0 = all dims
MODES_DTYPE="complex64"        # complex64 (8 B) or complex128 (16 B) per amplitude
# Size of all_modes = sum(dim^2) * ETA_NUM * n_freq * n_flux * 8 B. For the default DIMS that
# is ~6 GB per (flux, frequency); `bash fluxonium_dim_sweep.sh --dry-run` prints the total.

# ---- parallelization: each flux value is split over NUM_TASKS array tasks (1 GPU each) ----
# The dims are distributed with a cost (~dim^3) balanced greedy assignment, so the
# biggest dims end up in separate tasks. Total array size = NUM_TASKS * (number of fluxes).
# Bouchet per-user limits on running jobs: gpu_h200 6, gpu_b200 6, gpu_h100 12.
NUM_TASKS=${NUM_TASKS:-8}

# ---- python environment ----
# ENV_MODE=conda : `conda activate $CONDA_ENV` (needs jax with CUDA, dynamiqs, equinox,
#                  diffrax, qutip, scqubits, h5py; see README "Environment" and
#                  check_env.py, which the job runs first)
# ENV_MODE=uv    : `uv run` with floquet_gpu-tmon/pyproject.toml (the collaborators' setup;
#                  run `module load uv && uv sync --frozen` once in floquet_gpu-tmon)
ENV_MODE="${ENV_MODE:-conda}"
CONDA_ENV="${CONDA_ENV:-gbk_conda_env}"
