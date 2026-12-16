#!/bin/bash
# =========================================================================================
# Parameters for s050_fluxonium_gamma_beta_sweep.sh  (sourced by it; edit here, not in the .sh)
# Frequencies in GHz WITHOUT the 2*pi (the Python script multiplies by 2*pi).
#
# List syntax ("spec") used by every *_VALUES and DIMS:
#   comma-separated numbers and inclusive start:stop:step ranges, e.g.
#   "0.75"   "0.5,0.75,1"   "10:40:2.5"   "0.5:2:0.25,3"
#   (sorted, duplicates removed, float ranges rounded to 10 significant digits)
#
# Values written as ${VAR:-default} can be overridden from the environment, e.g.
#   BETA_VALUES="1.5,2" bash s050_fluxonium_gamma_beta_sweep.sh
# =========================================================================================

# ---- collection: floquet_gpu-tmon/output_data/<RUN_NAME>/ ---------------------------------
# RUN_NAME is a COLLECTION that grows over several submissions:
#   $SAVE_ROOT/$RUN_NAME/
#       collection_settings.sh     settings shared by every submission (fixed by the first one)
#       collection.log             one line per submission
#       <job name>_<array job id>/ one folder per submission (frozen config.sh + code copy,
#           points.txt, sweep_info.json)  with one folder per device point:
#           OM<omega0>_G<gamma0>_B<beta>_F<flux>/dim_XXXX[_fpartKKKofNNN].h5, point_info.json
# Submitting again with the same RUN_NAME only computes the device points that no earlier
# submission of the collection has (so you can add beta values later); the notebook, given
# the RUN_NAME folder, shows every point computed so far.
# The settings marked [shared] below must stay the same within a collection (the submission
# is refused otherwise): use a new RUN_NAME to change them.
RUN_NAME="${RUN_NAME:-gbsweep_v1}"
SAVE_ROOT="${SAVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/output_data}"

# ---- device points: every combination of the four lists ---------------------------------
#   beta    = EJ / EL
#   omega_0 = sqrt(8 EC EL (1 + beta))      plasma frequency at flux 0  [GHz]
#   gamma_0 = sqrt(8 EL (1 + beta) / EC)
#   => EC = omega_0/gamma_0, EL = omega_0 gamma_0 / (8 (1 + beta)), EJ = beta EL
# (the old default device EJ=6, EC=0.2, EL=8 GHz is omega_0=4.7329, gamma_0=23.664, beta=0.75)
OMEGA0_VALUES="${OMEGA0_VALUES:-5}"                # GHz
GAMMA0_VALUES="${GAMMA0_VALUES:-10:40:5}"          # <- EDIT
BETA_VALUES="${BETA_VALUES:-0.75}"                 # <- EDIT (add more values in later submissions)
# External flux / Phi_0. omega_q, phi_min, omega_p, n_zpf (so the drive frequencies and the
# eta -> eps conversion) are all evaluated at this flux; omega_0 only defines the circuit.
FLUX_VALUES="${FLUX_VALUES:-0.0}"

# ---- numerics of the full diagonalization ----
CUTOFF=1000          # [shared] oscillator basis of the full diagonalization (> largest dim)
CUTOFF_CHECK=0       # [shared] 0 -> CUTOFF + max(200, CUTOFF/4) for the convergence check; -1 skips
TIDY_TOL=1e-8        # [shared] as misc_func.tidy; 0 disables
# Note: the basis a device point needs depends on (gamma_0, beta). Every point checks its
# truncated operators against CUTOFF_CHECK and warns (log + notebook) if they are not converged.

# ---- truncation sizes (spec, integers): computed for EVERY device point ----
# The cost per device point is that of a whole fluxonium_dim_sweep run; trim this list
# (e.g. "10:150:10,200:600:100") when sweeping many points.
DIMS="${DIMS:-5:150:5,160:300:10,325:600:25}"

# ---- drive: H1 = eps * n * sin(omega_d t) ----
# Drive frequencies (spec) in units of OMEGA_D_REFERENCE, evaluated at each point's flux:
#   omega_q : omega_d = value * (E1 - E0)        e.g. "0.35" or "0.2:0.5:0.01"
#   omega_p : omega_d = value * sqrt(8 EC V''(phi_min))
#   GHz     : omega_d = 2 pi * value
# eps = |eta (omega_d^2 - omega_p^2) / omega_d| / n_zpf, omega_p and n_zpf at the flux.
OMEGA_D_VALUES="${OMEGA_D_VALUES:-0.35}"     # [shared]
OMEGA_D_REFERENCE="${OMEGA_D_REFERENCE:-omega_q}"   # [shared]
DRIVE="sin"          # [shared] sin (as in get_floquet_overlaps) or cos
# Drive strengths: eta = linspace(ETA_START, ETA_END, ETA_NUM) * scale, where
#   ETA_UNITS="n_zpf"    : scale = n_zpf of the device point (at its flux), so every
#                          (gamma_0, beta, flux) point gets its own eta grid, 0 .. 1.5 n_zpf
#                          (at flux 0, n_zpf = sqrt(gamma_0)/4)
#   ETA_UNITS="absolute" : scale = 1, the same eta grid for every point
# ETA_NUM points per device either way (the spacing differs between points with "n_zpf").
ETA_UNITS="n_zpf"    # [shared]
ETA_START=0.0        # [shared]
ETA_END=1.5          # [shared]
ETA_NUM=201          # [shared]

# ---- solver ----
ATOL=1e-8            # [shared]
RTOL=1e-8            # [shared]
MAX_STEPS=30000      # floor; raised automatically from a step probe at the largest drive
AMP_CHUNK=0          # amplitudes solved simultaneously on the GPU; 0 = auto
FREQ_CHUNK=0         # drive frequencies solved simultaneously;      0 = auto

# ---- output ----
TRACKED_BRANCHES="0,1"         # [shared] branches whose modes are saved in results/tracked_modes
SAVE_ALL_MODES="${SAVE_ALL_MODES:-true}"   # also save the modes of ALL branches (results/all_modes)
SAVE_ALL_MODES_MAX_DIM=0       # ... only for dims <= this; 0 = all dims
MODES_DTYPE="complex64"        # complex64 (8 B) or complex128 (16 B) per amplitude
# all_modes ~ sum(dim^2) * ETA_NUM * n_freq * 8 B per device point (~6 GB for the default
# DIMS and one frequency); --dry-run prints the total.

# ---- parallelization: array tasks (1 GPU each) ----
# POINTS_PER_TASK: device points run one after another by one task. The new points are dealt
#                  out in turn (task k gets points k, k + n_groups, ...), n_groups =
#                  ceil(n_points / POINTS_PER_TASK).
# FREQ_TASKS     : split the drive frequencies of each point over this many tasks.
# DIM_TASKS      : split the dims of each point over this many tasks (cost ~ dim^3 balanced;
#                  the task with the largest dim sets the time, more DIM_TASKS cannot help it).
# Array size = n_groups * FREQ_TASKS * DIM_TASKS.
# Bouchet per-user limits on running jobs: gpu_h200 6, gpu_b200 6, gpu_h100 12.
POINTS_PER_TASK=${POINTS_PER_TASK:-1}
FREQ_TASKS=${FREQ_TASKS:-1}
DIM_TASKS=${DIM_TASKS:-4}

# ---- python environment (see fluxonium_dim_sweep_config.sh / README) ----
ENV_MODE="${ENV_MODE:-conda}"
CONDA_ENV="${CONDA_ENV:-gbk_conda_env}"
