"""Transmon Floquet scar-plot simulation on a Bouchet GPU. Submit with:

    sbatch run_bouchet.sh

Edit the parameters below. Output: floquet_gpu-tmon/output_data/tmon_scar/<RUN_NAME>.h5
"""
from pathlib import Path

import numpy as np

from tmon_floquet import jax, run_simulation

# ---------------- parameters ----------------
RUN_NAME = "tmon_scar_EJ20_EC0.2"

EJ, EC, NG = 20.0, 0.2, 0.0          # GHz
NCUT, DIM = 40, 30                   # charge cutoff; number of transmon levels kept

F_D_GHZ = np.linspace(7.5, 10.0, 1001)  # drive frequencies (GHz)
ETA = np.linspace(0.0, 1.0, 201)        # eta = omega_d eps n_zpf / (omega_d^2 - omega_p^2)

DRIVE = "sin"                        # "sin" or "cos"
STATE_INDICES = (0, 1)               # states for the Xiao displaced-state fit
FIT_CUTOFF, OVERLAP_CUTOFF = 6, 0.8  # Xiao fit: polynomial order, mask threshold
FIT_RANGE_FRACTION = 0.5             # Xiao fit: refit every this fraction of the eta range
ATOL = RTOL = 1e-8
AMP_CHUNK = 8                        # eta values solved at once (x all freqs); lower if OOM
SAVE_MODES = False                   # also save branch-ordered Floquet modes (big: nf*na*dim^2*8 B)
# --------------------------------------------

OUT = Path(__file__).resolve().parents[1] / "output_data" / "tmon_scar" / f"{RUN_NAME}.h5"

if __name__ == "__main__":
    if jax.default_backend() != "gpu":
        raise SystemExit(f"no GPU visible to JAX (backend={jax.default_backend()}); "
                         'install the CUDA plugin: pip install "jax[cuda12]==<your jax version>"')
    run_simulation(EJ=EJ, EC=EC, ng=NG, ncut=NCUT, dim=DIM, f_d_GHz=F_D_GHZ, eta=ETA,
                   drive=DRIVE, state_indices=STATE_INDICES, fit_cutoff=FIT_CUTOFF,
                   overlap_cutoff=OVERLAP_CUTOFF, fit_range_fraction=FIT_RANGE_FRACTION,
                   atol=ATOL, rtol=RTOL, amp_chunk=AMP_CHUNK,
                   save_modes=SAVE_MODES, device="gpu", out_path=OUT)
