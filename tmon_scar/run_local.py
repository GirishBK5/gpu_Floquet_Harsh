"""Transmon Floquet scar-plot simulation on THIS computer (CPU). Keep the grid small.

    python run_local.py

Edit the parameters below. Output: floquet_gpu-tmon/output_data/tmon_scar/<RUN_NAME>.h5
"""

##%
from pathlib import Path

import numpy as np

from tmon_floquet import run_simulation

# ---------------- parameters ----------------
RUN_NAME = "local_test"

EJ, EC, NG = 20.0, 0.2, 0.0          # GHz
NCUT, DIM = 30, 20                   # charge cutoff; number of transmon levels kept

F_D_GHZ = np.linspace(7.5, 10.0, 81)  # drive frequencies (GHz)
ETA = np.linspace(0.0, 1.0, 81)       # eta = omega_d eps n_zpf / (omega_d^2 - omega_p^2)

DRIVE = "sin"                        # "sin" or "cos"
STATE_INDICES = (0, 1)               # states for the Xiao displaced-state fit
FIT_CUTOFF, OVERLAP_CUTOFF = 6, 0.8  # Xiao fit: polynomial order, mask threshold
FIT_RANGE_FRACTION = 0.5             # Xiao fit: refit every this fraction of the eta range
ATOL = RTOL = 1e-8
# --------------------------------------------

OUT = Path(__file__).resolve().parents[1] / "output_data" / "tmon_scar" / f"{RUN_NAME}.h5"

if __name__ == "__main__":
    run_simulation(EJ=EJ, EC=EC, ng=NG, ncut=NCUT, dim=DIM, f_d_GHz=F_D_GHZ, eta=ETA,
                   drive=DRIVE, state_indices=STATE_INDICES, fit_cutoff=FIT_CUTOFF,
                   overlap_cutoff=OVERLAP_CUTOFF, fit_range_fraction=FIT_RANGE_FRACTION,
                   atol=ATOL, rtol=RTOL,
                   device="cpu", out_path=OUT)
