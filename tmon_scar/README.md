# Transmon Floquet scar plots (GPU `floquet` package)

| file | what |
|---|---|
| `run_local.py` | parameters + run on this computer's CPU (small grids, ~20 s for 81×81) |
| `run_bouchet.py` + `run_bouchet.sh` | parameters + run on a Bouchet GPU: `mkdir -p logs && sbatch run_bouchet.sh` |
| `tmon_floquet.py` | the simulation (shared by both) |
| `plot_tmon_scar.ipynb` | branch plot with drive-frequency slider + scar plots (set `RUN_NAME`) |
| `jax_compat.py` | lets the package run on jax 0.6.2 (`gbk_conda_env`) |

Output: `floquet_gpu-tmon/output_data/tmon_scar/<RUN_NAME>.h5`

## Physics
Transmon EJ, EC, ng (GHz), diagonalized in the charge basis (`NCUT`), lowest `DIM` levels kept:

    H(t) = diag(E) + eps * n * sin(omega_d t)
    eta  = omega_d * eps * n_zpf / (omega_d^2 - omega_p^2),   omega_p = sqrt(8 EJ EC),  n_zpf = (EJ/32EC)^(1/4)

So for each drive frequency, eps = |eta (omega_d² − omega_p²)/omega_d| / n_zpf.

## Saved data (`[freq, eta, ...]`)
* `avg_n`, `quasienergies` (rad/ns): Blais branch analysis for every branch.
* `p_step`: 1 − |⟨branch_b(η_{k−1})|branch_b(η_k)⟩|² for every branch: the probability of leaving
  the branch at each η step. It depends on the η step size.
* `p_xiao`: 1 − |⟨displaced state|Floquet mode⟩|² for `STATE_INDICES` (Xiao fit; the package's
  `FloquetAnalysis`). The fit needs `FIT_RANGE_FRACTION=0.5`, `FIT_CUTOFF=6` for η up to ~1;
  with 1.0 / 4 it breaks down at large η.
* `epsilon`, `f_d_GHz`, `eta`, `system/*` (E, n_op, f_q, alpha, omega_p, n_zpf, ...),
  `branch_modes` (only if `SAVE_MODES`).

## Notes
* The whole grid is solved in one go (all frequencies × `AMP_CHUNK` η values at once). The GPU
  needs ~4 × n_freq × n_eta × dim² × 16 B (≈ 12 GB for 1001 × 201 × 30). Lower the grid if it
  runs out of memory.
* If the ODE solver runs out of `max_steps` it retries with twice as many.
* Bouchet: the job uses `gbk_conda_env`, which needs the CUDA plugin of its jax version
  (`pip install "jax[cuda12]==0.6.2"`, see `../fluxonium_dim_sweep/check_env.py`).
* Checked locally: quasienergies and ⟨N⟩ agree with qutip `FloquetBasis` (rtol 1e-11) to 1e-7 rad/ns and 5e-6.
