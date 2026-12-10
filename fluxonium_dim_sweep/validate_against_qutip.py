"""Check fluxonium_dim_sweep.py against qutip's FloquetBasis (the method of
simple_floquet/misc_func.get_floquet_overlaps) at a small truncation. Runs on a PC (CPU).

    python validate_against_qutip.py --dim 20 --every 5
    python validate_against_qutip.py --dim 20 --h5 path/to/dim_0020.h5   # check cluster output
    python validate_against_qutip.py --h5 path/to/dim_0020.h5 --freq_idx 3  # another drive frequency

Without --h5 the JAX pipeline is run here, on the CPU, into a temporary directory.
Compares the set of quasienergies (mod omega_d) and the set of avg_n at every `every`-th eta,
for qutip at the old tolerance (rtol 1e-6) and at a tight one (rtol 1e-10).
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_utils import load_dim_file  # noqa: E402
from fluxonium_system import TWO_PI, FluxoniumSystem, drive_grid  # noqa: E402


def qutip_floquet(E, n, omega_d, eps_vals, drive, rtol):
    import qutip as qt
    H0, N = qt.Qobj(np.diag(E)), qt.Qobj(n)
    T = 2 * np.pi / omega_d
    qe, modes = [], []
    for eps in eps_vals:
        fb = qt.FloquetBasis([H0, [eps * N, f"{drive}(w*t)"]], T, args={"w": omega_d},
                             options={"nsteps": 10**7, "rtol": rtol, "atol": rtol * 1e-2})
        qe.append(fb.e_quasi)
        modes.append(np.array([m.full().ravel() for m in fb.mode(0)]))
    return np.array(qe), np.array(modes)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dim", type=int, default=20)
    p.add_argument("--every", type=int, default=5, help="compare every n-th eta point")
    p.add_argument("--h5", default=None, help="existing dim_XXXX.h5 to check (else run JAX here)")
    p.add_argument("--EJ", type=float, default=6.0)
    p.add_argument("--EC", type=float, default=0.2)
    p.add_argument("--EL", type=float, default=8.0)
    p.add_argument("--flux", type=float, default=0.0)
    p.add_argument("--cutoff", type=int, default=400)
    p.add_argument("--freq_idx", type=int, default=0, help="drive frequency index in the file")
    a = p.parse_args()

    if a.h5 is None:
        import fluxonium_dim_sweep as fds
        out = tempfile.mkdtemp(prefix="flx_validate_")
        fds.main([f"--dims={a.dim}", f"--EJ={a.EJ}", f"--EC={a.EC}", f"--EL={a.EL}",
                  f"--flux={a.flux}", f"--cutoff={a.cutoff}", f"--out_dir={out}",
                  "--save_all_modes=false"])
        a.h5 = os.path.join(out, f"dim_{a.dim:04d}.h5")
    d = load_dim_file(a.h5, load_modes=False)
    cfg = d["config"]
    dim = int(d["truncation"]["dim"])
    E, n = d["truncation"]["H0_evals"], d["truncation"]["charge_op"]
    fi = a.freq_idx
    w = float(d["drive"]["omega_d"][fi])
    idx = np.arange(0, len(d["drive"]["eta"]), a.every)
    eps = d["drive"]["epsilon"][idx, fi]

    # also confirm the stored operators are what fluxonium_system builds
    s = FluxoniumSystem(TWO_PI * cfg["EJ"], TWO_PI * cfg["EC"], TWO_PI * cfg["EL"], cfg["flux"], cfg["cutoff"])
    E2, n2 = s.truncated_operators(dim, cfg["tidy_tol"])
    print(f"stored vs rebuilt operators: max|dE|={np.abs(E - E2).max():.1e}, "
          f"max|d|n||={np.abs(np.abs(n) - np.abs(n2)).max():.1e}")

    fold = lambda x: np.sort(((x + w / 2) % w) - w / 2, axis=-1)
    dist = lambda x, y: np.abs(((x - y) + w / 2) % w - w / 2).max()
    qe_jax = fold(d["results"]["quasienergies"][fi][idx])
    an_jax = np.sort(d["results"]["avg_n"][fi][idx], axis=-1)
    print(f"dim {dim}, f_d = {w / TWO_PI:.6f} GHz (freq_idx {fi}), {len(idx)} amplitudes")
    for rtol in (1e-6, 1e-10):
        t = time.time()
        qe, modes = qutip_floquet(E, n, w, eps, cfg["drive"], rtol)
        an = np.sort(np.abs(modes) ** 2 @ np.arange(dim), axis=-1)
        print(f"qutip rtol={rtol:g} ({time.time() - t:.1f} s, {len(idx)} amplitudes): "
              f"max|d quasienergy| = {dist(fold(qe), qe_jax):.2e} rad/ns, "
              f"max|d avg_n| = {np.abs(an - an_jax).max():.2e}")
    print("Expect the rtol=1e-10 differences to be ~1e-6 (quasienergy) / ~1e-4 (avg_n); "
          "rtol=1e-6 is noticeably less accurate.")


if __name__ == "__main__":
    main()
