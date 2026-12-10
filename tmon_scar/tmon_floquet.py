"""Transmon Floquet simulation on a (drive frequency, eta) grid, with the GPU `floquet` package.

Called by run_local.py (CPU) and run_bouchet.py (GPU). Units: energies in 2pi*GHz, time in ns.

    H(t) = diag(E_0..E_{dim-1}) + eps * n * sin(omega_d t)       (drive="sin", or "cos")
    eps  = |eta * (omega_d^2 - omega_p^2) / omega_d| / n_zpf,     omega_p = sqrt(8 EJ EC)

i.e. eta = omega_d * eps * n_zpf / (omega_d^2 - omega_p^2).

Saved per (freq, eta):
    avg_n, quasienergies   Blais branch analysis, for every branch b (starts at bare state b)
    p_step                 1 - |<branch_b(eta_{k-1}) | branch_b(eta_k)>|^2   (every branch)
    p_xiao                 1 - |<displaced state s | Floquet mode>|^2        (STATE_INDICES)
"""
from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # before importing jax

import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # the `floquet` package lives in floquet_gpu-tmon/
sys.path.insert(0, str(HERE))

import jax_compat  # noqa: E402

jax_compat.install()  # must run before `import floquet` (needed for jax 0.6.2)

import dynamiqs as dq  # noqa: E402
import equinox as eqx  # noqa: E402
import h5py  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

import floquet as ft  # noqa: E402
import floquet.floquet as ffl  # noqa: E402
from floquet.compute_floquet import compute_floquet_grid  # noqa: E402
from floquet.model import Model  # noqa: E402

TWO_PI = 2 * np.pi


# ----------------------------------------------------------------------------------------
# Transmon
# ----------------------------------------------------------------------------------------
def _diag_transmon(EJ, EC, ng, ncut):
    n = np.arange(-ncut, ncut + 1)
    H = np.diag(4 * EC * (n - ng) ** 2) - 0.5 * EJ * (np.eye(len(n), k=1) + np.eye(len(n), k=-1))
    E, V = np.linalg.eigh(H)
    return E, V, n


def transmon(EJ, EC, ng, ncut, dim):
    """Lowest `dim` transmon levels (charge basis, ncut). EJ, EC in GHz.

    Returns E (2pi GHz, E_0 = 0), the charge operator n in the eigenbasis, and derived params.
    """
    E, V, n = _diag_transmon(EJ, EC, ng, ncut)
    E, V = E[:dim], V[:, :dim]
    V = V * np.sign(V[np.argmax(np.abs(V), axis=0), np.arange(dim)])  # fix eigenvector signs
    n_op = V.T @ np.diag(n.astype(float)) @ V

    # convergence of the kept levels in ncut
    E_big = _diag_transmon(EJ, EC, ng, ncut + 10)[0][:dim]
    conv = float(np.max(np.abs(E_big - E)))
    if conv > 1e-8:
        print(f"WARNING: levels not converged in ncut (max change {conv:.1e} GHz); increase NCUT")

    E = TWO_PI * (E - E[0])
    return E, n_op, {
        "EJ": EJ, "EC": EC, "ng": ng, "ncut": ncut, "dim": dim,
        "f_q_GHz": E[1] / TWO_PI, "alpha_GHz": (E[2] - 2 * E[1]) / TWO_PI,
        "omega_p": TWO_PI * np.sqrt(8 * EJ * EC),           # 2pi GHz
        "n_zpf": (EJ / (32 * EC)) ** 0.25,                    # = 1 / (2 phi_zpf)
        "ncut_convergence_GHz": conv,
    }


def eta_to_eps(eta, omega_d, omega_p, n_zpf):
    """eps[a, w] (2pi GHz) for eta[a] and omega_d[w]."""
    return np.abs(np.outer(eta, (omega_d**2 - omega_p**2) / omega_d)) / n_zpf


# ----------------------------------------------------------------------------------------
# Model: the package's Model with a sin (or cos) drive. floquet.Model hard-codes cos.
# ----------------------------------------------------------------------------------------
class TransmonModel(Model):
    drive: str = eqx.field(static=True)

    def __init__(self, H0, H1, omega_d_values, drive_amplitudes, drive="sin"):
        super().__init__(H0, H1, omega_d_values, drive_amplitudes)
        assert drive in ("sin", "cos")
        self.drive = drive

    def hamiltonian(self, omega_d, amp, freq_idx=0):
        """Drive term in the interaction picture w.r.t. the diagonal H0."""
        E, H1 = self.H0_evals_at(freq_idx), self.H1_tilde_at(freq_idx)
        f = jnp.sin if self.drive == "sin" else jnp.cos

        def H(t):
            p = jnp.exp(1j * E * t)
            return dq.asqarray(amp * f(omega_d * t) * p[:, None] * H1 * p.conj()[None, :])

        return dq.timecallable(H)


# ----------------------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------------------
def branch_analysis(model, modes, energies):
    """Blais branch analysis. order[w, a, b] = index of the mode on branch b."""
    nf, na, dim = modes.shape[:3]
    assignment, excitation = (np.array(x) for x in ffl._branch_steps(model, modes))
    # where the argmax is not one-to-one, redo the step with the Hungarian algorithm
    for w, a in zip(*np.nonzero(ffl.FloquetAnalysis._clashes(assignment))):
        prev = np.eye(dim) if a == 0 else np.asarray(modes[w, a - 1])
        ovl = np.abs(prev.conj() @ np.asarray(modes[w, a]).T) ** 2
        assignment[w, a] = linear_sum_assignment(-ovl)[1]

    order = np.empty_like(assignment)
    branch = np.broadcast_to(np.arange(dim), (nf, dim))
    for a in range(na):
        branch = np.take_along_axis(assignment[:, a], branch, axis=-1)
        order[:, a] = branch
    avg_n = np.take_along_axis(excitation, order, axis=-1)
    qe = np.take_along_axis(np.asarray(energies), order, axis=-1)
    return avg_n, qe, order


def branch_modes(modes, order):
    """modes reordered by branch: [w, a, b, :] = Floquet mode on branch b (on device)."""
    nf, na = order.shape[:2]
    return modes[jnp.arange(nf)[:, None, None], jnp.arange(na)[None, :, None], jnp.asarray(order)]


def step_loss(bmodes):
    """1 - |<branch_b(a-1)|branch_b(a)>|^2, with the bare state b before the first eta."""
    nf, na, dim = bmodes.shape[:3]
    eye = jnp.broadcast_to(jnp.eye(dim, dtype=bmodes.dtype), (nf, 1, dim, dim))
    prev = jnp.concatenate([eye, bmodes[:, :-1]], axis=1)
    return np.asarray(1.0 - jnp.abs(jnp.sum(prev.conj() * bmodes, axis=-1)) ** 2)


def solve(model, opts_kw, max_steps, retries=3):
    """compute_floquet_grid; exceeding max_steps kills the grid, so retry with 2x."""
    for attempt in range(retries + 1):
        opts = ft.Options(max_steps=max_steps, **opts_kw)
        try:
            modes, energies = compute_floquet_grid(model, options=opts)
            modes.block_until_ready()
            return modes, energies, opts
        except Exception as e:
            if attempt == retries:
                raise
            print(f"solve failed with max_steps={max_steps} ({type(e).__name__}); retrying "
                  f"with {2 * max_steps}", flush=True)
            max_steps *= 2


# ----------------------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------------------
def run_simulation(*, EJ, EC, f_d_GHz, eta, out_path, ng=0.0, ncut=30, dim=20, drive="sin",
                   state_indices=(0, 1), fit_cutoff=6, overlap_cutoff=0.8,
                   fit_range_fraction=0.5, atol=1e-8, rtol=1e-8, max_steps=50_000,
                   amp_chunk=4, save_modes=False, device=None):
    t0 = time.time()
    params = {k: v for k, v in locals().items() if k not in ("f_d_GHz", "eta", "t0")}
    params["out_path"] = str(out_path)
    f_d_GHz, eta = np.asarray(f_d_GHz, float), np.asarray(eta, float)

    E, n_op, system = transmon(EJ, EC, ng, ncut, dim)
    omega_d = TWO_PI * f_d_GHz
    eps = eta_to_eps(eta, omega_d, system["omega_p"], system["n_zpf"])
    print(f"backend: {jax.default_backend()} {jax.devices()}\n"
          f"transmon EJ={EJ} EC={EC} ng={ng} GHz: f_q={system['f_q_GHz']:.4f} GHz, "
          f"alpha={system['alpha_GHz'] * 1e3:.1f} MHz, f_p={system['omega_p'] / TWO_PI:.4f} GHz\n"
          f"grid: {len(f_d_GHz)} freqs [{f_d_GHz[0]}, {f_d_GHz[-1]}] GHz x {len(eta)} eta "
          f"[{eta[0]}, {eta[-1]}], dim={dim}", flush=True)

    model = TransmonModel(np.diag(E), n_op, omega_d, eps, drive=drive)
    opts_kw = dict(device=device, atol=atol, rtol=rtol, amp_chunk=amp_chunk,
                   fit_cutoff=fit_cutoff, overlap_cutoff=overlap_cutoff,
                   fit_range_fraction=fit_range_fraction)

    # 1. Floquet modes and quasienergies for the whole grid (stay on the device)
    modes, energies, opts = solve(model, opts_kw, max_steps)
    t_solve = time.time()
    print(f"solve: {t_solve - t0:.1f} s", flush=True)

    # 2. Blais branch analysis + branch-step loss
    avg_n, qe, order = branch_analysis(model, modes, energies)
    bmodes = branch_modes(modes, order)
    p_step = step_loss(bmodes)

    # 3. Xiao displaced-state analysis (the package's FloquetAnalysis.run), reusing the solve
    ffl.compute_floquet_grid = lambda *a, **k: (modes, energies)
    try:
        xiao = ffl.FloquetAnalysis(model, state_indices=list(state_indices), options=opts).run()
    finally:
        ffl.compute_floquet_grid = compute_floquet_grid
    p_xiao = 1.0 - np.asarray(xiao["displaced_state_overlaps"]) ** 2
    print(f"analysis: {time.time() - t_solve:.1f} s", flush=True)

    # 4. save
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as f:
        f.attrs["params_json"] = json.dumps(params)
        f.attrs["created"] = datetime.datetime.now().isoformat(timespec="seconds")
        f.attrs["backend"] = jax.default_backend()
        f.attrs["max_steps_used"] = opts.max_steps
        f.attrs["runtime_s"] = time.time() - t0
        s = f.create_group("system")
        for k, v in system.items():
            s[k] = v
        s["E"], s["n_op"] = E, n_op
        f["f_d_GHz"], f["omega_d"], f["eta"], f["epsilon"] = f_d_GHz, omega_d, eta, eps
        f["state_indices"] = np.asarray(state_indices)
        f["avg_n"], f["quasienergies"], f["branch_order"] = avg_n, qe, order
        f["p_step"], f["p_xiao"] = p_step, p_xiao
        if save_modes:
            f.create_dataset("branch_modes", data=np.asarray(bmodes).astype(np.complex64),
                             compression="gzip")
    print(f"saved {out_path} ({(time.time() - t0) / 60:.1f} min total)", flush=True)
    return out_path
