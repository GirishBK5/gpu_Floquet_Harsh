"""Floquet branch analysis of a driven fluxonium vs. Hilbert-space truncation size.

For every truncation size `dim` (number of fluxonium eigenstates kept), solve the Floquet
problem of

    H(t) = diag(E_0..E_{dim-1}) + eps * n_dim * sin(omega_d t)

for all drive amplitudes eps(eta) and drive frequencies omega_d, then perform the
Blais branch analysis (avg_n of each branch vs eta). This is the GPU version of
simple_floquet/code/rf_squid_trial.ipynb ("Compare diff dim"), built on the `floquet`
package in the parent directory (floquet_gpu-tmon):

  * interaction-picture propagator over one period with dynamiqs (Tsit5, JIT, vmapped
    over a batch of drive frequencies and chunks of drive amplitudes, see
    compute_floquet_grid)
  * Floquet modes from a Cayley transform + Hermitian eigh of U(T), with the automatic
    retry of points where the GPU eigh silently returns NaN
  * branch analysis: overlaps between consecutive amplitudes computed on the device for
    all amplitudes at once (_branch_steps); one-to-one assignment fixed up on the host.

The drive frequencies are processed in batches of `freq_chunk` (all batches have the same
shape, so each dim is compiled once); every batch is solved, branch-analysed and written
before the next one starts, so any number of frequencies fits in GPU and host memory.

Each dim is written to its own self-describing HDF5 file <out_dir>/dim_XXXX.h5. It is
written to a temporary file that is renamed when complete, so a job that dies keeps the
dims it finished, and re-running the same command skips completed dims. Several SLURM
array tasks can share one flux value:
  * --task_id/--num_tasks split the dims with a greedy, cost (~dim^3) balanced assignment;
  * --freq_task_id/--freq_tasks split the drive frequencies (interleaved: part k gets
    frequencies k, k + freq_tasks, ...). With freq_tasks > 1 each part writes
    dim_XXXX_fpartKKKofNNN.h5, holding its frequencies and their global indices
    (drive/freq_index); analysis_utils.Sweep merges the parts.
One out_dir = one flux value; the SLURM script runs one sub-sweep per flux value.

Run `python fluxonium_dim_sweep.py --help` for all options. See README.md.
"""
from __future__ import annotations

import os

# Must be set before jax is imported. JAX would otherwise reserve 75% of GPU memory up
# front (which also costs several GB of host RAM).
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import datetime
import json
import math
import platform
import socket
import sys
import time
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# the floquet package lives in the repo root (parent of this directory), not installed
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import jax_compat  # noqa: E402

JAX_COMPAT_MODE = jax_compat.install()  # before `import floquet` (older JAX, e.g. 0.6.2)

import dynamiqs as dq  # noqa: E402
import equinox as eqx  # noqa: E402
import h5py  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

# Double precision everywhere. floquet.Options() also does this (dq.set_precision), but
# the model arrays are created before the first Options, so make it explicit.
jax.config.update("jax_enable_x64", True)

import floquet as ft  # noqa: E402
from floquet.compute_floquet import compute_floquet_grid  # noqa: E402
from floquet.floquet import FloquetAnalysis, _branch_steps  # noqa: E402
from floquet.model import Model  # noqa: E402

from analysis_utils import all_eta_max  # noqa: E402
from fluxonium_system import (  # noqa: E402
    OMEGA_D_REFERENCES, TWO_PI, FluxoniumSystem, convergence_check, drive_grid,
)

SCRIPT_VERSION = "2.1"


# ========================================================================================
# Command line
# ========================================================================================
def parse_dims(spec: str) -> list[int]:
    """'5:150:5,160:300:10,600' -> [5, 10, ..., 150, 160, ..., 300, 600]. Ranges are
    inclusive start:stop:step."""
    dims = set()
    for part in spec.replace(" ", "").split(","):
        if not part:
            continue
        if ":" in part:
            a, b, s = (int(x) for x in part.split(":"))
            if s <= 0 or b < a:
                raise argparse.ArgumentTypeError(f"bad range '{part}' (need start<=stop, step>0)")
            dims.update(range(a, b + 1, s))
        else:
            dims.add(int(part))
    dims = sorted(dims)
    if not dims or dims[0] < 2:
        raise argparse.ArgumentTypeError("need dims >= 2")
    return dims


def parse_float_spec(spec: str) -> list[float]:
    """'0.30:0.40:0.02,0.35' -> [0.30, 0.32, 0.34, 0.35, 0.36, 0.38, 0.40].

    Comma list of numbers and inclusive start:stop:step ranges; sorted, duplicates
    removed. Values are rounded to 10 significant digits, exactly as the expansion of
    FLUX_VALUES in fluxonium_dim_sweep.sh, so 0:0.5:0.1 gives 0.3 and not
    0.30000000000000004.
    """
    vals = []
    for part in spec.replace(" ", "").split(","):
        if not part:
            continue
        if ":" in part:
            a, b, s = (float(x) for x in part.split(":"))
            if s <= 0 or b < a:
                raise argparse.ArgumentTypeError(f"bad range '{part}' (need start<=stop, step>0)")
            n = int(math.floor((b - a) / s + 1e-9))
            vals += [a + i * s for i in range(n + 1)]
        else:
            vals.append(float(part))
    vals = sorted({float(f"{v:.10g}") for v in vals})
    if not vals:
        raise argparse.ArgumentTypeError("empty list")
    return vals


def int_list(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x != ""]


def str2bool(s: str) -> bool:
    if s.lower() in ("1", "true", "yes", "y", "on"):
        return True
    if s.lower() in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected true/false, got '{s}'")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fluxonium Floquet branch analysis vs Hilbert-space truncation (GPU)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    g = p.add_argument_group("fluxonium (energies in GHz, WITHOUT the 2*pi)")
    g.add_argument("--EJ", type=float, default=6.0)
    g.add_argument("--EC", type=float, default=0.2)
    g.add_argument("--EL", type=float, default=8.0)
    g.add_argument("--flux", type=float, default=0.0,
                   help="external flux / Phi_0 (one value per run directory; the SLURM "
                        "script runs one sub-sweep per value of FLUX_VALUES)")
    g.add_argument("--cutoff", type=int, default=1000,
                   help="harmonic-oscillator basis size of the full diagonalization "
                        "(must exceed the largest dim)")
    g.add_argument("--cutoff_check", type=int, default=0,
                   help="larger cutoff used only to check convergence "
                        "(0 -> cutoff + max(200, cutoff // 4); -1 -> skip the check)")
    g.add_argument("--tidy_tol", type=float, default=1e-8,
                   help="zero |H0|,|n| entries below this, as misc_func.tidy (0 disables)")

    g = p.add_argument_group("truncation sweep")
    g.add_argument("--dims", type=parse_dims, default=parse_dims("5:150:5,160:300:10,325:600:25"),
                   help="truncation sizes: comma list of ints and inclusive a:b:step ranges")
    g.add_argument("--task_id", type=int, default=0, help="this task's index (SLURM array)")
    g.add_argument("--num_tasks", type=int, default=1, help="number of tasks sharing the dims")

    g = p.add_argument_group("drive")
    g.add_argument("--omega_d_values", type=parse_float_spec, default=parse_float_spec("0.35"),
                   help="drive frequencies, in units of --omega_d_reference: comma list and "
                        "inclusive a:b:step ranges, e.g. '0.2:0.5:0.01,0.35'")
    g.add_argument("--omega_d_reference", choices=OMEGA_D_REFERENCES, default="omega_q",
                   help="omega_q = E1-E0 of the full model; omega_p = sqrt(8 EC V''(phi_min)); "
                        "GHz = the values are drive frequencies f_d in GHz (omega_d = 2 pi f_d)")
    g.add_argument("--drive", choices=["sin", "cos"], default="sin",
                   help="time dependence of the drive (rf_squid_trial / qutip code used sin)")
    g.add_argument("--eta_start", type=float, default=0.0)
    g.add_argument("--eta_end", type=float, default=4.0)
    g.add_argument("--eta_num", type=int, default=201)
    g.add_argument("--freq_task_id", type=int, default=0,
                   help="this task's part of the drive frequencies (SLURM array)")
    g.add_argument("--freq_tasks", type=int, default=1,
                   help="number of parts the drive frequencies are split into; part k gets "
                        "frequencies k, k + freq_tasks, ... (interleaved: balanced cost)")

    g = p.add_argument_group("solver")
    g.add_argument("--atol", type=float, default=1e-8)
    g.add_argument("--rtol", type=float, default=1e-8)
    g.add_argument("--max_steps", type=int, default=30_000,
                   help="minimum Tsit5 max_steps; raised automatically from the step probe")
    g.add_argument("--probe_factor", type=float, default=2.0,
                   help="max_steps >= probe_factor * (steps needed at the largest amplitude)")
    g.add_argument("--max_retries", type=int, default=3,
                   help="retries of a failed grid solve, doubling max_steps each time")
    g.add_argument("--amp_chunk", type=int, default=0,
                   help="amplitudes solved simultaneously (0 = auto from --batch_target)")
    g.add_argument("--freq_chunk", type=int, default=0,
                   help="drive frequencies solved simultaneously (0 = auto from --batch_target)")
    g.add_argument("--batch_target", type=float, default=32 * 600**2,
                   help="auto chunks: freq_chunk * amp_chunk ~ batch_target / dim^2 "
                        "propagators integrated in parallel (amplitudes first)")
    g.add_argument("--default_eigh", choices=["QR", "JACOBI", "None"], default="None")
    g.add_argument("--retry_eigh", choices=["QR", "JACOBI", "None"], default="JACOBI")

    g = p.add_argument_group("output")
    g.add_argument("--out_dir", type=Path, required=True,
                   help="directory for dim_XXXX.h5 (one directory per device/flux point)")
    g.add_argument("--tracked_branches", type=int_list, default=[0, 1],
                   help="branches whose Floquet modes are saved in results/tracked_modes "
                        "(all branches' avg_n and quasienergies are always saved)")
    g.add_argument("--save_all_modes", type=str2bool, default=True,
                   help="also save ALL branch-ordered Floquet modes (results/all_modes)")
    g.add_argument("--save_all_modes_max_dim", type=int, default=0,
                   help="... but only for dims <= this (0 = no limit)")
    g.add_argument("--modes_dtype", choices=["complex64", "complex128"], default="complex64",
                   help="dtype of results/all_modes (tracked_modes are always complex128)")
    g.add_argument("--overwrite", action="store_true",
                   help="recompute dims whose output already exists")
    args = p.parse_args(argv)

    for k in ("default_eigh", "retry_eigh"):
        setattr(args, k, None if getattr(args, k) == "None" else getattr(args, k))
    if args.cutoff_check == 0:
        args.cutoff_check = args.cutoff + max(200, args.cutoff // 4)
    if max(args.dims) > args.cutoff:
        p.error(f"largest dim {max(args.dims)} exceeds --cutoff {args.cutoff}")
    if not 0 <= args.task_id < args.num_tasks:
        p.error("need 0 <= task_id < num_tasks")
    if not 0 <= args.freq_task_id < args.freq_tasks:
        p.error("need 0 <= freq_task_id < freq_tasks")
    if args.freq_tasks > len(args.omega_d_values):
        p.error(f"freq_tasks={args.freq_tasks} exceeds the {len(args.omega_d_values)} drive "
                f"frequencies")
    if min(args.tracked_branches) < 0 or max(args.tracked_branches) >= min(args.dims):
        p.error("tracked branches must be < the smallest dim")
    if args.eta_num < 2:
        p.error("need eta_num >= 2")
    return args


def saves_all_modes(args, dim: int) -> bool:
    return args.save_all_modes and (args.save_all_modes_max_dim <= 0
                                    or dim <= args.save_all_modes_max_dim)


def output_name(dim: int, freq_task_id: int, freq_tasks: int) -> str:
    """dim_XXXX.h5, or dim_XXXX_fpartKKKofNNN.h5 when the frequencies are split."""
    if freq_tasks == 1:
        return f"dim_{dim:04d}.h5"
    return f"dim_{dim:04d}_fpart{freq_task_id:03d}of{freq_tasks:03d}.h5"


def freq_part(n_freq: int, freq_task_id: int, freq_tasks: int) -> np.ndarray:
    """Global indices of the drive frequencies of one part (interleaved split)."""
    return np.arange(n_freq)[freq_task_id::freq_tasks]


def select_freqs(grid: dict, idx: np.ndarray) -> dict:
    """The drive grid restricted to the frequencies idx (eta is shared)."""
    out = {k: (v if k == "eta" else v[:, idx] if k == "epsilon" else np.asarray(v)[idx])
           for k, v in grid.items()}
    out["freq_index"] = np.asarray(idx, dtype=np.int64)   # global frequency index
    out["n_freq_total"] = int(len(grid["omega_d"]))
    return out


# ========================================================================================
# Model: the collaborators' Model with a sin (or cos) drive
# ========================================================================================
class FluxoniumModel(Model):
    """floquet.Model with H(t) = H0 + amp * f(omega_d t) * H1, f = sin or cos.

    floquet.Model hard-codes cos; rf_squid_trial / get_floquet_overlaps use sin, which
    changes the Floquet modes at t = 0 (they are the cos-drive modes at t = -T/4).
    H0 is passed diagonal (fluxonium eigenbasis), so no basis change happens.
    """

    drive: str = eqx.field(static=True)

    def __init__(self, H0, H1, omega_d_values, drive_amplitudes, drive: str = "sin"):
        super().__init__(H0, H1, omega_d_values, drive_amplitudes)
        if drive not in ("sin", "cos"):
            raise ValueError("drive must be 'sin' or 'cos'")
        self.drive = drive

    def hamiltonian(self, omega_d: float, amp: float, freq_idx: int = 0) -> dq.TimeQArray:
        """Drive term in the interaction picture w.r.t. H0 (what is integrated)."""
        H0_evals, H1_tilde = self.H0_evals_at(freq_idx), self.H1_tilde_at(freq_idx)
        f = jnp.sin if self.drive == "sin" else jnp.cos

        def H(t):
            # e^{iH0t} H1 e^{-iH0t} = p[:, None] * H1 * conj(p)[None, :], O(N^2)
            p = jnp.exp(1j * H0_evals * t)
            return dq.asqarray(amp * f(omega_d * t) * p[:, None] * H1_tilde * p.conj()[None, :])

        return dq.timecallable(H)


def make_model(E, n_op, grid: dict, idx: np.ndarray, drive: str) -> FluxoniumModel:
    """Model for the drive frequencies grid['omega_d'][idx]."""
    return FluxoniumModel(np.diag(E), n_op, omega_d_values=grid["omega_d"][idx],
                          drive_amplitudes=grid["epsilon"][:, idx], drive=drive)


# ========================================================================================
# Solver pieces
# ========================================================================================
def make_options(args, max_steps: int, amp_chunk: int) -> ft.Options:
    return ft.Options(
        atol=args.atol, rtol=args.rtol, max_steps=int(max_steps), amp_chunk=int(amp_chunk),
        default_eigh=args.default_eigh, retry_eigh=args.retry_eigh, save_floquet_modes=False,
    )


@partial(jax.jit, static_argnames=("options",))
def _probe_steps(model: FluxoniumModel, amps_row: jax.Array, *, options: ft.Options):
    """Integrate one period at amplitude amps_row[w] for every drive frequency w and
    return the adaptive-step statistics (no Floquet diagonalization)."""
    omega_d = jnp.asarray(model.omega_d_values)

    def one(w, i, a):
        T = 2.0 * jnp.pi / w
        r = dq.sepropagator(model.hamiltonian(w, a, i), jnp.array([T]),
                            method=options.dq_method, options=options.dq_options)
        ok = jnp.all(jnp.isfinite(r.final_propagator.to_jax()))
        return r.infos.nsteps, r.infos.naccepted, r.infos.nrejected, ok

    return jax.vmap(one)(omega_d, jnp.arange(omega_d.shape[0]), amps_row)


def probe_steps(model, args, amp_row, max_steps: int) -> dict:
    """Steps needed at amp_row (one amplitude per frequency), doubling max_steps on failure."""
    for attempt in range(args.max_retries + 6):
        opts = make_options(args, max_steps, 1)
        try:
            nsteps, nacc, nrej, ok = (np.asarray(x) for x in
                                      _probe_steps(model, jnp.asarray(amp_row), options=opts))
            if np.all(ok):
                return {"nsteps": nsteps, "naccepted": nacc, "nrejected": nrej,
                        "max_steps": max_steps, "attempts": attempt + 1}
            print(f"  probe: non-finite propagator with max_steps={max_steps}", flush=True)
        except Exception as e:  # max_steps exceeded raises an (XLA) runtime error
            print(f"  probe failed with max_steps={max_steps}: {type(e).__name__}: "
                  f"{str(e).splitlines()[0][:200]}", flush=True)
        max_steps *= 2
    raise RuntimeError("step probe kept failing; check the system / tolerances")


def solve_grid(model, args, max_steps: int, amp_chunk: int):
    """compute_floquet_grid with retries (doubling max_steps) on failure."""
    for attempt in range(args.max_retries + 1):
        opts = make_options(args, max_steps, amp_chunk)
        try:
            modes, energies = compute_floquet_grid(model, options=opts)
            modes.block_until_ready()
            return modes, energies, max_steps, attempt
        except Exception as e:
            if attempt == args.max_retries:
                raise
            print(f"  grid solve failed (max_steps={max_steps}): {type(e).__name__}: "
                  f"{str(e).splitlines()[0][:200]} -> retrying with {2 * max_steps}", flush=True)
            max_steps *= 2


def branch_analysis_with_order(model: Model, f_modes: jax.Array, f_energies: jax.Array):
    """Blais branch analysis, as FloquetAnalysis.branch_analysis, also returning the order.

    The overlaps of consecutive amplitudes, their argmax and the mean excitation number
    are computed on the device for all amplitudes (floquet.floquet._branch_steps). Where
    the argmax is not one-to-one, the assignment is redone on the host with the Hungarian
    algorithm on |overlap|^2 (as max_overlap_idx in misc_func.py). Where the argmax is
    one-to-one it is already the optimal assignment.

    Returns:
        avg_n:  (n_freq, n_amp, dim) mean excitation of branch b (starts at bare state b)
        qe:     (n_freq, n_amp, dim) quasienergy of branch b, in (-omega_d/2, omega_d/2]
        order:  (n_freq, n_amp, dim) index (in the quasienergy-sorted output of
                compute_floquet) of the mode on branch b
        n_clash: (n_freq,) number of amplitude steps that needed the Hungarian fix-up
    """
    n_freq, n_amp = f_modes.shape[:2]
    dim = model.hilbert_dim
    assignment, excitation = (np.array(x) for x in _branch_steps(model, f_modes))

    bare = model.bare_state_array()
    n_clash = np.zeros(n_freq, dtype=np.int64)
    for w, a in zip(*np.nonzero(FloquetAnalysis._clashes(assignment))):
        prev = bare if a == 0 else np.asarray(f_modes[w, a - 1])
        ovl = np.abs(np.einsum("ih,kh->ik", prev.conj(), np.asarray(f_modes[w, a]), optimize=True))
        assignment[w, a] = linear_sum_assignment(-(ovl**2))[1]
        n_clash[w] += 1

    order = np.empty_like(assignment)
    branch = np.broadcast_to(np.arange(dim), (n_freq, dim))
    for a in range(n_amp):
        branch = np.take_along_axis(assignment[:, a], branch, axis=-1)
        order[:, a] = branch

    qe = np.take_along_axis(np.asarray(f_energies), order, axis=-1)
    avg_n = np.take_along_axis(excitation, order, axis=-1)
    return avg_n, qe, order, n_clash


def gather_modes(f_modes: jax.Array, order: np.ndarray) -> jax.Array:
    """f_modes[w, a, order[w, a, k], :] for every k, on the device.
    f_modes: (n_freq, n_amp, dim, dim); order: (n_freq, n_amp, K) -> (n_freq, n_amp, K, dim)."""
    nf, na = order.shape[:2]
    return f_modes[jnp.arange(nf)[:, None, None], jnp.arange(na)[None, :, None], jnp.asarray(order)]


# ========================================================================================
# Batching / book-keeping
# ========================================================================================
def assign_dims(dims: list[int], num_tasks: int) -> list[list[int]]:
    """Greedy longest-processing-time assignment with cost ~ dim^3 (+ a constant compile
    overhead). Deterministic, so every array task computes the same split."""
    loads = [0.0] * num_tasks
    tasks: list[list[int]] = [[] for _ in range(num_tasks)]
    for d in sorted(dims, reverse=True):
        t = int(np.argmin(loads))
        tasks[t].append(d)
        loads[t] += float(d) ** 3 + 2.0e6
    return [sorted(t) for t in tasks]


def plan_chunks(args, dim: int, n_freq: int, n_amp: int) -> tuple[int, int, int]:
    """(amp_chunk, freq_chunk, probe_chunk). About batch_target / dim^2 propagators are
    integrated in parallel: amplitudes first (all of them if they fit), then frequencies."""
    budget = max(1, int(args.batch_target // (dim * dim)))
    amp_chunk = min(args.amp_chunk, n_amp) if args.amp_chunk > 0 else min(n_amp, budget)
    if args.freq_chunk > 0:
        freq_chunk = min(args.freq_chunk, n_freq)
    else:
        freq_chunk = int(np.clip(budget // amp_chunk, 1, n_freq))
    probe_chunk = int(np.clip(budget, 1, n_freq))  # the probe uses one amplitude per frequency
    return amp_chunk, freq_chunk, probe_chunk


def freq_batches(n_freq: int, max_size: int) -> list[tuple[np.ndarray, int]]:
    """Split range(n_freq) into equal-size batches of at most max_size, the last one padded
    by repeating its last index (so all batches have one shape = one compilation).
    Returns [(indices, n_valid)]."""
    n_batches = math.ceil(n_freq / max_size)
    size = math.ceil(n_freq / n_batches)
    out = []
    for s in range(0, n_freq, size):
        idx = np.arange(s, min(s + size, n_freq))
        n_valid = len(idx)
        out.append((np.concatenate([idx, np.full(size - n_valid, idx[-1])]), n_valid))
    return out


def versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform(),
           "hostname": socket.gethostname(), "script_version": SCRIPT_VERSION,
           "jax_compat": JAX_COMPAT_MODE}
    for pkg in ("jax", "jaxlib", "dynamiqs", "equinox", "diffrax", "numpy", "scipy",
                "scqubits", "h5py", "qutip"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = "n/a"
    out["jax_backend"] = jax.default_backend()
    out["jax_devices"] = ", ".join(str(d) for d in jax.devices())
    try:
        out["device_kind"] = jax.devices()[0].device_kind
    except Exception:
        out["device_kind"] = "n/a"
    for k in ("SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID",
              "SLURM_JOB_PARTITION", "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK",
              "CUDA_VISIBLE_DEVICES", "CONDA_DEFAULT_ENV",
              "FLX_DATA_DIR", "FLX_CODE_GIT"):   # set by fluxonium_dim_sweep.sh
        out[k] = os.environ.get(k, "")
    return out


def memory_report() -> str:
    parts = []
    try:  # Linux only
        rss = int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        parts.append(f"host RSS {rss:.1f} GB (peak {peak:.1f} GB)")
    except Exception:
        pass
    try:
        stats = jax.devices()[0].memory_stats()
        if stats:
            parts.append(f"device {stats['bytes_in_use'] / 1e9:.2f} GB "
                         f"(peak {stats.get('peak_bytes_in_use', 0) / 1e9:.2f} GB)")
    except Exception:
        pass
    return " | ".join(parts) if parts else "n/a"


def fmt_bytes(n: float) -> str:
    for unit in ("B", "kB", "MB", "GB", "TB"):
        if n < 1000 or unit == "TB":
            return f"{n:.1f} {unit}"
        n /= 1000


def all_modes_bytes(args, dims, n_freq: int) -> float:
    item = 8 if args.modes_dtype == "complex64" else 16
    return float(sum(d * d for d in dims if saves_all_modes(args, d))) * args.eta_num * n_freq * item


# keys of the config that must agree for an existing file to be reused
_PHYSICS_KEYS = ("EJ", "EC", "EL", "flux", "cutoff", "tidy_tol", "omega_d_values",
                 "omega_d_reference", "drive", "eta_start", "eta_end", "eta_num", "atol", "rtol")


def existing_output_ok(path: Path, config: dict, need_all_modes: bool) -> bool:
    """True if `path` is a complete output with the same physics/solver config (and with
    results/all_modes if they are requested now)."""
    if not path.exists():
        return False
    try:
        with h5py.File(path, "r") as f:
            if not f.attrs.get("complete", False):
                return False
            old = json.loads(f.attrs["config_json"])
            has_all_modes = "results/all_modes" in f
    except OSError:
        return False
    diff = [k for k in _PHYSICS_KEYS if old.get(k) != config.get(k)]
    if diff:
        raise RuntimeError(
            f"{path} exists but was computed with different {diff}. Use another --out_dir "
            f"(a new submission of fluxonium_dim_sweep.sh) or --overwrite.")
    if need_all_modes and not has_all_modes:
        print(f"{path.name} exists without all_modes, which are now requested -> recompute",
              flush=True)
        return False
    return True


def write_items(group: h5py.Group, items: dict) -> None:
    """Write a (nested) dict of arrays / scalars / strings into an HDF5 group."""
    for name, val in items.items():
        if isinstance(val, dict):
            write_items(group.require_group(name), val)
        else:
            group.create_dataset(name, data=val)


# ========================================================================================
# One truncation size
# ========================================================================================
def run_dim(dim: int, system: FluxoniumSystem, derived: dict, grid: dict, conv: dict | None,
            args, config: dict, meta: dict) -> dict:
    t0 = time.time()
    n_freq, n_amp = len(grid["omega_d"]), len(grid["eta"])
    E, n_op = system.truncated_operators(dim, args.tidy_tol)
    amp_chunk, freq_chunk, probe_chunk = plan_chunks(args, dim, n_freq, n_amp)
    save_all = saves_all_modes(args, dim)
    tracked = np.asarray(args.tracked_branches)

    # ---- ODE step probe at the largest |amplitude| of every drive frequency ----
    t1 = time.time()
    amp_max_idx = np.argmax(np.abs(grid["epsilon"]), axis=0)               # (n_freq,)
    amp_max = grid["epsilon"][amp_max_idx, np.arange(n_freq)]
    probe = {k: np.zeros(n_freq, dtype=np.int64) for k in ("nsteps", "naccepted", "nrejected")}
    probe_max_steps = args.max_steps
    for idx, nv in freq_batches(n_freq, probe_chunk):
        pr = probe_steps(make_model(E, n_op, grid, idx, args.drive), args, amp_max[idx],
                         probe_max_steps)
        probe_max_steps = pr["max_steps"]
        for k in probe:
            probe[k][idx[:nv]] = pr[k][:nv]
    max_steps = int(max(args.max_steps, np.ceil(args.probe_factor * probe["nsteps"].max())))
    t_probe = time.time() - t1
    batches = freq_batches(n_freq, freq_chunk)
    print(f"[dim {dim}] probe: max {probe['nsteps'].max()} steps/period at the largest amplitude "
          f"({t_probe:.1f} s incl. compile) -> max_steps={max_steps}; amp_chunk={amp_chunk}, "
          f"{len(batches)} frequency batch(es) of {len(batches[0][0])}", flush=True)

    # ---- results kept in memory (small); all_modes are streamed to the file ----
    avg_n = np.full((n_freq, n_amp, dim), np.nan)
    qe = np.full((n_freq, n_amp, dim), np.nan)
    order = np.zeros((n_freq, n_amp, dim), dtype=np.int32)
    tracked_modes = np.zeros((n_freq, n_amp, len(tracked), dim), dtype=np.complex128)
    n_clash = np.zeros(n_freq, dtype=np.int64)
    max_steps_per_freq = np.zeros(n_freq, dtype=np.int64)
    retries_per_freq = np.zeros(n_freq, dtype=np.int64)
    batch_rows = []  # (first freq idx, n_freq in batch, max_steps, retries, solve s, branch s)

    out_path = args.out_dir / output_name(dim, args.freq_task_id, args.freq_tasks)
    tmp_path = args.out_dir / f".{out_path.name}.partial"
    with h5py.File(tmp_path, "w") as f:
        f.attrs["config_json"] = json.dumps(config)
        f.attrs["meta_json"] = json.dumps(meta)
        f.attrs["created"] = datetime.datetime.now().isoformat(timespec="seconds")
        f.attrs["dim"] = dim
        f.attrs["freq_task_id"] = args.freq_task_id
        f.attrs["freq_tasks"] = args.freq_tasks
        f.attrs["complete"] = False
        write_items(f, {
            "system": {**system.params(), **derived,
                       "evals_full": system.evals,          # all cutoff eigenvalues
                       "units": "angular frequency, 2*pi*GHz; time in ns"},
            "drive": {**grid, "omega_d_reference": args.omega_d_reference, "drive": args.drive,
                      "hamiltonian": f"H0 + epsilon * n * {args.drive}(omega_d t)"},
            "truncation": {"dim": dim, "H0_evals": E, "charge_op": n_op},
        })
        if conv is not None:
            write_items(f, {"convergence": conv})
        res = f.create_group("results")
        ds_all = None
        if save_all:
            # chunks: reading one branch over all eta, or all branches at one eta, are both cheap
            ds_all = res.create_dataset(
                "all_modes", shape=(n_freq, n_amp, dim, dim), dtype=args.modes_dtype,
                chunks=(1, min(16, n_amp), min(16, dim), dim))
            ds_all.attrs["layout"] = "[freq, amp, branch, bare level j] = <j|branch>"

        # ---- Floquet solve + branch analysis, one frequency batch at a time ----
        t_solve = t_branch = 0.0
        for bi, (idx, nv) in enumerate(batches):
            model = make_model(E, n_op, grid, idx, args.drive)
            ts = time.time()
            f_modes, f_energies, used, n_retry = solve_grid(model, args, max_steps, amp_chunk)
            max_steps = used  # keep a raised limit for the next batches
            dt_solve = time.time() - ts
            tb = time.time()
            an_b, qe_b, order_b, clash_b = branch_analysis_with_order(model, f_modes, f_energies)
            sl = idx[:nv]
            avg_n[sl], qe[sl], order[sl], n_clash[sl] = an_b[:nv], qe_b[:nv], order_b[:nv], clash_b[:nv]
            tracked_modes[sl] = np.asarray(gather_modes(f_modes, order_b[:, :, tracked]))[:nv]
            if ds_all is not None:
                block = gather_modes(f_modes, order_b).astype(args.modes_dtype)
                ds_all[sl[0]:sl[-1] + 1] = np.asarray(block)[:nv]
                del block
            del f_modes, f_energies
            max_steps_per_freq[sl], retries_per_freq[sl] = used, n_retry
            dt_branch = time.time() - tb
            t_solve += dt_solve
            t_branch += dt_branch
            batch_rows.append((int(sl[0]), nv, used, n_retry, dt_solve, dt_branch))
            if len(batches) > 1:
                done = sum(r[1] for r in batch_rows)
                eta_left = (time.time() - t0) / done * (n_freq - done)
                print(f"  [dim {dim}] batch {bi + 1}/{len(batches)}: f_d/GHz "
                      f"{grid['f_d_GHz'][sl[0]]:.4f}..{grid['f_d_GHz'][sl[-1]]:.4f}, solve "
                      f"{dt_solve:.1f} s, branch {dt_branch:.1f} s; ~{eta_left / 60:.1f} min left "
                      f"for this dim", flush=True)
        finite = bool(np.all(np.isfinite(avg_n)) and np.all(np.isfinite(qe)))
        mem = memory_report()

        # ---- eta_max heuristics, per drive frequency ----
        per_freq = [all_eta_max(avg_n[w], grid["eta"], args.tracked_branches) for w in range(n_freq)]
        eta_max = {k: np.stack([pf[k] for pf in per_freq]) for k in per_freq[0]}

        # ---- write the rest ----
        t4 = time.time()
        write_items(res, {
            "avg_n": avg_n,                                  # (n_freq, n_amp, dim)
            "quasienergies": qe,                             # (n_freq, n_amp, dim)
            "branch_order": order,                           # (n_freq, n_amp, dim)
            "tracked_branches": tracked.astype(np.int32),
            "tracked_modes": tracked_modes,                  # (n_freq, n_amp, n_tracked, dim)
            "eta_max": eta_max,                              # {heuristic: (n_freq, n_tracked)}
        })
        batch_rows = np.array(batch_rows, dtype=float)
        write_items(f, {"solver": {
            "max_steps_used": int(max_steps_per_freq.max()),
            "max_steps_per_freq": max_steps_per_freq,
            "grid_retries": int(retries_per_freq.max()),
            "grid_retries_per_freq": retries_per_freq,
            "amp_chunk": amp_chunk, "freq_chunk": len(batches[0][0]), "n_freq_batches": len(batches),
            "batches": batch_rows,
            "batches_columns": "first_freq_idx, n_freq, max_steps, retries, solve_s, branch_s",
            "probe_nsteps": probe["nsteps"], "probe_naccepted": probe["naccepted"],
            "probe_nrejected": probe["nrejected"], "probe_epsilon": amp_max,
            "probe_eta": grid["eta"][amp_max_idx],
            "n_clash_resolved": int(n_clash.sum()), "n_clash_per_freq": n_clash,
            "all_finite": finite,
            "atol": args.atol, "rtol": args.rtol, "method": "Tsit5 (dynamiqs), interaction picture",
            "default_eigh": str(args.default_eigh), "retry_eigh": str(args.retry_eigh),
            "jax_compat": JAX_COMPAT_MODE,
            "timings": {"probe_s": t_probe, "solve_s": t_solve, "branch_s": t_branch},
        }})
        f["solver/timings"].create_dataset("write_s", data=time.time() - t4)
        f["solver/timings"].create_dataset("total_s", data=time.time() - t0)
        f.attrs["complete"] = True
    os.replace(tmp_path, out_path)

    total = time.time() - t0
    b0 = args.tracked_branches[0]
    print(f"[dim {dim}] done in {total:.1f} s (probe {t_probe:.1f}, solve {t_solve:.1f}, branch "
          f"{t_branch:.1f}); max_steps used {int(max_steps_per_freq.max())}, clash fix-ups "
          f"{int(n_clash.sum())}, finite={finite}, all_modes={'saved' if save_all else 'no'} | {mem}\n"
          f"          eta_max branch {b0} @ f_d={grid['f_d_GHz'][0]:.4f} GHz: collision "
          f"{eta_max['collision_k1_thr0.6'][0, 0]:.3f}, rise>1 {eta_max['rise_delta1'][0, 0]:.3f}, "
          f"kmeans {eta_max['kmeans_gap2'][0, 0]:.3f} -> {out_path}", flush=True)
    return {"dim": dim, "total_s": total}


# ========================================================================================
def main(argv=None) -> None:
    args = parse_args(argv)
    t_start = time.time()
    meta = versions()
    print("=" * 88)
    print(f"fluxonium_dim_sweep.py v{SCRIPT_VERSION}  dim task {args.task_id}/{args.num_tasks}, "
          f"frequency part {args.freq_task_id}/{args.freq_tasks}  "
          f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}  ({Path(__file__).resolve()})")
    print(f"JAX {meta['jax']} (jaxlib {meta['jaxlib']}, eigh: {JAX_COMPAT_MODE}), dynamiqs "
          f"{meta['dynamiqs']}, backend={meta['jax_backend']} devices={meta['jax_devices']}")
    print("=" * 88, flush=True)
    if meta["jax_backend"] == "cpu":
        print("WARNING: JAX is running on the CPU (no GPU visible).", flush=True)
    if not jax.config.jax_enable_x64:
        raise RuntimeError("float64 is not enabled in JAX (dynamiqs should enable it)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}

    # ---------------- system (diagonalized once) ----------------
    EJ, EC, EL = TWO_PI * args.EJ, TWO_PI * args.EC, TWO_PI * args.EL
    t0 = time.time()
    system = FluxoniumSystem(EJ, EC, EL, args.flux, args.cutoff)
    derived = system.derived()
    grid_all = drive_grid(derived, args.omega_d_values, args.omega_d_reference,
                          args.eta_start, args.eta_end, args.eta_num)
    n_freq_total = len(grid_all["omega_d"])
    # this task's part of the drive frequencies (all of them if freq_tasks == 1)
    my_freqs = freq_part(n_freq_total, args.freq_task_id, args.freq_tasks)
    grid = select_freqs(grid_all, my_freqs)
    n_freq = len(my_freqs)
    fd = grid["f_d_GHz"]
    fd_txt = (str(np.round(fd, 6).tolist()) if n_freq <= 8
              else f"{n_freq} values {fd[0]:.6f}..{fd[-1]:.6f}")
    if args.freq_tasks > 1:
        fd_txt += (f"  [frequency part {args.freq_task_id} of {args.freq_tasks}: global "
                   f"indices {my_freqs.tolist() if n_freq <= 12 else my_freqs[:12].tolist() + ['...']}"
                   f" of {n_freq_total}]")
    print(f"fluxonium EJ={args.EJ} EC={args.EC} EL={args.EL} GHz, flux={args.flux}, "
          f"cutoff={args.cutoff}: diagonalized in {time.time() - t0:.1f} s\n"
          f"  omega_q/2pi={derived['omega_q'] / TWO_PI:.6f} GHz, alpha/2pi="
          f"{derived['alpha'] / TWO_PI * 1e3:.3f} MHz, omega_p/2pi={derived['omega_p'] / TWO_PI:.6f}"
          f" GHz, n_zpf={derived['n_zpf']:.4f}, gamma={derived['gamma']:.3f}\n"
          f"  f_d = omega_d/2pi [GHz] = {fd_txt}  ({args.omega_d_reference} units: "
          f"{grid['omega_d_values'].tolist() if n_freq <= 8 else '...'})\n"
          f"  eta = {args.eta_start}:{args.eta_end}:{args.eta_num}, eps_max = "
          f"{np.round(np.abs(grid['epsilon']).max(), 3)}", flush=True)

    conv = None
    if args.cutoff_check > 0:
        t0 = time.time()
        conv = convergence_check(system, max(args.dims), args.cutoff_check)
        print(f"  convergence vs cutoff {args.cutoff_check} over the lowest {max(args.dims)} "
              f"levels: max|dE|/2pi = {conv['max_abs_dE'] / TWO_PI:.2e} GHz, "
              f"max|d|n_ij|| = {conv['max_abs_dn']:.2e} ({time.time() - t0:.1f} s)", flush=True)
        if conv["max_abs_dE"] / TWO_PI > 1e-6 or conv["max_abs_dn"] > 1e-6:
            print("  WARNING: truncated operators are NOT converged in the oscillator cutoff; "
                  "increase --cutoff.", flush=True)

    # ---------------- which dims does this task do ----------------
    split = assign_dims(args.dims, args.num_tasks)
    my_dims = split[args.task_id]
    if args.task_id == 0 and args.freq_task_id == 0:
        manifest = {"config": config, "dims": args.dims, "task_split": split,
                    "f_d_GHz": grid_all["f_d_GHz"].tolist(),
                    "freq_split": [freq_part(n_freq_total, k, args.freq_tasks).tolist()
                                   for k in range(args.freq_tasks)],
                    "files": {str(d): [output_name(d, k, args.freq_tasks)
                                       for k in range(args.freq_tasks)] for d in args.dims},
                    "system": {k: (float(v) if np.ndim(v) == 0 else None)
                               for k, v in {**system.params(), **derived}.items()},
                    "meta": meta,
                    "all_modes_bytes_run": all_modes_bytes(args, args.dims, n_freq_total),
                    "created": datetime.datetime.now().isoformat(timespec="seconds")}
        (args.out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=1))
    todo = []
    for d in my_dims:
        path = args.out_dir / output_name(d, args.freq_task_id, args.freq_tasks)
        if not args.overwrite and existing_output_ok(path, config, saves_all_modes(args, d)):
            print(f"[dim {d}] already done, skipping", flush=True)
        else:
            todo.append(d)
    print(f"task {args.task_id}: dims {my_dims}; to compute: {todo}", flush=True)
    if args.save_all_modes:
        print(f"  all_modes ({args.modes_dtype}) for this task: "
              f"{fmt_bytes(all_modes_bytes(args, todo, n_freq))}; whole run (this flux): "
              f"{fmt_bytes(all_modes_bytes(args, args.dims, n_freq_total))}", flush=True)

    # largest first, so the expensive dims are not the ones cut off by the time limit
    summary, failed = [], []
    for d in sorted(todo, reverse=True):
        try:
            summary.append(run_dim(d, system, derived, grid, conv, args, config, meta))
        except Exception:  # keep going with the other dims; report at the end
            import traceback
            print(f"[dim {d}] FAILED:\n{traceback.format_exc()}", flush=True)
            failed.append(d)
        jax.clear_caches()  # every dim recompiles (new shapes); free the old executables

    print(f"\ndim task {args.task_id}, frequency part {args.freq_task_id}: finished {len(summary)} dims in "
          f"{(time.time() - t_start) / 60:.1f} min: "
          + ", ".join(f"{s['dim']}:{s['total_s']:.0f}s" for s in sorted(summary, key=lambda s: s['dim'])),
          flush=True)
    if failed:
        print(f"dim task {args.task_id}, frequency part {args.freq_task_id}: FAILED dims "
              f"{sorted(failed)}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
