"""Floquet branch analysis of driven fluxonia on a (omega_0, gamma_0, beta, flux) grid,
vs. Hilbert-space truncation.

Same physics and numerics as fluxonium_dim_sweep.py (whose solver code this script
imports), but the circuit is given by

    beta    = EJ / EL
    omega_0 = sqrt(8 EC EL (1 + beta))      plasma frequency at flux 0
    gamma_0 = sqrt(8 EL (1 + beta) / EC)

=>  EC = omega_0 / gamma_0,  EL = omega_0 gamma_0 / (8 (1 + beta)),  EJ = beta EL
(fluxonium_system.circuit_from_gamma_beta), and many such device points are run.

For every device point and truncation size `dim` it solves the Floquet problem of

    H(t) = diag(E_0..E_{dim-1}) + eps * n_dim * sin(omega_d t)

with everything that depends on the operating point evaluated at the point's external
flux: omega_q = E_1 - E_0, the global potential minimum phi_min, omega_p =
sqrt(8 EC V''(phi_min)), n_zpf, and so the drive frequencies (omega_d = value * omega_q
with the default reference) and eps = |eta (omega_d^2 - omega_p^2) / omega_d| / n_zpf.
omega_0 only defines the circuit.

The eta grid is linspace(eta_start, eta_end, eta_num) * scale, with scale = n_zpf of the
point (at its flux) for --eta_units n_zpf (the default: e.g. eta = 0 .. 1.5 n_zpf, a
different grid for every point) or scale = 1 for --eta_units absolute. The files store the
resulting eta values (drive/eta) and config eta_start/eta_end in absolute units, plus
eta_units, eta_scale and eta_start_in_units/eta_end_in_units.

Device points come from a points file (written by s050_fluxonium_gamma_beta_sweep.sh), one per
line: `tag omega0_GHz gamma0 beta flux`; this task does every point_groups-th point,
starting at point_group. Each point is written to <data_dir>/<tag>/dim_XXXX[...].h5, with
the same file format as fluxonium_dim_sweep.py plus the point (omega0, gamma0, beta) in the
config and a <tag>/point_info.json. For a quick manual run use --point instead:

    python m050_fluxonium_gamma_beta_sweep.py --point 5,20,0.75,0 --dims 10,20 --data_dir out

Dims (--task_id/--num_tasks) and drive frequencies (--freq_task_id/--freq_tasks) can be
split over several tasks exactly as in fluxonium_dim_sweep.py. Completed files are skipped,
so re-running a task resumes it.
"""
from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")   # before jax is imported

import argparse
import datetime
import json
import sys
import time
import traceback
from pathlib import Path
from typing import NamedTuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# solver, branch analysis and file writing (also sets up jax_compat, float64, floquet)
import fluxonium_dim_sweep as fds  # noqa: E402
from fluxonium_dim_sweep import (  # noqa: E402
    all_modes_bytes, assign_dims, existing_output_ok, fmt_bytes, freq_part, int_list,
    output_name, parse_dims, parse_float_spec, run_dim, saves_all_modes, select_freqs,
    str2bool, versions,
)
from fluxonium_system import (  # noqa: E402
    OMEGA_D_REFERENCES, TWO_PI, FluxoniumSystem, circuit_from_gamma_beta, convergence_check,
    drive_grid,
)

import jax  # noqa: E402

SCRIPT_VERSION = "1.1"     # 1.1: --eta_units (eta grid in units of n_zpf)
ETA_UNITS = ("n_zpf", "absolute")


class Point(NamedTuple):
    tag: str          # folder name
    omega0: float     # GHz (without 2 pi)
    gamma0: float
    beta: float
    flux: float       # Phi_0


def point_tag(omega0: float, gamma0: float, beta: float, flux: float) -> str:
    """Folder name of a device point (same format as s050_fluxonium_gamma_beta_sweep.sh)."""
    return f"OM{omega0:.10g}_G{gamma0:.10g}_B{beta:.10g}_F{flux:.10g}"


def read_points_file(path: Path) -> list[Point]:
    pts = []
    for ln in Path(path).read_text().splitlines():
        ln = ln.split("#", 1)[0].strip()
        if not ln:
            continue
        tag, w, g, b, f = ln.split()
        pts.append(Point(tag, float(w), float(g), float(b), float(f)))
    if not pts:
        raise ValueError(f"no points in {path}")
    return pts


def parse_point(s: str) -> Point:
    try:
        w, g, b, f = (float(x) for x in s.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"--point needs OMEGA0_GHZ,GAMMA0,BETA,FLUX, got '{s}'")
    return Point(point_tag(w, g, b, f), w, g, b, f)


# ========================================================================================
# Command line
# ========================================================================================
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fluxonium Floquet branch analysis on a (gamma_0, beta) grid, vs truncation (GPU)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    g = p.add_argument_group("device points (omega0 in GHz, WITHOUT the 2*pi)")
    g.add_argument("--points_file", type=Path, default=None,
                   help="lines 'tag omega0_GHz gamma0 beta flux' (written by the .sh)")
    g.add_argument("--point", type=parse_point, action="append", default=[],
                   help="OMEGA0_GHZ,GAMMA0,BETA,FLUX; repeatable (instead of --points_file)")
    g.add_argument("--point_group", type=int, default=0,
                   help="this task does points point_group, point_group + point_groups, ...")
    g.add_argument("--point_groups", type=int, default=1)
    g.add_argument("--data_dir", type=Path, required=True,
                   help="each point goes to <data_dir>/<tag>/")

    g = p.add_argument_group("fluxonium numerics")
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
    g.add_argument("--task_id", type=int, default=0, help="this task's group of dims")
    g.add_argument("--num_tasks", type=int, default=1, help="number of groups the dims are split into")

    g = p.add_argument_group("drive")
    g.add_argument("--omega_d_values", type=parse_float_spec, default=parse_float_spec("0.35"),
                   help="drive frequencies, in units of --omega_d_reference (evaluated at each "
                        "point's flux): comma list and inclusive a:b:step ranges")
    g.add_argument("--omega_d_reference", choices=OMEGA_D_REFERENCES, default="omega_q",
                   help="omega_q = E1-E0; omega_p = sqrt(8 EC V''(phi_min)); "
                        "GHz = the values are drive frequencies f_d in GHz")
    g.add_argument("--drive", choices=["sin", "cos"], default="sin")
    g.add_argument("--eta_units", choices=ETA_UNITS, default="n_zpf",
                   help="n_zpf: eta_start/eta_end are multiples of the point's n_zpf (at its "
                        "flux), so each point gets its own eta grid; absolute: the same eta "
                        "grid for every point")
    g.add_argument("--eta_start", type=float, default=0.0, help="in units of --eta_units")
    g.add_argument("--eta_end", type=float, default=1.5, help="in units of --eta_units")
    g.add_argument("--eta_num", type=int, default=201)
    g.add_argument("--freq_task_id", type=int, default=0,
                   help="this task's part of the drive frequencies")
    g.add_argument("--freq_tasks", type=int, default=1,
                   help="number of parts the drive frequencies are split into (interleaved)")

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
                   help="auto chunks: freq_chunk * amp_chunk ~ batch_target / dim^2")
    g.add_argument("--default_eigh", choices=["QR", "JACOBI", "None"], default="None")
    g.add_argument("--retry_eigh", choices=["QR", "JACOBI", "None"], default="JACOBI")

    g = p.add_argument_group("output")
    g.add_argument("--tracked_branches", type=int_list, default=[0, 1],
                   help="branches whose Floquet modes are saved in results/tracked_modes")
    g.add_argument("--save_all_modes", type=str2bool, default=True,
                   help="also save ALL branch-ordered Floquet modes (results/all_modes)")
    g.add_argument("--save_all_modes_max_dim", type=int, default=0,
                   help="... but only for dims <= this (0 = no limit)")
    g.add_argument("--modes_dtype", choices=["complex64", "complex128"], default="complex64")
    g.add_argument("--overwrite", action="store_true",
                   help="recompute dims whose output already exists")
    args = p.parse_args(argv)

    for k in ("default_eigh", "retry_eigh"):
        setattr(args, k, None if getattr(args, k) == "None" else getattr(args, k))
    if (args.points_file is None) == (not args.point):
        p.error("give either --points_file or --point (not both)")
    args.points = read_points_file(args.points_file) if args.points_file else list(args.point)
    for pt in args.points:
        if pt.omega0 <= 0 or pt.gamma0 <= 0 or pt.beta < 0:
            p.error(f"point {pt.tag}: need omega0 > 0, gamma0 > 0, beta >= 0")
    if not 0 <= args.point_group < args.point_groups:
        p.error("need 0 <= point_group < point_groups")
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
    if not args.eta_end > args.eta_start:
        p.error("need eta_end > eta_start")
    return args


def eta_range(args, derived: dict) -> tuple[float, float, float]:
    """(eta_start, eta_end, scale) in absolute units for one device point.

    With --eta_units n_zpf the range is scaled by the point's n_zpf. The result is rounded
    to 12 significant digits, so that every task (on any node) gets exactly the same numbers:
    existing files are only reused if their config agrees exactly."""
    if args.eta_units == "absolute":
        return args.eta_start, args.eta_end, 1.0
    scale = float(derived["n_zpf"])
    return (float(f"{args.eta_start * scale:.12g}"), float(f"{args.eta_end * scale:.12g}"),
            scale)


# ========================================================================================
# One device point
# ========================================================================================
def run_point(pt: Point, args, meta: dict) -> tuple[list[dict], list[int]]:
    """All of this task's dims (and frequency part) of one device point.
    Returns (summary of computed dims, failed dims)."""
    EJ, EC, EL = circuit_from_gamma_beta(pt.omega0, pt.gamma0, pt.beta)     # GHz
    out_dir = args.data_dir / pt.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    system = FluxoniumSystem(TWO_PI * EJ, TWO_PI * EC, TWO_PI * EL, pt.flux, args.cutoff)
    derived = system.derived()
    # the circuit really is the requested one
    for name, want, got in (("omega_0 [GHz]", pt.omega0, derived["omega_0"] / TWO_PI),
                            ("gamma_0", pt.gamma0, derived["gamma_0"]), ("beta", pt.beta, derived["beta"])):
        if not np.isclose(got, want, rtol=1e-10, atol=1e-12):
            raise RuntimeError(f"{pt.tag}: {name} = {got} != {want}")

    # run_dim reads the output folder, the device and the (absolute) eta range from `args`
    a = argparse.Namespace(**vars(args))
    a.out_dir, a.EJ, a.EC, a.EL, a.flux = out_dir, EJ, EC, EL, pt.flux
    a.eta_start, a.eta_end, eta_scale = eta_range(args, derived)
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()
              if k not in ("points", "point", "points_file", "point_group", "point_groups")}
    config.update({"point_tag": pt.tag, "omega0": pt.omega0, "gamma0": pt.gamma0,
                   "beta": pt.beta, "parametrization": "omega0_gamma0_beta",
                   "EJ_EC_EL_from": "EC = omega0/gamma0, EL = omega0*gamma0/(8(1+beta)), EJ = beta*EL",
                   "eta_scale": eta_scale, "eta_start_in_units": args.eta_start,
                   "eta_end_in_units": args.eta_end})
    grid_all = drive_grid(derived, a.omega_d_values, a.omega_d_reference,
                          a.eta_start, a.eta_end, a.eta_num)
    n_freq_total = len(grid_all["omega_d"])
    my_freqs = freq_part(n_freq_total, a.freq_task_id, a.freq_tasks)
    grid = select_freqs(grid_all, my_freqs)
    n_freq = len(my_freqs)
    fd = grid["f_d_GHz"]
    fd_txt = (str(np.round(fd, 6).tolist()) if n_freq <= 8
              else f"{n_freq} values {fd[0]:.6f}..{fd[-1]:.6f}")
    if a.freq_tasks > 1:
        fd_txt += f"  [frequency part {a.freq_task_id} of {a.freq_tasks}]"
    g = lambda k: derived[k] / TWO_PI
    print(f"\n{'#' * 88}\npoint {pt.tag}: omega_0/2pi={pt.omega0:g} GHz, gamma_0={pt.gamma0:g}, "
          f"beta={pt.beta:g}, flux={pt.flux:g}\n"
          f"  -> EJ={EJ:.6f}, EC={EC:.6f}, EL={EL:.6f} GHz; cutoff={a.cutoff}: diagonalized in "
          f"{time.time() - t0:.1f} s\n"
          f"  at flux {pt.flux:g}: omega_q/2pi={g('omega_q'):.6f} GHz, alpha/2pi="
          f"{g('alpha') * 1e3:.3f} MHz, phi_min={derived['phi_min']:.6g}, omega_p/2pi="
          f"{g('omega_p'):.6f} GHz, n_zpf={derived['n_zpf']:.4f}\n"
          f"  f_d = omega_d/2pi [GHz] = {fd_txt}  ({a.omega_d_reference} units)\n"
          f"  eta = {a.eta_start:.6g}:{a.eta_end:.6g}:{a.eta_num}"
          + (f" (= {args.eta_start:g}:{args.eta_end:g} x n_zpf)" if args.eta_units == "n_zpf" else "")
          + f", eps_max/2pi = "
          f"{np.abs(grid['epsilon']).max() / TWO_PI:.4g} GHz\n{'#' * 88}", flush=True)

    conv = None
    if a.cutoff_check > 0:
        t1 = time.time()
        conv = convergence_check(system, max(a.dims), a.cutoff_check)
        print(f"  convergence vs cutoff {a.cutoff_check} over the lowest {max(a.dims)} levels: "
              f"max|dE|/2pi = {conv['max_abs_dE'] / TWO_PI:.2e} GHz, max|d|n_ij|| = "
              f"{conv['max_abs_dn']:.2e} ({time.time() - t1:.1f} s)", flush=True)
        if conv["max_abs_dE"] / TWO_PI > 1e-6 or conv["max_abs_dn"] > 1e-6:
            print("  WARNING: truncated operators are NOT converged in the oscillator cutoff; "
                  "increase CUTOFF.", flush=True)

    split = assign_dims(a.dims, a.num_tasks)
    my_dims = split[a.task_id]
    if a.task_id == 0 and a.freq_task_id == 0:
        info = {"point": pt._asdict(),
                "circuit_GHz": {"EJ": EJ, "EC": EC, "EL": EL},
                "derived": {k: (float(v) if np.ndim(v) == 0 else None) for k, v in derived.items()},
                "convergence": None if conv is None else {
                    "cutoff": a.cutoff, "cutoff_check": conv["cutoff_check"],
                    "max_abs_dE": conv["max_abs_dE"], "max_abs_dn": conv["max_abs_dn"]},
                "eta": {"units": args.eta_units, "start_in_units": args.eta_start,
                        "end_in_units": args.eta_end, "scale": eta_scale,
                        "start": a.eta_start, "end": a.eta_end, "num": a.eta_num},
                "dims": a.dims, "task_split": split,
                "f_d_GHz": grid_all["f_d_GHz"].tolist(),
                "freq_split": [freq_part(n_freq_total, k, a.freq_tasks).tolist()
                               for k in range(a.freq_tasks)],
                "files": {str(d): [output_name(d, k, a.freq_tasks) for k in range(a.freq_tasks)]
                          for d in a.dims},
                "meta": meta, "created": datetime.datetime.now().isoformat(timespec="seconds")}
        (out_dir / "point_info.json").write_text(json.dumps(info, indent=1))

    todo = []
    for d in my_dims:
        path = out_dir / output_name(d, a.freq_task_id, a.freq_tasks)
        if not a.overwrite and existing_output_ok(path, config, saves_all_modes(a, d)):
            print(f"[dim {d}] already done, skipping", flush=True)
        else:
            todo.append(d)
    print(f"  dims of this task: {my_dims}; to compute: {todo}", flush=True)
    if a.save_all_modes and todo:
        print(f"  all_modes ({a.modes_dtype}) for these dims: "
              f"{fmt_bytes(all_modes_bytes(a, todo, n_freq))}", flush=True)

    summary, failed = [], []
    for d in sorted(todo, reverse=True):      # largest first
        try:
            summary.append(run_dim(d, system, derived, grid, conv, a, config, meta))
        except Exception:
            print(f"[{pt.tag} dim {d}] FAILED:\n{traceback.format_exc()}", flush=True)
            failed.append(d)
        jax.clear_caches()
    return summary, failed


def main(argv=None) -> None:
    args = parse_args(argv)
    t_start = time.time()
    meta = versions()
    meta.update({"script": Path(__file__).name, "script_version": SCRIPT_VERSION,
                 "engine": "fluxonium_dim_sweep.py", "engine_version": fds.SCRIPT_VERSION})
    mine = args.points[args.point_group::args.point_groups]
    print("=" * 88)
    print(f"{Path(__file__).name} v{SCRIPT_VERSION}  point group {args.point_group}/{args.point_groups} "
          f"({len(mine)} of {len(args.points)} points), dim group {args.task_id}/{args.num_tasks}, "
          f"frequency part {args.freq_task_id}/{args.freq_tasks}  "
          f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}  ({Path(__file__).resolve()})")
    print(f"JAX {meta['jax']} (jaxlib {meta['jaxlib']}, eigh: {meta['jax_compat']}), dynamiqs "
          f"{meta['dynamiqs']}, backend={meta['jax_backend']} devices={meta['jax_devices']}")
    print(f"points of this task: {[p.tag for p in mine]}")
    print("=" * 88, flush=True)
    if meta["jax_backend"] == "cpu":
        print("WARNING: JAX is running on the CPU (no GPU visible).", flush=True)
    if not jax.config.jax_enable_x64:
        raise RuntimeError("float64 is not enabled in JAX")
    args.data_dir.mkdir(parents=True, exist_ok=True)

    done, failed = [], {}
    for i, pt in enumerate(mine):
        tp = time.time()
        try:
            summary, bad = run_point(pt, args, meta)
        except Exception:
            print(f"[{pt.tag}] FAILED:\n{traceback.format_exc()}", flush=True)
            failed[pt.tag] = "setup"
            continue
        done.append((pt.tag, len(summary), time.time() - tp))
        if bad:
            failed[pt.tag] = sorted(bad)
        print(f"== point {i + 1}/{len(mine)} {pt.tag}: {len(summary)} dims computed in "
              f"{(time.time() - tp) / 60:.1f} min ({(time.time() - t_start) / 60:.1f} min so far)",
              flush=True)

    print(f"\npoint group {args.point_group}, dim group {args.task_id}, frequency part "
          f"{args.freq_task_id}: finished in {(time.time() - t_start) / 60:.1f} min: "
          + ", ".join(f"{t} ({n} dims, {s / 60:.1f} min)" for t, n, s in done), flush=True)
    if failed:
        print(f"FAILED: {failed}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
