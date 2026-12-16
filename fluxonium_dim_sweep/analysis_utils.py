"""Post-processing helpers shared by fluxonium_dim_sweep.py and the plotting notebook.

Pure numpy + h5py (no JAX), so they also run on a laptop.

eta_max heuristics are ports of the ones in Floquet-main/code/p011_v2_ultimate_transmon_sweep.ipynb
(cell "Extract and store Max drives parallely"). All of them scan eta upwards and return
the LAST eta at which the condition still holds (stopping at the first failure), exactly
like the `for eta_idx ...: if cond: maxdrive = eta else: break` loops there.
Input avg_n is branch-ordered with shape (n_amp, dim), i.e. avg_n[a, b] is the mean
excitation of the Floquet mode on branch b (connected to bare state b) at eta[a].
"""
from __future__ import annotations

import glob
import json
import os
import re
from typing import NamedTuple

import h5py
import numpy as np


# ----------------------------------------------------------------------------------------
# generic scan helper
# ----------------------------------------------------------------------------------------
def _last_true_before_first_false(ok: np.ndarray, eta: np.ndarray) -> tuple[float, int]:
    """eta at the last index of the leading run of True in `ok`.

    Returns (eta_max, idx). If ok[0] is False, returns (0.0, -1), matching p011, where the
    max drive stays at its initialized value of 0.
    """
    ok = np.asarray(ok, dtype=bool)
    bad = np.flatnonzero(~ok)
    idx = (len(ok) - 1) if bad.size == 0 else (bad[0] - 1)
    return (float(eta[idx]) if idx >= 0 else 0.0), int(idx)


# ----------------------------------------------------------------------------------------
# heuristics (p011 names in brackets)
# ----------------------------------------------------------------------------------------
def eta_max_collision(avg_n, eta, branch=0, threshold=0.6, k=1):
    """[WP for k=1, WP3 for k=3]  Branch collision.

    Holds while the mean distance (in avg_n) from `branch` to its k nearest OTHER
    branches is > threshold, i.e. no other branch has come close to it.
    """
    d = np.abs(avg_n - avg_n[:, [branch]])
    d = np.sort(d, axis=-1)[:, 1:1 + k]        # skip the branch itself (distance 0)
    return _last_true_before_first_false(np.nanmean(d, axis=-1) > threshold, eta)


def eta_max_collision_rank(avg_n, eta, rank=0, threshold=0.7, k=3):
    """[WP3L (thr 0.7, k=3), WP3L1 (thr 1, k=3), WP4L1 (thr 1.2, k=4)]

    Same as eta_max_collision but the reference value is the `rank`-th smallest avg_n
    at each eta, rather than a fixed branch.
    """
    ref = np.sort(avg_n, axis=-1)[:, [rank]]
    d = np.sort(np.abs(avg_n - ref), axis=-1)[:, 1:1 + k]
    return _last_true_before_first_false(np.nanmean(d, axis=-1) > threshold, eta)


def eta_max_rise(avg_n, eta, branch=0, delta=1.0):
    """Holds while avg_n of `branch` has risen by at most `delta` from its eta=0 value."""
    return _last_true_before_first_false(avg_n[:, branch] - avg_n[0, branch] <= delta, eta)


def eta_max_level(avg_n, eta, branch=0, level=1.0):
    """[WB with level = states in well]  Holds while avg_n of `branch` < level."""
    return _last_true_before_first_false(avg_n[:, branch] < level, eta)


def two_means_1d(x: np.ndarray) -> tuple[float, float]:
    """Exact (globally optimal) 1D k-means with k=2. Returns (low_centroid, high_centroid).

    Equivalent to kmeans1d.cluster(x, 2) used in p011 (up to ties), without the dependency.
    """
    x = np.sort(np.asarray(x, dtype=float))
    n = x.size
    if n < 2:
        return float(x[0]), float(x[0])
    c1, c2 = np.cumsum(x), np.cumsum(x**2)
    s = np.arange(1, n)                         # left cluster = x[:s]
    left_sse = c2[s - 1] - c1[s - 1] ** 2 / s
    right_n = n - s
    right_sum, right_sq = c1[-1] - c1[s - 1], c2[-1] - c2[s - 1]
    right_sse = right_sq - right_sum**2 / right_n
    best = int(np.argmin(left_sse + right_sse))
    split = s[best]
    return float(x[:split].mean()), float(x[split:].mean())


def eta_max_kmeans(avg_n, eta, branch=0, gap=2.0):
    """[KM]  Holds while avg_n of `branch` < (low 2-means centroid of all branches) - gap."""
    low = np.array([two_means_1d(row)[0] for row in avg_n])
    return _last_true_before_first_false(avg_n[:, branch] < low - gap, eta)


def eta_max_top_half(avg_n, eta):
    """[top_maxdrive_list_half]  Holds while the TOP branch (dim-1) has avg_n > dim/2.

    A truncation diagnostic: the highest kept level is the first to feel the edge of
    the truncated Hilbert space.
    """
    dim = avg_n.shape[-1]
    return _last_true_before_first_false(avg_n[:, -1] > dim / 2, eta)


def eta_max_top_kmeans(avg_n, eta, gap=2.0):
    """[top_maxdrive_list_KM]  Holds while avg_n of the top branch > low centroid + gap."""
    low = np.array([two_means_1d(row)[0] for row in avg_n])
    return _last_true_before_first_false(avg_n[:, -1] > low + gap, eta)


def all_eta_max(avg_n: np.ndarray, eta: np.ndarray, branches=(0, 1)) -> dict:
    """Evaluate every heuristic. Returns {name: array(len(branches))} plus branch-free ones.

    Each entry is the eta value; a parallel '<name>__idx' entry holds the index.
    """
    out = {}

    def put(name, res_list):
        out[name] = np.array([r[0] for r in res_list])
        out[name + "__idx"] = np.array([r[1] for r in res_list])

    put("collision_k1_thr0.6", [eta_max_collision(avg_n, eta, b, 0.6, 1) for b in branches])
    put("collision_k3_thr0.6", [eta_max_collision(avg_n, eta, b, 0.6, 3) for b in branches])
    put("collision_rank_k3_thr0.7", [eta_max_collision_rank(avg_n, eta, b, 0.7, 3) for b in branches])
    put("collision_rank_k3_thr1.0", [eta_max_collision_rank(avg_n, eta, b, 1.0, 3) for b in branches])
    put("collision_rank_k4_thr1.2", [eta_max_collision_rank(avg_n, eta, b, 1.2, 4) for b in branches])
    put("rise_delta1", [eta_max_rise(avg_n, eta, b, 1.0) for b in branches])
    put("rise_delta2", [eta_max_rise(avg_n, eta, b, 2.0) for b in branches])
    put("kmeans_gap2", [eta_max_kmeans(avg_n, eta, b, 2.0) for b in branches])
    put("top_half", [eta_max_top_half(avg_n, eta)])
    put("top_kmeans_gap2", [eta_max_top_kmeans(avg_n, eta, 2.0)])
    return out


# ----------------------------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------------------------
def _read_group(g: h5py.Group) -> dict:
    out = {}
    for k, v in g.items():
        if isinstance(v, h5py.Group):
            out[k] = _read_group(v)
        else:
            val = v[()]
            if isinstance(val, bytes):
                val = val.decode()
            out[k] = val
    for k, v in g.attrs.items():
        out.setdefault("_attrs", {})[k] = v.decode() if isinstance(v, bytes) else v
    return out


def load_dim_file(path: str, load_modes: bool = True, load_all_modes: bool = False) -> dict:
    """Load one per-dimension output file into a nested dict of numpy arrays.

    load_modes:     also load results/tracked_modes (n_freq, n_amp, n_tracked, dim).
    load_all_modes: also load results/all_modes (n_freq, n_amp, dim, dim) -- can be GBs
                    for large dims; prefer read_branch_modes / read_modes_at_amp.
    d['results']['has_all_modes'] tells whether the file contains all_modes.
    """
    skip = set()
    if not load_modes:
        skip.add("tracked_modes")
    if not load_all_modes:
        skip.add("all_modes")
    with h5py.File(path, "r") as f:
        if not f.attrs.get("complete", False):
            raise IOError(f"{path} is not marked complete")
        d = {}
        for k, v in f.items():
            if k == "results":
                d[k] = {kk: (_read_group(vv) if isinstance(vv, h5py.Group) else vv[()])
                        for kk, vv in v.items() if kk not in skip}
                d[k]["has_all_modes"] = "all_modes" in v
            elif isinstance(v, h5py.Group):
                d[k] = _read_group(v)
            else:
                d[k] = v[()]
        d["attrs"] = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in f.attrs.items()}
    d["config"] = json.loads(d["attrs"]["config_json"])
    d["path"] = path
    return d


def read_branch_modes(path: str, freq_idx: int, branch: int) -> np.ndarray:
    """Floquet mode of one branch at every eta, (n_amp, dim) = <j|branch>, read lazily
    from results/all_modes (or from tracked_modes if the branch was tracked)."""
    with h5py.File(path, "r") as f:
        r = f["results"]
        if "all_modes" in r:
            return r["all_modes"][freq_idx, :, branch, :]
        tracked = list(r["tracked_branches"][()])
        if branch in tracked:
            return r["tracked_modes"][freq_idx, :, tracked.index(branch), :]
    raise KeyError(f"branch {branch} is neither tracked nor saved in all_modes in {path}")


def read_modes_at_amp(path: str, freq_idx: int, amp_idx: int) -> np.ndarray:
    """All branches' Floquet modes at one (frequency, eta) point, (dim, dim) = [branch, j]."""
    with h5py.File(path, "r") as f:
        if "all_modes" not in f["results"]:
            raise KeyError(f"{path} has no results/all_modes")
        return f["results/all_modes"][freq_idx, amp_idx]


def find_flux_dirs(run_root: str) -> dict[float, str]:
    """{flux: directory} for the per-flux folders of one run ($SAVE_ROOT/$RUN_NAME). The flux
    is read from a completed dim file (exact value), the folder name is only a fallback."""
    out = {}
    for p in sorted(glob.glob(os.path.join(run_root, "EL*_EJ*_EC*_F*"))):
        if not os.path.isdir(p):
            continue
        files = find_dim_files(p)
        flux = None
        if files:
            with h5py.File(next(iter(files.values())), "r") as f:
                flux = float(json.loads(f.attrs["config_json"])["flux"])
        else:
            m = re.search(r"_F(-?[\d.]+)$", p)
            flux = float(m.group(1)) if m else None
        if flux is not None:
            out[flux] = p
    return dict(sorted(out.items()))


def find_dim_files(run_dir: str) -> dict[int, str]:
    """{dim: path} for every completed dim_XXXX.h5 in run_dir (partial files ignored)."""
    out = {}
    for p in glob.glob(os.path.join(run_dir, "dim_*.h5")):
        m = re.search(r"dim_(\d+)\.h5$", os.path.basename(p))
        if m:
            try:
                with h5py.File(p, "r") as f:
                    if f.attrs.get("complete", False):
                        out[int(m.group(1))] = p
            except OSError:
                pass
    return dict(sorted(out.items()))


def load_summary(run_dir: str) -> dict:
    """Small summary of one flux folder without reading the big arrays: the eta_max
    values saved by the sweep for every dim and drive frequency.

    Returns dict with dims (n_dim,), f_d_GHz / omega_d / omega_d_over_omega_q (n_freq,),
    eta, tracked_branches, flux, omega_q, and eta_max {heuristic: (n_dim, n_freq, n_tracked)}
    (NaN where a dim is missing a heuristic).
    """
    files = find_dim_files(run_dir)
    if not files:
        raise FileNotFoundError(f"no completed dim files in {run_dir}")
    dims = np.array(list(files))
    out, em = {"dims": dims, "run_dir": run_dir}, {}
    for i, (d, p) in enumerate(files.items()):
        with h5py.File(p, "r") as f:
            if i == 0:
                for k in ("f_d_GHz", "omega_d", "omega_d_over_omega_q", "eta"):
                    out[k] = f["drive"][k][()]
                out["tracked_branches"] = f["results/tracked_branches"][()]
                out["flux"] = float(f["system/flux"][()])
                out["omega_q"] = float(f["system/omega_q"][()])
            elif not np.allclose(f["drive/omega_d"][()], out["omega_d"]):
                raise ValueError(f"drive frequencies of dim {d} differ in {run_dir}")
            for k, ds in f["results/eta_max"].items():
                if k.endswith("__idx"):
                    continue
                if k not in em:
                    em[k] = np.full((len(dims),) + ds.shape, np.nan)
                em[k][i] = ds[()]
    out["eta_max"] = em
    return out


def load_run(run_dir: str, load_modes: bool = False, dims=None) -> dict[int, dict]:
    """(Single-part folders only; use Sweep for anything new.)"""
    return _load_run(run_dir, load_modes, dims)


# ----------------------------------------------------------------------------------------
# One device point: a folder of dim_XXXX[_fpartKKKofNNN].h5 files
# ----------------------------------------------------------------------------------------
_DIM_RE = re.compile(r"^dim_(\d+)(?:_fpart(\d+)of(\d+))?\.h5$")

# per-frequency solver arrays (merged onto the global frequency axis by PointData.solver)
_SOLVER_PER_FREQ = ("probe_nsteps", "probe_naccepted", "probe_nrejected", "probe_epsilon",
                    "probe_eta", "max_steps_per_freq", "grid_retries_per_freq", "n_clash_per_freq")


def _is_complete(path: str) -> bool:
    try:
        with h5py.File(path, "r") as f:
            return bool(f.attrs.get("complete", False))
    except OSError:
        return False


def _decode(v):
    v = v[()] if isinstance(v, h5py.Dataset) else v
    return v.decode() if isinstance(v, bytes) else v


class PointData:
    """The results of one device point (one folder of dim files).

    freq_idx is always the GLOBAL index into the drive frequencies; when they were split
    over FREQ_TASKS jobs (dim_XXXX_fpartKKKofNNN.h5) the right file is found automatically.
    A dim counts as done when all its frequency parts are complete.
    """

    def __init__(self, folder: str, n_parts_hint: int = 1):
        self.folder = folder
        self.parts: dict[int, dict[int, str]] = {}            # dim -> part -> path
        n_parts = None
        for q in glob.glob(os.path.join(folder, "dim_*.h5")):
            m = _DIM_RE.match(os.path.basename(q))
            if not m or not _is_complete(q):
                continue
            k, n = (int(m.group(2)), int(m.group(3))) if m.group(2) else (0, 1)
            if n_parts is not None and n != n_parts:
                raise ValueError(f"{folder} mixes files split into {n_parts} and {n} frequency parts")
            n_parts = n
            self.parts.setdefault(int(m.group(1)), {})[k] = q
        self.parts = {d: self.parts[d] for d in sorted(self.parts)}
        self.n_parts = n_parts or int(n_parts_hint)
        self._cache: dict = {}

    def __repr__(self):
        return f"PointData({self.folder!r}, {len(self.dims())} dims)"

    # ---------------------------------------------------------------- bookkeeping ------
    def dims(self) -> np.ndarray:
        """Dims whose frequency parts are all complete."""
        return np.array([d for d, p in self.parts.items() if len(p) == self.n_parts], dtype=int)

    def partial_dims(self) -> dict[int, list[int]]:
        """{dim: frequency parts done} for dims with only some parts complete."""
        return {d: sorted(p) for d, p in self.parts.items() if len(p) < self.n_parts}

    def point_info(self) -> dict | None:
        """point_info.json (m050_fluxonium_gamma_beta_sweep.py): point, circuit, derived, convergence."""
        p = os.path.join(self.folder, "point_info.json")
        return json.load(open(p)) if os.path.exists(p) else None

    def _any_file(self, dim: int | None = None) -> str:
        dims = self.dims() if dim is None else [dim]
        if len(dims) == 0:
            raise FileNotFoundError(f"no completed dims in {self.folder}")
        return self.parts[int(dims[-1])][min(self.parts[int(dims[-1])])]

    def config(self) -> dict:
        """CLI configuration of the Python script (all parameters, see config_json)."""
        with h5py.File(self._any_file(), "r") as f:
            return json.loads(f.attrs["config_json"])

    def meta(self, dim: int | None = None) -> dict:
        """Software versions, GPU, node and SLURM ids of the job that computed a file."""
        with h5py.File(self._any_file(dim), "r") as f:
            return json.loads(f.attrs["meta_json"])

    def _file_freq_index(self, path: str) -> np.ndarray:
        key = ("fidx", path)
        if key not in self._cache:
            with h5py.File(path, "r") as f:
                self._cache[key] = (f["drive/freq_index"][()] if "freq_index" in f["drive"]
                                    else np.arange(len(f["drive/omega_d"])))
        return self._cache[key]

    def _locate(self, dim: int, freq_idx: int) -> tuple[str, int]:
        """(file, index in that file) of a global drive-frequency index."""
        for path in self.parts[int(dim)].values():
            loc = np.flatnonzero(self._file_freq_index(path) == freq_idx)
            if loc.size:
                return path, int(loc[0])
        raise IndexError(f"frequency index {freq_idx} not found for dim {dim} in {self.folder}")

    # ---------------------------------------------------------------- system / drive ---
    def system(self) -> dict:
        """Device parameters and derived quantities (2*pi*GHz), incl. evals_full."""
        if "system" not in self._cache:
            with h5py.File(self._any_file(), "r") as f:
                self._cache["system"] = {k: _decode(v) for k, v in f["system"].items()}
        return self._cache["system"]

    def drive(self) -> dict:
        """The full drive grid (all frequency parts merged):
        omega_d_values, omega_d, f_d_GHz, omega_d_over_omega_q/_p (n_freq,), eta (n_amp,),
        epsilon (n_amp, n_freq), omega_d_reference, drive, hamiltonian."""
        if "drive" not in self._cache:
            dim = int(self.dims()[-1])
            out = {}
            for path in self.parts[dim].values():
                with h5py.File(path, "r") as f:
                    g = f["drive"]
                    idx = self._file_freq_index(path)
                    n_tot = int(g["n_freq_total"][()]) if "n_freq_total" in g else len(idx)
                    for k in ("omega_d_values", "omega_d", "f_d_GHz", "omega_d_over_omega_q",
                              "omega_d_over_omega_p"):
                        out.setdefault(k, np.full(n_tot, np.nan))[idx] = g[k][()]
                    eps = g["epsilon"][()]
                    out.setdefault("epsilon", np.full((eps.shape[0], n_tot), np.nan))[:, idx] = eps
                    for k in ("eta", "omega_d_reference", "drive", "hamiltonian"):
                        out[k] = _decode(g[k])
            self._cache["drive"] = out
        return self._cache["drive"]

    def f_d_GHz(self) -> np.ndarray:
        return self.drive()["f_d_GHz"]

    @property
    def eta(self) -> np.ndarray:
        """The eta grid of this point (absolute units, as used in eps)."""
        return self.drive()["eta"]

    def eta_units(self) -> dict:
        """How the eta grid was specified: {'units': 'n_zpf' or 'absolute', 'scale', 'n_zpf'}.
        units 'n_zpf' (m050_fluxonium_gamma_beta_sweep.py --eta_units n_zpf): eta =
        linspace(start, end, num) * scale with scale = n_zpf of the point; eta / n_zpf is
        then the same grid for every point. Older files / fluxonium_dim_sweep.py: 'absolute'."""
        c = self.config()
        return {"units": c.get("eta_units", "absolute"), "scale": float(c.get("eta_scale", 1.0)),
                "n_zpf": float(self.system()["n_zpf"])}

    def n_freq(self) -> int:
        return len(self.drive()["omega_d"])

    def tracked(self) -> list[int]:
        with h5py.File(self._any_file(), "r") as f:
            return [int(b) for b in f["results/tracked_branches"][()]]

    def truncation(self, dim: int) -> dict:
        """H0_evals (dim,) and charge_op (dim, dim) actually simulated."""
        with h5py.File(self._any_file(dim), "r") as f:
            return {k: f["truncation"][k][()] for k in ("H0_evals", "charge_op")}

    def convergence(self) -> dict | None:
        """Truncated operators at CUTOFF vs CUTOFF_CHECK (see fluxonium_system.convergence_check)."""
        with h5py.File(self._any_file(), "r") as f:
            return {k: v[()] for k, v in f["convergence"].items()} if "convergence" in f else None

    # ---------------------------------------------------------------- results -----------
    def _read(self, dim, freq_idx, name, *index):
        path, w = self._locate(dim, freq_idx)
        with h5py.File(path, "r") as f:
            return f["results"][name][(w,) + index]

    def avg_n(self, dim: int, freq_idx: int) -> np.ndarray:
        """(n_amp, dim): <N> of branch b vs eta."""
        key = ("avg_n", int(dim), int(freq_idx))
        if key not in self._cache:
            self._cache[key] = self._read(dim, freq_idx, "avg_n")
        return self._cache[key]

    def quasienergies(self, dim: int, freq_idx: int) -> np.ndarray:
        """(n_amp, dim), branch-ordered, in (-omega_d/2, omega_d/2] (2*pi*GHz)."""
        return self._read(dim, freq_idx, "quasienergies")

    def branch_order(self, dim: int, freq_idx: int) -> np.ndarray:
        return self._read(dim, freq_idx, "branch_order")

    def tracked_modes(self, dim: int, freq_idx: int) -> np.ndarray:
        """(n_amp, n_tracked, dim)."""
        return self._read(dim, freq_idx, "tracked_modes")

    def has_all_modes(self, dim: int) -> bool:
        with h5py.File(self._any_file(dim), "r") as f:
            return "all_modes" in f["results"]

    def branch_modes(self, dim: int, freq_idx: int, branch: int) -> np.ndarray:
        """(n_amp, dim) = <j|branch> for every eta: from all_modes, or tracked_modes."""
        path, w = self._locate(dim, freq_idx)
        return read_branch_modes(path, w, branch)

    def modes_at_amp(self, dim: int, freq_idx: int, amp_idx: int) -> np.ndarray:
        """(dim, dim) = [branch, j], all branches at one eta (needs all_modes)."""
        path, w = self._locate(dim, freq_idx)
        return read_modes_at_amp(path, w, amp_idx)

    def all_modes(self, dim: int, freq_idx: int) -> np.ndarray:
        """(n_amp, dim, dim) = [eta, branch, j] for one drive frequency (needs all_modes)."""
        return self._read(dim, freq_idx, "all_modes")

    def eta_max(self) -> dict:
        """eta_max saved by the sweep: {heuristic: (n_dim, n_freq, n_tracked)} for
        self.dims(), on the global frequency axis."""
        if "eta_max" not in self._cache:
            dims, n_freq, em = self.dims(), self.n_freq(), {}
            for i, d in enumerate(dims):
                for path in self.parts[int(d)].values():
                    idx = self._file_freq_index(path)
                    with h5py.File(path, "r") as f:
                        for k, ds in f["results/eta_max"].items():
                            if k.endswith("__idx"):
                                continue
                            if k not in em:
                                em[k] = np.full((len(dims), n_freq, ds.shape[-1]), np.nan)
                            em[k][i, idx] = ds[()]
            self._cache["eta_max"] = em
        return self._cache["eta_max"]

    def solver(self, dim: int) -> dict:
        """Solver diagnostics of one dim, parts merged: per-frequency arrays on the global
        frequency axis; max_steps_used / grid_retries = max, n_clash_resolved = sum,
        timings: 'wall' = slowest part, 'gpu' = sum over parts; device_kind per part."""
        key = ("solver", int(dim))
        if key in self._cache:
            return self._cache[key]
        n_freq, out = self.n_freq(), {"timings_wall": {}, "timings_gpu": {}, "device_kind": []}
        for path in self.parts[int(dim)].values():
            idx = self._file_freq_index(path)
            with h5py.File(path, "r") as f:
                s = f["solver"]
                for k in _SOLVER_PER_FREQ:
                    if k in s:
                        out.setdefault(k, np.full(n_freq, np.nan))[idx] = s[k][()]
                out["max_steps_used"] = max(out.get("max_steps_used", 0), int(s["max_steps_used"][()]))
                out["grid_retries"] = max(out.get("grid_retries", 0), int(s["grid_retries"][()]))
                out["n_clash_resolved"] = out.get("n_clash_resolved", 0) + int(s["n_clash_resolved"][()])
                out["all_finite"] = out.get("all_finite", True) and bool(s["all_finite"][()])
                for k in ("amp_chunk", "freq_chunk", "n_freq_batches", "atol", "rtol", "method",
                          "default_eigh", "retry_eigh", "jax_compat"):
                    if k in s:
                        out[k] = _decode(s[k])
                for k, v in s["timings"].items():
                    out["timings_wall"][k] = max(out["timings_wall"].get(k, 0.0), float(v[()]))
                    out["timings_gpu"][k] = out["timings_gpu"].get(k, 0.0) + float(v[()])
                out["device_kind"].append(json.loads(f.attrs["meta_json"]).get("device_kind", "?"))
        self._cache[key] = out
        return out


# ----------------------------------------------------------------------------------------
# A set of device points: Sweep (flux points of fluxonium_dim_sweep.sh) and Collection
# ((omega_0, gamma_0, beta, flux) points of s050_fluxonium_gamma_beta_sweep.sh)
# ----------------------------------------------------------------------------------------
# PointData methods available as <set>.<method>(point, ...)
_PER_POINT = ("dims", "partial_dims", "point_info", "config", "meta", "system", "drive",
              "eta_units", "f_d_GHz", "truncation", "convergence", "avg_n", "quasienergies", "branch_order",
              "tracked_modes", "has_all_modes", "branch_modes", "modes_at_amp", "all_modes",
              "eta_max", "solver", "_locate")

AXIS_LABELS = {"omega0": "omega_0/2pi [GHz]", "gamma0": "gamma_0", "beta": "beta",
               "flux": "flux [Phi_0]"}
AXIS_TEX = {"omega0": r"$\omega_0/2\pi$ [GHz]", "gamma0": r"$\gamma_0$", "beta": r"$\beta$",
            "flux": r"flux [$\Phi_0$]"}


class _PointSet:
    """Common interface of Sweep and Collection. A device point is identified by a key
    (a flux value for Sweep, a Point for Collection); every PointData method is available
    with the point as first argument, e.g. s.avg_n(point, dim, freq_idx)."""

    AXES: tuple[str, ...] = ()
    _pd: dict

    def _key(self, point):
        raise NotImplementedError

    def point_data(self, point) -> PointData:
        return self._pd[self._key(point)]

    def point_values(self, point) -> dict:
        raise NotImplementedError

    @property
    def points(self) -> list:
        """Device points with at least one completed dim (sorted)."""
        return [p for p in self._pd if self._pd[p].dims().size]

    def axes(self, available: bool = True) -> dict[str, np.ndarray]:
        """{axis: sorted distinct values} over the available (or all requested) points."""
        pts = self.points if available else list(self._pd)
        return {a: np.array(sorted({self.point_values(p)[a] for p in pts})) for a in self.AXES}

    @property
    def varying_axes(self) -> list[str]:
        """Axes with more than one value among the available points."""
        return [a for a, v in self.axes().items() if len(v) > 1]

    def point_label(self, point, axes=None) -> str:
        v = self.point_values(self._key(point))
        axes = axes or self.AXES
        sym = {"omega0": "w0/2pi", "gamma0": "g0", "beta": "b", "flux": "flux"}
        return ", ".join(f"{sym[a]}={v[a]:g}" for a in axes)

    def find(self, **values):
        """The available point nearest to the given axis values (missing axes: any value).
        Distances are measured in units of each axis' range."""
        if not self.points:
            raise FileNotFoundError("no completed points")
        ax = self.axes()
        bad = set(values) - set(self.AXES)
        if bad:
            raise KeyError(f"unknown axes {bad}; axes are {self.AXES}")

        def dist(p):
            pv = self.point_values(p)
            return sum(((pv[a] - float(x)) / (np.ptp(ax[a]) or 1.0)) ** 2 for a, x in values.items())
        return min(self.points, key=dist)

    @property
    def eta(self) -> np.ndarray:
        """The eta grid, if all points share one; ValueError otherwise (e.g. ETA_UNITS="n_zpf":
        every point has its own grid, use .drive(point)["eta"])."""
        grids = [self.point_data(p).eta for p in self.points]
        if any(g.shape != grids[0].shape or not np.allclose(g, grids[0], rtol=1e-12, atol=0)
               for g in grids[1:]):
            raise ValueError("the device points have different eta grids (eta in units of n_zpf?); "
                             "use .drive(point)['eta'] for one point")
        return grids[0]

    def n_freq(self, point=None) -> int:
        return self.point_data(self.points[0] if point is None else point).n_freq()

    def tracked(self, point=None) -> list[int]:
        return self.point_data(self.points[0] if point is None else point).tracked()


def _delegate(name):
    def f(self, point, *args, **kwargs):
        return getattr(self.point_data(point), name)(*args, **kwargs)
    f.__name__ = name
    f.__doc__ = getattr(PointData, name).__doc__
    return f


for _name in _PER_POINT:
    setattr(_PointSet, _name, _delegate(_name))


class Sweep(_PointSet):
    """Everything in one data folder of fluxonium_dim_sweep.sh,
    $SAVE_ROOT/$RUN_NAME/<job name>_<array job id>/ (device points = flux values).

        sw = Sweep("<data folder>")
        sw.describe()                       # device, sweep lists, solver, job, code, status
        sw.fluxes, sw.dims(flux), sw.f_d_GHz(flux), sw.eta
        sw.avg_n(flux, dim, freq_idx)       # (n_amp, dim), branch-ordered
        sw.branch_modes(flux, dim, freq_idx, branch)   # (n_amp, dim) = <j|branch>

    freq_idx is always the GLOBAL index into the run's drive frequencies (the sorted
    OMEGA_D_VALUES). Also works with an older layout (a folder with EL.._F.. subfolders,
    or a single flux folder holding dim_XXXX.h5 files).
    """

    AXES = ("flux",)

    def __init__(self, data_dir: str):
        self.data_dir = os.path.abspath(os.path.expanduser(str(data_dir)))
        if not os.path.isdir(self.data_dir):
            raise FileNotFoundError(self.data_dir)
        p = os.path.join(self.data_dir, "sweep_info.json")
        self.info = json.load(open(p)) if os.path.exists(p) else None

        subdirs = sorted(d for d in glob.glob(os.path.join(self.data_dir, "EL*_EJ*_EC*_F*"))
                         if os.path.isdir(d))
        if not subdirs and glob.glob(os.path.join(self.data_dir, "dim_*.h5")):
            subdirs = [self.data_dir]                     # a single flux folder was given
        if not subdirs and self.info is None:
            inner = sorted(os.path.dirname(q) for q in
                           glob.glob(os.path.join(self.data_dir, "*", "sweep_info.json")))
            hint = ("\nThis looks like a RUN_NAME folder; give one of its data folders:\n  "
                    + "\n  ".join(inner)) if inner else ""
            raise FileNotFoundError(f"no sweep data in {self.data_dir}{hint}")

        n_hint = int((self.info or {}).get("array", {}).get("freq_tasks", 1))
        folder_flux = {v: float(k) for k, v in (self.info or {}).get("flux_folders", {}).items()}
        found: dict[float, PointData] = {}
        self.flux_dirs: dict[float, str] = {}
        for d in subdirs:
            pd = PointData(d, n_hint)
            flux = None
            if pd.parts:
                with h5py.File(pd._any_file(next(iter(pd.parts))), "r") as f:
                    flux = float(json.loads(f.attrs["config_json"])["flux"])
            elif os.path.basename(d) in folder_flux:
                flux = folder_flux[os.path.basename(d)]
            else:
                m = re.search(r"_F(-?[\d.]+)$", d)
                flux = float(m.group(1)) if m else None
            if flux is None:
                continue
            self.flux_dirs[flux] = d
            found[flux] = pd
        self.flux_dirs = dict(sorted(self.flux_dirs.items()))
        self._pd = {fl: found[fl] for fl in self.flux_dirs}

    def _key(self, point) -> float:
        fl = float(point)
        if fl in self._pd:
            return fl
        near = [k for k in self._pd if np.isclose(k, fl, rtol=0, atol=1e-12)]
        if near:
            return near[0]
        raise KeyError(f"flux {point} is not in this sweep ({list(self._pd)})")

    def point_values(self, point) -> dict:
        return {"flux": float(point)}

    # ---------------------------------------------------------------- bookkeeping ------
    @property
    def fluxes(self) -> list[float]:
        """Flux values with at least one completed dim."""
        return self.points

    def nearest_flux(self, flux: float) -> float:
        return min(self.fluxes, key=lambda f: abs(f - flux))

    def requested_dims(self, point=None) -> list[int]:
        if self.info:
            return [int(d) for d in self.info["dims"]]
        for fl in self.flux_dirs:
            man = os.path.join(self.flux_dirs[fl], "run_manifest.json")
            if os.path.exists(man):
                return list(json.load(open(man))["dims"])
        return sorted({d for p in self._pd.values() for d in p.parts})

    # ---------------------------------------------------------------- overview ----------
    def status(self) -> list[dict]:
        """Per flux value: requested dims, completed dims, dims with only some parts."""
        req = self.requested_dims()
        rows = []
        for fl, d in self.flux_dirs.items():
            pd = self._pd[fl]
            done = pd.dims().tolist()
            rows.append({"flux": fl, "point": fl, "folder": os.path.basename(d), "requested": len(req),
                         "complete": len(done), "missing": sorted(set(req) - set(done)),
                         "parts_done_of_partial": pd.partial_dims(), "freq_parts": pd.n_parts})
        return rows

    def describe(self, flux: float | None = None) -> None:
        """Print what this data folder contains: job, code, device, sweep, solver, status."""
        TWO_PI = 2 * np.pi
        print(f"data folder {self.data_dir}")
        if self.info:
            i = self.info
            print(f"  run '{i['run_name']}', SLURM job name {i['job_name']}, array job "
                  f"{i['array_job_id']}, submitted {i['submitted']} by {i['user']} on {i['host']}")
            print(f"  code {i['code']['id']} (copy in code/), sbatch options: "
                  f"'{i['sbatch_args']}'; array: {i['array']['n_flux']} flux x "
                  f"{i['array']['freq_tasks']} frequency parts x {i['array']['dim_tasks']} dim groups")
            print(f"  logs: {i['logs']['out']}")
        else:
            print("  (no sweep_info.json: older layout; information below comes from the .h5 files)")
        if not self.fluxes:
            print("  no completed dims yet")
            for r in self.status():
                print(f"  flux {r['flux']:g}: 0/{r['requested']} dims")
            return
        fl = self.fluxes[0] if flux is None else self.nearest_flux(flux)
        s, c, dr = self.system(fl), self.config(fl), self.drive(fl)
        g = lambda k: float(s[k]) / TWO_PI
        print(f"Fluxonium EJ/2pi={g('EJ'):.4f}, EC/2pi={g('EC'):.4f}, EL/2pi={g('EL'):.4f} GHz, "
              f"cutoff={int(s['cutoff'])}, tidy_tol={c['tidy_tol']}")
        print(f"  flux values ({len(self.flux_dirs)}): {[float(f'{x:.6g}') for x in self.flux_dirs]}")
        print(f"  at flux {fl:g}: omega_q/2pi={g('omega_q'):.6f} GHz, alpha/2pi={g('alpha') * 1e3:.3f} MHz, "
              f"omega_p/2pi={g('omega_p'):.6f} GHz, n_zpf={float(s['n_zpf']):.4f}, "
              f"phi_min={float(s['phi_min']):.4g}, gamma={float(s['gamma']):.3f}")
        _describe_drive_solver(self, fl, self.requested_dims())
        print("Status:")
        for r in self.status():
            line = f"  flux {r['flux']:8.4f}: {r['complete']:3d}/{r['requested']} dims complete"
            if r["freq_parts"] > 1:
                line += f" (each in {r['freq_parts']} frequency parts)"
            if r["missing"]:
                line += f"; not complete: {r['missing']}"
            if r["parts_done_of_partial"]:
                line += f"; frequency parts done so far: {r['parts_done_of_partial']}"
            print(line)


def _describe_drive_solver(ps: _PointSet, pt, dims_requested) -> None:
    c, dr, eu = ps.config(pt), ps.drive(pt), ps.eta_units(pt)
    if eu["units"] == "n_zpf":
        eta_txt = (f"eta {c['eta_start_in_units']:g}..{c['eta_end_in_units']:g} x n_zpf of each point "
                   f"(here n_zpf={eu['scale']:.4f}: {dr['eta'][0]:.4g}..{dr['eta'][-1]:.4g})")
    else:
        eta_txt = f"eta {dr['eta'][0]:g}..{dr['eta'][-1]:g}"
    print(f"Drive: {dr['hamiltonian']}; {eta_txt} "
          f"({len(dr['eta'])} pts); {len(dr['omega_d'])} frequencies, values in units of "
          f"{dr['omega_d_reference']}: {np.round(dr['omega_d_values'], 6).tolist()}")
    print(f"  f_d [GHz] at {ps.point_label(pt)}: {np.round(dr['f_d_GHz'], 5).tolist()}")
    print(f"Dims requested ({len(dims_requested)}): {list(dims_requested)}")
    print(f"Solver: atol={c['atol']}, rtol={c['rtol']}, max_steps>={c['max_steps']}, "
          f"eigh default={c['default_eigh']} retry={c['retry_eigh']}; tracked branches "
          f"{ps.tracked(pt)}; all_modes={c['save_all_modes']} (max dim "
          f"{c['save_all_modes_max_dim'] or 'all'}, {c['modes_dtype']})")
    m = ps.meta(pt)
    print(f"Software (dim {int(ps.dims(pt)[-1])}): script {m.get('script', 'fluxonium_dim_sweep.py')} v{m.get('script_version')}, "
          f"jax {m.get('jax')}, dynamiqs {m.get('dynamiqs')}, eigh {m.get('jax_compat')}, "
          f"{m.get('device_kind')} on {m.get('hostname')}")


# ----------------------------------------------------------------------------------------
# A collection of s050_fluxonium_gamma_beta_sweep.sh submissions
# ----------------------------------------------------------------------------------------
class Point(NamedTuple):
    """A device point of fluxonium_gamma_beta_sweep (omega0 in GHz, flux in Phi_0)."""
    omega0: float
    gamma0: float
    beta: float
    flux: float


def _read_points_file(path: str) -> list[tuple[Point, str]]:
    out = []
    for ln in open(path).read().splitlines():
        ln = ln.split("#", 1)[0].strip()
        if ln:
            tag, w, g, b, f = ln.split()
            out.append((Point(float(w), float(g), float(b), float(f)), tag))
    return out


def _read_settings(path: str) -> dict:
    out = {}
    if os.path.exists(path):
        for ln in open(path).read().splitlines():
            if ln and not ln.startswith("#") and "=" in ln:
                k, v = ln.split("=", 1)
                out[k] = v
    return out


class Collection(_PointSet):
    """All submissions of s050_fluxonium_gamma_beta_sweep.sh in one collection
    ($SAVE_ROOT/$RUN_NAME), i.e. every device point computed so far.

        col = Collection("<collection folder>")      # or open_data(...)
        col.describe()
        col.points                                   # [Point(omega0, gamma0, beta, flux), ...]
        col.axes()                                   # {'gamma0': array([...]), 'beta': ...}
        p = col.find(gamma0=20, beta=0.75)           # nearest computed point
        col.avg_n(p, dim, freq_idx), col.eta_max(p), col.system(p), ...

    Given a single submission folder, only that submission is used. When several
    submissions computed the same point (--recompute), the newest one with at least one
    completed dim is used; `submissions=[names]` restricts the collection to some of them.
    """

    AXES = ("omega0", "gamma0", "beta", "flux")

    def __init__(self, path: str, submissions: list[str] | None = None):
        path = os.path.abspath(os.path.expanduser(str(path)))
        if not os.path.isdir(path):
            raise FileNotFoundError(path)
        if os.path.exists(os.path.join(path, "points.txt")):     # one submission folder
            self.root, only = os.path.dirname(path), [os.path.basename(path)]
        else:
            self.root, only = path, submissions
        self.settings = _read_settings(os.path.join(self.root, "collection_settings.sh"))

        subs = []
        for pf in glob.glob(os.path.join(self.root, "*", "points.txt")):
            sd = os.path.dirname(pf)
            name = os.path.basename(sd)
            if only and name not in only:
                continue
            ip = os.path.join(sd, "sweep_info.json")
            info = json.load(open(ip)) if os.path.exists(ip) else {}
            subs.append({"name": name, "dir": sd, "info": info, "points": _read_points_file(pf),
                         "submitted": info.get("submitted", ""),
                         "job": info.get("array_job_id", ""),
                         "code": info.get("code", {}).get("id", "?"),
                         "dims": [int(d) for d in info.get("dims", [])],
                         "freq_tasks": int(info.get("array", {}).get("freq_tasks", 1))})
        if not subs:
            raise FileNotFoundError(f"no fluxonium_gamma_beta_sweep submissions in {self.root}"
                                    + (f" named {only}" if only else ""))
        subs.sort(key=lambda s: (s["submitted"], s["name"]))
        self.submissions = subs

        cands: dict[Point, list[tuple[dict, PointData]]] = {}
        for s in subs:
            for pt, tag in s["points"]:
                cands.setdefault(pt, []).append((s, PointData(os.path.join(s["dir"], tag), s["freq_tasks"])))
        self._pd, self.source, self.duplicates = {}, {}, {}
        for pt in sorted(cands):
            done = [c for c in cands[pt] if c[1].dims().size]
            s, pd = (done or cands[pt])[-1]                     # newest (with results)
            self._pd[pt], self.source[pt] = pd, s
            if len(cands[pt]) > 1:
                self.duplicates[pt] = [c[0]["name"] for c in cands[pt]]

    def _key(self, point) -> Point:
        if isinstance(point, dict):
            point = Point(**point)
        pt = Point(*(float(x) for x in point))
        if pt in self._pd:
            return pt
        for k in self._pd:
            if np.allclose(k, pt, rtol=1e-9, atol=1e-12):
                return k
        raise KeyError(f"{pt} is not in this collection (use .find(...) for the nearest point)")

    def point_values(self, point) -> dict:
        return self._key(point)._asdict()

    def requested_dims(self, point) -> list[int]:
        return self.source[self._key(point)]["dims"]

    def circuit(self, point) -> dict:
        """EJ, EC, EL [GHz] of a point (computed from omega0, gamma0, beta)."""
        p = self._key(point)
        EC = p.omega0 / p.gamma0
        EL = p.omega0 * p.gamma0 / (8 * (1 + p.beta))
        return {"EJ": p.beta * EL, "EC": EC, "EL": EL}

    def converged_in_cutoff(self, point, tol: float = 1e-6) -> bool | None:
        """Truncated operators converged in the oscillator cutoff (None if not checked)."""
        info = self.point_info(point)
        c = (info or {}).get("convergence")
        if c is None:
            conv = self.convergence(point) if self.dims(point).size else None
            if conv is None:
                return None
            c = {"max_abs_dE": float(conv["max_abs_dE"]), "max_abs_dn": float(conv["max_abs_dn"])}
        return bool(c["max_abs_dE"] / (2 * np.pi) <= tol and c["max_abs_dn"] <= tol)

    # ---------------------------------------------------------------- overview ----------
    def status(self) -> list[dict]:
        """One row per requested point: source submission, dims complete / requested."""
        rows = []
        for pt, pd in self._pd.items():
            req = self.requested_dims(pt)
            done = pd.dims().tolist()
            rows.append({"point": pt, "submission": self.source[pt]["name"],
                         "requested": len(req), "complete": len(done),
                         "missing": sorted(set(req) - set(done)),
                         "parts_done_of_partial": pd.partial_dims(), "freq_parts": pd.n_parts})
        return rows

    def describe(self, max_rows: int = 60) -> None:
        print(f"collection {self.root}")
        if self.settings:
            print("  shared settings: " + ", ".join(f"{k}={v}" for k, v in self.settings.items()))
        print(f"  {len(self.submissions)} submission(s):")
        for s in self.submissions:
            n_done = sum(1 for pt, _ in s["points"] if self.source.get(pt) is s and self._pd[pt].dims().size)
            print(f"    {s['name']:28s} job {s['job']:>10s}  {s['submitted'][:19]:19s}  "
                  f"{len(s['points']):4d} points ({n_done} with results used)  code {s['code']}")
        codes = {s["code"] for s in self.submissions}
        if len(codes) > 1:
            print(f"  NOTE: the submissions ran {len(codes)} different code versions (see code/git_info.txt)")
        if self.duplicates:
            print(f"  {len(self.duplicates)} point(s) were computed by several submissions; the newest "
                  f"with results is used (Collection(path, submissions=[...]) to choose)")
        rows = self.status()
        n_full = sum(r["complete"] == r["requested"] for r in rows)
        n_some = sum(0 < r["complete"] < r["requested"] for r in rows)
        print(f"  {len(rows)} device points requested: {n_full} complete, {n_some} partly, "
              f"{len(rows) - n_full - n_some} without results yet")
        for a, v in self.axes(available=False).items():
            va = self.axes()[a]
            print(f"    {AXIS_LABELS[a]:18s} requested {np.round(v, 6).tolist()}"
                  + (f"  (with results: {np.round(va, 6).tolist()})" if not np.array_equal(v, va) else ""))
        if not self.points:
            return
        pt = self.points[0]
        s = self.system(pt)
        g = lambda k: float(s[k]) / (2 * np.pi)
        print(f"Example point {self.point_label(pt)}: EJ={g('EJ'):.4f}, EC={g('EC'):.4f}, "
              f"EL={g('EL'):.4f} GHz; at its flux omega_q/2pi={g('omega_q'):.6f} GHz, "
              f"omega_p/2pi={g('omega_p'):.6f} GHz, n_zpf={float(s['n_zpf']):.4f}; cutoff "
              f"{int(s['cutoff'])}")
        _describe_drive_solver(self, pt, self.requested_dims(pt))
        print("Status (dims complete / requested):")
        for r in rows[:max_rows]:
            line = (f"  {self.point_label(r['point']):42s} {r['complete']:3d}/{r['requested']:<3d}"
                    f" [{r['submission']}]")
            conv = self.converged_in_cutoff(r["point"]) if r["complete"] else None
            if conv is False:
                line += "  NOT CONVERGED IN CUTOFF"
            if 0 < len(r["missing"]) <= 8:
                line += f"  missing {r['missing']}"
            if r["parts_done_of_partial"]:
                line += f"  partial {r['parts_done_of_partial']}"
            print(line)
        if len(rows) > max_rows:
            print(f"  ... ({len(rows) - max_rows} more; see .status())")


def open_data(path: str):
    """Sweep (fluxonium_dim_sweep data folder) or Collection (fluxonium_gamma_beta_sweep
    collection or submission folder), whichever `path` is."""
    path = os.path.abspath(os.path.expanduser(str(path)))
    if (os.path.exists(os.path.join(path, "points.txt"))
            or os.path.exists(os.path.join(path, "collection_settings.sh"))
            or glob.glob(os.path.join(path, "*", "points.txt"))):
        return Collection(path)
    return Sweep(path)


def _load_run(run_dir: str, load_modes: bool = False, dims=None) -> dict[int, dict]:
    """Load all (or selected) dims of one run directory, checking the sweeps agree."""
    files = find_dim_files(run_dir)
    if dims is not None:
        files = {d: p for d, p in files.items() if d in set(dims)}
    data = {d: load_dim_file(p, load_modes=load_modes) for d, p in files.items()}
    if data:
        ref = next(iter(data.values()))
        for d, x in data.items():
            for key in ("eta", "omega_d"):
                if not np.allclose(x["drive"][key], ref["drive"][key]):
                    raise ValueError(f"drive grid '{key}' of dim {d} differs from the others")
            for key in ("EJ", "EC", "EL", "flux", "cutoff"):
                if not np.isclose(x["system"][key], ref["system"][key]):
                    raise ValueError(f"system param '{key}' of dim {d} differs from the others")
    return data
