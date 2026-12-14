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
# A whole data folder (one submission of fluxonium_dim_sweep.sh)
# ----------------------------------------------------------------------------------------
_DIM_RE = re.compile(r"^dim_(\d+)(?:_fpart(\d+)of(\d+))?\.h5$")

# per-frequency solver arrays (merged onto the global frequency axis by Sweep.solver)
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


class Sweep:
    """Everything in one data folder, $SAVE_ROOT/$RUN_NAME/<job name>_<array job id>/.

        sw = Sweep("<data folder>")
        sw.describe()                       # device, sweep lists, solver, job, code, status
        sw.fluxes, sw.dims(flux), sw.f_d_GHz(flux), sw.eta
        sw.avg_n(flux, dim, freq_idx)       # (n_amp, dim), branch-ordered
        sw.branch_modes(flux, dim, freq_idx, branch)   # (n_amp, dim) = <j|branch>

    freq_idx is always the GLOBAL index into the run's drive frequencies (the sorted
    OMEGA_D_VALUES); when the frequencies were split over FREQ_TASKS jobs (files
    dim_XXXX_fpartKKKofNNN.h5) the right file is found automatically. A dim counts as done
    when all its frequency parts are complete. Also works with an older layout (a folder
    with EL.._F.. subfolders, or a single flux folder holding dim_XXXX.h5 files).
    """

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

        self._parts: dict[float, dict[int, dict[int, str]]] = {}   # flux -> dim -> part -> path
        self._n_parts: dict[float, int] = {}
        self.flux_dirs: dict[float, str] = {}
        folder_flux = {v: float(k) for k, v in (self.info or {}).get("flux_folders", {}).items()}
        for d in subdirs:
            parts: dict[int, dict[int, str]] = {}
            n_parts = None
            for q in glob.glob(os.path.join(d, "dim_*.h5")):
                m = _DIM_RE.match(os.path.basename(q))
                if not m or not _is_complete(q):
                    continue
                k, n = (int(m.group(2)), int(m.group(3))) if m.group(2) else (0, 1)
                if n_parts is not None and n != n_parts:
                    raise ValueError(f"{d} mixes files split into {n_parts} and {n} frequency parts")
                n_parts = n
                parts.setdefault(int(m.group(1)), {})[k] = q
            flux = None
            if parts:
                with h5py.File(next(iter(next(iter(parts.values())).values())), "r") as f:
                    flux = float(json.loads(f.attrs["config_json"])["flux"])
            elif os.path.basename(d) in folder_flux:
                flux = folder_flux[os.path.basename(d)]
            else:
                m = re.search(r"_F(-?[\d.]+)$", d)
                flux = float(m.group(1)) if m else None
            if flux is None:
                continue
            self.flux_dirs[flux] = d
            self._parts[flux] = {dm: parts[dm] for dm in sorted(parts)}
            self._n_parts[flux] = n_parts or int((self.info or {}).get("array", {}).get("freq_tasks", 1))
        self.flux_dirs = dict(sorted(self.flux_dirs.items()))
        self._cache: dict = {}

    # ---------------------------------------------------------------- bookkeeping ------
    @property
    def fluxes(self) -> list[float]:
        """Flux values with at least one completed dim."""
        return [fl for fl in self.flux_dirs if self.dims(fl).size]

    def nearest_flux(self, flux: float) -> float:
        return min(self.fluxes, key=lambda f: abs(f - flux))

    def dims(self, flux: float) -> np.ndarray:
        """Dims whose frequency parts are all complete."""
        n = self._n_parts[flux]
        return np.array([d for d, p in self._parts[flux].items() if len(p) == n], dtype=int)

    def requested_dims(self) -> list[int]:
        if self.info:
            return [int(d) for d in self.info["dims"]]
        for fl in self.flux_dirs:
            man = os.path.join(self.flux_dirs[fl], "run_manifest.json")
            if os.path.exists(man):
                return list(json.load(open(man))["dims"])
        return sorted({d for p in self._parts.values() for d in p})

    def _any_file(self, flux: float, dim: int | None = None) -> str:
        dims = self.dims(flux) if dim is None else [dim]
        if len(dims) == 0:
            raise FileNotFoundError(f"no completed dims for flux {flux}")
        return self._parts[flux][int(dims[-1])][0]

    def config(self, flux: float) -> dict:
        """CLI configuration of the Python script (all parameters, see config_json)."""
        with h5py.File(self._any_file(flux), "r") as f:
            return json.loads(f.attrs["config_json"])

    def meta(self, flux: float, dim: int | None = None) -> dict:
        """Software versions, GPU, node and SLURM ids of the job that computed a file."""
        with h5py.File(self._any_file(flux, dim), "r") as f:
            return json.loads(f.attrs["meta_json"])

    def _file_freq_index(self, path: str) -> np.ndarray:
        key = ("fidx", path)
        if key not in self._cache:
            with h5py.File(path, "r") as f:
                self._cache[key] = (f["drive/freq_index"][()] if "freq_index" in f["drive"]
                                    else np.arange(len(f["drive/omega_d"])))
        return self._cache[key]

    def _locate(self, flux: float, dim: int, freq_idx: int) -> tuple[str, int]:
        """(file, index in that file) of a global drive-frequency index."""
        for path in self._parts[flux][int(dim)].values():
            loc = np.flatnonzero(self._file_freq_index(path) == freq_idx)
            if loc.size:
                return path, int(loc[0])
        raise IndexError(f"frequency index {freq_idx} not found for flux {flux}, dim {dim}")

    # ---------------------------------------------------------------- system / drive ---
    def system(self, flux: float) -> dict:
        """Device parameters and derived quantities (2*pi*GHz), incl. evals_full."""
        key = ("system", flux)
        if key not in self._cache:
            with h5py.File(self._any_file(flux), "r") as f:
                self._cache[key] = {k: _decode(v) for k, v in f["system"].items()}
        return self._cache[key]

    def drive(self, flux: float) -> dict:
        """The full drive grid of the run (all frequency parts merged):
        omega_d_values, omega_d, f_d_GHz, omega_d_over_omega_q/_p (n_freq,), eta (n_amp,),
        epsilon (n_amp, n_freq), omega_d_reference, drive, hamiltonian."""
        key = ("drive", flux)
        if key not in self._cache:
            dim = int(self.dims(flux)[-1])
            out = {}
            for path in self._parts[flux][dim].values():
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
            self._cache[key] = out
        return self._cache[key]

    def f_d_GHz(self, flux: float) -> np.ndarray:
        return self.drive(flux)["f_d_GHz"]

    @property
    def eta(self) -> np.ndarray:
        return self.drive(self.fluxes[0])["eta"]

    def n_freq(self, flux: float | None = None) -> int:
        return len(self.drive(self.fluxes[0] if flux is None else flux)["omega_d"])

    def tracked(self, flux: float | None = None) -> list[int]:
        with h5py.File(self._any_file(self.fluxes[0] if flux is None else flux), "r") as f:
            return [int(b) for b in f["results/tracked_branches"][()]]

    def truncation(self, flux: float, dim: int) -> dict:
        """H0_evals (dim,) and charge_op (dim, dim) actually simulated."""
        with h5py.File(self._parts[flux][int(dim)][0], "r") as f:
            return {k: f["truncation"][k][()] for k in ("H0_evals", "charge_op")}

    def convergence(self, flux: float) -> dict | None:
        with h5py.File(self._any_file(flux), "r") as f:
            return {k: v[()] for k, v in f["convergence"].items()} if "convergence" in f else None

    # ---------------------------------------------------------------- results -----------
    def _read(self, flux, dim, freq_idx, name, *index):
        path, w = self._locate(flux, dim, freq_idx)
        with h5py.File(path, "r") as f:
            return f["results"][name][(w,) + index]

    def avg_n(self, flux: float, dim: int, freq_idx: int) -> np.ndarray:
        """(n_amp, dim): <N> of branch b vs eta."""
        key = ("avg_n", flux, int(dim), int(freq_idx))
        if key not in self._cache:
            self._cache[key] = self._read(flux, dim, freq_idx, "avg_n")
        return self._cache[key]

    def quasienergies(self, flux: float, dim: int, freq_idx: int) -> np.ndarray:
        """(n_amp, dim), branch-ordered, in (-omega_d/2, omega_d/2] (2*pi*GHz)."""
        return self._read(flux, dim, freq_idx, "quasienergies")

    def branch_order(self, flux: float, dim: int, freq_idx: int) -> np.ndarray:
        return self._read(flux, dim, freq_idx, "branch_order")

    def tracked_modes(self, flux: float, dim: int, freq_idx: int) -> np.ndarray:
        """(n_amp, n_tracked, dim)."""
        return self._read(flux, dim, freq_idx, "tracked_modes")

    def has_all_modes(self, flux: float, dim: int) -> bool:
        with h5py.File(self._parts[flux][int(dim)][0], "r") as f:
            return "all_modes" in f["results"]

    def branch_modes(self, flux: float, dim: int, freq_idx: int, branch: int) -> np.ndarray:
        """(n_amp, dim) = <j|branch> for every eta: from all_modes, or tracked_modes."""
        path, w = self._locate(flux, dim, freq_idx)
        return read_branch_modes(path, w, branch)

    def modes_at_amp(self, flux: float, dim: int, freq_idx: int, amp_idx: int) -> np.ndarray:
        """(dim, dim) = [branch, j], all branches at one eta (needs all_modes)."""
        path, w = self._locate(flux, dim, freq_idx)
        return read_modes_at_amp(path, w, amp_idx)

    def all_modes(self, flux: float, dim: int, freq_idx: int) -> np.ndarray:
        """(n_amp, dim, dim) = [eta, branch, j] for one drive frequency (needs all_modes)."""
        return self._read(flux, dim, freq_idx, "all_modes")

    def eta_max(self, flux: float) -> dict:
        """eta_max saved by the sweep: {heuristic: (n_dim, n_freq, n_tracked)} for
        self.dims(flux), on the global frequency axis."""
        key = ("eta_max", flux)
        if key not in self._cache:
            dims, n_freq, em = self.dims(flux), self.n_freq(flux), {}
            for i, d in enumerate(dims):
                for path in self._parts[flux][int(d)].values():
                    idx = self._file_freq_index(path)
                    with h5py.File(path, "r") as f:
                        for k, ds in f["results/eta_max"].items():
                            if k.endswith("__idx"):
                                continue
                            if k not in em:
                                em[k] = np.full((len(dims), n_freq, ds.shape[-1]), np.nan)
                            em[k][i, idx] = ds[()]
            self._cache[key] = em
        return self._cache[key]

    def solver(self, flux: float, dim: int) -> dict:
        """Solver diagnostics of one dim, parts merged: per-frequency arrays on the global
        frequency axis; max_steps_used / grid_retries = max, n_clash_resolved = sum,
        timings: 'wall' = slowest part, 'gpu' = sum over parts; device_kind per part."""
        n_freq, out = self.n_freq(flux), {"timings_wall": {}, "timings_gpu": {}, "device_kind": []}
        for path in self._parts[flux][int(dim)].values():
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
        return out

    # ---------------------------------------------------------------- overview ----------
    def status(self) -> list[dict]:
        """Per flux value: requested dims, completed dims, dims with only some parts."""
        req = self.requested_dims()
        rows = []
        for fl, d in self.flux_dirs.items():
            n = self._n_parts[fl]
            done = [dm for dm, p in self._parts[fl].items() if len(p) == n]
            partial = {dm: sorted(p) for dm, p in self._parts[fl].items() if len(p) < n}
            rows.append({"flux": fl, "folder": os.path.basename(d), "requested": len(req),
                         "complete": len(done), "missing": sorted(set(req) - set(done)),
                         "parts_done_of_partial": partial, "freq_parts": n})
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
        print(f"Drive: {dr['hamiltonian']}; eta {dr['eta'][0]:g}..{dr['eta'][-1]:g} "
              f"({len(dr['eta'])} pts); {len(dr['omega_d'])} frequencies, values in units of "
              f"{dr['omega_d_reference']}: {np.round(dr['omega_d_values'], 6).tolist()}")
        print(f"  f_d [GHz] at flux {fl:g}: {np.round(dr['f_d_GHz'], 5).tolist()}")
        print(f"Dims requested ({len(self.requested_dims())}): {self.requested_dims()}")
        print(f"Solver: atol={c['atol']}, rtol={c['rtol']}, max_steps>={c['max_steps']}, "
              f"eigh default={c['default_eigh']} retry={c['retry_eigh']}; tracked branches "
              f"{self.tracked(fl)}; all_modes={c['save_all_modes']} (max dim "
              f"{c['save_all_modes_max_dim'] or 'all'}, {c['modes_dtype']})")
        m = self.meta(fl)
        print(f"Software (dim {int(self.dims(fl)[-1])}): script v{m.get('script_version')}, jax "
              f"{m.get('jax')}, dynamiqs {m.get('dynamiqs')}, eigh {m.get('jax_compat')}, "
              f"{m.get('device_kind')} on {m.get('hostname')}")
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
