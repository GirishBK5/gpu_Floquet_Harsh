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
