"""Check that the active Python environment can run fluxonium_dim_sweep.py.

    python check_env.py                 # anywhere (login node: reports, GPU optional)
    python check_env.py --require-gpu   # what the SLURM job runs first; exit 1 if unusable
    srun -p gpu_devel --gpus=1 -t 10 --pty python check_env.py --require-gpu

Reports package versions, whether JAX sees a GPU, double precision, the eigh mode
(native JAX EighImplementation or the jax_compat host-LAPACK shim for older JAX), runs a
tiny Floquet solve through the same code path as the sweep, and measures the FP64
matrix-multiply throughput of the device. Prints the pip commands for anything missing.
"""
from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))


def ver(pkg: str) -> str | None:
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--require-gpu", action="store_true", help="fail if JAX has no GPU")
    p.add_argument("--skip-solve", action="store_true", help="only check imports")
    a = p.parse_args()

    problems, fixes = [], []
    print(f"python {sys.version.split()[0]} at {sys.executable}")
    print(f"conda env: {os.environ.get('CONDA_DEFAULT_ENV', '-')}")
    if sys.version_info < (3, 10):
        problems.append("Python >= 3.10 needed")

    pkgs = ["numpy", "scipy", "h5py", "qutip", "scqubits", "jax", "jaxlib", "dynamiqs",
            "equinox", "diffrax", "jax-cuda12-plugin", "jax-cuda13-plugin", "matplotlib"]
    vers = {k: ver(k) for k in pkgs}
    for k in pkgs:
        print(f"  {k:18s} {vers[k] or '-- not installed --'}")
    for k in ("numpy", "scipy", "h5py", "qutip", "scqubits", "jax", "jaxlib", "dynamiqs",
              "equinox", "diffrax"):
        if vers[k] is None:
            problems.append(f"{k} missing")
    missing = [k for k in ("h5py", "scqubits", "qutip", "equinox", "diffrax") if vers[k] is None]
    if missing:
        fixes.append("pip install " + " ".join(missing))
    if vers["dynamiqs"] is None:
        fixes.append('pip install "dynamiqs>=0.3.3"')
    if vers["jax"] is None:
        fixes.append('pip install "jax[cuda12]"   # or as in floquet_gpu-tmon/pyproject.toml')
    elif vers["jax-cuda12-plugin"] is None and vers["jax-cuda13-plugin"] is None:
        fixes.append(f'pip install "jax[cuda12]=={vers["jax"]}"   # CUDA plugin for the '
                     f"installed jax {vers['jax']} (does not change jax itself)")

    if vers["jax"] is not None:
        import jax_compat
        mode = jax_compat.install()
        import jax
        jax.config.update("jax_enable_x64", True)
        backend = jax.default_backend()
        devs = jax.devices()
        print(f"JAX backend: {backend}; devices: {devs}")
        print(f"eigh implementation: {mode}"
              + ("  (older JAX: retry of NaN eigh points uses host LAPACK; fine)"
                 if mode != "native" else ""))
        if backend != "gpu":
            msg = "JAX does not see a GPU"
            if a.require_gpu:
                problems.append(msg)
            else:
                print(f"note: {msg} (expected on a login node)")
        else:
            kind = devs[0].device_kind
            print(f"GPU: {kind}")
            if not any(s in kind for s in ("H100", "H200", "B200", "A100", "GH200", "B100")):
                print(f"WARNING: {kind} probably has slow FP64; the sweep runs in double precision")

    if not problems and not a.skip_solve:
        try:
            import numpy as np
            import jax
            import jax.numpy as jnp
            import fluxonium_dim_sweep as fds
            import floquet as ft
            from floquet.compute_floquet import compute_floquet_grid
            from fluxonium_system import TWO_PI, FluxoniumSystem, drive_grid

            s = FluxoniumSystem(TWO_PI * 6, TWO_PI * 0.2, TWO_PI * 8, 0.0, 120)
            der = s.derived()
            grid = drive_grid(der, [0.35], "omega_q", 0.0, 1.0, 3)
            E, n = s.truncated_operators(8, 1e-8)
            model = fds.make_model(E, n, grid, np.arange(1), "sin")
            opts = ft.Options(atol=1e-8, rtol=1e-8, max_steps=30000, amp_chunk=3)
            t = time.time()
            modes, qe = compute_floquet_grid(model, options=opts)
            modes.block_until_ready()
            print(f"tiny Floquet solve: dtype {modes.dtype}, finite "
                  f"{bool(jnp.all(jnp.isfinite(modes)))}, {time.time() - t:.1f} s incl. compile")
            if modes.dtype != jnp.complex128:
                problems.append(f"Floquet modes are {modes.dtype}, expected complex128")
            # FP64 throughput of the device
            m = 2048 if jax.default_backend() == "gpu" else 512
            x = jnp.asarray(np.random.default_rng(0).standard_normal((m, m)) * (1 + 1j))
            f = jax.jit(lambda y: y @ y)
            f(x).block_until_ready()
            t = time.time()
            for _ in range(5):
                r = f(x)
            r.block_until_ready()
            dt = (time.time() - t) / 5
            print(f"complex128 {m}x{m} matmul: {8 * m**3 / dt / 1e12:.2f} TFLOP/s")
        except Exception as e:
            import traceback
            traceback.print_exc()
            problems.append(f"test solve failed: {type(e).__name__}: {e}")

    print("-" * 70)
    if problems:
        print("ENVIRONMENT NOT USABLE:\n  " + "\n  ".join(problems))
        if fixes:
            print("suggested (inside the activated env):\n  " + "\n  ".join(fixes))
        return 1
    print("environment OK")
    if fixes:
        print("for GPU runs also:\n  " + "\n  ".join(fixes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
