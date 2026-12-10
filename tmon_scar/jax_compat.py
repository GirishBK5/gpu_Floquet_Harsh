"""Compatibility of the `floquet` package with older JAX (e.g. gbk_conda_env: jax 0.6.2).

floquet/compute_floquet.py does

    from jax.lax.linalg import eigh as lax_eigh, EighImplementation
    ...
    prop_evecs, _ = lax_eigh(H, implementation=EighImplementation[eigh_impl])

`EighImplementation` (and the `implementation=` argument) only exist in newer JAX (the
collaborators pin jax 0.9.2). It is used for the *retry* of the rare points where the GPU
eigensolver silently returns NaN (Options.retry_eigh, default "JACOBI"), and optionally
for Options.default_eigh.

`install()` must be called BEFORE `import floquet`. With a JAX that has
EighImplementation it does nothing. Otherwise it adds a stand-in enum to jax.lax.linalg
and wraps jax.lax.linalg.eigh so that

    implementation=None              -> JAX's own eigh (unchanged; the normal path)
    implementation=QR / JACOBI / ... -> LAPACK eigh on the host (numpy, via
                                        jax.pure_callback), i.e. a different and very
                                        robust eigensolver, which is what the retry needs.

Nothing else in the package or in fluxonium_dim_sweep.py needs a newer JAX.
"""
from __future__ import annotations

import enum

import numpy as np

_MODE: str | None = None


def install() -> str:
    """Make `from jax.lax.linalg import EighImplementation` work. Returns the mode:
    'native' (JAX has it) or 'host-lapack-shim'."""
    global _MODE
    if _MODE is not None:
        return _MODE

    import jax
    import jax.lax.linalg as linalg
    import jax.numpy as jnp

    if hasattr(linalg, "EighImplementation"):
        _MODE = "native"
        return _MODE

    class EighImplementation(enum.Enum):  # stand-in with the names floquet uses
        QR = "QR"
        JACOBI = "JACOBI"
        QDWH = "QDWH"

    jax_eigh = linalg.eigh

    def _host_eigh(a):
        a = np.asarray(a)
        w, v = np.linalg.eigh(a)  # LAPACK zheevd / dsyevd, eigenvalues ascending
        return v.astype(a.dtype), w.astype(np.real(a).dtype)

    def eigh(x, *, implementation=None, **kwargs):
        """jax.lax.linalg.eigh with the newer `implementation=` keyword. Returns (v, w)."""
        if implementation is None:
            return jax_eigh(x, **kwargs)
        x = jnp.asarray(x)
        if kwargs.get("lower", True) is False or kwargs.get("subset_by_index") is not None:
            raise NotImplementedError("host eigh shim supports lower=True, full spectrum only")
        x = 0.5 * (x + jnp.conj(jnp.swapaxes(x, -1, -2)))  # symmetrize_input
        out = (jax.ShapeDtypeStruct(x.shape, x.dtype),
               jax.ShapeDtypeStruct(x.shape[:-1], jnp.real(x).dtype))
        return jax.pure_callback(_host_eigh, out, x, vmap_method="sequential")

    linalg.EighImplementation = EighImplementation
    linalg.eigh = eigh
    _MODE = "host-lapack-shim"
    return _MODE


def mode() -> str:
    return _MODE or "not installed"
