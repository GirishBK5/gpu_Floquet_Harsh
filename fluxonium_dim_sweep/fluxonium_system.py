"""Fluxonium system construction for the Hilbert-space-size (truncation) sweep.

Pure numpy / scipy / scqubits (no JAX), so the analysis notebook can import it
without a GPU stack.

Conventions (identical to simple_floquet/code/rf_squid_trial.ipynb and misc_func.py):
    * Energies are angular frequencies in units of 2*pi*GHz, times in ns.
      EJ, EC, EL are passed in 2*pi*GHz (e.g. EJ = 6 * 2*pi).
    * scqubits Fluxonium: H = 4 EC n^2 + EL phi^2 / 2 - EJ cos(phi + 2 pi flux),
      flux in units of Phi_0, harmonic-oscillator basis of size `cutoff`.
    * The full cutoff x cutoff Hamiltonian is diagonalized ONCE. A truncation of size
      `dim` keeps the `dim` lowest eigenstates:
          H0   = diag(E_0 ... E_{dim-1})              (not shifted, as in the notebook)
          n_op = V[:, :dim]^dag  n  V[:, :dim]
    * Drive: H(t) = H0 + eps * n_op * sin(omega_d t)   (sin, as in get_floquet_overlaps)
    * eta <-> eps conversion (misc_func.eta_to_eps):
          eps = |eta * (omega_d^2 - omega_p^2) / omega_d| / n_zpf
      with omega_p = sqrt(8 EC V''(phi_min)), phi_zpf = (2 EC / V''(phi_min))^(1/4),
      n_zpf = 1 / (2 phi_zpf), all at the device's flux (phi_min is the global minimum of
      the potential at that flux).
    * Alternative circuit parametrization (circuit_from_gamma_beta): beta = EJ/EL,
      omega_0 = sqrt(8 EC EL (1+beta)) (= omega_p at flux 0), gamma_0 = sqrt(8 EL (1+beta)/EC).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
import scqubits as scq
from scipy.optimize import minimize_scalar

TWO_PI = 2.0 * np.pi


# ----------------------------------------------------------------------------------------
# Classical potential helpers (copied from rf_squid_trial.ipynb, cell 1)
# ----------------------------------------------------------------------------------------
def fluxonium_phi_min(EJ: float, EL: float, flux: float) -> float:
    """Global minimum of V = EL phi^2/2 - EJ cos(phi + 2 pi flux).

    EL phi_min = -EJ sin(...) => |phi_min| <= EJ/EL, so a coarse grid over that range
    finds the global well, which is then refined.
    """
    phi_ext = TWO_PI * flux

    def V_(phi):
        return 0.5 * EL * phi**2 - EJ * np.cos(phi + phi_ext)

    bound = EJ / EL + 0.1
    phi_coarse = np.linspace(-bound, bound, 2001)
    phi0 = phi_coarse[np.argmin(V_(phi_coarse))]
    dphi = phi_coarse[1] - phi_coarse[0]
    result = minimize_scalar(
        V_, bounds=(phi0 - dphi, phi0 + dphi), method="bounded", options={"xatol": 1e-12}
    )
    return float(result.x)


def fluxonium_V_deriv(n: int, phi: float, EJ: float, EL: float, flux: float) -> float:
    """n-th derivative of V = EL phi^2/2 - EJ cos(phi + 2 pi flux) w.r.t. phi."""
    dV = -EJ * np.cos(phi + TWO_PI * flux + n * np.pi / 2)
    if n == 0:
        dV += 0.5 * EL * phi**2
    elif n == 1:
        dV += EL * phi
    elif n == 2:
        dV += EL
    return float(dV)


def fluxonium_g_n(n: int, EJ: float, EC: float, EL: float, flux: float) -> float:
    """g_n = phi_zpf^n V^(n)(phi_min) / n!,  phi_zpf = (2 EC / V''(phi_min))^(1/4)."""
    phi_min = fluxonium_phi_min(EJ, EL, flux)
    Vpp = fluxonium_V_deriv(2, phi_min, EJ, EL, flux)
    phi_zpf = (2 * EC / Vpp) ** 0.25
    return phi_zpf**n * fluxonium_V_deriv(n, phi_min, EJ, EL, flux) / math.factorial(n)


# ----------------------------------------------------------------------------------------
# (omega_0, gamma_0, beta) parametrization of the circuit
# ----------------------------------------------------------------------------------------
def circuit_from_gamma_beta(omega0: float, gamma0: float, beta: float) -> tuple[float, float, float]:
    """(EJ, EC, EL) of the fluxonium with

        beta    = EJ / EL
        omega_0 = sqrt(8 EC EL (1 + beta)) = sqrt(8 EC (EL + EJ))   plasma frequency at flux 0
        gamma_0 = sqrt(8 EL (1 + beta) / EC) = sqrt(8 (EL + EJ) / EC)

    i.e. EC = omega_0 / gamma_0, EL = omega_0 gamma_0 / (8 (1 + beta)), EJ = beta EL.
    The energies come out in the units of omega0 (GHz in, GHz out; 2*pi*GHz in, 2*pi*GHz out).
    """
    if omega0 <= 0 or gamma0 <= 0 or beta < 0:
        raise ValueError(f"need omega0 > 0, gamma0 > 0, beta >= 0 (got {omega0}, {gamma0}, {beta})")
    EC = omega0 / gamma0
    EL = omega0 * gamma0 / (8.0 * (1.0 + beta))
    EJ = beta * EL
    return EJ, EC, EL


# ----------------------------------------------------------------------------------------
# Drive-strength conversion (misc_func.py / helper_funcs.py)
# ----------------------------------------------------------------------------------------
def eta_to_eps(w_d, w_s, eta, n_zpf):
    return np.absolute(eta * (w_d**2 - w_s**2) / w_d) / n_zpf


def eps_to_eta(w_d, w_s, eps, n_zpf):
    return np.absolute(w_d * eps / (w_d**2 - w_s**2)) * n_zpf


# ----------------------------------------------------------------------------------------
# The system
# ----------------------------------------------------------------------------------------
@dataclass
class FluxoniumSystem:
    """Fully diagonalized fluxonium, from which truncations of any size are taken.

    Parameters (all energies in 2*pi*GHz):
        EJ, EC, EL: fluxonium energies.
        flux: external flux in units of Phi_0 (scqubits convention).
        cutoff: harmonic-oscillator basis size used for the full diagonalization.
    """

    EJ: float
    EC: float
    EL: float
    flux: float
    cutoff: int
    # filled by __post_init__
    evals: np.ndarray = field(init=False, repr=False)      # (cutoff,)
    evecs: np.ndarray = field(init=False, repr=False)      # (cutoff, cutoff), columns
    n_op_osc: np.ndarray = field(init=False, repr=False)   # charge op, oscillator basis

    def __post_init__(self):
        fl = scq.Fluxonium(
            EJ=self.EJ, EC=self.EC, EL=self.EL, flux=self.flux,
            cutoff=self.cutoff, truncated_dim=min(10, self.cutoff),
        )
        H = np.asarray(fl.hamiltonian())
        self.n_op_osc = np.asarray(fl.n_operator())
        # identical to the notebook: [D, V] = np.linalg.eigh(H_op)
        self.evals, self.evecs = np.linalg.eigh(H)

    # ---------------- truncation ----------------
    def truncated_operators(self, dim: int, tidy_tol: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """(H0 eigenvalues of the kept states, charge operator in that eigenbasis).

        Returns:
            E: shape (dim,), the lowest `dim` eigenvalues (not ground-shifted).
            n: shape (dim, dim) complex, V[:, :dim]^dag n V[:, :dim].
        tidy_tol > 0 zeroes |entries| < tidy_tol, as misc_func.tidy (default 1e-8 there).
        """
        if dim > self.cutoff:
            raise ValueError(f"dim={dim} exceeds the oscillator cutoff={self.cutoff}")
        Vi = self.evecs[:, :dim]
        n = Vi.conj().T @ self.n_op_osc @ Vi
        E = self.evals[:dim].copy()
        if tidy_tol > 0:
            n = n.copy()
            n[np.abs(n) < tidy_tol] = 0
            # the notebook also tidies diag(E): zero only |E| < tol
            E[np.abs(E) < tidy_tol] = 0
        return E, n

    # ---------------- derived parameters ----------------
    def derived(self) -> dict:
        """Static characterization of the device (all angular, 2*pi*GHz)."""
        D = self.evals
        phi_min = fluxonium_phi_min(self.EJ, self.EL, self.flux)
        Vpp = fluxonium_V_deriv(2, phi_min, self.EJ, self.EL, self.flux)
        phi_zpf = (2 * self.EC / Vpp) ** 0.25
        n_zpf = 1 / (2 * phi_zpf)
        omega_p = np.sqrt(8 * self.EC * Vpp)
        return {
            "omega_q": D[1] - D[0],
            "omega_12": D[2] - D[1],
            "alpha": D[2] + D[0] - 2 * D[1],
            "E0": D[0],
            "phi_min": phi_min,
            "Vpp": Vpp,
            "omega_p": omega_p,
            "phi_zpf": phi_zpf,
            "n_zpf": n_zpf,
            "gamma": 8 * n_zpf / phi_zpf,                            # = sqrt(8 Vpp / EC)
            "gamma_0": np.sqrt(8 * (self.EL + self.EJ) / self.EC),
            "beta": self.EJ / self.EL,
            "omega_0": np.sqrt(8 * self.EC * (self.EL + self.EJ)),       # = omega_p at flux 0
            "g3": fluxonium_g_n(3, self.EJ, self.EC, self.EL, self.flux),
            "g4": fluxonium_g_n(4, self.EJ, self.EC, self.EL, self.flux),
            "omega_L": np.sqrt(8 * self.EL * self.EC),                # oscillator-basis freq
        }

    def params(self) -> dict:
        return {"EJ": self.EJ, "EC": self.EC, "EL": self.EL, "flux": self.flux,
                "cutoff": self.cutoff}


def convergence_check(system: FluxoniumSystem, dim_max: int, cutoff_check: int) -> dict:
    """Compare the lowest dim_max levels / charge matrix elements against a larger cutoff.

    Eigenvector signs are arbitrary, so |n_ij| is compared. Returns max deviations, both
    globally and as a function of the number of levels kept (on a coarse grid).
    """
    ref = FluxoniumSystem(system.EJ, system.EC, system.EL, system.flux, cutoff_check)
    E1, n1 = system.truncated_operators(dim_max)
    E2, n2 = ref.truncated_operators(dim_max)
    dE = np.abs(E1 - E2)
    dn = np.abs(np.abs(n1) - np.abs(n2))
    levels = np.unique(np.clip(np.linspace(1, dim_max, 25).astype(int), 1, dim_max))
    return {
        "cutoff_check": cutoff_check,
        "max_abs_dE": float(dE.max()),
        "max_abs_dn": float(dn.max()),
        "levels": levels,
        "max_abs_dE_below": np.array([dE[:k].max() for k in levels]),
        "max_abs_dn_below": np.array([dn[:k, :k].max() for k in levels]),
    }


OMEGA_D_REFERENCES = ("omega_q", "omega_p", "GHz")


def drive_grid(derived: dict, omega_d_values, omega_d_reference: str,
               eta_start: float, eta_end: float, eta_num: int) -> dict:
    """Drive frequencies and amplitudes.

    omega_d = value * derived[omega_d_reference]   for reference 'omega_q' or 'omega_p'
    omega_d = 2 pi * value                          for reference 'GHz' (value = f_d in GHz)
    eps[a, w] = eta_to_eps(omega_d[w], omega_p, eta[a], n_zpf)   -> shape (n_amp, n_freq)

    Returns omega_d_values (as given), omega_d (2 pi GHz), omega_d / omega_q,
    omega_d / omega_p, f_d_GHz, eta, epsilon.
    """
    values = np.atleast_1d(np.asarray(omega_d_values, dtype=float))
    if omega_d_reference not in OMEGA_D_REFERENCES:
        raise ValueError(f"omega_d_reference must be one of {OMEGA_D_REFERENCES}")
    if omega_d_reference == "GHz":
        omega_d = TWO_PI * values
    else:
        omega_d = values * derived[omega_d_reference]
    if np.any(omega_d <= 0):
        raise ValueError("drive frequencies must be > 0")
    eta = np.linspace(eta_start, eta_end, eta_num)
    eps = np.stack(
        [eta_to_eps(w, derived["omega_p"], eta, derived["n_zpf"]) for w in omega_d], axis=-1
    )
    return {"omega_d_values": values, "omega_d": omega_d,
            "omega_d_over_omega_q": omega_d / derived["omega_q"],
            "omega_d_over_omega_p": omega_d / derived["omega_p"],
            "f_d_GHz": omega_d / TWO_PI, "eta": eta, "epsilon": eps}
