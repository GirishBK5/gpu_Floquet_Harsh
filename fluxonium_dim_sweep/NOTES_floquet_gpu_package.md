# Notes: the `floquet_gpu-tmon` package (collaborators' fast Floquet code)

Detailed reference notes written while building `fluxonium_dim_sweep/`. Paths are relative to
`floquet_gpu-tmon/`. Units throughout: angular frequency in 2π·GHz, time in ns.

## 1. What it is

A JAX/dynamiqs (GPU) rewrite of the qutip-based `floquet` package (Xiao displaced-state fit plus
Blais branch analysis; the docstrings still refer to its "transmon tutorial"). It solves Floquet problems of the form

    H(t) = H0 + A cos(ω_d t) H1

on a dense grid of drive frequencies ω_d and amplitudes A, on a GPU. The users are Harsh Babla
(`hkb7`), who wrote the scripts and README, and the Bouchet `pi_sp979` group. There are three
drivers:

| driver | system | H0 | H1 | grid |
|---|---|---|---|---|
| `tmon_batched.py` (+`tmon_config.sh`, `tmon_batched.sh`) | transmon (scqubits, `ncut`=41, 30 levels) | diag eigenenergies − E0 | n in eigenbasis | 22001 ω_d/ω_p ∈ [1.2,10] × 201 ξ² ∈ [0,4]; SLURM array over (ζ, n_g) |
| `ist_batched.py` (+`ist_config.sh`, `ist_batched.sh`) | "IST" = scqubits `Fluxonium` at flux 0.5, cutoff 200, 30 levels; EC=ω0ζ/8, EJ=ηω0/ζ, EL=(1+η)ω0/ζ, η=8α̃/ζ | same | n | 22001 × 251; array over (ζ, α̃) = 205 tasks |
| `bif_ro/bif_ro_batched.py` (+`bif_ro_model.py`, `params.py`) | transmon (15) ⊗ Kerr-cat resonator (40) = **600-dim** | ω_r-dependent coupled H0, diagonalized on device | 1⊗(a†²+a²) | 501 ω_r × 201 photon numbers, ω_d = 2ω_r |

Amplitudes come from `XiSqToAmp`: A = √(ξ²)/|H1₀₁| · |ω01² − ω_d²|/(2ω_d). `ChiacToAmp` (from a
target ac-Stark shift) also exists. `plot.py`/`plot_tmon.ipynb` hold the `FloquetPlot` class:
"jaya_xu" landscapes (1 − overlap² with the displaced state), "blais" landscapes (⟨n⟩), branch and
quasienergy line cuts, and GIF animation via `gifit`.

## 2. Package layout (`floquet/`)

* `options.py` — `Options`: device (falls back to the JAX default), `dq.set_precision("double")`
  (**everything is float64/complex128**), `dq_method = Tsit5(atol, rtol, max_steps)` (defaults
  1e-8, 1e-8, 30000), `dq_options = Options(save_propagators=True, t0=0)`, `amp_chunk` (default 4),
  `fit_freq_chunk`, `default_eigh`/`retry_eigh` ("QR", "JACOBI", None; JACOBI is GPU-only, so it
  falls back to None on CPU), fit options (`fit_range_fraction`, `fit_cutoff`, `overlap_cutoff`).
  `Options` is hashable (`Serializable.__hash__`) because it is passed to `jax.jit` as a **static**
  argument: any change recompiles.
* `model.py` — `Model(eqx.Module)`. Array fields are pytree leaves, traced under jit;
  `hilbert_dim` is static. If H0 is not diagonal it is diagonalized (eigenvectors matched to basis
  states with `linear_sum_assignment`, phase fixed), and everything runs in the H0 eigenbasis:
  `H0_evals`, `H1_tilde = V†H1V`. H0/H1 can depend on frequency, with shape (n_ω, n, n).
  `hamiltonian(ω, A)` returns the **interaction-picture drive term**
  `A cos(ωt) · p[:,None]·H1~·p*[None,:]` with p = exp(iE t), which costs O(N²) and needs no matrix
  exponentials. `mean_excitation` = Σ_i i·|ψ_i|² (the basis index, or the energy rank if H0 was
  diagonalized).
* `compute_floquet.py`
  * `compute_floquet(model, ω, A)` (jit, `options` static): `dq.sepropagator` over one period
    [0,T] gives W(T). Undo the interaction picture: U = e^{−iE T} W(T), in the H0 eigenbasis.
    **Cayley transform**: Hc = i(I+e^{iφ}U)⁻¹(I−e^{iφ}U), symmetrized. This is Hermitian and
    shares U's eigenvectors, so a Hermitian `eigh` replaces the non-Hermitian `eig`. That is fast
    and well-conditioned on GPU, where JAX has no general `eig`. Eigenvalues are recovered as
    diag(V†UV). Quasienergies are −angle/T folded into (−ω/2, ω/2]. The phase of each mode is
    fixed so its largest component is real and positive. Modes are sorted by quasienergy.
    Returns modes at t=0 (rows = modes).
  * `_compute_floquet_grid` (jit): `vmap` over all drive frequencies × `lax.map(..., batch_size=
    amp_chunk)` over the amplitude rows. That makes one compiled program for the whole
    (ω_d, A) grid, run as vmapped chunks of `n_ω × amp_chunk` simultaneous ODE solves. Returns
    (n_ω, n_A, N, N) modes and (n_ω, n_A, N) quasienergies, which **stay on the device**.
  * `compute_floquet_grid`: runs the grid, then finds points with NaNs (JAX's GPU `eigh` for
    N>32 occasionally fails silently) and recomputes only those, sequentially, with
    `retry_eigh="JACOBI"`. It raises `FloatingPointError` if they are still bad.
* `floquet.py`
  * `_branch_steps` (jit): `lax.scan` over amplitudes. At every step it takes |overlaps| between
    the modes at a−1 (bare states for a=0) and at a, then their argmax and `mean_excitation`, for
    all ω at once, on the device.
  * `FloquetAnalysis.branch_analysis`: where the argmax is not one-to-one (`_clashes`), it redoes
    that step on the host with scipy `linear_sum_assignment(−|ovl|)`. It then follows branches
    through the steps (`order[w,a,i]` = mode index on branch i) and returns branch-ordered
    `avg_excitation` and quasienergies.
  * `identify_floquet_modes`, `run()`: Xiao displaced-state analysis, iterated over amplitude
    ranges (`fit_range_fraction`); returns `bare_state_overlaps`, `fit_data`,
    `displaced_state_overlaps`, `intermediate_displaced_state_overlaps`, `quasienergies`,
    `avg_excitation`, and optionally `floquet_modes`.
* `displaced_state.py` — `DisplacedState(Fit)`: a polynomial in scaled (ω_d, A) ∈ [−1,1] for the
  displaced state |ñ⟩ = |n⟩ + Σ c ω^k0 A^k1 |l⟩, without the A⁰ terms. Least-squares fit on the
  device. `fit_freq_chunk` gives an *online* fit: a running QR accumulated over frequency chunks,
  which also works on h5py datasets, so the full mode array never sits in RAM. Masked points are
  zero rows, so shapes stay fixed and nothing recompiles.
* `amplitude_converters.py` — `XiSqToAmp`, `ChiacToAmp`.
* `utils/file_io.py` — `Serializable` (h5py round trip of classes), `open_h5_for_writing` with
  pre-allocated chunked datasets that are filled batch by batch. `utils/parallel.py` — a pathos
  map (not used in the GPU path).

## 3. The speed-up techniques (why it is fast)

1. **GPU + JIT (XLA)**: one compiled program per array shape. They found JIT gives orders of
   magnitude at small N. At large N the matmul cost dominates.
2. **Vectorization (`vmap`) over drive frequencies and chunks of amplitudes**: hundreds or
   thousands of independent ODE solves run as one batched solve. `lax.map(batch_size=amp_chunk)`
   bounds memory.
3. **Interaction picture w.r.t. diagonal H0**: the large diagonal energies (which would force tiny
   steps) are removed analytically. H_I(t) is built in O(N²) from phases. With a nearly banded
   drive operator (n in the eigenbasis), the remaining dynamics are slow, so far fewer Tsit5 steps
   are needed.
4. **Propagator over a single period** (`sepropagator`, one save point at T) instead of
   per-state evolution.
5. **Cayley transform → Hermitian eigh** instead of a general eig of U. On GPU at large N this
   beats diagonalizing U directly (README benchmark). The Sambe/Shirley-space solver was always
   slower, so it is not used.
6. **Data stays on the device**: modes are never copied to the host for the branch analysis. Only
   small derived arrays come back. Host fix-ups happen only where needed (argmax clashes, NaN
   eigh points).
7. **Batching over frequencies on the SLURM side**: frequencies are split into batches of
   `FREQS_PER_BATCH`, each a `Model` with the same shape, so one compile is reused. Only the
   last, ragged batch costs an extra compile. Results stream into pre-allocated chunked HDF5
   datasets, written to node-local `/tmp` first and copied to project space with
   `cp` → `.partial` → `mv`.
8. **SLURM arrays over the device parameters** (ζ, n_g / ζ, α̃): 1 GPU per task, on partitions
   `gpu_b200,gpu_h200,gpu_h100`, which are the FP64-capable GPUs. `XLA_PYTHON_CLIENT_PREALLOCATE=
   false` stops JAX from reserving 75 % of GPU memory and several GB of host RAM. Environment: `uv`
   (`module load uv; uv run python ...`) with pinned versions (jax 0.9.2 cuda13, dynamiqs 0.3.3,
   equinox 0.13.6, diffrax 0.7.2, qutip 5.2.3, Python ≥ 3.14).
9. **Online/chunked displaced-state refit** (QR accumulation) over the full frequency range, read
   chunk by chunk from HDF5.

README benchmark conclusions: dynamiqs ≥ qutip on CPU and much faster on GPU; Cayley beats
diagonalizing the propagator at large N on GPU; Sambe is never worth it; H200 ≈ B200; all
methods agree to numerical precision.

## 4. Things to be careful about (found while testing)

* Exceeding `max_steps` **raises a runtime error and kills the whole grid** (Equinox runtime
  error / "INTERNAL: CpuCallback error"). `fluxonium_dim_sweep.py` therefore first probes the
  step count at the largest amplitude and sets `max_steps` with headroom.
* The installed `jax 0.6.2` (gbk_local_copy env) is too old: `jax.lax.linalg.EighImplementation`
  needs jax ≥ ~0.9. Use the pinned uv environment.
* `Model.hamiltonian` hard-codes a **cos** drive. The qutip code (`get_floquet_overlaps`) uses
  **sin**, so the t=0 Floquet modes differ (sin-drive modes = cos-drive modes at t=−T/4).
  `FluxoniumModel` in `fluxonium_dim_sweep.py` makes the drive selectable.
* The branch fix-up uses `linear_sum_assignment(−|ovl|)`, while `misc_func.max_overlap_idx` uses
  −|ovl|². These are identical whenever the argmax is one-to-one. They can differ only at
  clashes, and `fluxonium_dim_sweep.py` uses |ovl|² to match the qutip code.
* On a CPU, for small N (≤ 20), qutip `FloquetBasis` is faster than the JAX path: the vmapped
  adaptive solver steps all batch members in lockstep. The JAX path is built for GPUs and large
  batches.
* Accuracy check (fluxonium EJ=6, EC=0.2, EL=8 GHz, ω_d=0.35ω_q, η ≤ 4; dims 10 and 20):
  JAX at atol=rtol=1e-8 agrees with JAX at 1e-11 to 4e-6 rad/ns in quasienergy and 2e-4 in ⟨N⟩.
  **qutip at rtol=1e-6 (the old setting) is off by up to 3e-3 rad/ns and 0.16 in ⟨N⟩.** qutip at
  1e-10 converges onto the JAX result.
