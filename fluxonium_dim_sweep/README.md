# Fluxonium Floquet branch analysis vs Hilbert-space size (GPU, Bouchet)

GPU version of the "compare diff dim" study in `simple_floquet/code/rf_squid_trial.ipynb`, extended
to sweeps over flux and drive frequency. It uses the collaborators' `floquet` package (parent
directory) for the Floquet solve and the branch analysis. See `NOTES_floquet_gpu_package.md` for
how that package works.

| file | what |
|---|---|
| `fluxonium_dim_sweep_config.sh` | **all parameters**: run name, device, flux values, dims, drive frequencies, solver, output, SLURM split, environment |
| `fluxonium_dim_sweep.sh` | SLURM job script; `bash` it to submit itself as an array |
| `fluxonium_dim_sweep.py` | main script: builds the fluxonium, solves the Floquet problem for every truncation `dim`, branch analysis, writes `dim_XXXX.h5` |
| `plot_fluxonium_dim_sweep.ipynb` | loads a data folder and makes all plots, each with a drive-frequency slider (no JAX needed) |
| `check_env.py` | checks that a Python environment can run the sweep (the job runs it first) |
| `jax_compat.py` | lets the `floquet` package run on older JAX (e.g. jax 0.6.2 in `gbk_conda_env`) |
| `fluxonium_system.py` | fluxonium construction, truncation, η↔ε, drive grid, convergence check (numpy/scqubits) |
| `analysis_utils.py` | η_max heuristics (ported from `p011`), `Sweep` (reads a whole data folder) |
| `validate_against_qutip.py` | PC check: this pipeline vs qutip `FloquetBasis` at a small dim |

## Physics (defaults = the rf_squid_trial device)

* Fluxonium EJ = 6, EC = 0.2, EL = 8 GHz (×2π). For each flux value it is diagonalized once in a
  `cutoff = 1000` oscillator basis. For a truncation `dim` the lowest `dim` eigenstates are kept:
  H0 = diag(E_0…E_{dim−1}), n = V_dim† n V_dim.
  A convergence check against `cutoff + 250` is stored in every file. For this device the lowest
  600 levels are converged to ~1e-11 already at cutoff 700.
* Drive: H(t) = H0 + ε n sin(ω_d t), ε = |η(ω_d² − ω_p²)/ω_d| / n_zpf, η ∈ linspace(0, 4, 201).
  ω_d is given as a multiple of ω_q (default, 0.35 as in rf_squid_trial), of ω_p, or in GHz
  (`OMEGA_D_REFERENCE`). These are exactly the old notebook's conventions; ε, ω_d, H0 and |n| were
  checked against its saved npz files.
* Branch analysis (Blais): the branch b mode at each η is the one with maximum overlap with
  branch b at the previous η (one-to-one, Hungarian on |overlap|²). ⟨N⟩_b = Σ_j j |⟨j|b̃⟩|².
* Default dims: `5:150:5, 160:300:10, 325:600:25` (57 sizes).

## Setting up a sweep: `fluxonium_dim_sweep_config.sh`

* **Every submission gets its own data folder**, named after the SLURM job name and the array
  job id:
  ```
  floquet_gpu-tmon/output_data/<RUN_NAME>/<job name>_<array job id>/
      sweep_info.json    everything about the sweep (device, lists, solver, array layout, job, code)
      config.sh          the parameters, frozen at submission (the jobs source it)
      code/              copy of floquet/ + fluxonium_dim_sweep/ that the jobs run,
                         with git_info.txt (commit + diff) and SHA256SUMS
      submissions.log    one line per submission / resume
      EL8.000_EJ6.000_EC0.200_F<flux>/dim_XXXX.h5 (+ run_manifest.json)
  ```
  The job name is `#SBATCH --job-name` in `fluxonium_dim_sweep.sh` (`flx_dimsweep`) or
  `--job-name=...` / `-J ...` at submission. Submitting the same parameters again (e.g. after a
  code change) therefore never overwrites or mixes with an older run, and the folder records
  exactly which code produced it. `RUN_NAME` only groups related submissions; `SAVE_ROOT` moves
  `output_data`.
* `FLUX_VALUES`, `DIMS`, `OMEGA_D_VALUES` take a list *spec*: comma-separated values and
  inclusive `start:stop:step` ranges, e.g. `FLUX_VALUES="0:0.5:0.05"`,
  `OMEGA_D_VALUES="0.2:0.5:0.01,0.35"`.
* Array tasks (one GPU each) per flux value = `FREQ_TASKS` × `DIM_TASKS`:
  * `DIM_TASKS` (default 8): the dims are split with a dim³-balanced greedy assignment, so the
    biggest dims get separate tasks. One dim cannot be split, so the task holding dim 600 sets
    the wall time.
  * `FREQ_TASKS` (default 1): the drive frequencies are split into this many parts
    (interleaved: part k gets frequencies k, k+FREQ_TASKS, …, which balances the cost). Each part
    writes its own files `dim_XXXX_fpartKKKofNNN.h5`; the notebook merges them. Use it when one
    task cannot do all frequencies of dim 600 in the time limit:
    task time ≈ (time per frequency at dim 600) × n_freq / FREQ_TASKS.
  * Within a task, its frequencies are solved in batches on the GPU (cost ~linear in their
    number, memory constant).
  * Array index = (flux_idx × FREQ_TASKS + freq_task) × DIM_TASKS + dim_task.
* `SAVE_ALL_MODES=true` (default now) also stores the Floquet modes of **all** branches.
  `SAVE_ALL_MODES_MAX_DIM` limits it to small dims (0 = all) and `MODES_DTYPE` sets the precision.
  The size is Σ dim² × 201 × 8 B ≈ **6 GB per (flux, drive frequency)** for the default dims;
  `--dry-run` prints the total for the run.

## Environment (`gbk_conda_env`)

The jobs `conda activate gbk_conda_env` (`ENV_MODE=conda`, `CONDA_ENV` in the config). The sweep
needs `jax` with CUDA, `dynamiqs`, `equinox`, `diffrax`, `qutip`, `scqubits`, `h5py`.

Your env (judging from the local copy `gbk_local_copy`) has jax 0.6.2 and dynamiqs 0.3.4. Both
dynamiqs 0.3.4 and your `blueprint` package require `jax<0.7`, so **don't upgrade jax**.
`jax_compat.py` makes the collaborators' code run on jax 0.6.2. The only thing missing for GPUs is
the CUDA plugin of the same jax version:

```bash
module load miniconda && conda activate gbk_conda_env
python check_env.py                       # lists versions and the exact pip command needed, e.g.
pip install "jax[cuda12]==0.6.2"          # adds jax-cuda12-plugin/pjrt only; jax stays 0.6.2
srun -p gpu_devel --gpus=1 -t 15 --pty python check_env.py --require-gpu   # check on a GPU
```

Alternatively, `ENV_MODE=uv` uses the collaborators' pinned environment (jax 0.9.2):
`cd floquet_gpu-tmon && module load uv && uv sync --frozen` once.

## Running on Bouchet

```bash
cd floquet_gpu-tmon/fluxonium_dim_sweep
# edit fluxonium_dim_sweep_config.sh (RUN_NAME, FLUX_VALUES, OMEGA_D_VALUES, FREQ_TASKS, ...)
bash fluxonium_dim_sweep.sh --dry-run    # prints the plan: fluxes, frequencies, dims, array size, output size
bash fluxonium_dim_sweep.sh              # submits; prints "DATA FOLDER (give this to the notebook): ..."
bash fluxonium_dim_sweep.sh --resume <data folder>   # finish it after a timeout / preemption / failure
```
* Always submit with `bash`, not `sbatch` (a direct `sbatch` job stops with a message).
* Extra sbatch options can be appended, e.g. `bash fluxonium_dim_sweep.sh --time=1-00:00:00 -J flx_long`.
* Quick test first:
  `RUN_NAME=test DIMS="10,100,300" DIM_TASKS=1 bash fluxonium_dim_sweep.sh --partition=gpu_devel --time=02:00:00`
* The jobs read the parameters from the data folder's `config.sh` and run the code in its `code/`
  folder, so the config and the code can be edited (for the next run) while jobs are queued.
* `--resume <data folder>` resubmits that sweep with its own frozen parameters and code; completed
  files are skipped. New logs get the new job id; the data stay in the same folder.
* Every job first runs `check_env.py --require-gpu`, so an environment problem fails in seconds.
* Logs go to `out/<job name>_<array job id>/output-…_<task>.txt` and
  `err/<job name>_<array job id>/errors-…_<task>.txt` (next to the script). The array is
  submitted on hold and released once these folders exist, because SLURM does not create them.
  Each finished dim prints a line with timings, the ODE step count,
  `max_steps`, memory and η_max; with several frequency batches there is a progress line per batch.
* Only H100/H200/B200 partitions are requested, because the solver runs in float64 and the other
  GPUs are slow in FP64.
* Plot: open `plot_fluxonium_dim_sweep.ipynb` and set `DATA_DIR` to the data folder; nothing else
  is needed. Every plot has a drive-frequency slider (`ipywidgets`); `FLUX` picks the flux point of
  the detailed sections. `USE_SLIDERS=False` (or `FLX_SLIDERS=0`) draws static plots at
  `FREQ_IDX`, e.g. for exporting to html/pdf. The notebook copy inside a data folder
  (`code/fluxonium_dim_sweep/`) finds its data folder by itself.

## Speed-ups used

* JIT plus `vmap` over a batch of drive frequencies and chunks of amplitudes. Automatic sizing puts
  ≈ 32·600²/dim² propagators in flight, amplitudes first: all 201 amplitudes for dim ≲ 240,
  32 at dim 600. All frequency batches have the same shape (the last is padded), so each dim
  compiles once.
* Interaction picture (no stiff diagonal), Cayley + Hermitian `eigh`, NaN-eigh retry (Jacobi on
  new JAX, host LAPACK on old JAX).
* Branch overlaps for all amplitudes computed on the device. Only small arrays go to the host;
  `all_modes` are streamed to the file batch by batch.
* One full diagonalization per flux reused for all dims. Dims are split over GPUs by a
  dim³-balanced greedy assignment. Each task runs its largest dim first and frees JAX caches
  between dims.
* ODE step probe at the strongest drive of every frequency, so `max_steps` is set automatically.
  Exceeding it would otherwise crash the whole grid. Failed solves are retried with `max_steps`
  doubled.

## Output: `dim_XXXX.h5` (one per truncation size, flux value and frequency part)

With `FREQ_TASKS > 1` the files are `dim_XXXX_fpartKKKofNNN.h5` and each holds only its
frequencies; `drive/freq_index` gives their index in the full sorted list of drive frequencies
(the arrays below then have n_freq = that part's count). Read a data folder with
`analysis_utils.Sweep`, which merges the parts and always uses the global frequency index:

```python
from analysis_utils import Sweep
sw = Sweep("<data folder>"); sw.describe()
sw.fluxes, sw.dims(flux), sw.f_d_GHz(flux), sw.eta, sw.system(flux), sw.drive(flux), sw.config(flux)
sw.avg_n(flux, dim, freq_idx)                      # (n_amp, dim)
sw.branch_modes(flux, dim, freq_idx, branch)       # (n_amp, dim) = <j|branch>
sw.eta_max(flux)                                   # {heuristic: (n_dim, n_freq, n_tracked)}
sw.solver(flux, dim), sw.status()
```

Attributes: `config_json` (all CLI arguments), `meta_json` (versions, GPU, node, SLURM ids, conda
env, eigh mode, data folder, code id), `created`, `dim`, `freq_task_id`, `freq_tasks`,
`complete`. Each flux folder also has `run_manifest.json` (dim split, frequency split, file names).

| group/dataset | shape | meaning |
|---|---|---|
| `system/{EJ,EC,EL,flux,cutoff}` | | inputs (2π·GHz) |
| `system/{omega_q,alpha,omega_p,phi_min,Vpp,phi_zpf,n_zpf,gamma,gamma_0,beta,g3,g4,omega_L,E0,omega_12}` | | derived |
| `system/evals_full` | (cutoff,) | all eigenvalues of the full diagonalization |
| `drive/{omega_d_values,omega_d_reference,omega_d,f_d_GHz,omega_d_over_omega_q,omega_d_over_omega_p,eta,epsilon}` | ε: (n_amp, n_freq) | drive grid (this file's frequencies) |
| `drive/{freq_index,n_freq_total}` | (n_freq,) | global index of each frequency; total number of frequencies |
| `truncation/{dim,H0_evals,charge_op}` | (dim,), (dim,dim) | exact operators simulated |
| `results/avg_n` | (n_freq, n_amp, dim) | ⟨N⟩ of branch b vs η |
| `results/quasienergies` | (n_freq, n_amp, dim) | branch-ordered, in (−ω_d/2, ω_d/2] |
| `results/branch_order` | (n_freq, n_amp, dim) | index of branch b's mode among the quasienergy-sorted modes |
| `results/tracked_modes` | (n_freq, n_amp, n_tracked, dim) c128 | Floquet modes (t=0) of `TRACKED_BRANCHES` |
| `results/all_modes` | (n_freq, n_amp, dim, dim) c64 | `[freq, η, branch, level j]` = ⟨j\|b̃⟩, if `SAVE_ALL_MODES` |
| `results/eta_max/<heuristic>` | (n_freq, n_tracked) | η_max (and `__idx`) for each heuristic |
| `solver/*` | | per-frequency probe steps, max_steps, retries, clash fix-ups; batches; chunks; timings |
| `convergence/*` | | cutoff convergence of levels / charge matrix |

`analysis_utils.read_branch_modes(path, freq_idx, branch)` and `read_modes_at_amp(...)` read
pieces of `all_modes` without loading the whole array.

## Validation

On CPU locally:
* Operators and drive grid reproduce the saved `rf_squid_trial` npz files to 1e-12.
* dims 10 and 20 against a tight JAX run (1e-11) and qutip at rtol 1e-10: JAX at the default
  1e-8 is accurate to 4e-6 in quasienergy and 2e-4 in ⟨N⟩. The old qutip setting (rtol 1e-6) is
  off by up to 3e-3 and 0.16, so small differences from the old data are expected and come from
  qutip.
* Branch-collision η_max at dims 5–40 reproduces the values read by hand in the notebook.
* jax 0.6.2 + dynamiqs 0.3.4 (your env, with `jax_compat`) and jax 0.9.2 + dynamiqs 0.3.3 (the
  collaborators' pins) agree to ~1e-12, with identical branch assignment.
* Several frequencies in padded batches agree with single-frequency runs to ~1e-14. The host-LAPACK
  eigh fallback agrees with the default eigh to ~1e-13.
* `all_modes` reproduce `avg_n` to complex64 precision.
* Frequencies split over 2 jobs (`FREQ_TASKS=2`) and merged by `Sweep` agree with a single-job run
  to ~1e-11 (identical branch assignment, η_max and solver diagnostics).
* The SLURM script was tested with stand-ins for sbatch/scontrol/module/conda: new data folder per
  submission, frozen parameters and code (edits after submission are ignored), the (flux,
  frequency part, dim group) task mapping, `--resume` (recomputes only missing files), log folders.
  The notebook was run on the resulting data folder at several slider positions.
  **It has not yet run on Bouchet itself.**
