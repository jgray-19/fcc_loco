# fcc_loco

Simulated LOCO on FCC-ee (LCC_107, Z), 4D, no radiation: [accelmo](https://github.com/jgray-19/accelmo)
against [pyLOCO](https://github.com/elafmusa/pyLOCO) 0.4.1 (PyPI `accelerator-pyloco`) on the same data.

## Case

- **Truth: xsuite.** Rms k1L error on every powered quadrupole (2663): 0.5 % in the arcs, 0.001 %
  on the final focus (`qd0`, `qf1`), 0.05 % elsewhere; added in 3 stages, with the tunes
  re-matched after each using the arc quadrupoles.
- **Readout errors:** 1 % rms BPM gains and corrector calibrations, 1 µm BPM noise.
- **Scan:** ±1 µrad on 10 horizontal and 10 vertical correctors.
- **Fitted by both:** every quadrupole, BPM gain and corrector calibration, with Gaussian priors of
  1 % on each.

## Methods

| | accelmo | pyloco-svd | pyloco-cholesky |
|---|---|---|---|
| Model | MAD-NG | pyAT | pyAT |
| Jacobian | parametric maps | analytical, vectorised, multiprocessing | as pyloco-svd |
| Data | every trim, x and y | `(d+ - d-)/2` per corrector, XX and YY blocks | as pyloco-svd |
| BPM gains | eliminated (Schur complement) | fitted in the full system | as pyloco-svd |
| Linear solve | LU | SVD of the normal matrix | Cholesky of the same matrix |
| Priors act on | total parameter change | each step | each step |
| Stops | χ² change below 0.1 % | after 5 iterations | after 5 iterations |

`pyloco-cholesky` replaces pyLOCO's `solve_step_lm` at run time (`fcc_loco/solvers.py`); pyLOCO
itself is unmodified. The χ² of the two codes is over different data and is not comparable.

## Timing stages

Each stage is exclusive wall-clock time; `other` is the rest of the total.

| Stage | accelmo | pyLOCO |
|---|---|---|
| model setup | fitter construction | load the ring |
| start workers | spawn MAD-NG workers | - |
| Jacobian | in `Jacobian + JᵀJ` | `compute_jacobian` |
| JᵀJ | in `Jacobian + JᵀJ` | normal matrix and priors |
| linear solve | `np.linalg.solve` | SVD or Cholesky factorisation |
| trial model | chi² of a trial step | response matrix |
| eliminate BPM gains | accelmo only | - |

## Run

Needs the sibling checkouts `../sgd-magnet-tuner`, `../pymadng-utils` and `../MAD-NG.py`. The fits
need tens of GB: use a compute host, one method at a time.

```
uv sync
scripts/00_fetch_lattice.sh
uv run scripts/00_make_model.py
uv run scripts/01_make_data.py --seed 1
uv run scripts/02_fit.py accelmo --seed 1
uv run scripts/02_fit.py pyloco-cholesky --seed 1
uv run scripts/02_fit.py pyloco-svd --seed 1
uv run scripts/03_compare.py
```

`uv run pytest` runs the checks that need no MAD-NG.
