# PGF and LGF Evaluation

This folder contains legacy verification and plotting scripts for the periodic
Green's function (PGF) and lattice Green's function (LGF) formulas in
`main_v1_sisc_demo.tex`. The canonical implementation lives in the
`completepgf` package; `PGF_LGF_Plot/pgf_lgf.py` is only a compatibility shim.

Implemented cases:

- 1D, 2D, and 3D nonzero-wave-number PGFs from Eq. `(pgf)`.
- 1D PGF self and on-axis terms from Appendix Eq. `(PGF_1D_self)` and
  `(pgf_1D_AXIS)`.
- 2D PGF self terms by the Ewald form in `(pgf_Q_2D_ewald)`.
- 2D PGF on-plane/on-axis terms through the embedded 3D decomposition in
  `(PGF_2D_AXIS)`.
- 3D PGF plane, axis, and self terms using coordinate exchange and
  `(self_p_3D_PGF)`.
- 1D, 2D, and 3D NPSP LGFs from Eq. `(lgf)`.
- NPSP LGF self and on-axis terms from Appendix Eq. `(self_p_3D)`,
  `(self_p_2D)`, `(LGF_2D_AXIS)`, `(on_axis_1D)`, and `(self_p_1D)`.

The Lerch transcendent used by the 1D PGF on-axis formula is implemented in
`completepgf/core.py`.  It uses a direct power series inside the unit disk and a
Laplace-integral analytic continuation outside that region, following the
approach discussed by Fredrik Johansson:
<https://fredrikj.net/blog/2022/02/computing-the-lerch-transcendent/>.

The implementation evaluates the lattice sums with NumPy and SciPy in
double precision, using the analytical truncation bounds to size fixed arrays.
The `dps` option is retained only for the general Lerch-transcendent integral
fallback; the manuscript verification and benchmark paths use double-precision
complex arithmetic and NumPy/SciPy special functions.

## Install

```bash
python3 -m pip install --user -r PGF_LGF_Plot/requirements.txt
```

## Run Verification

```bash
python3 PGF_LGF_Plot/verify_convergence.py
```

The script writes:

- `output/singular_convergence.csv`
- `output/singular_convergence.png`
- `output/verification_summary.md`

The verification uses the paper's representative parameters where applicable:
`Lx=1`, `Ly=2`, `Lz=3`, `k0=1-0.1j`, `kx0=0.3`, `ky0=0.7`, and `kz0=0.4`.
The offset samples are evaluated from nonsingular expressions and extrapolated
to the singular point, then compared with the derived singular formulas.

## Run Error Analysis Experiment

```bash
python3 PGF_LGF_Plot/error_analysis_experiment.py
```

The experiment sweeps representative singular-entry tolerances, propagates a
two-dimensional LGF table error through a cyclic convolution, and records the
deterministic FFT embedding-size ratios. It writes:

- `output/error_analysis_entries.csv`
- `output/error_analysis_convolution.csv`
- `output/error_analysis_complexity.csv`
- `output/error_analysis.png`
- `output/error_analysis_summary.md`

## Run Speed Benchmark

```bash
python3 PGF_LGF_Plot/benchmark_singular_speed.py
```

The benchmark compares one analytical singular evaluation with the full
extrapolation workflow, including all nearby nonsingular evaluations and the
polynomial fit.  It writes:

- `output/singular_speed_benchmark.csv`
- `output/singular_speed_benchmark.png`
- `output/singular_speed_benchmark.md`

## Cached Analytic Cross-Check

To cross-check the current analytical evaluator against the cached analytic
column from `output/singular_convergence.csv` without re-running the
extrapolation:

```bash
python3 PGF_LGF_Plot/check_against_cached.py
```

## Minimal Use

```python
from PGF_LGF_Plot.pgf_lgf import SumOptions, pgf_1d, lgf_2d

opt = SumOptions(tol=1e-9, max_terms=60, dps=40)

# Complete 1D PGF: regular, self, and on-axis cases are selected internally.
g = pgf_1d(0.5, 0.0, 0.0, Lx=1.0, k0=1 - 0.1j, kx0=0.3, options=opt)

# Complete 2D NPSP LGF.
h = lgf_2d(0.5, 0.0, 0.0, Lx=1.0, Ly=2.0, options=opt)
```
