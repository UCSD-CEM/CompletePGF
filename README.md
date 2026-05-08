# CompletePGF

`CompletePGF` packages the PGF/LGF code and numerical results used by
`main_v1_sisc_demo.tex` into a self-contained Python library and paper
reproducibility folder.

## Layout

- `completepgf/`: installable Python API, split by PGF/LGF type and dimension.
- `PGF_LGF_Plot/`: legacy manuscript scripts and cached outputs. Its
  `pgf_lgf.py` is a compatibility shim that imports the canonical
  implementation from `completepgf/`.
- `scripts/`: reproducibility and validation commands.
- `examples/`: minimal API example.

## Install

From this directory:

```bash
python -m pip install -e .
```

The same runtime dependencies are listed in `requirements.txt`.

## Minimal API Use

```python
from completepgf import LGF2D, PGF1D, SumOptions, lgf_2d, pgf_1d

opt = SumOptions(tol=1e-9, max_terms=60, dps=40)

g = pgf_1d(0.5, 0.0, 0.0, Lx=1.0, k0=1 - 0.1j, kx0=0.3, options=opt)
h = lgf_2d(0.5, 0.0, 0.0, Lx=1.0, Ly=2.0, options=opt)

pgf = PGF1D(Lx=1.0, k0=1 - 0.1j, kx0=0.3, options=opt)
lgf = LGF2D(Lx=1.0, Ly=2.0, options=opt)
g2 = pgf.axis(0.5)
h2 = lgf.axis(0.5)
```

The implementation is organized as:

- `core.py`: shared options, constants, special-function helpers, and utility
  functions.
- `pgf_1d.py`, `pgf_2d.py`, `pgf_3d.py`: wave-propagating PGF formulas.
- `lgf_1d.py`, `lgf_2d.py`, `lgf_3d.py`: no-phase static LGF formulas.
- `evaluators.py`: class wrappers `PGF1D`, `PGF2D`, `PGF3D`, `LGF1D`,
  `LGF2D`, and `LGF3D`.
- `pgf_lgf.py`: backwards-compatible re-export module.

The main public functions are:

- `pgf_1d`, `pgf_2d`, `pgf_3d`: complete nonzero-wave-number Floquet PGFs.
- `lgf_1d`, `lgf_2d`, `lgf_3d`: complete no-phase static periodic LGFs.
- `pgf_*_spectral`, `lgf_*_series`: nonsingular series forms.
- `pgf_*_self`, `pgf_*_axis`, `lgf_*_self`, `lgf_*_axis`: singular-entry
  formulas used to complete kernel tables.
- `PGF1D`, `PGF2D`, `PGF3D`, `LGF1D`, `LGF2D`, `LGF3D`: parameterized class
  wrappers with `evaluate`, `axis`, `self_term`, and series/spectral helpers
  where applicable.
- `SumOptions`: tolerance, truncation, and precision controls.

All wrappers select self, on-axis/on-plane, or regular formulas internally
based on the supplied coordinates and `singular_tol`.

## Reproduce Paper Outputs

From this directory, run the full PGF/LGF reproduction workflow:

```bash
python scripts/reproduce_paper.py
```

For a faster smoke run:

```bash
python scripts/reproduce_paper.py --quick
```

The command writes to `results/reproduced/`:

- `pgf_lgf/singular_convergence.csv` and `.png`
- `pgf_lgf/error_analysis_*.csv`, `error_analysis.png`, and summaries
- `pgf_lgf/singular_speed_benchmark.csv`, `.png`, and `.md`
- `paper_figures/`, containing the figure filenames used by
  `main_v1_sisc_demo.tex`
- `reproduction_manifest.json`

The FFT memory/runtime benchmark figures are not packaged in this repository
yet. They can be added later after the manuscript source and benchmark data are
ready for release.

## Validate Reproduced Outputs

After reproduction, run:

```bash
python scripts/validate_outputs.py --output-dir results/reproduced
```

The validator checks required files, finite numerical values, singular-limit
error thresholds, and cyclic-convolution error bounds. It writes
`results/reproduced/validation_report.md`.

## Legacy Commands

The original copied scripts remain runnable:

```bash
python PGF_LGF_Plot/verify_convergence.py
python PGF_LGF_Plot/error_analysis_experiment.py
python PGF_LGF_Plot/benchmark_singular_speed.py
python PGF_LGF_Plot/check_against_cached.py
```
