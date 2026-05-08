"""Regenerate PGF/LGF plots from existing CSVs in PGF_LGF_Plot/output/.

Use this when only the figure styling (labels, legends, fonts) has changed and
re-running the benchmarks is unnecessary.

Run:
    python3 PGF_LGF_Plot/replot_from_csv.py
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

try:
    from .benchmark_singular_speed import make_plot as make_speed_plot
    from .error_analysis_experiment import make_plot as make_error_plot
    from .verify_convergence import make_plot as make_convergence_plot
except ImportError:  # pragma: no cover - allow direct script execution
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from benchmark_singular_speed import make_plot as make_speed_plot
    from error_analysis_experiment import make_plot as make_error_plot
    from verify_convergence import make_plot as make_convergence_plot


_FLOAT_FIELDS = {
    "tol",
    "abs_error",
    "value_real",
    "value_imag",
    "reference_real",
    "reference_imag",
    "kernel_l1_error",
    "kernel_max_error",
    "kernel_spectral_error",
    "source_linf",
    "source_l2",
    "output_linf_error",
    "output_l2_error",
    "linf_bound",
    "l2_spectral_bound",
    "l2_l1_bound",
    "linf_bound_ratio",
    "l2_spectral_bound_ratio",
    "size_ratio",
    "nlogn_ratio",
    "analytic_median_s",
    "analytic_min_s",
    "analytic_max_s",
    "extrapolation_median_s",
    "extrapolation_min_s",
    "extrapolation_max_s",
    "analytical_speedup_vs_extrapolation",
    "extrapolated_abs_error",
    "h",
    "sample_real",
    "sample_imag",
    "analytic_real",
    "analytic_imag",
    "extrapolated_real",
    "extrapolated_imag",
    "smallest_h_abs_error",
}
_INT_FIELDS = {
    "grid_size",
    "periodic_dims",
    "standard_size",
    "reduced_size",
    "offset_count",
}


def _coerce(field: str, value: str):
    if field in _FLOAT_FIELDS:
        return float(value)
    if field in _INT_FIELDS:
        return int(value)
    return value


def _read_csv(path: Path) -> List[Dict[str, object]]:
    with path.open() as f:
        reader = csv.DictReader(f)
        return [{k: _coerce(k, v) for k, v in row.items()} for row in reader]


def main() -> int:
    output_dir = Path(__file__).with_name("output")

    entry_rows = _read_csv(output_dir / "error_analysis_entries.csv")
    convolution_rows = _read_csv(output_dir / "error_analysis_convolution.csv")
    complexity_rows = _read_csv(output_dir / "error_analysis_complexity.csv")
    make_error_plot(entry_rows, convolution_rows, complexity_rows, output_dir)

    speed_rows = _read_csv(output_dir / "singular_speed_benchmark.csv")
    make_speed_plot(speed_rows, output_dir)

    convergence_rows = _read_csv(output_dir / "singular_convergence.csv")
    make_convergence_plot(convergence_rows, output_dir)

    print(f"Replotted figures in {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
