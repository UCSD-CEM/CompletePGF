"""Validate reproduced CompletePGF paper outputs."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple


DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "results" / "reproduced"


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _float(row: Dict[str, str], key: str) -> float:
    return float(row[key])


def _all_finite(rows: List[Dict[str, str]], keys: List[str]) -> bool:
    for row in rows:
        for key in keys:
            if not math.isfinite(_float(row, key)):
                return False
    return True


def validate(output_dir: Path, singular_threshold: float) -> Tuple[List[str], List[str]]:
    failures: List[str] = []
    warnings: List[str] = []

    required = [
        output_dir / "pgf_lgf" / "singular_convergence.csv",
        output_dir / "pgf_lgf" / "error_analysis_entries.csv",
        output_dir / "pgf_lgf" / "error_analysis_convolution.csv",
        output_dir / "pgf_lgf" / "error_analysis_complexity.csv",
        output_dir / "reproduction_manifest.json",
    ]
    figure_names = [
        "singular_convergence.png",
        "error_analysis.png",
    ]
    required.extend(output_dir / "paper_figures" / name for name in figure_names)

    for path in required:
        if not path.exists():
            failures.append(f"missing required output: {path}")

    if failures:
        return failures, warnings

    singular_rows = _read_csv(output_dir / "pgf_lgf" / "singular_convergence.csv")
    if not _all_finite(
        singular_rows,
        ["h", "sample_real", "sample_imag", "analytic_real", "analytic_imag", "abs_error"],
    ):
        failures.append("singular_convergence.csv contains non-finite values")
    max_extrapolated = max(_float(row, "extrapolated_abs_error") for row in singular_rows)
    if max_extrapolated > singular_threshold:
        failures.append(
            f"max extrapolated singular error {max_extrapolated:.3e} exceeds {singular_threshold:.3e}"
        )

    entry_rows = _read_csv(output_dir / "pgf_lgf" / "error_analysis_entries.csv")
    if not _all_finite(entry_rows, ["tol", "value_real", "value_imag", "reference_real", "reference_imag", "abs_error"]):
        failures.append("error_analysis_entries.csv contains non-finite values")

    convolution_rows = _read_csv(output_dir / "pgf_lgf" / "error_analysis_convolution.csv")
    for row in convolution_rows:
        output_l2 = _float(row, "output_l2_error")
        spectral_bound = _float(row, "l2_spectral_bound")
        l1_bound = _float(row, "l2_l1_bound")
        if output_l2 > spectral_bound * (1 + 1e-9) + 1e-15:
            failures.append(f"spectral convolution bound violated at tol={row['tol']}")
        if output_l2 > l1_bound * (1 + 1e-9) + 1e-15:
            failures.append(f"L1 convolution bound violated at tol={row['tol']}")

    complexity_rows = _read_csv(output_dir / "pgf_lgf" / "error_analysis_complexity.csv")
    for row in complexity_rows:
        standard = float(row["standard_size"])
        reduced = float(row["reduced_size"])
        expected = standard / reduced
        actual = _float(row, "size_ratio")
        if abs(actual - expected) > 1e-12 * max(1.0, expected):
            failures.append(f"complexity size ratio mismatch at grid={row['grid_size']}, dims={row['periodic_dims']}")

    speed_csv = output_dir / "pgf_lgf" / "singular_speed_benchmark.csv"
    speed_png = output_dir / "paper_figures" / "singular_speed_benchmark.png"
    if speed_csv.exists():
        speed_rows = _read_csv(speed_csv)
        if not _all_finite(speed_rows, ["analytic_median_s", "extrapolation_median_s", "analytical_speedup_vs_extrapolation"]):
            failures.append("singular_speed_benchmark.csv contains non-finite values")
        slow_cases = [
            row["case"]
            for row in speed_rows
            if _float(row, "analytical_speedup_vs_extrapolation") <= 1.0
        ]
        if slow_cases:
            warnings.append("analytical timing was not faster for: " + ", ".join(slow_cases))
        if not speed_png.exists():
            warnings.append("speed CSV exists, but paper_figures/singular_speed_benchmark.png is missing")
    else:
        warnings.append("speed benchmark was skipped")

    return failures, warnings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--singular-threshold", type=float, default=1e-3)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    failures, warnings = validate(output_dir, args.singular_threshold)

    lines = ["# CompletePGF Validation Report", ""]
    lines.append(f"Output directory: `{output_dir}`")
    lines.append("")
    if failures:
        lines.append("Status: failed")
        lines.append("")
        lines.append("Failures:")
        lines.extend(f"- {failure}" for failure in failures)
    else:
        lines.append("Status: passed")
    if warnings:
        lines.append("")
        lines.append("Warnings:")
        lines.extend(f"- {warning}" for warning in warnings)

    report_path = output_dir / "validation_report.md"
    report_path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
