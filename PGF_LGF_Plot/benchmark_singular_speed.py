"""Benchmark analytical singular values against extrapolation.

The analytical path evaluates the singular formula once.  The extrapolation
path evaluates the nonsingular expression at several offsets and fits the
zero-offset value.  This measures the practical cost of using interpolation or
extrapolation to populate a divergent PGF/LGF table entry.

Run from the repository root:

    python3 PGF_LGF_Plot/benchmark_singular_speed.py
"""

from __future__ import annotations

import argparse
import csv
import statistics
import time
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np

try:
    from .pgf_lgf import SumOptions
    from .verify_convergence import (
        _as_complex,
        _poly_extrapolate_zero,
        build_limit_cases,
        configure_matplotlib,
    )
except ImportError:
    from pgf_lgf import SumOptions
    from verify_convergence import (
        _as_complex,
        _poly_extrapolate_zero,
        build_limit_cases,
        configure_matplotlib,
    )


def _time_call(func: Callable[[], complex], repeats: int) -> Dict[str, float]:
    timings = []
    value = None
    for _ in range(repeats):
        start = time.perf_counter()
        value = func()
        timings.append(time.perf_counter() - start)
    return {
        "value": value,
        "min": min(timings),
        "median": statistics.median(timings),
        "max": max(timings),
    }


def _extrapolated_value(case, offsets: np.ndarray, options: SumOptions) -> complex:
    values = np.array([_as_complex(case.sample(float(h), options)) for h in offsets])
    return _poly_extrapolate_zero(offsets, values)


def run_benchmark(
    options: SumOptions,
    output_dir: Path,
    repeats: int,
    offsets: np.ndarray,
) -> List[Dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []

    for case in build_limit_cases():
        # Warm up cached constants and any special-function paths.
        analytic_reference = _as_complex(case.analytic(options))
        extrapolated_reference = _extrapolated_value(case, offsets, options)

        analytic = _time_call(lambda: _as_complex(case.analytic(options)), repeats)
        extrapolated = _time_call(lambda: _extrapolated_value(case, offsets, options), repeats)
        analytical_speedup = (
            extrapolated["median"] / analytic["median"] if analytic["median"] else float("inf")
        )
        error = abs(extrapolated_reference - analytic_reference)

        rows.append(
            {
                "case": case.name,
                "description": case.description,
                "offset_count": len(offsets),
                "analytic_median_s": analytic["median"],
                "analytic_min_s": analytic["min"],
                "analytic_max_s": analytic["max"],
                "extrapolation_median_s": extrapolated["median"],
                "extrapolation_min_s": extrapolated["min"],
                "extrapolation_max_s": extrapolated["max"],
                "analytical_speedup_vs_extrapolation": analytical_speedup,
                "extrapolated_abs_error": error,
            }
        )

    with (output_dir / "singular_speed_benchmark.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def make_plot(rows: List[Dict[str, object]], output_dir: Path) -> None:
    configure_matplotlib()
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "font.size": 16,
            "axes.labelsize": 15,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 14,
        }
    )

    names = [row["case"] for row in rows]
    analytic_ms = [1000 * row["analytic_median_s"] for row in rows]
    extrap_ms = [1000 * row["extrapolation_median_s"] for row in rows]
    speedups = [row["analytical_speedup_vs_extrapolation"] for row in rows]

    y = np.arange(len(names))
    height = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    ax.barh(y - height / 2, analytic_ms, height, label="Analytical singular")
    ax.barh(y + height / 2, extrap_ms, height, label="Extrapolation")
    ax.set_xscale("log")
    ax.set_xlabel("median runtime (ms)")
    ax.set_yticks(y)
    yticklabels = [
        n.replace("pgf_", "PGF_")
        .replace("lgf_", "LGF_")
        .replace("_1d_", "_1D_")
        .replace("_2d_", "_2D_")
        .replace("_3d_", "_3D_")
        for n in names
    ]
    ax.set_yticklabels(yticklabels, fontsize=14)
    ax.invert_yaxis()
    ax.grid(True, axis="x", which="both", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=2, fontsize=14)

    xmin = min(min(analytic_ms), min(extrap_ms))
    xmax = max(max(analytic_ms), max(extrap_ms))
    ax.set_xlim(xmin * 0.55, xmax * 7.0)
    for i, speedup in enumerate(speedups):
        x_text = max(analytic_ms[i], extrap_ms[i]) * 1.25
        ax.text(x_text, y[i], f"{speedup:.1f}x", va="center", fontsize=13)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_dir / "singular_speed_benchmark.png", dpi=180)
    plt.close(fig)


def write_summary(rows: List[Dict[str, object]], output_dir: Path, options: SumOptions) -> None:
    lines = [
        "# Singular-Point Speed Benchmark",
        "",
        "This benchmark compares one analytical singular evaluation with an extrapolation workflow that evaluates nearby nonsingular points and fits the zero-offset value.",
        "",
        f"Options: `tol={options.tol}`, `max_terms={options.max_terms}`, `dps={options.dps}`.",
        "The analytical evaluator uses double-precision complex arithmetic and NumPy/SciPy lattice sums; `dps` only affects the general Lerch fallback.",
        "Period-dependent singular constants are warmed up before timing, matching repeated PGF-table population where those constants are reusable.",
        "",
        "| case | analytical median (ms) | extrapolation median (ms) | analytical speedup | extrapolated abs. error |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {case} | {analytic:.3f} | {extrap:.3f} | {speedup:.2f}x | {error:.3e} |".format(
                case=row["case"],
                analytic=1000 * row["analytic_median_s"],
                extrap=1000 * row["extrapolation_median_s"],
                speedup=row["analytical_speedup_vs_extrapolation"],
                error=row["extrapolated_abs_error"],
            )
        )
    lines.extend(
        [
            "",
            "The extrapolation timings include all offset evaluations and the polynomial fit.",
            "Large speedups are expected near singular axes or planes because nonsingular spectral and Bessel series converge slowly as the offset approaches zero.",
        ]
    )
    (output_dir / "singular_speed_benchmark.md").write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--max-terms", type=int, default=35)
    parser.add_argument("--dps", type=int, default=35)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--offsets",
        type=float,
        nargs="+",
        default=[0.16, 0.11, 0.075, 0.052, 0.036],
        help="Nonsingular offsets used by the extrapolation method.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).with_name("output"))
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    options = SumOptions(tol=args.tol, max_terms=args.max_terms, min_terms=4, dps=args.dps)
    offsets = np.array(args.offsets, dtype=float)
    rows = run_benchmark(options, args.output_dir, args.repeats, offsets)
    if not args.no_plots:
        make_plot(rows, args.output_dir)
    write_summary(rows, args.output_dir, options)

    print("Singular speed benchmark:")
    for row in rows:
        print(
            "  {case}: analytical={analytic:.3f} ms, extrapolation={extrap:.3f} ms, "
            "speedup={speedup:.2f}x, extrapolated_abs_error={error:.3e}".format(
                case=row["case"],
                analytic=1000 * row["analytic_median_s"],
                extrap=1000 * row["extrapolation_median_s"],
                speedup=row["analytical_speedup_vs_extrapolation"],
                error=row["extrapolated_abs_error"],
            )
        )
    print(f"\nWrote benchmark results to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
