"""Generate error-analysis data for the SISC manuscript.

The experiment has two parts:

1. Tolerance-driven convergence of representative singular PGF/LGF
   formulas, measured against a tighter reference evaluation.
2. Propagation of kernel-table error through one cyclic convolution,
   compared with the norm bounds used in the manuscript.
3. The deterministic FFT embedding-size ratios behind the complexity
   comparison.

Run from the repository root:

    python3 PGF_LGF_Plot/error_analysis_experiment.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Callable, Dict, Iterable, List

import numpy as np

try:
    from .pgf_lgf import (
        SumOptions,
        lgf_2d,
        lgf_2d_axis,
        lgf_3d_ewald_self,
        pgf_1d_axis,
        pgf_2d,
    )
    from .verify_convergence import configure_matplotlib
except ImportError:
    from pgf_lgf import (
        SumOptions,
        lgf_2d,
        lgf_2d_axis,
        lgf_3d_ewald_self,
        pgf_1d_axis,
        pgf_2d,
    )
    from verify_convergence import configure_matplotlib


ENTRY_CASES: Dict[str, Callable[[SumOptions], complex]] = {
    "pgf_1d_axis_lerch": lambda opt: pgf_1d_axis(0.37, 1.0, 1.0 - 0.1j, 0.3, options=opt),
    "pgf_2d_axis_ewald": lambda opt: pgf_2d(0.5, 0.0, 0.0, 1.0, 2.0, 1.0 - 0.1j, 0.3, 0.7, options=opt),
    "lgf_2d_axis_near": lambda opt: lgf_2d_axis(1.0 / 64.0, 1.0, 2.0, options=opt),
    "lgf_3d_self_ewald": lambda opt: lgf_3d_ewald_self(1.0, 2.0, 3.0, options=opt),
}


def _options(max_terms: int = 600, tol: float = 1e-13) -> SumOptions:
    return SumOptions(tol=tol, max_terms=max_terms, min_terms=4, dps=35)


def run_entry_convergence(tolerances: Iterable[float]) -> List[Dict[str, object]]:
    ref_options = _options(600, tol=1e-14)
    rows: List[Dict[str, object]] = []

    for name, evaluator in ENTRY_CASES.items():
        reference = complex(evaluator(ref_options))
        for tol in tolerances:
            options = _options(600, tol=float(tol))
            value = complex(evaluator(options))
            rows.append(
                {
                    "case": name,
                    "tol": float(tol),
                    "value_real": value.real,
                    "value_imag": value.imag,
                    "reference_real": reference.real,
                    "reference_imag": reference.imag,
                    "abs_error": abs(value - reference),
                }
            )
    return rows


def _cyclic_convolution(kernel: np.ndarray, source: np.ndarray) -> np.ndarray:
    return np.fft.ifft(np.fft.fft(kernel) * np.fft.fft(source))


def _lgf_2d_axis_table(n: int, options: SumOptions) -> np.ndarray:
    Lx = 1.0
    Ly = 2.0
    xs = np.arange(n, dtype=np.float64) * Lx / n
    return np.array(
        [lgf_2d(float(x), 0.0, 0.0, Lx, Ly, options=options) for x in xs],
        dtype=np.complex128,
    )


def run_convolution_propagation(tolerances: Iterable[float], n: int, seed: int) -> List[Dict[str, object]]:
    rng = np.random.default_rng(seed)
    source = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    source -= source.mean()
    source /= np.linalg.norm(source)

    ref_options = _options(600, tol=1e-14)
    reference_kernel = _lgf_2d_axis_table(n, ref_options)

    rows: List[Dict[str, object]] = []
    source_linf = float(np.max(np.abs(source)))
    source_l2 = float(np.linalg.norm(source))

    for tol in tolerances:
        options = _options(600, tol=float(tol))
        kernel = _lgf_2d_axis_table(n, options)
        kernel_error = kernel - reference_kernel
        output_error = _cyclic_convolution(kernel_error, source)

        kernel_l1 = float(np.sum(np.abs(kernel_error)))
        kernel_spectral = float(np.max(np.abs(np.fft.fft(kernel_error))))
        output_linf = float(np.max(np.abs(output_error)))
        output_l2 = float(np.linalg.norm(output_error))
        linf_bound = kernel_l1 * source_linf
        l2_spectral_bound = kernel_spectral * source_l2
        l2_l1_bound = kernel_l1 * source_l2

        rows.append(
            {
                "tol": float(tol),
                "grid_size": n,
                "kernel_l1_error": kernel_l1,
                "kernel_max_error": float(np.max(np.abs(kernel_error))),
                "kernel_spectral_error": kernel_spectral,
                "source_linf": source_linf,
                "source_l2": source_l2,
                "output_linf_error": output_linf,
                "output_l2_error": output_l2,
                "linf_bound": linf_bound,
                "l2_spectral_bound": l2_spectral_bound,
                "l2_l1_bound": l2_l1_bound,
                "linf_bound_ratio": linf_bound / output_linf if output_linf else float("inf"),
                "l2_spectral_bound_ratio": (
                    l2_spectral_bound / output_l2 if output_l2 else float("inf")
                ),
            }
        )
    return rows


def run_complexity_ratios(grid_sizes: Iterable[int]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for n in grid_sizes:
        standard = (2 * int(n) - 1) ** 3
        standard_work = standard * np.log2(standard)
        for periodic_dims in (1, 2, 3):
            reduced_shape = [int(n)] * periodic_dims + [2 * int(n) - 1] * (3 - periodic_dims)
            reduced = int(np.prod(reduced_shape))
            reduced_work = reduced * np.log2(reduced)
            rows.append(
                {
                    "grid_size": int(n),
                    "periodic_dims": periodic_dims,
                    "standard_size": standard,
                    "reduced_size": reduced,
                    "size_ratio": standard / reduced,
                    "nlogn_ratio": standard_work / reduced_work,
                }
            )
    return rows


def write_csv(rows: List[Dict[str, object]], path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def make_plot(
    entry_rows: List[Dict[str, object]],
    convolution_rows: List[Dict[str, object]],
    complexity_rows: List[Dict[str, object]],
    output_dir: Path,
) -> None:
    configure_matplotlib()
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "font.size": 17,
            "axes.titlesize": 17,
            "axes.labelsize": 16,
            "xtick.labelsize": 15,
            "ytick.labelsize": 15,
            "legend.fontsize": 15,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))

    ax = axes[0]
    entry_styles = {
        "pgf_1d_axis_lerch": {"marker": "o", "linestyle": "-", "markersize": 7},
        "pgf_2d_axis_ewald": {"marker": "s", "linestyle": "--", "markersize": 9, "markerfacecolor": "none", "markeredgewidth": 1.5},
        "lgf_2d_axis_near": {"marker": "^", "linestyle": ":", "markersize": 7},
        "lgf_3d_self_ewald": {"marker": "D", "linestyle": "-.", "markersize": 5},
    }
    for name in ENTRY_CASES:
        rows = [row for row in entry_rows if row["case"] == name]
        tolerances = [row["tol"] for row in rows]
        errors = [max(row["abs_error"], 1e-16) for row in rows]
        label = (
            name.replace("pgf_", "PGF_")
            .replace("lgf_", "LGF_")
            .replace("_1d_", "_1D_")
            .replace("_2d_", "_2D_")
            .replace("_3d_", "_3D_")
        )
        ax.loglog(tolerances, errors, linewidth=1.5, label=label, **entry_styles[name])
    ax.invert_xaxis()
    ax.set_xlabel("requested tolerance")
    ax.set_ylabel("absolute error")
    ax.set_title("singular-entry convergence")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(fontsize=13)

    ax = axes[1]
    tolerances = [row["tol"] for row in convolution_rows]
    output_l2 = [max(row["output_l2_error"], 1e-16) for row in convolution_rows]
    spectral = [max(row["l2_spectral_bound"], 1e-16) for row in convolution_rows]
    l1 = [max(row["l2_l1_bound"], 1e-16) for row in convolution_rows]
    ax.loglog(tolerances, output_l2, marker="o", linewidth=1.5, label=r"$\|\delta u\|_2$")
    ax.loglog(tolerances, spectral, marker="s", linewidth=1.5, label=r"$\|\widehat e\|_\infty\|q\|_2$")
    ax.loglog(tolerances, l1, marker="^", linewidth=1.5, label=r"$\|e\|_1\|q\|_2$")
    ax.invert_xaxis()
    ax.set_xlabel("requested tolerance")
    ax.set_ylabel("absolute error or bound")
    ax.set_title("cyclic-convolution propagation")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(fontsize=14)

    ax = axes[2]
    for periodic_dims in (1, 2, 3):
        rows = [row for row in complexity_rows if row["periodic_dims"] == periodic_dims]
        grid_sizes = [row["grid_size"] for row in rows]
        ratios = [row["size_ratio"] for row in rows]
        ax.plot(grid_sizes, ratios, marker="o", linewidth=1.5, label=f"{periodic_dims}D periodic")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("points per direction")
    ax.set_ylabel("standard / cyclic size")
    ax.set_title("embedding-size reduction")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(fontsize=14)

    fig.tight_layout()
    fig.savefig(output_dir / "error_analysis.png", dpi=180)
    plt.close(fig)


def write_summary(
    entry_rows: List[Dict[str, object]],
    convolution_rows: List[Dict[str, object]],
    complexity_rows: List[Dict[str, object]],
    output_dir: Path,
) -> None:
    lines = [
        "# Error Analysis Experiment",
        "",
        "The entry experiment compares representative singular formulas against a reference with `max_terms=600` and `tol=1e-14`.",
        "The convolution experiment uses a one-dimensional cyclic row of a two-dimensional LGF table with `N=64` and a neutral random source.",
        "",
        "| case | requested tol. | abs. error |",
        "| --- | ---: | ---: |",
    ]
    selected_tols = {1e-4, 1e-8, 1e-12}
    for row in entry_rows:
        if row["tol"] in selected_tols:
            lines.append(
                f"| {row['case']} | {row['tol']:.0e} | {row['abs_error']:.3e} |"
            )

    lines.extend(
        [
            "",
            "| requested tol. | output L2 error | spectral bound | L1 bound |",
            "| ---: | ---: | ---: | ---: |",
        ]
    )
    for row in convolution_rows:
        if row["tol"] in selected_tols:
            lines.append(
                "| {tol:.0e} | {err:.3e} | {spec:.3e} | {l1:.3e} |".format(
                    tol=row["tol"],
                    err=row["output_l2_error"],
                    spec=row["l2_spectral_bound"],
                    l1=row["l2_l1_bound"],
                )
            )

    lines.extend(
        [
            "",
            "| grid size | periodic dimensions | size ratio | N log N ratio |",
            "| ---: | ---: | ---: | ---: |",
        ]
    )
    for row in complexity_rows:
        if row["grid_size"] == 128:
            lines.append(
                "| {n} | {dims} | {size:.2f} | {work:.2f} |".format(
                    n=row["grid_size"],
                    dims=row["periodic_dims"],
                    size=row["size_ratio"],
                    work=row["nlogn_ratio"],
                )
            )
    (output_dir / "error_analysis_summary.md").write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tolerances",
        type=float,
        nargs="+",
        default=[1e-4, 1e-6, 1e-8, 1e-10, 1e-12],
        help="Requested truncation tolerances used to show convergence.",
    )
    parser.add_argument("--grid-size", type=int, default=64)
    parser.add_argument("--complexity-grid-sizes", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).with_name("output"))
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    entry_rows = run_entry_convergence(args.tolerances)
    convolution_rows = run_convolution_propagation(args.tolerances, args.grid_size, args.seed)
    complexity_rows = run_complexity_ratios(args.complexity_grid_sizes)

    write_csv(entry_rows, args.output_dir / "error_analysis_entries.csv")
    write_csv(convolution_rows, args.output_dir / "error_analysis_convolution.csv")
    write_csv(complexity_rows, args.output_dir / "error_analysis_complexity.csv")
    write_summary(entry_rows, convolution_rows, complexity_rows, args.output_dir)
    if not args.no_plots:
        make_plot(entry_rows, convolution_rows, complexity_rows, args.output_dir)

    print("Entry convergence:")
    for name in ENTRY_CASES:
        rows = [row for row in entry_rows if row["case"] == name]
        last = rows[-1]
        print(f"  {name}: tol={last['tol']:.0e}, abs_error={last['abs_error']:.3e}")

    print("\nConvolution propagation:")
    for row in convolution_rows:
        print(
            "  tol={tol:.0e}: ||du||_2={err:.3e}, spectral_bound={bound:.3e}, "
            "bound/error={ratio:.2f}".format(
                tol=row["tol"],
                err=row["output_l2_error"],
                bound=row["l2_spectral_bound"],
                ratio=row["l2_spectral_bound_ratio"],
            )
        )
    print(f"\nWrote error-analysis outputs to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
