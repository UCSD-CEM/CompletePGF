"""Verify singular PGF/LGF formulas against nonsingular limits.

The script uses the same representative parameters as the manuscript
figures where possible.  It also checks that regular off-axis wrapper
functions agree with their explicit spectral/LGF series.

Run from the repository root:

    python3 PGF_LGF_Plot/verify_convergence.py
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np

try:
    from .pgf_lgf import (
        SumOptions,
        complex_to_pair,
        free_space_green,
        lgf_1d,
        lgf_1d_axis,
        lgf_1d_self,
        lgf_1d_series,
        lgf_2d,
        lgf_2d_axis,
        lgf_2d_self,
        lgf_2d_series,
        lgf_3d,
        lgf_3d_ewald_self,
        lgf_3d_series,
        pgf_1d,
        pgf_1d_axis,
        pgf_1d_self,
        pgf_1d_spectral,
        pgf_2d,
        pgf_2d_ewald,
        pgf_2d_ewald_self,
        pgf_2d_spectral,
        pgf_3d,
        pgf_3d_ewald_decomposition,
        pgf_3d_self,
        pgf_3d_spectral,
    )
except ImportError:
    from pgf_lgf import (
        SumOptions,
        complex_to_pair,
        free_space_green,
        lgf_1d,
        lgf_1d_axis,
        lgf_1d_self,
        lgf_1d_series,
        lgf_2d,
        lgf_2d_axis,
        lgf_2d_self,
        lgf_2d_series,
        lgf_3d,
        lgf_3d_ewald_self,
        lgf_3d_series,
        pgf_1d,
        pgf_1d_axis,
        pgf_1d_self,
        pgf_1d_spectral,
        pgf_2d,
        pgf_2d_ewald,
        pgf_2d_ewald_self,
        pgf_2d_spectral,
        pgf_3d,
        pgf_3d_ewald_decomposition,
        pgf_3d_self,
        pgf_3d_spectral,
    )


@dataclass
class LimitCase:
    name: str
    analytic: Callable[[SumOptions], complex]
    sample: Callable[[float, SumOptions], complex]
    description: str


def configure_matplotlib() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "font.size": 15,
            "axes.titlesize": 15,
            "axes.labelsize": 14,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "legend.fontsize": 13,
        }
    )


def _as_complex(value) -> complex:
    return complex(value)


def _poly_extrapolate_zero(hs: np.ndarray, values: np.ndarray) -> complex:
    degree = min(2, len(hs) - 1)
    real_coeff = np.polyfit(hs, values.real, degree)
    imag_coeff = np.polyfit(hs, values.imag, degree)
    return complex(real_coeff[-1], imag_coeff[-1])


def build_limit_cases() -> List[LimitCase]:
    Lx = 1.0
    Ly = 2.0
    Lz = 3.0
    k0 = 1 - 0.1j
    kx0 = 0.3
    ky0 = 0.7
    kz0 = 0.4
    x_axis = 0.5

    return [
        LimitCase(
            "pgf_1d_self",
            lambda opt: pgf_1d_self(Lx, k0, kx0, options=opt),
            lambda h, opt: pgf_1d_spectral(0, h, 0, Lx, k0, kx0, options=opt)
            - free_space_green(h, k0),
            "Eq. (PGF_1D_self) vs Eq. (pgf_1) minus G0 as rho -> 0",
        ),
        LimitCase(
            "pgf_1d_axis",
            lambda opt: pgf_1d_axis(x_axis, Lx, k0, kx0, options=opt),
            lambda h, opt: pgf_1d_spectral(x_axis, h, 0, Lx, k0, kx0, options=opt),
            "Eq. (pgf_1D_AXIS) vs Eq. (pgf_1) as rho -> 0",
        ),
        LimitCase(
            "pgf_2d_self",
            lambda opt: pgf_2d_ewald_self(Lx, Ly, k0, kx0, ky0, options=opt),
            lambda h, opt: pgf_2d_ewald(0, 0, h, Lx, Ly, k0, kx0, ky0, options=opt)
            - free_space_green(h, k0),
            "Eq. (pgf_Q_2D_ewald) vs nonsingular 2D Ewald minus G0 as z -> 0",
        ),
        LimitCase(
            "pgf_2d_axis",
            lambda opt: pgf_2d(x_axis, 0, 0, Lx, Ly, k0, kx0, ky0, options=opt),
            lambda h, opt: pgf_2d_spectral(x_axis, 0, h, Lx, Ly, k0, kx0, ky0, options=opt),
            "2D Ewald on-plane value vs Eq. (pgf_2) as z -> 0",
        ),
        LimitCase(
            "pgf_3d_self",
            lambda opt: pgf_3d_self(Lx, Ly, Lz, k0, kx0, ky0, kz0, options=opt),
            lambda h, opt: pgf_3d_ewald_decomposition(
                0, 0, h, Lx, Ly, Lz, k0, kx0, ky0, kz0, options=opt
            )
            - free_space_green(h, k0),
            "Eq. (self_p_3D_PGF) vs nonsingular 2D-Ewald decomposition minus G0",
        ),
        LimitCase(
            "lgf_1d_self",
            lambda opt: lgf_1d_self(Lx, options=opt),
            lambda h, opt: lgf_1d_series(0, h, 0, Lx, options=opt) - free_space_green(h, 0),
            "Eq. (self_p_1D) vs Eq. (lgf_1) minus static G0 as rho -> 0",
        ),
        LimitCase(
            "lgf_1d_axis",
            lambda opt: lgf_1d_axis(x_axis, Lx, options=opt),
            lambda h, opt: lgf_1d_series(x_axis, h, 0, Lx, options=opt),
            "Eq. (on_axis_1D) vs Eq. (lgf_1) as rho -> 0",
        ),
        LimitCase(
            "lgf_2d_self",
            lambda opt: lgf_2d_self(Lx, Ly, options=opt),
            lambda h, opt: lgf_2d_series(0, h, 0, Lx, Ly, options=opt) - free_space_green(h, 0),
            "Eq. (self_p_2D) vs Eq. (lgf_2) minus static G0 as y -> 0",
        ),
        LimitCase(
            "lgf_2d_axis",
            lambda opt: lgf_2d_axis(x_axis, Lx, Ly, options=opt),
            lambda h, opt: lgf_2d_series(x_axis, 0, h, Lx, Ly, options=opt),
            "Eq. (LGF_2D_AXIS) vs Eq. (lgf_2) as z -> 0",
        ),
        LimitCase(
            "lgf_3d_self",
            lambda opt: lgf_3d_ewald_self(Lx, Ly, Lz, options=opt),
            lambda h, opt: lgf_3d_series(0, h, 0, Lx, Ly, Lz, options=opt) - free_space_green(h, 0),
            "Eq. (self_p_3D) vs Eq. (lgf_3) minus static G0 as y -> 0",
        ),
    ]


def normal_checks(options: SumOptions) -> Dict[str, float]:
    Lx = 1.0
    Ly = 2.0
    Lz = 3.0
    k0 = 1 - 0.1j
    kx0 = 0.3
    ky0 = 0.7
    kz0 = 0.4

    checks = {
        "pgf_1d_regular": pgf_1d(0.4, 0.23, 0.11, Lx, k0, kx0, options=options)
        - pgf_1d_spectral(0.4, 0.23, 0.11, Lx, k0, kx0, options=options),
        "pgf_2d_regular": pgf_2d(0.4, 0.23, 0.11, Lx, Ly, k0, kx0, ky0, options=options)
        - pgf_2d_spectral(0.4, 0.23, 0.11, Lx, Ly, k0, kx0, ky0, options=options),
        "pgf_3d_regular": pgf_3d(0.4, 0.23, 0.11, Lx, Ly, Lz, k0, kx0, ky0, kz0, options=options)
        - pgf_3d_spectral(0.4, 0.23, 0.11, Lx, Ly, Lz, k0, kx0, ky0, kz0, options=options),
        "lgf_1d_regular": lgf_1d(0.4, 0.23, 0.11, Lx, options=options)
        - lgf_1d_series(0.4, 0.23, 0.11, Lx, options=options),
        "lgf_2d_regular": lgf_2d(0.4, 0.23, 0.11, Lx, Ly, options=options)
        - lgf_2d_series(0.4, 0.23, 0.11, Lx, Ly, options=options),
        "lgf_3d_regular": lgf_3d(0.4, 0.23, 0.11, Lx, Ly, Lz, options=options)
        - lgf_3d_series(0.4, 0.23, 0.11, Lx, Ly, Lz, options=options),
    }
    return {name: abs(complex(value)) for name, value in checks.items()}


def run_limits(options: SumOptions, output_dir: Path) -> List[Dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    hs = np.array([0.16, 0.11, 0.075, 0.052, 0.036], dtype=float)
    rows: List[Dict[str, object]] = []

    for case in build_limit_cases():
        analytic = _as_complex(case.analytic(options))
        samples = np.array([_as_complex(case.sample(float(h), options)) for h in hs])
        extrapolated = _poly_extrapolate_zero(hs, samples)
        final_error = abs(samples[-1] - analytic)
        extrapolated_error = abs(extrapolated - analytic)
        analytic_re, analytic_im = analytic.real, analytic.imag
        ext_re, ext_im = extrapolated.real, extrapolated.imag

        for h, sample in zip(hs, samples):
            rows.append(
                {
                    "case": case.name,
                    "description": case.description,
                    "h": float(h),
                    "sample_real": sample.real,
                    "sample_imag": sample.imag,
                    "analytic_real": analytic_re,
                    "analytic_imag": analytic_im,
                    "abs_error": abs(sample - analytic),
                    "extrapolated_real": ext_re,
                    "extrapolated_imag": ext_im,
                    "extrapolated_abs_error": extrapolated_error,
                    "smallest_h_abs_error": final_error,
                }
            )

    with (output_dir / "singular_convergence.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def make_plot(rows: List[Dict[str, object]], output_dir: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    case_names = list(dict.fromkeys(row["case"] for row in rows))
    fig, axes = plt.subplots(5, 2, figsize=(11, 16), sharex=True)
    axes = axes.ravel()

    for ax, case_name in zip(axes, case_names):
        case_rows = [row for row in rows if row["case"] == case_name]
        hs = np.array([row["h"] for row in case_rows], dtype=float)
        errors = np.array([row["abs_error"] for row in case_rows], dtype=float)
        ax.loglog(hs, errors, marker="o", linewidth=1.5)
        title = (
            case_name.replace("pgf_", "PGF_")
            .replace("lgf_", "LGF_")
            .replace("_1d_", "_1D_")
            .replace("_2d_", "_2D_")
            .replace("_3d_", "_3D_")
        )
        ax.set_title(title)
        ax.set_xlabel("offset h")
        ax.set_ylabel("|nearby value - analytic|")
        ax.grid(True, which="both", alpha=0.35)

    for ax in axes[len(case_names) :]:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_dir / "singular_convergence.png", dpi=180)
    plt.close(fig)


def write_summary(
    rows: List[Dict[str, object]],
    checks: Dict[str, float],
    output_dir: Path,
) -> None:
    case_names = list(dict.fromkeys(row["case"] for row in rows))
    lines = [
        "# PGF/LGF Verification Summary",
        "",
        "Regular off-axis wrapper checks:",
    ]
    for name, error in checks.items():
        lines.append(f"- {name}: |wrapper - explicit| = {error:.3e}")

    lines.extend(["", "Singular-limit extrapolation checks:"])
    for case_name in case_names:
        row = next(row for row in rows if row["case"] == case_name)
        analytic = complex(row["analytic_real"], row["analytic_imag"])
        extrapolated = complex(row["extrapolated_real"], row["extrapolated_imag"])
        analytic_pair = complex_to_pair(analytic)
        extrapolated_pair = complex_to_pair(extrapolated)
        lines.append(
            "- {name}: analytic={analytic}, extrapolated={extrapolated}, "
            "extrapolated_abs_error={error:.3e}".format(
                name=case_name,
                analytic=analytic_pair,
                extrapolated=extrapolated_pair,
                error=row["extrapolated_abs_error"],
            )
        )

    (output_dir / "verification_summary.md").write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tol", type=float, default=1e-10)
    parser.add_argument("--max-terms", type=int, default=80)
    parser.add_argument("--dps", type=int, default=35)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).with_name("output"))
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    options = SumOptions(tol=args.tol, max_terms=args.max_terms, min_terms=4, dps=args.dps)
    checks = normal_checks(options)
    rows = run_limits(options, args.output_dir)
    if not args.no_plots:
        make_plot(rows, args.output_dir)
    write_summary(rows, checks, args.output_dir)

    print("Regular checks:")
    for name, error in checks.items():
        print(f"  {name}: {error:.3e}")
    print("\nSingular extrapolation:")
    for case_name in dict.fromkeys(row["case"] for row in rows):
        row = next(row for row in rows if row["case"] == case_name)
        print(
            "  {name}: extrapolated_abs_error={error:.3e}, smallest_h_abs_error={last:.3e}".format(
                name=case_name,
                error=row["extrapolated_abs_error"],
                last=row["smallest_h_abs_error"],
            )
        )
    print(f"\nWrote results to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
