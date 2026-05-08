"""Cross-check the analytical singular formulas against the cached
analytic column of ``output/singular_convergence.csv``.

The cache row for each case carries the analytic value computed by the
current reference path.  This script recomputes that analytic value with
the current code and reports the absolute difference.

Usage::

    python3 PGF_LGF_Plot/check_against_cached.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

try:
    from .pgf_lgf import SumOptions
    from .verify_convergence import _as_complex, build_limit_cases
except ImportError:
    from pgf_lgf import SumOptions
    from verify_convergence import _as_complex, build_limit_cases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path,
                        default=Path(__file__).with_name("output") / "singular_convergence.csv")
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--max-terms", type=int, default=35)
    parser.add_argument("--dps", type=int, default=35)
    args = parser.parse_args()

    options = SumOptions(
        tol=args.tol, max_terms=args.max_terms, min_terms=4, dps=args.dps,
    )

    cached = {}
    with args.csv.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row["case"]
            if name in cached:
                continue
            cached[name] = complex(float(row["analytic_real"]), float(row["analytic_imag"]))

    print(f"Mode: current analytical evaluator (dps={args.dps})")
    print(f"Reference rows from {args.csv}")
    print(f"{'case':<14} {'cached analytic':<48} {'new analytic':<48} {'|delta|':<12}")

    max_err = 0.0
    for case in build_limit_cases():
        ref = cached[case.name]
        new_val = _as_complex(case.analytic(options))
        err = abs(new_val - ref)
        max_err = max(max_err, err)
        print(f"{case.name:<14} {str(ref):<48} {str(new_val):<48} {err:.3e}")

    print(f"\nMax |delta|: {max_err:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
