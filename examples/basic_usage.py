"""Minimal CompletePGF API example."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from completepgf import SumOptions, complex_to_pair, lgf_2d, pgf_1d  # noqa: E402


def main() -> int:
    options = SumOptions(tol=1e-9, max_terms=60, dps=40)
    pgf_value = pgf_1d(0.5, 0.0, 0.0, Lx=1.0, k0=1 - 0.1j, kx0=0.3, options=options)
    lgf_value = lgf_2d(0.5, 0.0, 0.0, Lx=1.0, Ly=2.0, options=options)

    print("pgf_1d_axis:", complex_to_pair(pgf_value))
    print("lgf_2d_axis:", complex_to_pair(lgf_value))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

