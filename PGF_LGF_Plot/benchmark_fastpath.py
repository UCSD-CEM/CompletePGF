"""Compatibility wrapper for the singular-entry speed benchmark.

The separate implementation-parity benchmark has been retired after numerical
parity was confirmed.  Use ``benchmark_singular_speed.py`` for the paper
benchmark, which compares direct analytical singular evaluation against
nearby-offset extrapolation.
"""

from __future__ import annotations

try:
    from .benchmark_singular_speed import main
except ImportError:
    from benchmark_singular_speed import main


if __name__ == "__main__":
    raise SystemExit(main())
