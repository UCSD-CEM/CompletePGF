"""Compatibility wrapper for rendering the singular speed figure.

The current paper figure is generated directly by
``benchmark_singular_speed.py`` and compares analytical singular evaluation
with nearby-offset extrapolation.  This wrapper reruns that benchmark so older
commands still regenerate ``output/singular_speed_benchmark.png``.
"""

from __future__ import annotations

try:
    from .benchmark_singular_speed import main
except ImportError:
    from benchmark_singular_speed import main


if __name__ == "__main__":
    raise SystemExit(main())
