"""Compatibility shim for legacy PGF_LGF_Plot scripts.

The canonical implementation lives in the ``completepgf`` package.  This file
is intentionally a thin re-export layer so there is only one formula source.
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from completepgf.pgf_lgf import *  # noqa: F401,F403,E402
from completepgf.pgf_lgf import __all__  # noqa: E402,F401
