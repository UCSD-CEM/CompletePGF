"""Compatibility API for CompletePGF PGF/LGF evaluators.

The implementation is split into dimension-specific modules.  This module keeps
legacy imports such as ``from completepgf.pgf_lgf import pgf_2d`` working while
avoiding duplicated formula code.
"""

from __future__ import annotations

from .core import (
    DEFAULT_OPTIONS,
    J,
    SumOptions,
    WoodAnomalyError,
    complex_to_pair,
    free_space_green,
    lerch_phi,
)
from .evaluators import LGF1D, LGF2D, LGF3D, PGF1D, PGF2D, PGF3D
from .lgf_1d import lgf_1d, lgf_1d_axis, lgf_1d_self, lgf_1d_series
from .lgf_2d import lgf_2d, lgf_2d_axis, lgf_2d_self, lgf_2d_series
from .lgf_3d import (
    lgf_3d,
    lgf_3d_conv_part,
    lgf_3d_div_part,
    lgf_3d_ewald_self,
    lgf_3d_series,
)
from .pgf_1d import pgf_1d, pgf_1d_axis, pgf_1d_self, pgf_1d_spectral
from .pgf_2d import (
    pgf_2d,
    pgf_2d_embedded_plane,
    pgf_2d_ewald,
    pgf_2d_ewald_self,
    pgf_2d_spectral,
)
from .pgf_3d import pgf_3d, pgf_3d_ewald_decomposition, pgf_3d_self, pgf_3d_spectral


__all__ = [
    "DEFAULT_OPTIONS",
    "J",
    "SumOptions",
    "WoodAnomalyError",
    "complex_to_pair",
    "free_space_green",
    "lerch_phi",
    "PGF1D",
    "PGF2D",
    "PGF3D",
    "LGF1D",
    "LGF2D",
    "LGF3D",
    "pgf_1d",
    "pgf_1d_axis",
    "pgf_1d_self",
    "pgf_1d_spectral",
    "pgf_2d",
    "pgf_2d_embedded_plane",
    "pgf_2d_ewald",
    "pgf_2d_ewald_self",
    "pgf_2d_spectral",
    "pgf_3d",
    "pgf_3d_ewald_decomposition",
    "pgf_3d_self",
    "pgf_3d_spectral",
    "lgf_1d",
    "lgf_1d_axis",
    "lgf_1d_self",
    "lgf_1d_series",
    "lgf_2d",
    "lgf_2d_axis",
    "lgf_2d_self",
    "lgf_2d_series",
    "lgf_3d",
    "lgf_3d_conv_part",
    "lgf_3d_div_part",
    "lgf_3d_ewald_self",
    "lgf_3d_series",
]
