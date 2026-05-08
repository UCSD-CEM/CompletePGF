"""One-dimensional lattice Green's function evaluators."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Optional

from .core import (
    DEFAULT_OPTIONS,
    SumOptions,
    _EULER_GAMMA,
    _PI,
    _geometric_truncation,
    _np,
    _scipy_special,
    _wrap_unit,
)
from .lgf_3d import lgf_3d_div_part


def lgf_1d_series(
    x: float,
    y: float,
    z: float,
    Lx: float,
    *,
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Eq. (lgf_1), valid for sqrt(y^2 + z^2) > 0.

    Vectorized: the m-th term ``K_0(2 m \\pi \\rho / L_x)`` decays with
    rate ``2 \\pi \\rho / L_x`` per unit ``m``.
    """

    rho = math.sqrt(float(y) * float(y) + float(z) * float(z))
    if rho <= options.singular_tol:
        raise ValueError("lgf_1d_series requires a nonzero transverse radius")

    np = _np
    K0 = _scipy_special.k0
    pi = _PI

    M = _geometric_truncation(2 * pi * rho / Lx, options.tol,
                              hard_limit=options.max_terms)
    m = np.arange(1, M + 1, dtype=np.float64)
    bessel = K0(2 * m * pi * rho / Lx) * np.cos(2 * m * pi * float(x) / Lx)
    return complex(-math.log(rho) / (2 * pi * Lx) + float(bessel.sum()) / (pi * Lx))


def lgf_1d_axis(
    x: float,
    Lx: float,
    *,
    aux_Ly: Optional[float] = None,
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Closed form of Appendix Eq. (on_axis_1D).

    The auxiliary-length argument is retained for API compatibility; the
    closed form is independent of that numerical decomposition.
    """

    Lx_f = float(Lx)
    xw = float(x) % Lx_f
    if xw <= options.singular_tol or Lx_f - xw <= options.singular_tol:
        return lgf_1d_self(Lx, options=options)

    a = xw / Lx_f
    psi_pair = (
        float(_scipy_special.digamma(a))
        + float(_scipy_special.digamma(1.0 - a))
        + 2.0 * _EULER_GAMMA
    )
    return lgf_1d_self(Lx, options=options) - (
        psi_pair / (4 * _PI * Lx_f)
    )


@lru_cache(maxsize=256)
def lgf_1d_self(
    Lx: float,
    *,
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Appendix Eq. (self_p_1D)."""

    return lgf_3d_div_part(Lx, Lx, Lx, options=options)


def lgf_1d(
    x: float,
    y: float,
    z: float,
    Lx: float,
    *,
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Complete 1D LGF, including normal, self, and on-axis entries."""

    if math.hypot(float(y), float(z)) > options.singular_tol:
        return lgf_1d_series(x, y, z, Lx, options=options)
    xw = _wrap_unit(x, Lx, options.singular_tol)
    if xw <= options.singular_tol:
        return lgf_1d_self(Lx, options=options)
    return lgf_1d_axis(xw, Lx, options=options)
