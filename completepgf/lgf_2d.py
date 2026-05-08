"""Two-dimensional lattice Green's function evaluators."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Optional, Tuple

from .core import (
    DEFAULT_OPTIONS,
    SumOptions,
    _PI,
    _geometric_truncation,
    _np,
    _radius3,
    _scipy_special,
    _wrap_unit,
)
from .lgf_3d import lgf_3d_div_part


def lgf_2d_series(
    x: float,
    y: float,
    z: float,
    Lx: float,
    Ly: float,
    *,
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Eq. (lgf_2), valid away from its written singular axis.

    Vectorized.  The m-axis truncation is governed by the smallest
    radial argument ``min_rho = min_n \\sqrt{(n L_y + y)^2 + z^2}``,
    yielding decay rate ``2 \\pi \\,\\mathrm{min\\_rho} / L_x``.  For each
    fixed ``m`` the n-axis terms decay with rate ``2 \\pi m L_y / L_x``,
    so a small fixed ``N`` cap suffices once ``m`` is large.
    """

    if abs(float(y)) <= options.singular_tol and abs(float(z)) <= options.singular_tol:
        raise ValueError("lgf_2d_series is singular when y = z = 0")

    np = _np
    K0 = _scipy_special.k0
    pi = _PI
    x_f, y_f, z_f = float(x), float(y), float(z)
    az = abs(z_f)

    q = math.exp(-2 * pi * az / Ly)
    log_arg = 1.0 - 2 * q * math.cos(2 * pi * y_f / Ly) + q * q
    base = -az / (2 * Lx * Ly) - math.log(log_arg) / (4 * pi * Lx)

    # Slowest decay: through the n=0 term, ``min_rho = sqrt(y^2 + z^2)``;
    # but include n=-1, +1 candidates because y can be negative.
    n_candidates = np.array([-1.0, 0.0, 1.0])
    min_rho = float(np.min(np.sqrt((n_candidates * Ly + y_f) ** 2 + z_f * z_f)))
    if min_rho <= 0:
        min_rho = max(az, options.singular_tol)
    M = _geometric_truncation(2 * pi * min_rho / Lx, options.tol,
                              hard_limit=options.max_terms)
    # Per-m n bound: smallest m=1 dominates; bound from n with rate 2*pi*Ly/Lx.
    N = _geometric_truncation(2 * pi * Ly / Lx, options.tol,
                              hard_limit=options.max_terms)

    m = np.arange(1, M + 1, dtype=np.float64)[:, None]
    n = np.arange(-N, N + 1, dtype=np.float64)[None, :]
    rho = np.sqrt((n * Ly + y_f) ** 2 + z_f * z_f)
    arg = 2 * m * pi * rho / Lx
    bessel = K0(arg) * np.cos(2 * m * pi * x_f / Lx)
    return complex(base + float(bessel.sum()) / (pi * Lx))


def _lgf_2d_self_vectorized(
    Lx: float, Ly: float, aux_Lz: float, options: SumOptions,
) -> float:
    """Vectorized evaluation of (self_p_2D).

    The standalone Bessel sum is sum_{m>=1, n!=0} K_0(2 m pi |n| Ly / Lx),
    which factors into a product of two geometric series; the residual
    convergent and divergent parts come from the auxiliary 3D
    decomposition.
    """

    np = _np
    pi = _PI
    K0 = _scipy_special.k0

    # K_0(2 m pi n Ly / Lx) decays geometrically with rate 2 pi Ly / Lx in
    # both indices.
    rate = 2 * pi * Ly / Lx
    M = _geometric_truncation(rate, options.tol, hard_limit=options.max_terms)
    N = _geometric_truncation(rate, options.tol, hard_limit=options.max_terms)
    m = np.arange(1, M + 1, dtype=np.float64)[:, None]
    n = np.arange(1, N + 1, dtype=np.float64)[None, :]
    arg = 2 * pi * m * n * Ly / Lx
    bessel_sum = 2.0 * float(K0(arg).sum())  # symmetric in n -> +/-

    div_val = float(complex(lgf_3d_div_part(Lx, Ly, aux_Lz, options=options)).real)

    return (
        bessel_sum / (pi * Lx)
        - math.log(4 * pi * pi / (Ly * Ly)) / (4 * pi * Lx)
        + div_val
    )


@lru_cache(maxsize=256)
def lgf_2d_self(
    Lx: float,
    Ly: float,
    *,
    aux_Lz: Optional[float] = None,
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Appendix Eq. (self_p_2D)."""

    if aux_Lz is None:
        aux_Lz_default = math.sqrt(Lx * Ly)
    else:
        aux_Lz_default = float(aux_Lz)

    return complex(_lgf_2d_self_vectorized(Lx, Ly, aux_Lz_default, options))


@lru_cache(maxsize=128)
def _lgf_2d_axis_grid(
    Lx: float,
    Ly: float,
    M: int,
    Nn: int,
) -> Tuple[object, object]:
    np = _np
    m = np.arange(1, M + 1, dtype=np.float64)[:, None]
    n = np.arange(0, Nn + 1, dtype=np.float64)[None, :]
    scale = 2 * _PI * m / Ly
    return n, scale


def _lgf_2d_axis_vectorized(
    xw: float, Lx: float, Ly: float, options: SumOptions,
) -> float:
    """Vectorized evaluation of (LGF_2D_AXIS_paired).

    The paired series has the closest argument min(xw, Lx - xw) for n = 0,
    so the m-sum decays geometrically with rate
    ``2 pi min(xw, Lx-xw) / Ly``.  The n-sum decays at rate
    ``2 pi Lx / Ly`` independent of xw.
    """

    pi = _PI
    K0 = _scipy_special.k0
    Lx_f = float(Lx)
    Ly_f = float(Ly)
    xw_f = float(xw)

    log_arg = 2 * (1 - math.cos(2 * pi * xw_f / Lx_f))
    base = -math.log(log_arg) / (4 * pi * Ly_f)

    min_dist = min(xw_f, Lx_f - xw_f)
    M = _geometric_truncation(2 * pi * min_dist / Ly_f, options.tol,
                              hard_limit=options.max_terms)
    Nn = _geometric_truncation(2 * pi * Lx_f / Ly_f, options.tol,
                               hard_limit=options.max_terms)

    n, scale = _lgf_2d_axis_grid(Lx_f, Ly_f, M, Nn)
    if abs(xw_f - 0.5 * Lx_f) <= options.singular_tol:
        total = 2.0 * float(K0(scale * (n * Lx_f + xw_f)).sum())
    else:
        arg1 = scale * (n * Lx_f + xw_f)
        arg2 = scale * ((n + 1) * Lx_f - xw_f)
        total = float((K0(arg1) + K0(arg2)).sum())
    return base + total / (pi * Ly_f)


def lgf_2d_axis(
    x: float,
    Lx: float,
    Ly: float,
    *,
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Appendix Eq. (LGF_2D_AXIS), using coordinate exchange.

    The exchanged series has z = 0 and a nonzero transverse coordinate.  Pairing
    the positive distances avoids the slower square-shell traversal used by the
    general LGF evaluator.
    """

    xw = _wrap_unit(x, Lx, options.singular_tol)
    if xw <= options.singular_tol:
        return lgf_2d_self(Lx, Ly, options=options)

    return complex(_lgf_2d_axis_vectorized(float(xw), Lx, Ly, options))


def lgf_2d(
    x: float,
    y: float,
    z: float,
    Lx: float,
    Ly: float,
    *,
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Complete 2D LGF, including normal, self, and on-axis entries."""

    if _radius3(x, y, z) <= options.singular_tol:
        return lgf_2d_self(Lx, Ly, options=options)
    if abs(y) <= options.singular_tol and abs(z) <= options.singular_tol:
        return lgf_2d_axis(x, Lx, Ly, options=options)
    return lgf_2d_series(x, y, z, Lx, Ly, options=options)
