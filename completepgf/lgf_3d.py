"""Three-dimensional lattice Green's function evaluators."""

from __future__ import annotations

from functools import lru_cache
from itertools import permutations
import math
from typing import Optional, Tuple

from .core import (
    DEFAULT_OPTIONS,
    SumOptions,
    _PI,
    _gaussian_truncation,
    _geometric_truncation,
    _np,
    _radius3,
    _scipy_special,
)


def lgf_3d_series(
    x: float,
    y: float,
    z: float,
    Lx: float,
    Ly: float,
    Lz: float,
    *,
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Eq. (lgf_3), valid away from the selected singular axis.

    Vectorized: the m-axis truncation is governed by the closest radial
    argument ``min_{n,k}\\sqrt{(nL_y+y)^2+(kL_z+z)^2}``; the inner k-sum
    in the log term decays geometrically at rate ``2 \\pi L_z / L_y``;
    the n,k caps for the bessel sum decay at rates
    ``2 \\pi L_y / L_x`` and ``2 \\pi L_z / L_x`` respectively.
    """

    if abs(float(y)) <= options.singular_tol and abs(float(z)) <= options.singular_tol:
        raise ValueError("lgf_3d_series is singular when y = z = 0")

    np = _np
    K0 = _scipy_special.k0
    pi = _PI
    x_f, y_f, z_f = float(x), float(y), float(z)
    az = abs(z_f)
    base = (z_f * z_f - az * Lz + Lz * Lz / 6) / (2 * Lx * Ly * Lz)

    # Log sum over k (1D): geometric decay at rate 2*pi*Lz/Ly.
    K_log = _geometric_truncation(2 * pi * Lz / Ly, options.tol,
                                  hard_limit=options.max_terms)
    k_arr = np.arange(-K_log, K_log + 1, dtype=np.float64)
    akz = np.abs(k_arr * Lz + z_f)
    q_log = np.exp(-2 * pi * akz / Ly)
    logs = float(np.log(1.0 - 2 * q_log * math.cos(2 * pi * y_f / Ly) + q_log * q_log).sum())

    # Triple Bessel sum.  Slow direction: m at the closest radial arg.
    n_candidates = np.array([-1.0, 0.0, 1.0])
    k_candidates = np.array([-1.0, 0.0, 1.0])
    nn, kk = np.meshgrid(n_candidates, k_candidates, indexing="ij")
    radials = np.sqrt((nn * Ly + y_f) ** 2 + (kk * Lz + z_f) ** 2)
    min_rho = float(radials.min())
    if min_rho <= 0:
        min_rho = max(az, options.singular_tol)
    M = _geometric_truncation(2 * pi * min_rho / Lx, options.tol,
                              hard_limit=options.max_terms)
    N = _geometric_truncation(2 * pi * Ly / Lx, options.tol,
                              hard_limit=options.max_terms)
    K = _geometric_truncation(2 * pi * Lz / Lx, options.tol,
                              hard_limit=options.max_terms)
    m_arr = np.arange(1, M + 1, dtype=np.float64)[:, None, None]
    n_arr = np.arange(-N, N + 1, dtype=np.float64)[None, :, None]
    k_arr3 = np.arange(-K, K + 1, dtype=np.float64)[None, None, :]
    rho = np.sqrt((n_arr * Ly + y_f) ** 2 + (k_arr3 * Lz + z_f) ** 2)
    arg = 2 * m_arr * pi * rho / Lx
    bessel = K0(arg) * np.cos(2 * m_arr * pi * x_f / Lx)
    bsum = float(bessel.sum())
    return complex(base - logs / (4 * pi * Lx) + bsum / (pi * Lx))


def _lgf_3d_ewald_self_vectorized(
    Lx: float,
    Ly: float,
    Lz: float,
    beta: float,
    options: SumOptions,
) -> float:
    """Vectorized double-precision evaluation of (self_p_3D).

    The real-space sum decays as ``erfc(rho/(2 sqrt(beta)))`` (Gaussian in
    rho), and the reciprocal sum decays as ``exp(-beta kappa^2)`` (Gaussian
    in kappa).  Both index ranges are sized from
    ``_gaussian_truncation``.
    """

    np = _np
    erfc = _scipy_special.erfc
    pi = _PI
    volume = Lx * Ly * Lz
    sqrt_beta = math.sqrt(beta)

    real_pref = -1.0 / (4 * pi * math.sqrt(pi * beta)) - beta / volume

    # Real-space truncation: erfc(rho/(2 sqrt(beta))) ~ exp(-(rho/(2 sqrt(beta)))^2)
    half = 1.0 / (2 * sqrt_beta)
    Mx = _gaussian_truncation(Lx * half, options.tol, hard_limit=options.max_terms)
    My = _gaussian_truncation(Ly * half, options.tol, hard_limit=options.max_terms)
    Mz = _gaussian_truncation(Lz * half, options.tol, hard_limit=options.max_terms)
    Mi = np.arange(-Mx, Mx + 1, dtype=np.float64)[:, None, None]
    Ni = np.arange(-My, My + 1, dtype=np.float64)[None, :, None]
    Ki = np.arange(-Mz, Mz + 1, dtype=np.float64)[None, None, :]
    rho = np.sqrt((Mi * Lx) ** 2 + (Ni * Ly) ** 2 + (Ki * Lz) ** 2)
    mask_r = (Mi != 0) | (Ni != 0) | (Ki != 0)
    rho_safe = np.where(mask_r, rho, 1.0)
    real_sum = float(np.where(mask_r, erfc(rho_safe / (2 * sqrt_beta)) / rho_safe, 0.0).sum())

    # Reciprocal-space truncation: exp(-beta kappa^2) where
    # kappa^2 ~ (2 pi m / Lx)^2 + ..., so per-axis half-width is 2 pi sqrt(beta) / L.
    half_kx = 2 * pi * sqrt_beta / Lx
    half_ky = 2 * pi * sqrt_beta / Ly
    half_kz = 2 * pi * sqrt_beta / Lz
    mx = _gaussian_truncation(half_kx, options.tol, hard_limit=options.max_terms)
    my = _gaussian_truncation(half_ky, options.tol, hard_limit=options.max_terms)
    mz = _gaussian_truncation(half_kz, options.tol, hard_limit=options.max_terms)
    mi = np.arange(-mx, mx + 1, dtype=np.float64)[:, None, None]
    ni = np.arange(-my, my + 1, dtype=np.float64)[None, :, None]
    ki = np.arange(-mz, mz + 1, dtype=np.float64)[None, None, :]
    kappa = (2 * pi * mi / Lx) ** 2 + (2 * pi * ni / Ly) ** 2 + (2 * pi * ki / Lz) ** 2
    mask_k = (mi != 0) | (ni != 0) | (ki != 0)
    kappa_safe = np.where(mask_k, kappa, 1.0)
    spec_sum = float(np.where(mask_k, np.exp(-beta * kappa_safe) / kappa_safe, 0.0).sum())

    return real_pref + real_sum / (4 * pi) + spec_sum / volume


@lru_cache(maxsize=256)
def lgf_3d_ewald_self(
    Lx: float,
    Ly: float,
    Lz: float,
    *,
    beta: Optional[float] = None,
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Appendix Eq. (self_p_3D)."""

    if beta is None:
        beta_default = (Lx * Ly * Lz) ** (2.0 / 3.0) / (4 * _PI)
    else:
        beta_default = float(beta)

    return complex(_lgf_3d_ewald_self_vectorized(Lx, Ly, Lz, beta_default, options))


def _lgf_3d_conv_part_vectorized(
    Lx: float, Ly: float, Lz: float, options: SumOptions,
) -> float:
    """Vectorized evaluation of the convergent part in (seg_lgf_3d_a)."""

    np = _np
    pi = _PI
    base = Lz / (12 * Lx * Ly) - math.log(4 * pi * pi / (Ly * Ly)) / (4 * pi * Lx)

    # log_term sum: q = exp(-2 pi |k| Lz / Ly), term = log(1 - 2q + q^2) =
    # 2 log(1 - q).  Geometric decay in k with rate 2 pi Lz / Ly.
    K_max_log = _geometric_truncation(2 * _PI * Lz / Ly, options.tol,
                                      hard_limit=options.max_terms)
    k_idx = np.arange(1, K_max_log + 1, dtype=np.float64)
    q = np.exp(-2 * pi * k_idx * Lz / Ly)
    log_sum = 2.0 * float(np.log1p(-2 * q + q * q + np.zeros_like(q)).sum() if False else
                          np.log(1 - 2 * q + q * q).sum())

    # Bessel sum: K_0(2 m pi sqrt((nLy)^2 + (kLz)^2) / Lx) with m >= 1 and
    # at least one of n,k nonzero.  K_0(z) ~ exp(-z) so geometric decay
    # along m and along radial (n,k) shell.  Use scipy.kn(0, ...) with
    # vectorized arrays.
    K0 = _scipy_special.k0

    # Bound on m for the smallest radial argument min_radial = min(Ly, Lz).
    min_radial = min(Ly, Lz)
    M_bessel = _geometric_truncation(2 * _PI * min_radial / Lx, options.tol,
                                     hard_limit=options.max_terms)
    # Bound on (n,k) radial shell for m=1: terms decay as exp(-2 pi r / Lx).
    Nmax = _geometric_truncation(2 * _PI * Ly / Lx, options.tol,
                                 hard_limit=options.max_terms)
    Kmax = _geometric_truncation(2 * _PI * Lz / Lx, options.tol,
                                 hard_limit=options.max_terms)

    m_arr = np.arange(1, M_bessel + 1, dtype=np.float64)[:, None, None]
    n_arr = np.arange(-Nmax, Nmax + 1, dtype=np.float64)[None, :, None]
    k_arr = np.arange(-Kmax, Kmax + 1, dtype=np.float64)[None, None, :]
    rho = np.sqrt((n_arr * Ly) ** 2 + (k_arr * Lz) ** 2)
    arg = 2 * pi * m_arr * rho / Lx
    mask = ((n_arr != 0) | (k_arr != 0)) & np.broadcast_to(np.ones_like(m_arr, dtype=bool),
                                                            arg.shape)
    arg_safe = np.where(mask, arg, 1.0)  # avoid kn(0) at rho=0
    bessel = np.where(mask, K0(arg_safe), 0.0)
    bessel_sum = float(bessel.sum())

    return base - log_sum / (4 * pi * Lx) + bessel_sum / (pi * Lx)


@lru_cache(maxsize=256)
def lgf_3d_conv_part(
    Lx: float,
    Ly: float,
    Lz: float,
    *,
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Convergent part in Appendix Eq. (seg_lgf_3d_a), evaluated at self."""

    return complex(_lgf_3d_conv_part_vectorized(Lx, Ly, Lz, options))


@lru_cache(maxsize=256)
def lgf_3d_div_part(
    Lx: float,
    Ly: Optional[float] = None,
    Lz: Optional[float] = None,
    *,
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Divergent part Q_3D^p|div used by lower-dimensional self terms."""

    if Ly is None:
        Ly = Lx
    if Lz is None:
        Lz = Lx
    return lgf_3d_ewald_self(Lx, Ly, Lz, options=options) - lgf_3d_conv_part(
        Lx, Ly, Lz, options=options
    )


def _permuted_lgf_3d(
    coords: Tuple[float, float, float],
    periods: Tuple[float, float, float],
    *,
    options: SumOptions,
) -> complex:
    for perm in permutations((0, 1, 2)):
        pc = tuple(coords[i] for i in perm)
        if abs(pc[1]) <= options.singular_tol and abs(pc[2]) <= options.singular_tol:
            continue
        pp = tuple(periods[i] for i in perm)
        return lgf_3d_series(pc[0], pc[1], pc[2], pp[0], pp[1], pp[2], options=options)
    raise ValueError("no nonsingular 3D LGF orientation is available")


def lgf_3d(
    x: float,
    y: float,
    z: float,
    Lx: float,
    Ly: float,
    Lz: float,
    *,
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Complete 3D LGF, including normal and self entries."""

    if _radius3(x, y, z) <= options.singular_tol:
        return lgf_3d_ewald_self(Lx, Ly, Lz, options=options)
    if abs(y) <= options.singular_tol and abs(z) <= options.singular_tol:
        return _permuted_lgf_3d((x, y, z), (Lx, Ly, Lz), options=options)
    return lgf_3d_series(x, y, z, Lx, Ly, Lz, options=options)
