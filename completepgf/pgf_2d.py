"""Two-dimensional PGF evaluators and Ewald/decomposition helpers."""

from __future__ import annotations

import cmath
from functools import lru_cache
import math
from typing import Optional, Tuple

from .core import (
    DEFAULT_OPTIONS,
    SumOptions,
    WoodAnomalyError,
    _PI,
    _gaussian_truncation,
    _geometric_truncation,
    _np,
    _radius3,
    _scipy_special,
)


def _kzmn(k0: complex, kx: complex, ky: complex) -> complex:
    root = cmath.sqrt(
        complex(k0) * complex(k0) - complex(kx) * complex(kx) - complex(ky) * complex(ky)
    )
    return -root if root.imag > 0 else root


def pgf_2d_spectral(
    x: float,
    y: float,
    z: float,
    Lx: float,
    Ly: float,
    k0: complex,
    kx0: complex,
    ky0: complex,
    *,
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Eq. (pgf_2), valid for |z| > 0.

    Vectorized: each term decays as ``exp(-Im(k_{zmn})|z|)``.  For large
    indices ``Im(k_{zmn}) ~ \\sqrt{(2\\pi m/L_x)^2 + (2\\pi n/L_y)^2}``,
    so the per-axis decay rates are ``2\\pi|z|/L_x`` and
    ``2\\pi|z|/L_y`` and the truncation is geometric.
    """

    az = abs(float(z))
    if az <= options.singular_tol:
        raise ValueError("pgf_2d_spectral requires |z| > 0")

    np = _np
    pi = _PI
    k0c = complex(k0)

    M = _geometric_truncation(2 * pi * az / Lx, options.tol,
                              hard_limit=options.max_terms)
    N = _geometric_truncation(2 * pi * az / Ly, options.tol,
                              hard_limit=options.max_terms)
    m_idx = np.arange(-M, M + 1, dtype=np.float64)[:, None]
    n_idx = np.arange(-N, N + 1, dtype=np.float64)[None, :]
    kxm = kx0 + 2 * pi * m_idx / Lx
    kyn = ky0 + 2 * pi * n_idx / Ly
    kz = np.sqrt(k0c * k0c - kxm * kxm - kyn * kyn + 0j)
    kz = np.where(kz.imag > 0, -kz, kz)
    if abs(kz).min() <= options.singular_tol:
        raise WoodAnomalyError("2D PGF spectral denominator reached zero")
    term = np.exp(-1j * kxm * float(x) - 1j * kyn * float(y) - 1j * kz * az) / (2j * kz * Lx * Ly)
    return complex(term.sum())


def _pgf_2d_ewald_self_vectorized(
    Lx: float,
    Ly: float,
    k0: complex,
    kx0: complex,
    ky0: complex,
    E: float,
    options: SumOptions,
) -> complex:
    """Vectorized double-precision evaluation of (pgf_Q_2D_ewald).

    Uses the Gaussian truncation bounds derived from the Ewald exponentials:
    the spatial sum index satisfies ``M Lx E <= sqrt(log(1/eps))`` and the
    spectral sum index satisfies ``2 pi m / Lx <= 2 E sqrt(log(1/eps))``.
    """

    np = _np
    erfc = _scipy_special.erfc
    pi = _PI

    M_max = _gaussian_truncation(Lx * E, options.tol, hard_limit=options.max_terms)
    N_max = _gaussian_truncation(Ly * E, options.tol, hard_limit=options.max_terms)

    M = np.arange(-M_max, M_max + 1, dtype=np.float64)[:, None]
    N = np.arange(-N_max, N_max + 1, dtype=np.float64)[None, :]
    R = np.sqrt((M * Lx) ** 2 + (N * Ly) ** 2)
    mask = (M != 0) | (N != 0)
    Rm = np.where(mask, R, 1.0)  # avoid division by zero in the M=N=0 cell

    k0c = complex(k0)
    phase = np.exp(1j * (kx0 * M * Lx + ky0 * N * Ly))
    a_minus = Rm * E - 1j * k0c / (2 * E)
    a_plus = Rm * E + 1j * k0c / (2 * E)
    spatial = phase * (
        np.exp(-1j * k0c * Rm) * erfc(a_minus)
        + np.exp(1j * k0c * Rm) * erfc(a_plus)
    ) / (8 * pi * Rm)
    spatial = np.where(mask, spatial, 0.0)
    spatial_sum = complex(spatial.sum())

    # Spectral sum truncated by erfc Gaussian decay.  The argument of erfc
    # is jk_zmn/(2E) which behaves like j sqrt(kxm^2 + kyn^2)/(2E) for the
    # static / weakly-radiating regime, so |erfc| ~ exp(-(kxm^2+kyn^2)/(4E^2)).
    half_x = (2 * pi / Lx) / (2 * E)
    half_y = (2 * pi / Ly) / (2 * E)
    Mmax_spec = _gaussian_truncation(half_x, options.tol, hard_limit=options.max_terms)
    Nmax_spec = _gaussian_truncation(half_y, options.tol, hard_limit=options.max_terms)
    m_idx = np.arange(-Mmax_spec, Mmax_spec + 1, dtype=np.float64)[:, None]
    n_idx = np.arange(-Nmax_spec, Nmax_spec + 1, dtype=np.float64)[None, :]
    kxm = kx0 + 2 * pi * m_idx / Lx
    kyn = ky0 + 2 * pi * n_idx / Ly
    kzmn = np.sqrt(k0c * k0c - kxm * kxm - kyn * kyn + 0j)
    kzmn = np.where(kzmn.imag > 0, -kzmn, kzmn)
    spectral = erfc(1j * kzmn / (2 * E)) / (2j * kzmn * Lx * Ly)
    spectral_sum = complex(spectral.sum())

    A = -1j * k0c / (2 * E)
    origin_corr = (
        4j * k0c
        - 2j * k0c * complex(erfc(complex(A)))
        - 4 * E * cmath.exp(-A * A) / math.sqrt(pi)
    ) / (8 * pi)

    return spatial_sum + spectral_sum + origin_corr


@lru_cache(maxsize=256)
def pgf_2d_ewald_self(
    Lx: float,
    Ly: float,
    k0: complex,
    kx0: complex,
    ky0: complex,
    *,
    ewald_E: Optional[float] = None,
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Complete 2D PGF self term from the Ewald representation.

    Appendix Eq. (pgf_Q_2D_ewald) subtracts the static 1/(4 pi r)
    singularity.  The manuscript also defines the physical self term by
    omitting G0(0).  The finite regular part of the Ewald origin term is
    therefore added here so that this value is the limit of
    ``pgf_2d_ewald(r) - G0(r)`` as r -> 0.
    """

    if ewald_E is None:
        ewald_E_default = math.sqrt(_PI / (Lx * Ly))
    else:
        ewald_E_default = float(ewald_E)

    return _pgf_2d_ewald_self_vectorized(Lx, Ly, k0, kx0, ky0, ewald_E_default, options)


def _pgf_2d_ewald_vectorized(
    x: float,
    y: float,
    z: float,
    Lx: float,
    Ly: float,
    k0: complex,
    kx0: complex,
    ky0: complex,
    E: float,
    options: SumOptions,
) -> complex:
    """Vectorized double-precision evaluation of Eq. (pgf_2d_ewald)."""

    np = _np
    erfc = _scipy_special.erfc
    pi = _PI
    az = abs(z)
    k0c = complex(k0)

    M_max = _gaussian_truncation(Lx * E, options.tol, hard_limit=options.max_terms)
    N_max = _gaussian_truncation(Ly * E, options.tol, hard_limit=options.max_terms)
    M = np.arange(-M_max, M_max + 1, dtype=np.float64)[:, None]
    N = np.arange(-N_max, N_max + 1, dtype=np.float64)[None, :]
    R = np.sqrt((M * Lx + x) ** 2 + (N * Ly + y) ** 2 + z * z)
    if R.min() <= options.singular_tol:
        raise ValueError("pgf_2d_ewald is singular at R = 0")
    phase = np.exp(1j * (kx0 * M * Lx + ky0 * N * Ly))
    spatial = phase * (
        np.exp(-1j * k0c * R) * erfc(R * E - 1j * k0c / (2 * E))
        + np.exp(1j * k0c * R) * erfc(R * E + 1j * k0c / (2 * E))
    ) / (8 * pi * R)
    spatial_sum = complex(spatial.sum())

    half_x = (2 * pi / Lx) / (2 * E)
    half_y = (2 * pi / Ly) / (2 * E)
    Mmax_spec = _gaussian_truncation(half_x, options.tol, hard_limit=options.max_terms)
    Nmax_spec = _gaussian_truncation(half_y, options.tol, hard_limit=options.max_terms)
    m_idx = np.arange(-Mmax_spec, Mmax_spec + 1, dtype=np.float64)[:, None]
    n_idx = np.arange(-Nmax_spec, Nmax_spec + 1, dtype=np.float64)[None, :]
    kxm = kx0 + 2 * pi * m_idx / Lx
    kyn = ky0 + 2 * pi * n_idx / Ly
    kzmn = np.sqrt(k0c * k0c - kxm * kxm - kyn * kyn + 0j)
    kzmn = np.where(kzmn.imag > 0, -kzmn, kzmn)
    spectral = (
        np.exp(-1j * kxm * x - 1j * kyn * y)
        * (
            np.exp(-1j * kzmn * az) * erfc(1j * kzmn / (2 * E) - az * E)
            + np.exp(1j * kzmn * az) * erfc(1j * kzmn / (2 * E) + az * E)
        )
        / (4j * kzmn * Lx * Ly)
    )
    spectral_sum = complex(spectral.sum())
    return spatial_sum + spectral_sum


@lru_cache(maxsize=128)
def _pgf_2d_ewald_on_plane_plan(
    Lx: float,
    Ly: float,
    k0: complex,
    kx0: complex,
    ky0: complex,
    E: float,
    options: SumOptions,
) -> Tuple[object, object, object, object, object, object]:
    """Reusable z=0 Ewald grids.

    The reciprocal part is independent of the on-plane displacement except
    for its phase factor, so cache the square-root and erfc work that would
    otherwise dominate repeated axis/table entries.
    """

    np = _np
    erfc = _scipy_special.erfc
    pi = _PI
    k0c = complex(k0)

    M_max = _gaussian_truncation(Lx * E, options.tol, hard_limit=options.max_terms)
    N_max = _gaussian_truncation(Ly * E, options.tol, hard_limit=options.max_terms)
    M = np.arange(-M_max, M_max + 1, dtype=np.float64)[:, None]
    N = np.arange(-N_max, N_max + 1, dtype=np.float64)[None, :]
    image_x = M * Lx
    image_y = N * Ly
    spatial_phase = np.exp(1j * (kx0 * image_x + ky0 * image_y))

    half_x = (2 * pi / Lx) / (2 * E)
    half_y = (2 * pi / Ly) / (2 * E)
    Mmax_spec = _gaussian_truncation(half_x, options.tol, hard_limit=options.max_terms)
    Nmax_spec = _gaussian_truncation(half_y, options.tol, hard_limit=options.max_terms)
    m_idx = np.arange(-Mmax_spec, Mmax_spec + 1, dtype=np.float64)[:, None]
    n_idx = np.arange(-Nmax_spec, Nmax_spec + 1, dtype=np.float64)[None, :]
    kxm = kx0 + 2 * pi * m_idx / Lx
    kyn = ky0 + 2 * pi * n_idx / Ly
    kzmn = np.sqrt(k0c * k0c - kxm * kxm - kyn * kyn + 0j)
    kzmn = np.where(kzmn.imag > 0, -kzmn, kzmn)
    spectral_base = erfc(1j * kzmn / (2 * E)) / (2j * kzmn * Lx * Ly)

    return image_x, image_y, spatial_phase, kxm, kyn, spectral_base


def _pgf_2d_ewald_on_plane_vectorized(
    x: float,
    y: float,
    Lx: float,
    Ly: float,
    k0: complex,
    kx0: complex,
    ky0: complex,
    E: float,
    options: SumOptions,
) -> complex:
    """Specialized z=0 Ewald evaluation for non-self on-plane entries."""

    erfc = _scipy_special.erfc
    pi = _PI
    k0c = complex(k0)
    image_x, image_y, spatial_phase, kxm, kyn, spectral_base = _pgf_2d_ewald_on_plane_plan(
        float(Lx), float(Ly), complex(k0), complex(kx0), complex(ky0), float(E), options
    )

    R = _np.sqrt((image_x + x) ** 2 + (image_y + y) ** 2)
    if R.min() <= options.singular_tol:
        raise ValueError("pgf_2d_ewald is singular at R = 0")

    spatial = spatial_phase * (
        _np.exp(-1j * k0c * R) * erfc(R * E - 1j * k0c / (2 * E))
        + _np.exp(1j * k0c * R) * erfc(R * E + 1j * k0c / (2 * E))
    ) / (8 * pi * R)
    if abs(y) <= options.singular_tol:
        spectral = _np.exp(-1j * kxm * x) * spectral_base
    else:
        spectral = _np.exp(-1j * kxm * x) * _np.exp(-1j * kyn * y) * spectral_base
    return complex(spatial.sum() + spectral.sum())


def pgf_2d_ewald(
    x: float,
    y: float,
    z: float,
    Lx: float,
    Ly: float,
    k0: complex,
    kx0: complex,
    ky0: complex,
    *,
    ewald_E: Optional[float] = None,
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Full 2D Ewald representation in Appendix Eq. (pgf_2d_ewald)."""

    if ewald_E is None:
        ewald_E_default = math.sqrt(_PI / (Lx * Ly))
    else:
        ewald_E_default = float(ewald_E)

    if abs(float(z)) <= options.singular_tol:
        return _pgf_2d_ewald_on_plane_vectorized(
            float(x), float(y), Lx, Ly, k0, kx0, ky0,
            ewald_E_default, options,
        )

    return _pgf_2d_ewald_vectorized(
        float(x), float(y), float(z), Lx, Ly, k0, kx0, ky0,
        ewald_E_default, options,
    )


def _delta_pgf_2d_3d_vectorized(
    x: float,
    y: float,
    z: float,
    Lx: float,
    Ly: float,
    Lz: float,
    k0: complex,
    kx0: complex,
    ky0: complex,
    kz0: complex,
    options: SumOptions,
) -> complex:
    """Vectorized evaluation of the Delta term in (pgf_2D_3D).

    The summand decays at rate ``exp(-Im(k_zmn) Lz)`` for large |m|+|n|;
    in the static-decay regime this gives geometric decay of order
    ``exp(-2 pi |m| Lz / Lx)`` and similar for n.
    """

    np = _np
    pi = _PI
    k0c = complex(k0)

    rx = _geometric_truncation(2 * pi * Lz / Lx, options.tol,
                               hard_limit=options.max_terms)
    ry = _geometric_truncation(2 * pi * Lz / Ly, options.tol,
                               hard_limit=options.max_terms)
    M = np.arange(-rx, rx + 1, dtype=np.float64)[:, None]
    N = np.arange(-ry, ry + 1, dtype=np.float64)[None, :]
    kxm = kx0 + 2 * pi * M / Lx
    kyn = ky0 + 2 * pi * N / Ly
    kzmn = np.sqrt(k0c * k0c - kxm * kxm - kyn * kyn + 0j)
    kzmn = np.where(kzmn.imag > 0, -kzmn, kzmn)
    den_minus = 1 - np.exp(-1j * (kzmn - kz0) * Lz)
    den_plus = 1 - np.exp(-1j * (kzmn + kz0) * Lz)
    if abs(kzmn).min() <= options.singular_tol:
        raise WoodAnomalyError("Delta PGF denominator reached zero")
    if abs(den_minus).min() <= options.singular_tol or abs(den_plus).min() <= options.singular_tol:
        raise WoodAnomalyError("Delta PGF image denominator reached zero")
    bracket = (
        np.exp(-1j * (kzmn - kz0) * Lz) * np.exp(-1j * kzmn * z) / den_minus
        + np.exp(-1j * (kzmn + kz0) * Lz) * np.exp(1j * kzmn * z) / den_plus
    )
    summand = np.exp(-1j * kxm * x - 1j * kyn * y) * bracket / (2j * kzmn * Lx * Ly)
    return complex(summand.sum())


def _delta_pgf_2d_3d(
    x: float,
    y: float,
    z: float,
    Lx: float,
    Ly: float,
    Lz: float,
    k0: complex,
    kx0: complex,
    ky0: complex,
    kz0: complex,
    *,
    options: SumOptions,
) -> complex:
    """Delta term in Appendix Eq. (pgf_2D_3D)."""

    return _delta_pgf_2d_3d_vectorized(
        float(x), float(y), float(z), Lx, Ly, Lz,
        k0, kx0, ky0, kz0, options,
    )


def pgf_2d_embedded_plane(
    x: float,
    y: float,
    z: float,
    Lx: float,
    Ly: float,
    k0: complex,
    kx0: complex,
    ky0: complex,
    *,
    aux_Lz: Optional[float] = None,
    aux_kz0: complex = 0,
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Appendix Eq. (PGF_2D_AXIS), used for z = 0 plane entries."""

    if aux_Lz is None:
        aux_Lz = math.sqrt(Lx * Ly)
    coords = (x, y, z)
    periods = (Lx, Ly, aux_Lz)
    phases = (kx0, ky0, aux_kz0)
    from .pgf_3d import _permuted_pgf_3d

    g3 = _permuted_pgf_3d(coords, periods, phases, k0, options=options)
    delta = _delta_pgf_2d_3d(
        x,
        y,
        z,
        Lx,
        Ly,
        aux_Lz,
        k0,
        kx0,
        ky0,
        aux_kz0,
        options=options,
    )
    return g3 - delta


def pgf_2d(
    x: float,
    y: float,
    z: float,
    Lx: float,
    Ly: float,
    k0: complex,
    kx0: complex,
    ky0: complex,
    *,
    aux_Lz: Optional[float] = None,
    aux_kz0: complex = 0,
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Complete 2D PGF, including normal, self, and on-plane entries."""

    if abs(z) > options.singular_tol:
        return pgf_2d_spectral(x, y, z, Lx, Ly, k0, kx0, ky0, options=options)
    if _radius3(x, y, z) <= options.singular_tol:
        return pgf_2d_ewald_self(Lx, Ly, k0, kx0, ky0, options=options)
    # The Ewald representation is regular for non-self points on the z = 0
    # plane and is substantially faster than the auxiliary 3D decomposition.
    return pgf_2d_ewald(x, y, z, Lx, Ly, k0, kx0, ky0, options=options)
