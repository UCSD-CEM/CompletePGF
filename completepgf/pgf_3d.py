"""Three-dimensional periodic Green's function evaluators."""

from __future__ import annotations

from functools import lru_cache
from itertools import permutations
from typing import Tuple

from .core import (
    DEFAULT_OPTIONS,
    SumOptions,
    WoodAnomalyError,
    _PI,
    _geometric_truncation,
    _np,
    _radius3,
)
from .pgf_2d import _delta_pgf_2d_3d, pgf_2d_ewald, pgf_2d_ewald_self


def pgf_3d_spectral(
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
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Eq. (pgf_3), valid when the selected transverse coordinate is nonzero.

    The leading ``exp(-jk_{zmn}|z|)`` term has the same |z|-driven decay
    as :func:`pgf_2d_spectral`; the auxiliary image-bracket terms decay
    additionally with ``Im(k_{zmn}) L_z``.
    """

    az = abs(float(z))
    if az <= options.singular_tol:
        raise ValueError("pgf_3d_spectral requires |z| > 0 for this orientation")

    np = _np
    pi = _PI
    k0c = complex(k0)
    z_f = float(z)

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
        raise WoodAnomalyError("3D PGF spectral denominator reached zero")
    den_minus = 1 - np.exp(-1j * (kz - kz0) * Lz)
    den_plus = 1 - np.exp(-1j * (kz + kz0) * Lz)
    if abs(den_minus).min() <= options.singular_tol or abs(den_plus).min() <= options.singular_tol:
        raise WoodAnomalyError("3D PGF image denominator reached zero")
    bracket = (
        np.exp(-1j * kz * az)
        + np.exp(-1j * (kz - kz0) * Lz) * np.exp(-1j * kz * z_f) / den_minus
        + np.exp(-1j * (kz + kz0) * Lz) * np.exp(1j * kz * z_f) / den_plus
    )
    term = np.exp(-1j * kxm * float(x) - 1j * kyn * float(y)) * bracket / (2j * kz * Lx * Ly)
    return complex(term.sum())


def _permuted_pgf_3d(
    coords: Tuple[float, float, float],
    periods: Tuple[float, float, float],
    phases: Tuple[complex, complex, complex],
    k0: complex,
    *,
    options: SumOptions,
) -> complex:
    for perm in permutations((0, 1, 2)):
        pc = tuple(coords[i] for i in perm)
        if abs(pc[2]) <= options.singular_tol:
            continue
        pp = tuple(periods[i] for i in perm)
        pk = tuple(phases[i] for i in perm)
        return pgf_3d_spectral(
            pc[0],
            pc[1],
            pc[2],
            pp[0],
            pp[1],
            pp[2],
            k0,
            pk[0],
            pk[1],
            pk[2],
            options=options,
        )
    raise ValueError("no nonsingular 3D PGF orientation is available")


def pgf_3d_ewald_decomposition(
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
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Evaluate 3D PGF as 2D Ewald plus the convergent 2D-to-3D delta."""

    return pgf_2d_ewald(x, y, z, Lx, Ly, k0, kx0, ky0, options=options) + _delta_pgf_2d_3d(
        x, y, z, Lx, Ly, Lz, k0, kx0, ky0, kz0, options=options
    )


@lru_cache(maxsize=256)
def pgf_3d_self(
    Lx: float,
    Ly: float,
    Lz: float,
    k0: complex,
    kx0: complex,
    ky0: complex,
    kz0: complex,
    *,
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Appendix Eq. (self_p_3D_PGF)."""

    q2d = pgf_2d_ewald_self(Lx, Ly, k0, kx0, ky0, options=options)
    return q2d + _delta_pgf_2d_3d(
        0, 0, 0, Lx, Ly, Lz, k0, kx0, ky0, kz0, options=options
    )


def pgf_3d(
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
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Complete 3D PGF, including normal, self, axis, and plane entries."""

    if _radius3(x, y, z) <= options.singular_tol:
        return pgf_3d_self(Lx, Ly, Lz, k0, kx0, ky0, kz0, options=options)
    if abs(z) > options.singular_tol:
        return pgf_3d_spectral(
            x, y, z, Lx, Ly, Lz, k0, kx0, ky0, kz0, options=options
        )
    return _permuted_pgf_3d(
        (x, y, z), (Lx, Ly, Lz), (kx0, ky0, kz0), k0, options=options
    )
