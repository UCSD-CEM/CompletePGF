"""One-dimensional periodic Green's function evaluators."""

from __future__ import annotations

import cmath
import math

from .core import (
    DEFAULT_OPTIONS,
    SumOptions,
    WoodAnomalyError,
    _PI,
    _geometric_truncation,
    _lerch_phi_s1_half,
    _np,
    _scipy_special,
    _wrap_unit,
    lerch_phi,
)


def pgf_1d_spectral(
    x: float,
    y: float,
    z: float,
    Lx: float,
    k0: complex,
    kx0: complex,
    *,
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Eq. (pgf_1), valid for sqrt(y^2 + z^2) > 0.

    Vectorized double-precision evaluation: the m-th term decays as
    ``H_0^{(2)}(k_{\\rho m} \\rho)`` with effective decay rate
    ``2 \\pi \\rho / L_x`` for large |m|, so the truncation bound is
    ``M = O(L_x \\log(1/\\varepsilon)/(2 \\pi \\rho))``.
    """

    rho = math.sqrt(float(y) * float(y) + float(z) * float(z))
    if rho <= options.singular_tol:
        raise ValueError("pgf_1d_spectral requires a nonzero transverse radius")

    np = _np
    hankel2 = _scipy_special.hankel2
    pi = _PI
    k0c = complex(k0)

    M = _geometric_truncation(2 * pi * rho / Lx, options.tol,
                              hard_limit=options.max_terms)
    m = np.arange(-M, M + 1, dtype=np.float64)
    kxm = kx0 + 2 * pi * m / Lx
    krho = np.sqrt(k0c * k0c - kxm * kxm + 0j)
    krho = np.where(krho.imag > 0, -krho, krho)
    term = np.exp(-1j * kxm * float(x)) * hankel2(0, krho * rho) / (4j * Lx)
    return complex(term.sum())


def pgf_1d_self(
    Lx: float,
    k0: complex,
    kx0: complex,
    *,
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Appendix Eq. (PGF_1D_self)."""

    Lx_f = float(Lx)
    k0c = complex(k0)
    kx0c = complex(kx0)
    a_plus = cmath.exp(-1j * (k0c + kx0c) * Lx_f)
    a_minus = cmath.exp(-1j * (k0c - kx0c) * Lx_f)
    if abs(1 - a_plus) <= options.singular_tol or abs(1 - a_minus) <= options.singular_tol:
        raise WoodAnomalyError("1D PGF self term reaches a Wood-anomaly limit")
    return -(cmath.log(1 - a_plus) + cmath.log(1 - a_minus)) / (4 * _PI * Lx_f)


def pgf_1d_axis(
    x: float,
    Lx: float,
    k0: complex,
    kx0: complex,
    *,
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Appendix Eq. (pgf_1D_AXIS), for x in (0, Lx)."""

    x_f = float(x) % float(Lx)
    if x_f <= options.singular_tol or float(Lx) - x_f <= options.singular_tol:
        return pgf_1d_self(Lx, k0, kx0, options=options)
    if abs(x_f / float(Lx) - 0.5) <= options.singular_tol:
        Lx_f = float(Lx)
        k0c = complex(k0)
        kx0c = complex(kx0)
        a_plus_c = cmath.exp(-1j * (k0c + kx0c) * Lx_f)
        a_minus_c = cmath.exp(-1j * (k0c - kx0c) * Lx_f)
        phi_plus = complex(_lerch_phi_s1_half(a_plus_c))
        phi_minus = complex(_lerch_phi_s1_half(a_minus_c))
        return (
            cmath.exp(1j * k0c * x_f) * a_plus_c * phi_plus
            + cmath.exp(-1j * k0c * x_f) * phi_minus
        ) / (4 * _PI * Lx_f)

    Lx_f = float(Lx)
    k0c = complex(k0)
    kx0c = complex(kx0)
    xw = _wrap_unit(x, Lx_f, options.singular_tol)
    if xw <= options.singular_tol:
        return pgf_1d_self(Lx, k0, kx0, options=options)

    a_plus = cmath.exp(-1j * (k0c + kx0c) * Lx_f)
    a_minus = cmath.exp(-1j * (k0c - kx0c) * Lx_f)
    alpha_plus = (Lx_f - xw) / Lx_f
    alpha_minus = xw / Lx_f
    if (
        abs(alpha_plus - 0.5) <= options.singular_tol
        and abs(alpha_minus - 0.5) <= options.singular_tol
    ):
        phi_plus = _lerch_phi_s1_half(a_plus)
        phi_minus = _lerch_phi_s1_half(a_minus)
    else:
        phi_plus = lerch_phi(a_plus, 1, alpha_plus, options=options)
        phi_minus = lerch_phi(a_minus, 1, alpha_minus, options=options)
    return (
        cmath.exp(1j * k0c * xw) * a_plus * phi_plus
        + cmath.exp(-1j * k0c * xw) * phi_minus
    ) / (4 * _PI * Lx_f)


def pgf_1d(
    x: float,
    y: float,
    z: float,
    Lx: float,
    k0: complex,
    kx0: complex,
    *,
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Complete 1D PGF, including normal, self, and on-axis entries."""

    if math.hypot(float(y), float(z)) > options.singular_tol:
        return pgf_1d_spectral(x, y, z, Lx, k0, kx0, options=options)
    xw = _wrap_unit(x, Lx, options.singular_tol)
    if xw <= options.singular_tol:
        return pgf_1d_self(Lx, k0, kx0, options=options)
    return pgf_1d_axis(xw, Lx, k0, kx0, options=options)
