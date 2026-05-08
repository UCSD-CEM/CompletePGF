"""Shared numerical utilities for CompletePGF."""

from __future__ import annotations

import cmath
from dataclasses import dataclass
import math
from typing import Tuple

import mpmath as mp

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

try:
    from scipy import special as _scipy_special
except ImportError:  # pragma: no cover - exercised when SciPy is unavailable.
    _scipy_special = None


J = 1j
_PI = math.pi
_EULER_GAMMA = 0.577215664901532860606512090082402431


class WoodAnomalyError(RuntimeError):
    """Raised when a denominator reaches a Wood-anomaly limit."""


@dataclass(frozen=True)
class SumOptions:
    """Controls precision and truncation of the lattice sums.

    The implementation always evaluates in float64 / complex128 with
    NumPy + SciPy, sized by the analytical truncation bounds in
    ``_geometric_truncation`` and ``_gaussian_truncation``.  ``dps`` is
    retained only for the general Lerch-transcendent integral fallback;
    the manuscript benchmark paths use standard double-precision complex
    arithmetic and NumPy/SciPy special functions.
    """

    tol: float = 1e-10
    max_terms: int = 90
    min_terms: int = 4
    dps: int = 40
    singular_tol: float = 1e-12


DEFAULT_OPTIONS = SumOptions()


def _require_scipy_numpy() -> None:
    if _np is None or _scipy_special is None:
        raise ImportError(
            "CompletePGF requires NumPy and SciPy at runtime; "
            "install via `pip install -e CompletePGF` or "
            "`pip install -r CompletePGF/requirements.txt`."
        )


def _geometric_truncation(ratio_log_inv: float, tol: float, *,
                          hard_limit: int = 90, safety: int = 8) -> int:
    """Smallest N such that a geometric tail with per-step decay
    ``exp(-ratio_log_inv)`` falls below ``tol``.

    Used to size fixed NumPy arrays for paired/Bessel sums whose terms decay
    geometrically away from the singular point.  The ``safety`` headroom
    accounts for the slowly-varying prefactors that multiply the leading
    geometric factor (e.g. the ``1/sqrt(z)`` in the K_0 large-argument
    asymptotic).
    """

    if ratio_log_inv <= 0:
        return hard_limit
    # Demand the residual to be tol*1e-4 so that the truncation error is
    # well below the user-requested tol after summation prefactors.
    log_inv_eps = -math.log(max(tol * 1e-4, 1e-300))
    n = int(math.ceil(log_inv_eps / ratio_log_inv)) + safety
    return min(max(n, safety), hard_limit)


def _gaussian_truncation(half_width: float, tol: float, *,
                         hard_limit: int = 90, safety: int = 4) -> int:
    """Smallest N such that a Gaussian tail with per-step half-width
    ``half_width`` (so the n-th term ~ exp(-(n*half_width)^2)) falls below
    ``tol``.

    This is the Ewald-spatial / Ewald-spectral truncation used for the 2D
    and 3D self entries.
    """

    if half_width <= 0:
        return hard_limit
    log_inv_eps = -math.log(max(tol * 1e-4, 1e-300))
    n = int(math.ceil(math.sqrt(log_inv_eps) / half_width)) + safety
    return min(max(n, safety), hard_limit)


def _wrap_unit(x: float, period: float, tol: float) -> float:
    """Map a coordinate to [0, period) for singular-case checks."""

    x_f = float(x)
    period_f = float(period)
    if period_f == 0:
        return x_f
    y = math.fmod(x_f, period_f)
    if y < 0:
        y += period_f
    if abs(y - period_f) <= tol:
        return 0.0
    return y


def _relative_small(shell_sum, total, options: SumOptions) -> bool:
    return abs(shell_sum) <= options.tol * (1 + abs(total))


def _radius3(x: float, y: float, z: float) -> float:
    return math.sqrt(float(x) * float(x) + float(y) * float(y) + float(z) * float(z))


def free_space_green(r: float, k0: complex) -> complex:
    """Free-space Green's function G0(r) = exp(-j k0 r) / (4 pi r)."""

    r_f = abs(float(r))
    if r_f == 0:
        return 0j
    return cmath.exp(-1j * complex(k0) * r_f) / (4 * _PI * r_f)


def lerch_phi(
    z: complex,
    s: complex,
    a: complex,
    *,
    options: SumOptions = DEFAULT_OPTIONS,
) -> complex:
    """Evaluate the Lerch transcendent Phi(z, s, a).

    A direct power series is used inside the unit disk.  Otherwise the
    Laplace-integral continuation

        Phi(z, s, a) = 1/Gamma(s) * int_0^inf t^(s-1) exp(-a t)
                       / (1 - z exp(-t)) dt

    is used for Re(a) > 0 and z away from the branch cut.  This is the
    representation recommended in Fredrik Johansson's discussion of
    reliable Lerch-transcendent evaluation.  The manuscript needs s = 1,
    but the implementation also supports general s where the integral is
    numerically regular.
    """

    zc = complex(z)
    sc = complex(s)
    ac = complex(a)

    if ac.real <= 0:
        raise ValueError("lerch_phi requires Re(a) > 0 for this evaluator")
    if abs(zc - 1) <= options.singular_tol:
        raise WoodAnomalyError("Lerch Phi has a pole at z = 1 for s = 1")

    # The power series is the defining representation inside the unit disk.
    # Use it over most of the disk to avoid the much slower generic contour
    # integral, falling back only near the unit circle where convergence slows.
    if abs(zc) < 0.98:
        total = 0j
        zn = 1 + 0j
        max_iter = max(options.max_terms * 200, options.min_terms + 50)
        for n in range(max_iter):
            add = zn / (n + ac) ** sc
            total += add
            zn *= zc
            if n >= options.min_terms and _relative_small(add, total, options):
                return total
        return total

    with mp.workdps(options.dps):
        z_mp = mp.mpc(zc)
        s_mp = mp.mpc(sc)
        a_mp = mp.mpc(ac)

        def integrand(t):
            return t ** (s_mp - 1) * mp.e ** (-a_mp * t) / (1 - z_mp * mp.e ** (-t))

        return complex(mp.quad(integrand, [0, 1, mp.inf]) / mp.gamma(s_mp))


def _lerch_phi_s1_half(z: complex) -> complex:
    """Closed form for Phi(z, 1, 1/2)."""

    root = cmath.sqrt(complex(z))
    if abs(root) == 0:
        return 2 + 0j
    return cmath.log((1 + root) / (1 - root)) / root


def complex_to_pair(value: complex) -> Tuple[float, float]:
    """Return a Python-float pair useful for CSV/JSON output."""

    value_c = complex(value)
    return float(value_c.real), float(value_c.imag)


_require_scipy_numpy()
