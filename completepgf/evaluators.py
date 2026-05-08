"""Class-oriented convenience wrappers for PGF/LGF evaluators."""

from __future__ import annotations

from dataclasses import dataclass

from .core import DEFAULT_OPTIONS, SumOptions
from .lgf_1d import lgf_1d, lgf_1d_axis, lgf_1d_self, lgf_1d_series
from .lgf_2d import lgf_2d, lgf_2d_axis, lgf_2d_self, lgf_2d_series
from .lgf_3d import lgf_3d, lgf_3d_ewald_self, lgf_3d_series
from .pgf_1d import pgf_1d, pgf_1d_axis, pgf_1d_self, pgf_1d_spectral
from .pgf_2d import (
    pgf_2d,
    pgf_2d_embedded_plane,
    pgf_2d_ewald,
    pgf_2d_ewald_self,
    pgf_2d_spectral,
)
from .pgf_3d import pgf_3d, pgf_3d_ewald_decomposition, pgf_3d_self, pgf_3d_spectral


@dataclass(frozen=True)
class PGF1D:
    """Parameterized one-dimensional wave-propagating PGF evaluator."""

    Lx: float
    k0: complex
    kx0: complex
    options: SumOptions = DEFAULT_OPTIONS

    def evaluate(self, x: float, y: float, z: float) -> complex:
        return pgf_1d(x, y, z, self.Lx, self.k0, self.kx0, options=self.options)

    __call__ = evaluate

    def spectral(self, x: float, y: float, z: float) -> complex:
        return pgf_1d_spectral(x, y, z, self.Lx, self.k0, self.kx0, options=self.options)

    def axis(self, x: float) -> complex:
        return pgf_1d_axis(x, self.Lx, self.k0, self.kx0, options=self.options)

    def self_term(self) -> complex:
        return pgf_1d_self(self.Lx, self.k0, self.kx0, options=self.options)


@dataclass(frozen=True)
class PGF2D:
    """Parameterized two-dimensional wave-propagating PGF evaluator."""

    Lx: float
    Ly: float
    k0: complex
    kx0: complex
    ky0: complex
    options: SumOptions = DEFAULT_OPTIONS

    def evaluate(self, x: float, y: float, z: float) -> complex:
        return pgf_2d(x, y, z, self.Lx, self.Ly, self.k0, self.kx0, self.ky0, options=self.options)

    __call__ = evaluate

    def spectral(self, x: float, y: float, z: float) -> complex:
        return pgf_2d_spectral(x, y, z, self.Lx, self.Ly, self.k0, self.kx0, self.ky0, options=self.options)

    def ewald(self, x: float, y: float, z: float) -> complex:
        return pgf_2d_ewald(x, y, z, self.Lx, self.Ly, self.k0, self.kx0, self.ky0, options=self.options)

    def embedded_plane(self, x: float, y: float, z: float = 0.0) -> complex:
        return pgf_2d_embedded_plane(
            x, y, z, self.Lx, self.Ly, self.k0, self.kx0, self.ky0, options=self.options
        )

    def self_term(self) -> complex:
        return pgf_2d_ewald_self(self.Lx, self.Ly, self.k0, self.kx0, self.ky0, options=self.options)


@dataclass(frozen=True)
class PGF3D:
    """Parameterized three-dimensional wave-propagating PGF evaluator."""

    Lx: float
    Ly: float
    Lz: float
    k0: complex
    kx0: complex
    ky0: complex
    kz0: complex
    options: SumOptions = DEFAULT_OPTIONS

    def evaluate(self, x: float, y: float, z: float) -> complex:
        return pgf_3d(
            x, y, z, self.Lx, self.Ly, self.Lz, self.k0, self.kx0, self.ky0, self.kz0,
            options=self.options,
        )

    __call__ = evaluate

    def spectral(self, x: float, y: float, z: float) -> complex:
        return pgf_3d_spectral(
            x, y, z, self.Lx, self.Ly, self.Lz, self.k0, self.kx0, self.ky0, self.kz0,
            options=self.options,
        )

    def ewald_decomposition(self, x: float, y: float, z: float) -> complex:
        return pgf_3d_ewald_decomposition(
            x, y, z, self.Lx, self.Ly, self.Lz, self.k0, self.kx0, self.ky0, self.kz0,
            options=self.options,
        )

    def self_term(self) -> complex:
        return pgf_3d_self(
            self.Lx, self.Ly, self.Lz, self.k0, self.kx0, self.ky0, self.kz0,
            options=self.options,
        )


@dataclass(frozen=True)
class LGF1D:
    """Parameterized one-dimensional no-phase static LGF evaluator."""

    Lx: float
    options: SumOptions = DEFAULT_OPTIONS

    def evaluate(self, x: float, y: float, z: float) -> complex:
        return lgf_1d(x, y, z, self.Lx, options=self.options)

    __call__ = evaluate

    def series(self, x: float, y: float, z: float) -> complex:
        return lgf_1d_series(x, y, z, self.Lx, options=self.options)

    def axis(self, x: float) -> complex:
        return lgf_1d_axis(x, self.Lx, options=self.options)

    def self_term(self) -> complex:
        return lgf_1d_self(self.Lx, options=self.options)


@dataclass(frozen=True)
class LGF2D:
    """Parameterized two-dimensional no-phase static LGF evaluator."""

    Lx: float
    Ly: float
    options: SumOptions = DEFAULT_OPTIONS

    def evaluate(self, x: float, y: float, z: float) -> complex:
        return lgf_2d(x, y, z, self.Lx, self.Ly, options=self.options)

    __call__ = evaluate

    def series(self, x: float, y: float, z: float) -> complex:
        return lgf_2d_series(x, y, z, self.Lx, self.Ly, options=self.options)

    def axis(self, x: float) -> complex:
        return lgf_2d_axis(x, self.Lx, self.Ly, options=self.options)

    def self_term(self) -> complex:
        return lgf_2d_self(self.Lx, self.Ly, options=self.options)


@dataclass(frozen=True)
class LGF3D:
    """Parameterized three-dimensional no-phase static LGF evaluator."""

    Lx: float
    Ly: float
    Lz: float
    options: SumOptions = DEFAULT_OPTIONS

    def evaluate(self, x: float, y: float, z: float) -> complex:
        return lgf_3d(x, y, z, self.Lx, self.Ly, self.Lz, options=self.options)

    __call__ = evaluate

    def series(self, x: float, y: float, z: float) -> complex:
        return lgf_3d_series(x, y, z, self.Lx, self.Ly, self.Lz, options=self.options)

    def self_term(self) -> complex:
        return lgf_3d_ewald_self(self.Lx, self.Ly, self.Lz, options=self.options)

