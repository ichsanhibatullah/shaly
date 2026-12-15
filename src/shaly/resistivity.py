"""Formation-water resistivity: apparent Rw, Pickett-plot fit and temperature correction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._utils import ArrayLike, as_float_array, first_series, restore_type

__all__ = ["PickettFit", "pickett_fit", "rw_from_rwa", "rw_temperature_correction", "rwa"]


def rwa(rt: ArrayLike, phi: ArrayLike, a: float = 1.0, m: float = 2.0) -> ArrayLike:
    """Apparent water resistivity ``Rwa = phi**m * Rt / a`` (equals Rw where Sw = 1)."""
    rt_ = as_float_array(rt)
    phi_ = as_float_array(phi)
    return restore_type(phi_**m * rt_ / a, first_series(rt, phi))


def rw_from_rwa(
    rt: ArrayLike, phi: ArrayLike, a: float = 1.0, m: float = 2.0, percentile: float = 10.0
) -> float:
    """Estimate Rw as a low percentile of Rwa over an interval.

    Water-bearing points have the lowest Rwa, so a low percentile over an
    interval that contains some water-bearing rock is a robust Rw estimate.
    """
    r = as_float_array(rwa(rt, phi, a=a, m=m))
    r = r[np.isfinite(r) & (r > 0)]
    if r.size == 0:
        raise ValueError("no valid Rwa values")
    return float(np.percentile(r, percentile))


@dataclass(frozen=True)
class PickettFit:
    """Result of a Pickett-plot fit on water-bearing points (Sw = 1 line)."""

    m: float
    a_rw: float
    a: float
    n_points: int

    @property
    def rw(self) -> float:
        """Rw implied by the fit for the stated tortuosity factor ``a``."""
        return self.a_rw / self.a

    def rt_at(self, phi: ArrayLike, sw: float = 1.0, n: float = 2.0) -> ArrayLike:
        """Rt on the iso-Sw line for porosity ``phi`` (for drawing Pickett lines)."""
        p = as_float_array(phi)
        return restore_type(self.a_rw / (p**self.m * sw**n), phi)


def pickett_fit(
    rt: ArrayLike, phi: ArrayLike, m: float | None = None, a: float = 1.0
) -> PickettFit:
    """Fit the Sw = 1 line of a Pickett plot to water-bearing points.

    On log-log axes ``log10(Rt) = log10(a*Rw) - m * log10(phi)``. Pass only
    points from a water-bearing interval. If ``m`` is given it is held fixed
    and only ``a*Rw`` is fitted; otherwise both slope and intercept are
    fitted by least squares.
    """
    rt_ = as_float_array(rt).ravel()
    phi_ = as_float_array(phi).ravel()
    ok = np.isfinite(rt_) & np.isfinite(phi_) & (rt_ > 0) & (phi_ > 0)
    x = np.log10(phi_[ok])
    y = np.log10(rt_[ok])
    if x.size < 2:
        raise ValueError("need at least two valid points for a Pickett fit")
    if m is None:
        slope, intercept = np.polyfit(x, y, 1)
        m_fit = -slope
    else:
        m_fit = float(m)
        intercept = float(np.mean(y + m_fit * x))
    return PickettFit(m=float(m_fit), a_rw=float(10**intercept), a=a, n_points=int(x.size))


def rw_temperature_correction(
    rw1: float, t1: float, t2: float, unit: str = "C"
) -> float:
    """Arps (1953) correction of Rw from temperature ``t1`` to ``t2``.

    ``Rw2 = Rw1 * (T1 + c) / (T2 + c)`` with ``c = 21.5`` for degC and
    ``c = 6.77`` for degF.
    """
    c = {"C": 21.5, "F": 6.77}.get(unit.upper())
    if c is None:
        raise ValueError("unit must be 'C' or 'F'")
    return rw1 * (t1 + c) / (t2 + c)
