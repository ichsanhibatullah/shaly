"""Formation-water resistivity: apparent Rw, Pickett-plot fit, shaly-sand-aware Rw
and temperature correction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._utils import ArrayLike, as_float_array, first_series, restore_type

__all__ = [
    "PickettFit",
    "RwEstimate",
    "estimate_rw",
    "pickett_fit",
    "rt_shale_corrected",
    "rw_from_rwa",
    "rw_shaly",
    "rw_temperature_correction",
    "rwa",
]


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


# --------------------------------------------------------------------------
# Shaly-sand-aware Rw (v0.3)
# --------------------------------------------------------------------------


def rt_shale_corrected(rt: ArrayLike, vsh: ArrayLike, rsh: float) -> ArrayLike:
    """Rt with the shale's parallel conduction removed (Simandoux at Sw = 1).

    ``1/Rt_corr = 1/Rt - Vsh/Rsh``. Plotting ``Rt_corr`` on a Pickett plot
    puts shaly water-bearing points back on the clean-sand Sw = 1 line.
    Points where the shale term explains all the conductivity become NaN.
    """
    rt_ = as_float_array(rt)
    v = as_float_array(vsh)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = 1.0 / rt_ - v / rsh
        out = np.where(c > 0, 1.0 / c, np.nan)
    return restore_type(out, first_series(rt, vsh))


def rw_shaly(
    rt: ArrayLike,
    phi: ArrayLike,
    vsh: ArrayLike | None = None,
    rsh: float | None = None,
    model: str = "simandoux",
    a: float = 1.0,
    m: float = 2.0,
    qv: ArrayLike | None = None,
    b: float | None = None,
) -> ArrayLike:
    """Per-sample Rw implied by a saturation model at Sw = 1.

    Inverts the model for Rw assuming the rock is fully water-bearing:

    * ``archie``:    ``Rw = phi**m * Rt / a`` (this is Rwa)
    * ``simandoux``: ``1/Rt = phi**m / (a Rw) + Vsh/Rsh``
    * ``indonesia``: ``1/sqrt(Rt) = Vsh**(1-Vsh/2)/sqrt(Rsh) + phi**(m/2)/sqrt(a Rw)``
    * ``waxman_smits`` (``phi`` = total porosity, needs ``qv`` and ``b``):
      ``1/Rt = phi**m / a * (1/Rw + B Qv)``

    In shaly water sands Archie's Rwa UNDERSTATES Rw: shale conduction lowers
    Rt and is credited to the water. An Rw that is too low then makes every
    Sw computed with it too low (optimistic). The shaly-sand inversions remove
    the shale's share first.
    Samples where the shale term alone explains Rt return NaN.
    """
    model = model.lower()
    rt_ = as_float_array(rt)
    p = as_float_array(phi)
    like = first_series(rt, phi)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if model == "archie":
            rw = p**m * rt_ / a
        elif model in ("simandoux", "indonesia"):
            if vsh is None or rsh is None:
                raise ValueError(f"{model} needs vsh and rsh")
            v = as_float_array(vsh)
            if model == "simandoux":
                c = 1.0 / rt_ - v / rsh
                rw = np.where(c > 0, p**m / (a * c), np.nan)
            else:
                r = 1.0 / np.sqrt(rt_) - v ** (1.0 - v / 2.0) / np.sqrt(rsh)
                rw = np.where(r > 0, (p ** (m / 2.0) / r) ** 2 / a, np.nan)
        elif model == "waxman_smits":
            if qv is None or b is None:
                raise ValueError("waxman_smits needs qv and b")
            q = as_float_array(qv)
            cw = a / (rt_ * p**m) - b * q
            rw = np.where(cw > 0, 1.0 / cw, np.nan)
        else:
            raise ValueError(f"unknown model {model!r}")
    return restore_type(rw, like)


@dataclass(frozen=True)
class RwEstimate:
    """Rw estimated from a water-bearing interval with several models."""

    by_model: dict
    n_points: int
    statistic: str

    def __getitem__(self, model: str) -> float:
        return self.by_model[model]

    def to_frame(self):
        import pandas as pd

        return pd.DataFrame(
            {"rw": self.by_model, "vs_archie": {k: v / self.by_model["archie"] for k, v in self.by_model.items()}}
        )


def estimate_rw(
    rt: ArrayLike,
    phi: ArrayLike,
    vsh: ArrayLike | None = None,
    rsh: float | None = None,
    models: tuple[str, ...] = ("archie", "simandoux", "indonesia"),
    a: float = 1.0,
    m: float = 2.0,
    statistic: str = "median",
    qv: ArrayLike | None = None,
    b: float | None = None,
    vsh_max: float | None = None,
) -> RwEstimate:
    """Estimate Rw from a WATER-BEARING interval with each model in ``models``.

    Pass only samples you believe are at Sw = 1 (a water leg below the
    contact). ``statistic`` is ``median`` (default, robust) or ``p10``
    (a low percentile, for intervals that may hold some hydrocarbon).
    Comparing models shows how much shale conduction biases the Archie Rwa
    (low, in a shaly water leg). ``vsh_max`` keeps only samples with
    ``Vsh <= vsh_max``: the shale corrections are least reliable in shale.
    """
    if vsh_max is not None:
        if vsh is None:
            raise ValueError("vsh_max needs vsh")
        keep = as_float_array(vsh) <= vsh_max
        rt = as_float_array(rt)[keep]
        phi = as_float_array(phi)[keep]
        vsh = as_float_array(vsh)[keep]
        if qv is not None and np.ndim(qv) > 0:
            qv = as_float_array(qv)[keep]
    out = {}
    n = 0
    for mdl in models:
        r = as_float_array(rw_shaly(rt, phi, vsh=vsh, rsh=rsh, model=mdl, a=a, m=m, qv=qv, b=b))
        r = r[np.isfinite(r) & (r > 0)]
        if r.size == 0:
            raise ValueError(f"no valid Rw values for {mdl}")
        n = max(n, int(r.size))
        if statistic == "median":
            out[mdl] = float(np.median(r))
        elif statistic == "p10":
            out[mdl] = float(np.percentile(r, 10))
        else:
            raise ValueError("statistic must be 'median' or 'p10'")
    return RwEstimate(by_model=out, n_points=n, statistic=statistic)
