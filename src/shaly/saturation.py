"""Water saturation models: Archie, Simandoux and Indonesia.

Symbols
-------
rt     : true (deep) formation resistivity, ohm.m
rw     : formation water resistivity at formation temperature, ohm.m
rsh    : shale resistivity, ohm.m
phi    : porosity (effective porosity for the shaly-sand models), v/v
vsh    : shale volume, v/v
a, m, n: tortuosity factor, cementation exponent, saturation exponent

All outputs are clipped to [0, 1]. Inputs may be scalars, arrays or Series.
"""

from __future__ import annotations

import numpy as np

from ._utils import ArrayLike, as_float_array, clip01, first_series, restore_type

__all__ = ["sw_archie", "sw_indonesia", "sw_model", "sw_simandoux"]


def _check_positive(**kw: float) -> None:
    for k, v in kw.items():
        if v <= 0:
            raise ValueError(f"{k} must be positive, got {v}")


def sw_archie(
    rt: ArrayLike, phi: ArrayLike, rw: float, a: float = 1.0, m: float = 2.0, n: float = 2.0
) -> ArrayLike:
    """Archie (1942): ``Sw = (a * Rw / (phi**m * Rt)) ** (1/n)``. For clean formations."""
    _check_positive(rw=rw, a=a, m=m, n=n)
    rt_ = as_float_array(rt)
    phi_ = as_float_array(phi)
    with np.errstate(divide="ignore", invalid="ignore"):
        sw = (a * rw / (phi_**m * rt_)) ** (1.0 / n)
    return restore_type(clip01(sw), first_series(rt, phi))


def sw_simandoux(
    rt: ArrayLike,
    phi: ArrayLike,
    vsh: ArrayLike,
    rw: float,
    rsh: float,
    a: float = 1.0,
    m: float = 2.0,
    n: float = 2.0,
    modified: bool = False,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> ArrayLike:
    """Simandoux (1963) shaly-sand water saturation.

    Solves for Sw in::

        1/Rt = phi**m * Sw**n / (a * Rw * K) + Vsh * Sw / Rsh

    where ``K = 1`` for the classic form and ``K = 1 - Vsh`` when
    ``modified=True`` (the "modified Simandoux" of Bardon & Pied, 1969).

    For ``n = 2`` the quadratic is solved in closed form. For other ``n`` the
    equation is solved by Newton iteration (the left side increases
    monotonically with Sw, so the root is unique).
    """
    _check_positive(rw=rw, rsh=rsh, a=a, m=m, n=n)
    rt_ = as_float_array(rt)
    phi_ = as_float_array(phi)
    v = as_float_array(vsh)
    k = (1.0 - v) if modified else np.ones_like(v)

    with np.errstate(divide="ignore", invalid="ignore"):
        A = phi_**m / (a * rw * k)  # coefficient of Sw**n
        B = v / rsh  # coefficient of Sw
        C = 1.0 / rt_
        if n == 2.0:
            # A Sw^2 + B Sw - C = 0  ->  positive root (stable form)
            disc = np.sqrt(B**2 + 4.0 * A * C)
            sw = 2.0 * C / (B + disc)
        else:
            sw = np.broadcast_to(np.clip((C / A) ** (1.0 / n), 1e-6, 1.0), np.broadcast(A, B, C).shape).copy()
            for _ in range(max_iter):
                f = A * sw**n + B * sw - C
                df = n * A * sw ** (n - 1.0) + B
                step = f / df
                sw = np.clip(sw - step, 1e-9, None)
                if np.nanmax(np.abs(step), initial=0.0) < tol:
                    break
    return restore_type(clip01(sw), first_series(rt, phi, vsh))


def sw_indonesia(
    rt: ArrayLike,
    phi: ArrayLike,
    vsh: ArrayLike,
    rw: float,
    rsh: float,
    a: float = 1.0,
    m: float = 2.0,
    n: float = 2.0,
) -> ArrayLike:
    """Indonesia equation (Poupon & Leveaux, 1971).

    Developed for the fresh-water, high-shale-content sands of Indonesia::

        1/sqrt(Rt) = [ Vsh**(1 - Vsh/2) / sqrt(Rsh) + phi**(m/2) / sqrt(a*Rw) ] * Sw**(n/2)
    """
    _check_positive(rw=rw, rsh=rsh, a=a, m=m, n=n)
    rt_ = as_float_array(rt)
    phi_ = as_float_array(phi)
    v = as_float_array(vsh)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = v ** (1.0 - v / 2.0) / np.sqrt(rsh) + phi_ ** (m / 2.0) / np.sqrt(a * rw)
        sw = (1.0 / (np.sqrt(rt_) * term)) ** (2.0 / n)
    return restore_type(clip01(sw), first_series(rt, phi, vsh))


def sw_model(model: str, **kwargs) -> ArrayLike:
    """Dispatch to a saturation model by name: ``archie``, ``simandoux``,
    ``modified_simandoux`` or ``indonesia``."""
    model = model.lower()
    if model == "archie":
        kwargs.pop("vsh", None)
        kwargs.pop("rsh", None)
        return sw_archie(**kwargs)
    if model == "simandoux":
        return sw_simandoux(**kwargs)
    if model == "modified_simandoux":
        return sw_simandoux(modified=True, **kwargs)
    if model == "indonesia":
        return sw_indonesia(**kwargs)
    raise ValueError(f"unknown saturation model {model!r}")
