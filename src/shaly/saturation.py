"""Water saturation models: Archie, Simandoux, Indonesia, Waxman-Smits and dual water.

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

import warnings

import numpy as np

from ._utils import ArrayLike, as_float_array, clip01, first_series, restore_type

__all__ = [
    "b_juhasz",
    "qv_from_cec",
    "qv_from_shale",
    "rwb_from_shale",
    "sw_archie",
    "sw_dual_water",
    "sw_indonesia",
    "sw_model",
    "sw_simandoux",
    "sw_waxman_smits",
    "swb_from_vsh",
]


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


# --------------------------------------------------------------------------
# Cation-exchange models (v0.3): Waxman-Smits and dual water.
# These work on TOTAL porosity and describe the shale by its clay chemistry
# (Qv, or bound water) instead of by Vsh and Rsh alone.
# --------------------------------------------------------------------------


def b_juhasz(rw: float, temp_c: float) -> float:
    """Equivalent counter-ion conductance B (S/m per meq/cc), Juhasz (1981).

    ``B = (-1.28 + 0.225 T - 4.059e-4 T**2) / (1 + Rw**1.23 * (0.045 T - 0.27))``
    with T in degC and Rw in ohm.m at that temperature. This is the usual
    curve fit to Waxman & Smits' laboratory data.
    """
    _check_positive(rw=rw)
    t = float(temp_c)
    return float((-1.28 + 0.225 * t - 4.059e-4 * t**2) / (1.0 + rw**1.23 * (0.045 * t - 0.27)))


def qv_from_cec(cec: ArrayLike, phit: ArrayLike, rho_grain: float = 2.65) -> ArrayLike:
    """Qv (meq/cc of pore volume) from core CEC in meq/100 g.

    ``Qv = CEC * (1 - phit) * rho_grain / (100 * phit)``.
    """
    c = as_float_array(cec)
    p = as_float_array(phit)
    with np.errstate(divide="ignore", invalid="ignore"):
        qv = c * (1.0 - p) * rho_grain / (100.0 * p)
    return restore_type(qv, first_series(cec, phit))


def qv_from_shale(
    vsh: ArrayLike,
    phit: ArrayLike,
    rsh: float,
    phit_shale: float,
    rw: float,
    b: float,
    a: float = 1.0,
    m: float = 2.0,
) -> ArrayLike:
    """Qv from logs, by the normalised-Qv idea of Juhasz (1981).

    The shale's own Qv follows from Waxman-Smits at Sw = 1 in pure shale,
    ``1/Rsh = phit_sh**m / a * (1/Rw + B * Qv_sh)``, and is scaled to each
    sample by the share of its pore volume that is shale pore volume,
    ``Qv = Qv_sh * Vsh * phit_sh / phit``. Use when no core CEC exists.
    """
    _check_positive(rsh=rsh, phit_shale=phit_shale, rw=rw, b=b, a=a, m=m)
    qv_sh = (a / (rsh * phit_shale**m) - 1.0 / rw) / b
    if qv_sh <= 0:
        warnings.warn(
            "shale is less conductive than its pores filled with formation water would be "
            f"(Rsh={rsh:g}, phit_sh={phit_shale:g}, Rw={rw:g}); Qv set to 0. Typical of very "
            "saline brine, where clay counter-ion conduction is negligible, or of an "
            "overstated shale porosity.",
            stacklevel=2,
        )
        qv_sh = 0.0
    v = as_float_array(vsh)
    p = as_float_array(phit)
    with np.errstate(divide="ignore", invalid="ignore"):
        qv = qv_sh * np.clip(v * phit_shale / p, 0.0, 1.0)
    return restore_type(qv, first_series(vsh, phit))


def _newton_sw(f, dfdsw, sw0: np.ndarray, tol: float, max_iter: int) -> np.ndarray:
    sw = sw0.copy()
    for _ in range(max_iter):
        with np.errstate(divide="ignore", invalid="ignore"):
            step = f(sw) / dfdsw(sw)
        sw = np.clip(sw - step, 1e-6, None)
        if np.nanmax(np.abs(step), initial=0.0) < tol:
            break
    return sw


def sw_waxman_smits(
    rt: ArrayLike,
    phit: ArrayLike,
    rw: float,
    qv: ArrayLike,
    b: float | None = None,
    temp_c: float | None = None,
    a: float = 1.0,
    m: float = 2.0,
    n: float = 2.0,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> ArrayLike:
    """Waxman-Smits (1968) total water saturation.

    Solves::

        1/Rt = phit**m* * Swt**n* / a * (1/Rw + B * Qv / Swt)

    for ``Swt`` by Newton iteration (unique root: the right side increases
    with Swt). ``m`` and ``n`` here are the shaly-sand exponents m* and n*.
    Give ``b`` directly or ``temp_c`` to compute it with :func:`b_juhasz`.
    With ``Qv = 0`` this is Archie on total porosity.
    """
    _check_positive(rw=rw, a=a, m=m, n=n)
    if b is None:
        if temp_c is None:
            raise ValueError("give b or temp_c")
        b = b_juhasz(rw, temp_c)
    rt_ = as_float_array(rt)
    p = as_float_array(phit)
    q = as_float_array(qv)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = p**m / a
        ct = 1.0 / rt_
        cw = 1.0 / rw
        bq = b * q
        shape = np.broadcast(k, ct, bq).shape
        sw0 = np.broadcast_to(np.clip((ct / (k * cw)) ** (1.0 / n), 1e-3, 1.0), shape).copy()
        sw = _newton_sw(
            lambda s: k * (cw * s**n + bq * s ** (n - 1.0)) - ct,
            lambda s: k * (n * cw * s ** (n - 1.0) + (n - 1.0) * bq * s ** (n - 2.0)),
            sw0,
            tol,
            max_iter,
        )
    return restore_type(clip01(sw), first_series(rt, phit, qv))


def swb_from_vsh(vsh: ArrayLike, phit: ArrayLike, phit_shale: float) -> ArrayLike:
    """Bound-water saturation for dual water: ``Swb = Vsh * phit_sh / phit`` in [0, 1]."""
    v = as_float_array(vsh)
    p = as_float_array(phit)
    with np.errstate(divide="ignore", invalid="ignore"):
        swb = np.clip(v * phit_shale / p, 0.0, 1.0)
    return restore_type(swb, first_series(vsh, phit))


def rwb_from_shale(rsh: float, phit_shale: float, a: float = 1.0, m: float = 2.0) -> float:
    """Bound-water resistivity from a wet shale: ``Rwb = Rsh * phit_sh**m / a``.

    In pure shale all the pore water is bound (Swb = Swt = 1), so dual water
    reduces to Archie with Rwb.
    """
    _check_positive(rsh=rsh, phit_shale=phit_shale, a=a, m=m)
    return float(rsh * phit_shale**m / a)


def sw_dual_water(
    rt: ArrayLike,
    phit: ArrayLike,
    rw: float,
    rwb: float,
    swb: ArrayLike,
    a: float = 1.0,
    m: float = 2.0,
    n: float = 2.0,
    effective: bool = False,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> ArrayLike:
    """Dual-water model (Clavier, Coates & Dumanoir, 1984).

    Solves::

        1/Rt = phit**m * Swt**n / a * (1/Rw + Swb / Swt * (1/Rwb - 1/Rw))

    for total water saturation ``Swt`` (Newton; ``Swt >= Swb``). With
    ``effective=True`` returns the effective saturation
    ``Swe = (Swt - Swb) / (1 - Swb)``, the share of effective pore space
    that holds free water.
    """
    _check_positive(rw=rw, rwb=rwb, a=a, m=m, n=n)
    rt_ = as_float_array(rt)
    p = as_float_array(phit)
    sb = as_float_array(swb)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = p**m / a
        ct = 1.0 / rt_
        cw = 1.0 / rw
        dc = sb * (1.0 / rwb - cw)  # bound-water excess conductivity
        shape = np.broadcast(k, ct, dc).shape
        sw0 = np.broadcast_to(np.clip((ct / (k * cw)) ** (1.0 / n), 1e-3, 1.0), shape).copy()
        swt = _newton_sw(
            lambda s: k * (cw * s**n + dc * s ** (n - 1.0)) - ct,
            lambda s: k * (n * cw * s ** (n - 1.0) + (n - 1.0) * dc * s ** (n - 2.0)),
            sw0,
            tol,
            max_iter,
        )
        swt = np.clip(np.maximum(swt, sb), 0.0, 1.0)
        out = swt
        if effective:
            out = np.where(sb < 1.0, (swt - sb) / (1.0 - sb), 1.0)
    return restore_type(clip01(out), first_series(rt, phit, swb))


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
