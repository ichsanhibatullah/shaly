"""Porosity from density, neutron and sonic logs.

Porosity is in fractions (v/v). Neutron porosity given in percent can be
converted with :func:`percent_to_fraction`.
"""

from __future__ import annotations

import numpy as np

from ._utils import ArrayLike, as_float_array, clip01, first_series, restore_type

__all__ = [
    "MATRIX_DENSITY",
    "percent_to_fraction",
    "phi_density",
    "phi_effective",
    "phi_neutron_density",
    "phi_sonic_wyllie",
]

#: Typical matrix densities (g/cc).
MATRIX_DENSITY = {"sandstone": 2.65, "limestone": 2.71, "dolomite": 2.87}


def percent_to_fraction(x: ArrayLike) -> ArrayLike:
    """Convert a log in percent (e.g. NPHI in p.u.) to a fraction."""
    return restore_type(as_float_array(x) / 100.0, x)


def phi_density(
    rhob: ArrayLike, rho_matrix: float = 2.65, rho_fluid: float = 1.0
) -> ArrayLike:
    """Density porosity ``(rho_ma - RHOB) / (rho_ma - rho_fl)``, clipped to [0, 1]."""
    if rho_matrix <= rho_fluid:
        raise ValueError("rho_matrix must be greater than rho_fluid")
    r = as_float_array(rhob)
    return restore_type(clip01((rho_matrix - r) / (rho_matrix - rho_fluid)), rhob)


def phi_sonic_wyllie(
    dt: ArrayLike, dt_matrix: float = 55.5, dt_fluid: float = 189.0
) -> ArrayLike:
    """Wyllie time-average sonic porosity ``(DT - DTma) / (DTfl - DTma)`` (us/ft)."""
    d = as_float_array(dt)
    return restore_type(clip01((d - dt_matrix) / (dt_fluid - dt_matrix)), dt)


def phi_neutron_density(
    phid: ArrayLike, phin: ArrayLike, method: str = "average"
) -> ArrayLike:
    """Combine density and neutron porosity into total porosity.

    ``method='average'`` returns ``(PHID + PHIN) / 2`` (liquid-filled formations).
    ``method='rms'`` returns ``sqrt((PHID**2 + PHIN**2) / 2)``, the usual
    gas-zone approximation.
    """
    d = as_float_array(phid)
    n = as_float_array(phin)
    if method == "average":
        phit = (d + n) / 2.0
    elif method == "rms":
        phit = np.sqrt((d**2 + n**2) / 2.0)
    else:
        raise ValueError("method must be 'average' or 'rms'")
    return restore_type(clip01(phit), first_series(phid, phin))


def phi_effective(
    phit: ArrayLike, vsh: ArrayLike, phit_shale: float | None = 0.0
) -> ArrayLike:
    """Effective porosity, removing the porosity carried by shale.

    ``PHIE = PHIT - Vsh * PHIT_shale``. With ``phit_shale=0`` this returns
    ``PHIT`` unchanged; a common shortcut instead is ``PHIT * (1 - Vsh)``,
    which you get by setting ``phit_shale=None``.
    """
    p = as_float_array(phit)
    v = as_float_array(vsh)
    if phit_shale is None:
        phie = p * (1.0 - v)
    else:
        phie = p - v * phit_shale
    return restore_type(clip01(phie), first_series(phit, vsh))
