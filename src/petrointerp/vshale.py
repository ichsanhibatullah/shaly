"""Shale volume from the gamma-ray log.

All functions accept scalars, NumPy arrays or pandas Series and return the
same shape. Results are clipped to the physical range [0, 1].
"""

from __future__ import annotations

import numpy as np

from ._utils import ArrayLike, as_float_array, clip01, restore_type

__all__ = [
    "gamma_ray_index",
    "vsh_clavier",
    "vsh_gr",
    "vsh_larionov_older",
    "vsh_larionov_tertiary",
    "vsh_linear",
    "vsh_steiber",
]


def gamma_ray_index(gr: ArrayLike, gr_clean: float, gr_shale: float) -> ArrayLike:
    """Gamma-ray index ``IGR = (GR - GRclean) / (GRshale - GRclean)``, clipped to [0, 1].

    Parameters
    ----------
    gr : array-like
        Gamma-ray log (API).
    gr_clean : float
        GR reading of clean (shale-free) formation, e.g. a low percentile (P5).
    gr_shale : float
        GR reading of pure shale, e.g. a high percentile (P95).
    """
    if gr_shale <= gr_clean:
        raise ValueError("gr_shale must be greater than gr_clean")
    g = as_float_array(gr)
    igr = clip01((g - gr_clean) / (gr_shale - gr_clean))
    return restore_type(igr, gr)


def vsh_linear(gr: ArrayLike, gr_clean: float, gr_shale: float) -> ArrayLike:
    """Linear shale volume, ``Vsh = IGR``. Tends to overestimate Vsh."""
    return gamma_ray_index(gr, gr_clean, gr_shale)


def vsh_larionov_tertiary(gr: ArrayLike, gr_clean: float, gr_shale: float) -> ArrayLike:
    """Larionov (1969) for Tertiary (unconsolidated) rocks.

    ``Vsh = 0.083 * (2 ** (3.7 * IGR) - 1)``
    """
    igr = as_float_array(gamma_ray_index(gr, gr_clean, gr_shale))
    return restore_type(clip01(0.083 * (2.0 ** (3.7 * igr) - 1.0)), gr)


def vsh_larionov_older(gr: ArrayLike, gr_clean: float, gr_shale: float) -> ArrayLike:
    """Larionov (1969) for older (pre-Tertiary, consolidated) rocks.

    ``Vsh = 0.33 * (2 ** (2 * IGR) - 1)``
    """
    igr = as_float_array(gamma_ray_index(gr, gr_clean, gr_shale))
    return restore_type(clip01(0.33 * (2.0 ** (2.0 * igr) - 1.0)), gr)


def vsh_clavier(gr: ArrayLike, gr_clean: float, gr_shale: float) -> ArrayLike:
    """Clavier et al. (1971): ``Vsh = 1.7 - sqrt(3.38 - (IGR + 0.7) ** 2)``."""
    igr = as_float_array(gamma_ray_index(gr, gr_clean, gr_shale))
    return restore_type(clip01(1.7 - np.sqrt(3.38 - (igr + 0.7) ** 2)), gr)


def vsh_steiber(gr: ArrayLike, gr_clean: float, gr_shale: float) -> ArrayLike:
    """Steiber (1970): ``Vsh = IGR / (3 - 2 * IGR)``."""
    igr = as_float_array(gamma_ray_index(gr, gr_clean, gr_shale))
    return restore_type(clip01(igr / (3.0 - 2.0 * igr)), gr)


_METHODS = {
    "linear": vsh_linear,
    "larionov_tertiary": vsh_larionov_tertiary,
    "larionov_older": vsh_larionov_older,
    "clavier": vsh_clavier,
    "steiber": vsh_steiber,
}


def vsh_gr(
    gr: ArrayLike, gr_clean: float, gr_shale: float, method: str = "linear"
) -> ArrayLike:
    """Shale volume from GR with a named method.

    ``method`` is one of ``linear``, ``larionov_tertiary``, ``larionov_older``,
    ``clavier`` or ``steiber``.
    """
    try:
        fn = _METHODS[method]
    except KeyError:
        raise ValueError(f"unknown Vsh method {method!r}; choose from {sorted(_METHODS)}") from None
    return fn(gr, gr_clean, gr_shale)
