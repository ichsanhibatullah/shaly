"""shaly: deterministic well-log interpretation on top of lasio.

Shale volume, porosity, water saturation (Archie, Simandoux, Indonesia),
cutoffs and net pay, as plain vectorised functions plus a one-call workflow,
and Monte Carlo uncertainty on net pay (``shaly.uncertainty``).
"""

from . import uncertainty
from .io import read_las, standardize_curves, write_las
from .netpay import Cutoffs, apply_cutoffs, summarize, summarize_zones
from .porosity import (
    percent_to_fraction,
    phi_density,
    phi_effective,
    phi_neutron_density,
    phi_sonic_wyllie,
)
from .resistivity import PickettFit, pickett_fit, rw_from_rwa, rw_temperature_correction, rwa
from .saturation import sw_archie, sw_indonesia, sw_model, sw_simandoux
from .uncertainty import (
    Fixed,
    LogNormal,
    Normal,
    Triangular,
    Uniform,
    run_monte_carlo,
    sample_parameters,
    tornado,
)
from .vshale import (
    gamma_ray_index,
    vsh_clavier,
    vsh_gr,
    vsh_larionov_older,
    vsh_larionov_tertiary,
    vsh_linear,
    vsh_steiber,
)
from .workflow import Parameters, interpret, pick_gr_endpoints, pick_rsh

__version__ = "0.2.0"

__all__ = [
    "Cutoffs",
    "Fixed",
    "LogNormal",
    "Normal",
    "Parameters",
    "PickettFit",
    "Triangular",
    "Uniform",
    "apply_cutoffs",
    "gamma_ray_index",
    "interpret",
    "percent_to_fraction",
    "phi_density",
    "phi_effective",
    "phi_neutron_density",
    "phi_sonic_wyllie",
    "pick_gr_endpoints",
    "pick_rsh",
    "pickett_fit",
    "read_las",
    "run_monte_carlo",
    "rw_from_rwa",
    "rw_temperature_correction",
    "rwa",
    "sample_parameters",
    "standardize_curves",
    "summarize",
    "summarize_zones",
    "sw_archie",
    "sw_indonesia",
    "sw_model",
    "sw_simandoux",
    "tornado",
    "uncertainty",
    "vsh_clavier",
    "vsh_gr",
    "vsh_larionov_older",
    "vsh_larionov_tertiary",
    "vsh_linear",
    "vsh_steiber",
    "write_las",
]
