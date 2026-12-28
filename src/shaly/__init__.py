"""shaly: deterministic well-log interpretation on top of lasio.

Shale volume, porosity, water saturation (Archie, Simandoux, Indonesia,
Waxman-Smits, dual water), shaly-sand-aware Rw, cutoffs and net pay, as plain
vectorised functions plus a one-call workflow, Monte Carlo uncertainty on net
pay (``shaly.uncertainty``) and physics-based ML features (``shaly.features``).
"""

from . import features, uncertainty
from .features import add_physics_features, physics_features
from .io import read_las, standardize_curves, write_las
from .netpay import Cutoffs, apply_cutoffs, summarize, summarize_zones
from .porosity import (
    percent_to_fraction,
    phi_density,
    phi_effective,
    phi_neutron_density,
    phi_sonic_wyllie,
)
from .resistivity import (
    PickettFit,
    RwEstimate,
    estimate_rw,
    pickett_fit,
    rt_shale_corrected,
    rw_from_rwa,
    rw_shaly,
    rw_temperature_correction,
    rwa,
)
from .saturation import (
    b_juhasz,
    qv_from_cec,
    qv_from_shale,
    rwb_from_shale,
    sw_archie,
    sw_dual_water,
    sw_indonesia,
    sw_model,
    sw_simandoux,
    sw_waxman_smits,
    swb_from_vsh,
)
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
from .workflow import Parameters, interpret, pick_gr_endpoints, pick_phit_shale, pick_rsh

__version__ = "0.3.0"

__all__ = [
    "Cutoffs",
    "Fixed",
    "LogNormal",
    "Normal",
    "Parameters",
    "PickettFit",
    "RwEstimate",
    "Triangular",
    "Uniform",
    "add_physics_features",
    "apply_cutoffs",
    "b_juhasz",
    "estimate_rw",
    "features",
    "gamma_ray_index",
    "interpret",
    "percent_to_fraction",
    "phi_density",
    "phi_effective",
    "phi_neutron_density",
    "phi_sonic_wyllie",
    "physics_features",
    "pick_gr_endpoints",
    "pick_phit_shale",
    "pick_rsh",
    "pickett_fit",
    "qv_from_cec",
    "qv_from_shale",
    "read_las",
    "rt_shale_corrected",
    "run_monte_carlo",
    "rw_from_rwa",
    "rw_shaly",
    "rw_temperature_correction",
    "rwa",
    "rwb_from_shale",
    "sample_parameters",
    "standardize_curves",
    "summarize",
    "summarize_zones",
    "sw_archie",
    "sw_dual_water",
    "sw_indonesia",
    "sw_model",
    "sw_simandoux",
    "sw_waxman_smits",
    "swb_from_vsh",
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
