"""halo_model_cosmosis_v2: halo_model_cosmosis.py plus the option conc_mdef.

Identical to halo_model_cosmosis.py (it imports and calls it), with one new
ini option in the [halo_model] section:

    conc_mdef = 200c_as_is   (default) the original behaviour: Child+18 c200c
                             used directly in the 200m NFW (old runs).
    conc_mdef = 200m         Child+18 converted to the 200m definition, both the
                             mass (M200m -> M200c) and the concentration
                             (c200c -> c200m); see haloModel_v2.child18_c200m.

Only the c(M) relation is affected: with concentration_fixed set, the fixed c
is used as before. concentration_amplitude, if set, multiplies the converted c.
halo_model_cosmosis.py and haloModel.py are not modified.
"""
import numpy as np
from cosmosis.datablock import option_section

import halo_model_cosmosis as _base
from haloModel_v2 import child18_c200m

_MDEFS = ("200c_as_is", "200m")


class _LensingModel200m(_base.lensingModel):
    """lensingModel whose Child+18 concentration is in the 200m definition."""

    def concentration_at_M(self, M, z=0.0, model_name="Child18", **kwargs):
        if model_name != "Child18":
            raise ValueError("halo_model: conc_mdef = 200m is implemented only "
                             "for conc_model = Child18, got %s" % model_name)
        self.c, self.M200c, self.c200c = child18_c200m(M, z, self.omega_m)
        return self.c


def setup(options):
    config = _base.setup(options)
    try:
        mdef = options.get_string(option_section, "conc_mdef",
                                  default="200c_as_is").strip().lower()
    except Exception:
        mdef = "200c_as_is"
    if mdef not in _MDEFS:
        raise ValueError("halo_model: conc_mdef must be one of %s, got %s"
                         % (_MDEFS, mdef))
    print("[halo_model_cosmosis_v2] conc_mdef = %s" % mdef, flush=True)
    return (config, mdef)


def execute(block, config):
    base_config, mdef = config
    if mdef != "200m":
        return _base.execute(block, base_config)
    original = _base.lensingModel
    _base.lensingModel = _LensingModel200m
    try:
        return _base.execute(block, base_config)
    finally:
        _base.lensingModel = original


def cleanup(config):
    return _base.cleanup(config[0])
