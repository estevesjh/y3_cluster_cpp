"""haloModel_v2: Child+18 concentration converted to the 200m mass definition.

haloModel.child18_mass_concentration returns c200c as a function of M200c
(Child et al. 2018, 'stacked_nfw'). The lensing model (lensingModel, nfwModel)
uses a 200m NFW profile: masses are M200m and c = R200m / r_s. The original
pipeline passes M200m to the relation and uses the returned c200c as if it
were c200m. This file adds the conversion (both M and c), without changing
haloModel.py:

    M200m --(NFW, c200m)--> M200c --(Child+18)--> c200c --(NFW)--> c200m

M200c and c200m depend on each other, so we iterate to a fixed point.
The density contrasts are 200 rho_m(z) and 200 rho_c(z) = 200 rho_m(z) / Omega_m(z),
with Omega_m(z) = Omega_m (1+z)^3 / [Omega_m (1+z)^3 + 1 - Omega_m] (flat LCDM)
at the same redshift z at which the relation is evaluated (z_halo).

Author: Arwa (Claude-assisted), Dec 2026. Old runs are unchanged: this is only
used when halo_model_cosmosis_v2.py is run with conc_mdef = 200m.
"""
import numpy as np
from haloModel import child18_mass_concentration


def _mu(x):
    """NFW enclosed-mass shape, M(<r) proportional to mu(r/r_s)."""
    return np.log1p(x) - x / (1.0 + x)


def _radius_ratio(c, target, lo, hi, n_iter=60):
    """Solve  mu(c x) / mu(c) / x^3 = target  for x (vectorised bisection).

    x = r_new / r_old for an NFW halo of concentration c = r_old / r_s;
    target = Delta_new / Delta_old (both in the same reference density).
    The left-hand side decreases with x, so the root is unique in [lo, hi].
    """
    c = np.asarray(c, dtype=float)
    lo = np.full_like(c, lo)
    hi = np.full_like(c, hi)
    mu_c = _mu(c)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        g = _mu(c * mid) / mu_c / mid**3 - target
        lo = np.where(g > 0, mid, lo)
        hi = np.where(g > 0, hi, mid)
    return 0.5 * (lo + hi)


def omega_m_at_z(omega_m, z):
    a3 = (1.0 + z) ** 3
    return omega_m * a3 / (omega_m * a3 + 1.0 - omega_m)


def child18_c200m(M200m, z, omega_m, halo_sample='stacked_nfw',
                  c_start=5.0, n_iter=30, tol=1e-6):
    """Child+18 concentration in the 200m definition.

    Parameters
    ----------
    M200m : array, Msun/h
    z : float, redshift of the relation (z_halo)
    omega_m : float, Omega_m of the sampled cosmology

    Returns
    -------
    c200m, M200c, c200c : arrays with the shape of M200m
    """
    M200m = np.atleast_1d(np.asarray(M200m, dtype=float))
    om_z = omega_m_at_z(omega_m, z)
    c_m = np.full_like(M200m, c_start)
    for _ in range(n_iter):
        # 200m -> 200c with the current c200m: r200c < r200m
        x = _radius_ratio(c_m, 1.0 / om_z, 0.05, 1.0)
        c_c = c_m * x
        M200c = M200m * _mu(c_c) / _mu(c_m)
        # Child+18 at M200c
        c_c = child18_mass_concentration(M200c, z, halo_sample=halo_sample)
        # 200c -> 200m: r200m > r200c
        y = _radius_ratio(c_c, om_z, 1.0, 20.0)
        c_m_new = c_c * y
        done = np.max(np.abs(c_m_new - c_m)) < tol
        c_m = c_m_new
        if done:
            break
    return c_m, M200c, c_c
