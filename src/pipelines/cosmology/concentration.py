"""Mass-concentration relations.

Consolidates the concentration functions previously scattered across
``y3_buzzard/haloModel.py`` (``child18_mass_concentration``,
``peakHeight_nonLinearMass``, ``duffy_concentration_relation``) and
``y3_buzzard/mass_concentration.py`` (``c_from_m200``, the hydro_mc-based
M200m route). ``y3_buzzard/massconcen.py`` is a byte-for-byte duplicate
of the latter (plus a dead, unconditionally-raising
``c_from_m200_ragagnin``) and is not ported.

The ``y3_buzzard`` originals stay in place — this is a copy into the
canonical shared location, not a move; see ``README.md`` in this
directory for why.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import interp1d

from . import hydro_mc

CONC_MDEFS = ("200m", "200c")


def child18_mass_concentration(M200c, z, halo_sample='stacked_nfw'):
    """The concentration mass relation model of Child et al 2018.

    We assume that this is an universal relation that does not depend on cosmology

    Parameters
    -----------------------------------------------------------------------------------------------
    M200c: array_like
        Halo mass in :math:`M_{\\odot}/h`; can be a number or a numpy array.
    z: float
        Redshift
    halo_sample: str
        Can be ``individual_all`` (default), ``individual_relaxed`` (the mean concentration of
        individual, relaxed halos), ``stacked_nfw`` (the stacked profile with with an NFW profile),
        and ``stacked_einasto`` (the stacked profile with with an Einasto profile).

    Returns
    -----------------------------------------------------------------------------------------------
    c: array_like
        Halo concentration; has the same dimensions as ``M``.
    """
    if halo_sample == 'individual_all':
        m = -0.10
        A = 3.44
        b = 430.49
        c0 = 3.19
    elif halo_sample == 'individual_relaxed':
        m = -0.09
        A = 2.88
        b = 1644.53
        c0 = 3.54
    elif halo_sample == 'stacked_nfw':
        m = -0.07
        A = 4.61
        b = 638.65
        c0 = 3.59
    elif halo_sample == 'stacked_einasto':
        m = -0.01
        A = 63.2
        b = 431.48
        c0 = 3.36
    else:
        raise Exception('Unknown halo sample for child18 concentration model, %s.' % (halo_sample))

    Mstar = peakHeight_nonLinearMass(z)
    M_MT = M200c / (Mstar * b)
    c200c = c0 + A * (M_MT**m * (1.0 + M_MT)**-m - 1.0)
    return c200c


def _nfw_mu(x):
    """NFW enclosed-mass shape, M(<r) proportional to mu(r/r_s)."""
    return np.log1p(x) - x / (1.0 + x)


def _nfw_radius_ratio(c, target, lo, hi, n_iter=60):
    """Solve  mu(c x) / mu(c) / x^3 = target  for x (vectorised bisection).

    x = r_new / r_old for an NFW halo of concentration c = r_old / r_s;
    target = Delta_new / Delta_old (both in the same reference density).
    The left-hand side decreases with x, so the root is unique in [lo, hi].
    """
    c = np.asarray(c, dtype=float)
    lo = np.full_like(c, lo)
    hi = np.full_like(c, hi)
    mu_c = _nfw_mu(c)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        g = _nfw_mu(c * mid) / mu_c / mid**3 - target
        lo = np.where(g > 0, mid, lo)
        hi = np.where(g > 0, hi, mid)
    return 0.5 * (lo + hi)


def omega_m_at_z(omega_m, z):
    """Flat-LCDM matter density parameter Omega_m(z)."""
    a3 = (1.0 + z) ** 3
    return omega_m * a3 / (omega_m * a3 + 1.0 - omega_m)


def child18_c200m(M200m, z, omega_m, halo_sample='stacked_nfw',
                  c_start=5.0, n_iter=30, tol=1e-6):
    """Child+18 concentration converted to the 200m mass definition.

    Iterates M200m --(NFW, c200m)--> M200c --(Child+18)--> c200c --(NFW)--> c200m
    to a fixed point using Omega_m(z) at the relation redshift z.

    Returns
    -------
    c200m, M200c, c200c : arrays with the shape of M200m
    """
    M200m_arr = np.asarray(M200m, dtype=float)
    scalar_input = (M200m_arr.ndim == 0)
    M200m_1d = np.atleast_1d(M200m_arr)
    om_z = omega_m_at_z(omega_m, z)
    c_m = np.full_like(M200m_1d, c_start, dtype=float)
    M200c = M200m_1d
    c_c = c_m
    for _ in range(n_iter):
        x = _nfw_radius_ratio(c_m, 1.0 / om_z, 0.05, 1.0)
        c_c = c_m * x
        M200c = M200m_1d * _nfw_mu(c_c) / _nfw_mu(c_m)
        c_c = child18_mass_concentration(M200c, z, halo_sample=halo_sample)
        y = _nfw_radius_ratio(c_c, om_z, 1.0, 20.0)
        c_m_new = c_c * y
        done = np.max(np.abs(c_m_new - c_m)) < tol
        c_m = c_m_new
        if done:
            break
    if scalar_input:
        return c_m[0], M200c[0], c_c[0]
    return c_m, M200c, c_c


def peakHeight_nonLinearMass(z):
    """peakHeight_nonLinearMass

    The non-linear mass. E.g. eqaution 13 in Child et al. 2018
    Mstar is log-linear with redshift.
    log(Mstar) = 12.5 - 1.5*z

    You can check with Colossus
    How to generate the data:
    from colossus.cosmology import cosmology
    from colossus.lss.peaks import nonLinearMass
    cosmology.setCosmology('WMAP7-only')
    z = np.linspace(0, 2, 100)
    Mstar = nonLinearMass(z)
    """
    return 10**(12.5 - 1.5 * z)


DUFFY08_TABLE1 = {
    "200c": (5.71, -0.084, -0.47),
    "vir":  (7.85, -0.081, -0.71),
    "200m": (10.14, -0.081, -1.01),
}


def duffy_concentration_relation(m_h, z_eff=0.4, conc_mdef=None):
    """Duffy et al. (2008, Table 1 full sample) power-law c(M, z).

    Cosmology-independent fit evaluated on the specified mass definition
    (defaulting to the legacy 'vir' coefficients when conc_mdef is None).
    """
    mdef = "vir" if conc_mdef is None else str(conc_mdef).strip().lower()
    if mdef not in DUFFY08_TABLE1:
        raise ValueError(
            f"duffy_concentration_relation: conc_mdef must be one of {tuple(DUFFY08_TABLE1)}, got {conc_mdef!r}"
        )
    amp, slope, z_exp = DUFFY08_TABLE1[mdef]
    m_h_pivot = 2.0e12
    return amp * np.power(m_h / m_h_pivot, slope) * np.power(1.0 + z_eff, z_exp)


# m200 is mass M200m in linear units of solar mass/h^-1
def c_from_m200(m200, z, omega_m, omega_b, sigma8, h0, mstar, mstar_z):
    """Child et al. 2018 eq 18, entered from M200m via the hydro_mc M200m->M200c conversion.

    Uses parameters from the "individual, all" row of Child+18 Table 1
    (distinct from ``child18_mass_concentration``'s default
    ``stacked_nfw`` row), and a caller-supplied ``mstar(z)`` table (eqs
    13-17 of Child+18) rather than the ``peakHeight_nonLinearMass``
    approximation above.
    """
    A = 3.44
    b = 430.49
    m = -0.10
    co = 3.19

    interp = interp1d(mstar_z, mstar)
    Mstar = interp(z)

    # eq 18 demands M200c, not M200m. Convert via the mass-definition
    # relations of Ragagnin, Saro, Singh, & Dolag 2021
    # (https://github.com/aragagnin/hydro_mc).
    M_200c = hydro_mc.mass_from_mm_relation(
        "200m",
        "200c",
        M=m200,
        a=1.0 / (1 + z),
        omega_m=omega_m,
        omega_b=omega_b,
        sigma8=sigma8,
        h0=h0,
    )
    # note M_200c should be strictly less then M_200m

    mmb = M_200c / Mstar / b
    c200 = A * (mmb**m * (1 + mmb) ** (-1 * m) - 1) + co
    return c200
