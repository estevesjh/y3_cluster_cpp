"""Halo-model ingredients for cluster lensing and halo bias.

This module provides the physical ingredients used by the cluster-observable
calculations:

* a one-halo NFW contribution to the projected surface density and excess
  surface density, using a chosen mass--concentration relation;
* a two-halo contribution obtained from the nonlinear matter power spectrum
  through ``cluster_toolkit``; and
* the Tinker et al. (2010) halo-bias relation, evaluated from the peak height
  of a halo in the linear matter power spectrum.

For a halo of mass ``M`` at redshift ``z``, ``lensingModel`` stores the
one-halo and two-halo contributions to ``Sigma`` and ``DeltaSigma`` as
separate channels. The two-halo channel also provides the projected
halo--matter correlation function. ``biasModel`` converts the linear power
spectrum into the mass-dependent halo bias used to weight the two-halo term.

The analytic NFW lensing expressions follow Wright & Brainerd (2000). Mass
and radius units, the halo mass definition, and the density normalization
must be kept consistent with the concentration relation and the consuming
observable pipeline.

The mass--concentration relations are implemented in ``concentration.py``.
The original implementation was written by Johnny Esteves on May 16, 2024.
"""
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import CubicSpline
import cluster_toolkit as ct

# Dual-mode import: as a package member (``cosmology.halo_model``) via the
# src/pipelines sys.path convention, or loaded by file path as a CosmoSIS
# module (no package context), where the bootstrap below makes the absolute
# ``cosmology.*`` imports resolve.
_PIPELINES_DIR = str(Path(__file__).resolve().parents[1])
if _PIPELINES_DIR not in sys.path:
    sys.path.insert(0, _PIPELINES_DIR)

from cosmology.nfw_model import sigmaNFW_Analytical, deltaSigmaNFW_Analytical
from cosmology.concentration import (CONC_MDEFS, DUFFY08_TABLE1,
                                     child18_c200m,
                                     child18_mass_concentration,
                                     duffy_concentration_relation)


class lensingModel(object):
    """ Compute the lensing model for a given mass-concentration relation
        and bias model

        The lensing model is basically a halo model with the fist (1h) and second (2h) halos terms.

        The 1h term is a NFW profile (computed analytically, see: Wright & Brained 2000)
        The 2h term is based on a given power-spectrum (computed from cluster toolkit via two point correlation function)

        The outputs are \Delta\Sigma and \Sigma for a given mass M and redshift z.

        All the mass definitions are baseond the mean mass density (e.g. 200m)

        input:
            R : array, radius values

        Example:
        --------
        lensModel = lensingModel(R, omega_m=0.3, odelta=200)
        lensModel.first_halo_term(M, z=0, conc_model_name='Child18')
        lensModel.second_halo_term(z, k, P)

        bias = 3.
        dSigma = lensModel.dSigma['1h'] + bias*lensModel.dSigma['2h']
        Sigma  = lensModel.Sigma['1h'] + bias*lensModel.Sigma['2h']

        twoPointCorrelationFunction = lensModel.Wp
    """
    def __init__(self, R, omega_m=0.3, odelta=200, exclusion=True, conc_mdef="200m"):
        self.omega_m = omega_m
        self.odelta = odelta
        self.exclusion = exclusion
        mdef = str(conc_mdef).strip().lower()
        if mdef not in CONC_MDEFS:
            raise ValueError(
                f"lensingModel: conc_mdef must be one of {CONC_MDEFS}, got {conc_mdef!r}"
            )
        self.conc_mdef = mdef
        self.rhoc0 = 2.77533742639e+11  # Msun/Mpc^3/h^2 (critical density)
        self.rhom0 = self.omega_m * self.rhoc0
        self.R = R

        self.Sigma = {'1h':None, '2h':None}
        self.dSigma = {'1h':None, '2h':None}
        self.sigma_bar = {'1h':None, '2h':None}
        self.m3d = {'1h':None, '2h':None}

    def first_halo_term(self, M, z=0.0, conc_model_name='Child18', conc_mdef=None):
        if not hasattr(self,'c'):
             self.concentration_at_M(M, z=z, model_name=conc_model_name, conc_mdef=conc_mdef)

        if isinstance(M, (int, float)):
            M = np.array([M])

        if isinstance(self.c, (int, float)):
            self.c = self.c * np.ones_like(M)

        # units are Msun/pc^2
        mm, rr  = np.meshgrid(M, self.R, indexing='ij')
        self.Sigma['1h'] = sigmaNFW_Analytical(rr, mm, self.c[:,np.newaxis], rho_c=self.rhom0*(1+z)**3)/1e12
        self.dSigma['1h'] = deltaSigmaNFW_Analytical(rr, mm, self.c[:,np.newaxis], rho_c=self.rhom0*(1+z)**3)/1e12
        self.sigma_bar['1h'] = self.Sigma['1h'] + self.dSigma['1h']

    def second_halo_term(self, z, k, P, r_xi=None, xi_mm=None):
        ## Cluster Toolkit Halo-Halo projected \Sigma and \Delta \Sigma second halo term computation
        ## It also computed the 2-point correlation function \Xi_{mm}
        # The mass and concentration are dummy values
        # The redshift is needed if the power-spectrum is non linear
        p2h = ct_2hTerm(self.omega_m, Md=1e14, cd=5, bias=1.0)
        p2h.pk_to_dsigma(self.R, k, P, z, r_xi=r_xi, xi_mm=xi_mm)
        self.Sigma['2h'] = p2h.Sigma
        self.dSigma['2h'] = p2h.dSigma
        self.sigma_bar['2h'] = p2h.sigma_bar
        self.Wp = p2h.Xi
        rho_m_h = self.omega_m * p2h.RHO_C
        self.m3d['2h'] = ct_2hTerm.m3d_at_r(self.R, self.Wp, rho_m=rho_m_h)

    def concentration_at_M(self, M, z=0.0, model_name="Child18", conc_mdef=None,
                           halo_sample="stacked_nfw", **kwargs):
        """ Set the mass-concentration model
        """
        mdef = self.conc_mdef if conc_mdef is None else str(conc_mdef).strip().lower()
        if mdef not in CONC_MDEFS:
            raise ValueError(
                f"lensingModel: conc_mdef must be one of {CONC_MDEFS}, got {mdef!r}"
            )
        if model_name=="Child18":
            if mdef == "200m":
                self.c, self.M200c, self.c200c = child18_c200m(
                    M, z, self.omega_m, halo_sample=halo_sample
                )
            else:
                self.c = child18_mass_concentration(M, z, halo_sample=halo_sample)

        elif model_name == 'Duffy08':
            self.c = duffy_concentration_relation(M, z_eff=z, conc_mdef=mdef)
        else:
            raise Exception('Unknown mass-concentration model, %s.' % (model_name))
        return self.c


class max1h2hOperators(object):
    """Operators for 3D halo-exclusion max(1h, 2h) profile assembly.

    Computes the 2D matching tables (shape: (n_z, n_M)) that bridge the
    1-halo core and the decoupled 2-halo outer tail:
        - rtrans: 3D crossing scale r_trans(M, z) where xi_1h = b * xi_nl
        - c0: Core mass decoupling constant C_0(M, z) = [M_3D,1h(<r_trans) - b * M_3D,2h(<r_trans)] / pi
        - delta_gap_0: Surface density boundary gap Delta_gap^(Sigma)(M, z) = b * Sigma_hh(r_trans) - Sigma_1h(r_trans)
        - delta_gap_1: Excess surface density boundary gap Delta_gap(M, z) = [b * DeltaSigma_hh(r_trans) + C_0 / r_trans^2] - DeltaSigma_1h(r_trans)
    """

    def __init__(self, lens_model):
        self.lens_model = lens_model

    @staticmethod
    def _interp_2d_log_r(ln_rq, ln_r_grid, data_2d):
        """Piecewise-linear interpolation along log(r) for 2D arrays shape (n_z, n_M)."""
        d = np.diff(ln_r_grid)
        dln_r = d[0]
        rows = np.arange(ln_rq.shape[0])[:, None]
        # Fast path: uniform log-spaced grid (standard in cosmology pipelines)
        if np.all(np.abs(d - dln_r) < 1e-6 * np.abs(dln_r)):
            fj = (ln_rq - ln_r_grid[0]) / dln_r
            j = np.clip(fj.astype(int), 0, len(ln_r_grid) - 2)
            w = fj - j
            y0 = data_2d[rows, j]
            y1 = data_2d[rows, j + 1]
            out = y0 + w * (y1 - y0)
        else:
            j = np.clip(np.searchsorted(ln_r_grid, ln_rq) - 1, 0, len(ln_r_grid) - 2)
            x0 = ln_r_grid[j]
            x1 = ln_r_grid[j + 1]
            y0 = data_2d[rows, j]
            y1 = data_2d[rows, j + 1]
            slope = (y1 - y0) / (x1 - x0)
            out = y0 + slope * (ln_rq - x0)
        out = np.where(ln_rq < ln_r_grid[0], data_2d[rows, 0], out)
        out = np.where(ln_rq > ln_r_grid[-1], data_2d[rows, -1], out)
        return out

    def compute_rtrans(self, M, z, bias, r_xi, xi_nl, conc=None):
        """Compute the 2D crossing scale r_trans(M, z) where xi_1h = b * xi_nl.

        Parameters
        ----------
        M : array_like, shape (n_M,)
            Halo masses (Msun/h).
        z : array_like, shape (n_z,)
            Redshifts.
        bias : array_like, shape (n_z, n_M)
            Halo bias b(M, z).
        r_xi : array_like, shape (n_r,)
            Comoving radial grid (Mpc/h).
        xi_nl : array_like, shape (n_z, n_r)
            Nonlinear matter correlation function xi_nl(r, z).
        conc : array_like, shape (n_M,), optional
            Halo concentrations. If None, uses self.lens_model.c.

        Returns
        -------
        r_trans : ndarray, shape (n_z, n_M)
            Crossing radius in Mpc/h.
        """
        M_arr = np.atleast_1d(M)
        bias_arr = np.atleast_2d(bias)
        r_arr = np.asarray(r_xi, dtype=float)
        xi_arr = np.atleast_2d(xi_nl)

        if conc is None:
            conc = getattr(self.lens_model, 'c', None)
            if conc is None:
                conc = self.lens_model.concentration_at_M(
                    M_arr, z=0.0, model_name='Child18')
        c_arr = np.asarray(conc, dtype=float)
        if c_arr.ndim == 0 or c_arr.size == 1:
            c_arr = np.full(M_arr.size, float(c_arr))

        rho_m = self.lens_model.rhom0
        r200 = (3.0 * M_arr / (800.0 * np.pi * rho_m))**(1.0 / 3.0)
        rs = r200 / c_arr
        delta_c = (200.0 / 3.0) * c_arr**3 / (np.log(1.0 + c_arr) - c_arr / (1.0 + c_arr))
        rho_s = delta_c * rho_m

        # Window optimization: crossing r_trans lies strictly in [0.2, 50.0] Mpc/h
        # across all cluster masses (10^12 to 10^16 Msun/h) and redshifts (0 to 3)
        mask = (r_arr >= 0.2) & (r_arr <= 50.0)
        if np.any(mask):
            idx_win = np.where(mask)[0]
            i0 = max(0, idx_win[0] - 1)
            i1 = min(len(r_arr), idx_win[-1] + 2)
        else:
            i0, i1 = 0, len(r_arr)
        r_sub = r_arr[i0:i1]

        # xi_1h on subgrid has shape (1, n_M, n_sub)
        x_sub = r_sub[None, :] / rs[:, None]
        xi_1h_sub = rho_s[:, None] / (rho_m * x_sub * (1.0 + x_sub)**2) - 1.0

        # xi_2h on subgrid has shape (n_z, n_M, n_sub)
        diff_sub = xi_1h_sub[None, :, :] - (bias_arr[:, :, None] * xi_arr[:, None, i0:i1])

        # Bracket crossing detection on subgrid
        is_crossing = (diff_sub[:, :, :-1] >= 0) & (diff_sub[:, :, 1:] <= 0)
        idx_cross = np.argmax(is_crossing, axis=-1) + i0
        ra = r_arr[idx_cross]
        rb = r_arr[idx_cross + 1]

        has_cross = np.any(is_crossing, axis=-1)
        ra = np.where(has_cross, ra, np.maximum(r_arr[0], 0.25 * r200[None, :]))
        rb = np.where(has_cross, rb, np.minimum(r_arr[-1], 4.0 * r200[None, :]))

        # Vectorized bisection over (n_z, n_M) with O(1) grid interpolation
        ln_r_arr = np.log(r_arr)
        for _ in range(5):
            rmid = np.sqrt(ra * rb)
            xmid = rmid / rs[None, :]
            x1h_mid = rho_s[None, :] / (rho_m * xmid * (1.0 + xmid)**2) - 1.0
            x2h_mid = bias_arr * self._interp_2d_log_r(np.log(rmid), ln_r_arr, xi_arr)
            f_mid = x1h_mid - x2h_mid
            ra = np.where(f_mid > 0, rmid, ra)
            rb = np.where(f_mid <= 0, rmid, rb)

        return np.sqrt(ra * rb)

    def compute_c0(self, r_trans, M, z, bias, r_xi, m3d_hh, conc=None):
        """Compute the 2D core mass decoupling constant C_0(M, z) in (Msun/h).

        C_0(M, z) = [M_3D,1h(<r_trans) - b(M, z) * M_3D,2h(<r_trans)] / pi
        """
        M_arr = np.atleast_1d(M)
        bias_arr = np.atleast_2d(bias)
        r_arr = np.asarray(r_xi, dtype=float)
        m3d_2h_arr = np.atleast_2d(m3d_hh)

        if conc is None:
            conc = getattr(self.lens_model, 'c', None)
            if conc is None:
                conc = self.lens_model.concentration_at_M(
                    M_arr, z=0.0, model_name='Child18')
        c_arr = np.asarray(conc, dtype=float)
        if c_arr.ndim == 0 or c_arr.size == 1:
            c_arr = np.full(M_arr.size, float(c_arr))

        rho_m = self.lens_model.rhom0
        r200 = (3.0 * M_arr / (800.0 * np.pi * rho_m))**(1.0 / 3.0)
        rs = r200 / c_arr
        delta_c = (200.0 / 3.0) * c_arr**3 / (np.log(1.0 + c_arr) - c_arr / (1.0 + c_arr))
        rho_s = delta_c * rho_m

        ln_r_arr = np.log(r_arr)
        xk = r_trans / rs[None, :]
        m1h = (4.0 * np.pi * rho_s[None, :] * (rs[None, :]**3) * (np.log(1.0 + xk) - xk / (1.0 + xk))
               - (4.0 / 3.0) * np.pi * rho_m * r_trans**3)
        m2h = self._interp_2d_log_r(np.log(r_trans), ln_r_arr, m3d_2h_arr)

        return (m1h - bias_arr * m2h) / np.pi

    def compute_delta_gap_0(self, r_trans, M, z, bias, conc=None, z_density=0.0):
        """Compute the 2D surface density boundary gap Delta_gap^(Sigma)(M, z) in (Msun/pc^2).

        Delta_gap^(Sigma)(M, z) = b(M, z) * Sigma_hh(r_trans, z) - Sigma_1h(r_trans, M)
        """
        M_arr = np.atleast_1d(M)
        bias_arr = np.atleast_2d(bias)

        if conc is None:
            conc = getattr(self.lens_model, 'c', None)
            if conc is None:
                conc = self.lens_model.concentration_at_M(
                    M_arr, z=0.0, model_name='Child18')
        c_arr = np.asarray(conc, dtype=float)
        if c_arr.ndim == 0 or c_arr.size == 1:
            c_arr = np.full(M_arr.size, float(c_arr))

        rho_c_z = self.lens_model.rhom0 * (1.0 + z_density)**3
        ln_R_2h = np.log(self.lens_model.R)
        sig_2h = np.atleast_2d(self.lens_model.Sigma['2h'])

        s2h = self._interp_2d_log_r(np.log(r_trans), ln_R_2h, sig_2h)
        s1h = sigmaNFW_Analytical(r_trans, M_arr[None, :], c_arr[None, :], rho_c=rho_c_z) / 1e12

        return bias_arr * s2h - s1h

    def compute_delta_gap_1(self, r_trans, c0, M, z, bias, conc=None, z_density=0.0):
        """Compute the 2D excess surface density boundary gap Delta_gap(M, z) in (Msun/pc^2).

        Delta_gap(M, z) = [b(M, z) * DeltaSigma_hh(r_trans, z) + c0 / r_trans^2] - DeltaSigma_1h(r_trans, M)
        """
        M_arr = np.atleast_1d(M)
        bias_arr = np.atleast_2d(bias)

        if conc is None:
            conc = getattr(self.lens_model, 'c', None)
            if conc is None:
                conc = self.lens_model.concentration_at_M(
                    M_arr, z=0.0, model_name='Child18')
        c_arr = np.asarray(conc, dtype=float)
        if c_arr.ndim == 0 or c_arr.size == 1:
            c_arr = np.full(M_arr.size, float(c_arr))

        rho_c_z = self.lens_model.rhom0 * (1.0 + z_density)**3
        ln_R_2h = np.log(self.lens_model.R)
        dsig_2h = np.atleast_2d(self.lens_model.dSigma['2h'])

        ds2h = self._interp_2d_log_r(np.log(r_trans), ln_R_2h, dsig_2h)
        ds1h = deltaSigmaNFW_Analytical(r_trans, M_arr[None, :], c_arr[None, :], rho_c=rho_c_z) / 1e12
        c0_term = (c0 / (r_trans * r_trans)) / 1e12

        return (bias_arr * ds2h + c0_term) - ds1h


class biasModel:
    """ Compute the Bias Tinker et al. 2010 model
        for a given linear power-spectrum

        The calculation is based on the peak height of a top-hat sphere
        of lagrangian radius R corresponding to a mass M of linear
        power-spectrum.

        This class call cluster_toolkit to compute the peak height
        https://cluster-toolkit.readthedocs.io/en/latest/

        input:
            k : array, wavenumbers
            P : array, linear power-spectrum
            z : array, redshift

        Example:
        --------
        bM = biasModel(k, P, omega_m=0.3)
        bias = bM.bias_at_M(M, odelta=200)
    """
    def __init__(self, k, P, omega_m=0.3, odelta=200):
        self.k = k
        self.P = P
        self.omega_m = omega_m
        self.odelta = odelta

    def bias_at_M(self, M):
        """ Compute the bias for a given mass M

        Based on Bias Tinker et al. 2010 Eqn 6

        Computes peak height of top hat sphere of lagrangian radius R [Mpc/h comoving]
        corresponding to a mass M [Msun/h] of linear power spectrum.
        """
        if not hasattr(self,'nu'):
            self.nu = self.compute_nu(M)

        bias = self.bias_at_nu(self.nu, odelta=self.odelta)
        return bias

    def nu_at_M(self, M):
        """ Compute peak-height
        https://cluster-toolkit.readthedocs.io/en/latest/api/cluster_toolkit.peak_height.html#cluster_toolkit.peak_height.nu_at_M

        """
        Nu0 = ct.peak_height.nu_at_M(M, self.k, self.P, self.omega_m)
        return Nu0

    def bias_at_nu(self,nu):
        """ Bias Tinker et a. 2010 Eqn 6
        """
        A, a, B, b, C, c = self.get_tinker_pars()
        bias = self._bias_at_nu(nu, A, a, B, b, C, c, deltac=1.686)
        return bias

    def get_tinker_pars(self):
        y = np.log10(self.odelta)
        # for delta=200
        tinker_best_fit = {
            'A': 1.0 + 0.24*y*np.exp(- (4/y)**4),
            'a': 0.44*y - 0.88,
            'B': 0.183,
            'b': 1.5,
            'C': 0.019+0.107*y+0.19*np.exp(-(4/y)**4),
            'c': 2.4
        }
        return [tinker_best_fit[col] for col in ['A','a','B','b','C','c']]

    def _bias_at_nu(self, nu, A, a, B, b, C, c, deltac=1.686):
        """ Bias Tinker et a. 2010 Eqn 6
        """
        res = 1.0 - A * nu**a/ (nu**a + deltac**a)
        res+= B * nu**b
        res+= C* nu**c
        return res

## Using Cluster Tool-kit
# The NSIZE of 50 is fast and has an accuracy of 0.1%
class ct_2hTerm(object):
    ## following cluster toolkit definition
    RHO_C = 2.77533742639e+11 # Msun/Mpc^3/h^2 (critical density)

    def __init__(self,omega_m=0.3,exclusion=True,NSIZE=50, Md=1e13, cd=4.,bias=1.00,
                 dsigma_method='direct'):
        self.omega_m = omega_m
        self.NSIZE = NSIZE
        self.Rfix = np.logspace(-3., 3., NSIZE, base=10) #Xi_hm MUST be evaluated to higher than BAO
        # Md/cd parameterize cluster_toolkit's inner-edge NFW extension in
        # Sigma_at_R (below Rfix[0]) and the 'sandwich' stabilizer; the
        # published table is the pure b=1 two-halo term under both methods.
        self.Md, self.cd = Md, cd
        self.bias = bias
        # 'exclusion' is a deprecated no-op kept for call-site
        # compatibility: the NFW add/subtract pair it used to gate is a
        # numerical stabilizer, not physics, and only enters the
        # 'sandwich' method (where skipping it is never correct).
        self.exclusion = exclusion
        if dsigma_method not in ('direct', 'sandwich'):
            raise ValueError("dsigma_method must be 'direct' or 'sandwich', "
                             "got %r" % (dsigma_method,))
        self.dsigma_method = dsigma_method
        self.Sigma = None
        self.dSigma = None
        self.sigma_bar = None
        self.m3d = None
        self._r_ext = None
        self._sigma_ext = None

    @classmethod
    def m3d_at_r(cls, r_grid, xi_grid, rho_m=None, n_gl=5):
        r"""Enclosed 3D mass profile M_3D(<r):
            M_3D(<r) = 4*pi * rho_m * \int_0^r r'^2 \xi(r') dr'
                     = 4*pi * rho_m * \int_0^r r'^3 \xi(r') d\ln r'
        evaluated via Gauss-Legendre quadrature on logarithmic intervals.
        Below r_grid[0], assumes an analytic flat core:
            M_3D(<r_0) = (4*pi/3) * rho_m * xi(r_0) * r_0^3.

        Parameters
        ----------
        r_grid : array_like, shape (n_r,)
            Comoving radial grid (Mpc/h), must be strictly increasing.
        xi_grid : array_like, shape (n_r,) or (n_z, n_r)
            Correlation function values on r_grid.
        rho_m : float or array_like, optional
            Background matter density (Msun * h^2 / Mpc^3). If None,
            uses 1.0 (returning the volume integral / mass per unit density).
        n_gl : int, optional
            Gauss-Legendre quadrature order per log interval (default: 5).

        Returns
        -------
        m3d : ndarray, shape (n_r,) or (n_z, n_r)
            Enclosed 3D mass profile M_3D(<r) in Msun/h (or (Mpc/h)^3 if rho_m=1).
        """
        r_arr = np.asarray(r_grid, dtype=float)
        xi_arr = np.asarray(xi_grid, dtype=float)
        is_1d = (xi_arr.ndim == 1)
        if is_1d:
            xi_arr = xi_arr[np.newaxis, :]

        lnr = np.log(r_arr)
        dlnr = np.diff(lnr)
        xg, wg = np.polynomial.legendre.leggauss(n_gl)
        t_nodes = lnr[:-1, None] + 0.5 * dlnr[:, None] * (xg[None, :] + 1.0)
        w_nodes = 0.5 * dlnr[:, None] * wg[None, :]
        exp_3t = np.exp(3.0 * t_nodes)

        # Gauss-Legendre quadrature on logarithmic intervals. Within interval i
        # [lnr[i], lnr[i+1]], quadrature nodes are t = lnr[i] + u * dlnr[i]
        # where u = 0.5 * (xg + 1). Direct linear interpolation between knots:
        #   xi(t) = xi_i + u * (xi_{i+1} - xi_i)
        # evaluates in pure NumPy vectorization with zero spline overhead or
        # knot search.
        u = 0.5 * (xg + 1.0)
        xi_left = xi_arr[:, :-1, np.newaxis]
        xi_right = xi_arr[:, 1:, np.newaxis]
        xi_eval = xi_left + (xi_right - xi_left) * u[np.newaxis, np.newaxis, :]
        integrand = exp_3t[None, :, :] * xi_eval
        steps = np.sum(w_nodes[None, :, :] * integrand, axis=-1)

        cum = np.cumsum(steps, axis=-1)
        zeros = np.zeros((xi_arr.shape[0], 1), dtype=float)
        cum = np.concatenate([zeros, cum], axis=-1)
        cum += (1.0 / 3.0) * (r_arr[0]**3) * xi_arr[:, 0:1]
        cum *= 4.0 * np.pi

        if rho_m is not None:
            cum = cum * rho_m

        return cum[0] if is_1d else cum

    # Physical aliases and convenience methods
    mass_3d_at_r = m3d_at_r
    enclosed_mass_3d = m3d_at_r
    m3d = m3d_at_r
    int_r2_xi = m3d_at_r
    int_r2_xi_nl = m3d_at_r
    cumulative_volume_integral = m3d_at_r

    def mass_3d(self, r_grid=None, rho_m=None, n_gl=5):
        """Enclosed 3D mass profile M_3D,hh(<r) for the 2-halo term (b=1) via GL."""
        if r_grid is None:
            r_grid = self.Rfix
        if rho_m is None:
            rho_m = self.omega_m * self.RHO_C
        if not hasattr(self, '_xi_rfix') or self._xi_rfix is None:
            raise RuntimeError("pk_to_sigma must be called before mass_3d")
        return self.m3d_at_r(r_grid, self._xi_rfix, rho_m=rho_m, n_gl=n_gl)

    def _pk_to_xi(self,k,pk):
        assert np.ndim(pk) == 1, "per-z P(k) slice expected"
        xi_mm = ct.xi.xi_mm_at_r(self.Rfix, k, pk)
        return ct.xi.xi_2halo(self.bias, xi_mm)

    def _pk_to_sigma(self,Rp,k,pk):
        xi_2halo = self._pk_to_xi(k, pk)
        Sigma_mm = ct.deltasigma.Sigma_at_R(Rp, self.Rfix, xi_2halo, self.Md, self.cd, self.omega_m)
        return Sigma_mm, xi_2halo

    def _to_dsigma(self,Rp,sigma):
        dSigma_mm = ct.deltasigma.DeltaSigma_at_R(Rp, Rp, sigma, self.Md, self.cd, self.omega_m)
        return dSigma_mm

    @staticmethod
    def _dsigma_direct(r_grid, sigma_grid, Rp):
        """DeltaSigma = Sigmabar(<R) - Sigma(R) by cumulative trapezoid of
        Sigma R dR on a log-spaced grid extended well below Rp.min(), so
        the two-halo interior mass is integrated rather than modeled."""
        lnr = np.log(r_grid)
        integrand = sigma_grid * r_grid**2  # Sigma R dR = Sigma R^2 dlnR
        cum = np.concatenate([[0.0], np.cumsum(
            0.5*(integrand[1:] + integrand[:-1]) * np.diff(lnr))])
        cum += 0.5 * sigma_grid[0] * r_grid[0]**2  # flat inner disc
        sigma_bar = 2.0 * cum / r_grid**2
        return np.interp(np.log(Rp), lnr, sigma_bar - sigma_grid)

    @staticmethod
    def _make_r_ext(Rp):
        r_min = min(1e-3, float(np.min(Rp)))
        return np.logspace(np.log10(r_min), np.log10(float(np.max(Rp))), 256)

    def _extract_xi_rfix(self, r_xi, xi_mm, n_z):
        r_xi_arr = np.asarray(r_xi, dtype=float)
        xi_2d = np.atleast_2d(np.asarray(xi_mm, dtype=float))
        if xi_2d.shape != (n_z, r_xi_arr.size):
            raise ValueError(
                "xi_mm must have shape (%d, %d), got %r"
                % (n_z, r_xi_arr.size, xi_2d.shape)
            )
        if r_xi_arr.size == self.Rfix.size and np.allclose(r_xi_arr, self.Rfix, rtol=1e-10, atol=0.0):
            xi_sub = xi_2d
        else:
            xi_sub = None
            if self.Rfix.size > 1 and (r_xi_arr.size - 1) % (self.Rfix.size - 1) == 0:
                step = (r_xi_arr.size - 1) // (self.Rfix.size - 1)
                if np.allclose(r_xi_arr[::step], self.Rfix, rtol=1e-10, atol=0.0):
                    xi_sub = xi_2d[:, ::step]
            if xi_sub is None:
                if r_xi_arr[0] <= self.Rfix[0] * (1.0 + 1e-12) and r_xi_arr[-1] >= self.Rfix[-1] * (1.0 - 1e-12):
                    ln_r_xi = np.log(r_xi_arr)
                    ln_rfix = np.log(self.Rfix)
                    if np.all(np.isfinite(xi_2d)):
                        xi_sub = CubicSpline(ln_r_xi, xi_2d, axis=1)(ln_rfix)
                    else:
                        xi_sub = np.empty((n_z, self.Rfix.size), dtype=float)
                        for i in range(n_z):
                            xi_sub[i] = np.interp(ln_rfix, ln_r_xi, xi_2d[i])
                else:
                    return None
        return np.ascontiguousarray(xi_sub, dtype=float)

    def pk_to_sigma(self, Rp, k, pk, zvec, r_xi=None, xi_mm=None):
        zvec = np.atleast_1d(zvec)
        xi_sub = None
        if r_xi is not None and xi_mm is not None:
            xi_sub = self._extract_xi_rfix(r_xi, xi_mm, zvec.size)
        if xi_sub is None or pk is not None:
            if pk is not None:
                pk = np.atleast_2d(pk)
                assert pk.shape == (zvec.size, k.size), \
                    "P(k, z) must be (n_z, n_k) = (%d, %d), got %r" % (
                        zvec.size, k.size, pk.shape)
        self.zvec = zvec
        self.Sigma = np.zeros((zvec.size, Rp.size))
        self.Xi = self.Sigma.copy()
        self._xi_rfix = np.zeros((zvec.size, self.Rfix.size), dtype=float)

        ln_Rp = np.log(Rp)
        ln_Rfix = np.log(self.Rfix)
        for i in range(zvec.size):
            if xi_sub is not None:
                xi_2halo = ct.xi.xi_2halo(self.bias, np.ascontiguousarray(xi_sub[i], dtype=float))
            else:
                xi_2halo = self._pk_to_xi(k, pk[i])
            self._xi_rfix[i] = xi_2halo
            self.Xi[i] = np.interp(ln_Rp, ln_Rfix, xi_2halo)

        if self.dsigma_method == 'direct':
            r_ext = self._make_r_ext(Rp)
            sigma_ext = np.empty((zvec.size, r_ext.size), dtype=float)
            for i in range(zvec.size):
                sigma_ext[i] = ct.deltasigma.Sigma_at_R(
                    r_ext, self.Rfix, self._xi_rfix[i], self.Md, self.cd, self.omega_m
                )
            self._r_ext = r_ext
            self._sigma_ext = sigma_ext
            ln_r_ext = np.log(r_ext)
            if np.all(np.isfinite(sigma_ext)):
                self.Sigma = np.ascontiguousarray(
                    CubicSpline(ln_r_ext, sigma_ext, axis=1)(ln_Rp), dtype=float
                )
            else:
                for i in range(zvec.size):
                    if np.all(np.isfinite(sigma_ext[i])):
                        self.Sigma[i] = CubicSpline(ln_r_ext, sigma_ext[i])(ln_Rp)
                    else:
                        self.Sigma[i] = np.interp(ln_Rp, ln_r_ext, sigma_ext[i])
        else:
            self._r_ext = None
            self._sigma_ext = None
            for i in range(zvec.size):
                self.Sigma[i] = ct.deltasigma.Sigma_at_R(
                    Rp, self.Rfix, self._xi_rfix[i], self.Md, self.cd, self.omega_m
                )
        return

    def pk_to_dsigma(self, Rp, k, pk, zvec=None, r_xi=None, xi_mm=None):
        self.R = Rp
        if zvec is None:
            zvec = np.atleast_1d(0.0)

        # check if Sigma is computed
        if not hasattr(self, 'Sigma') or self.Sigma is None:
            self.pk_to_sigma(Rp, k, pk, zvec, r_xi=r_xi, xi_mm=xi_mm)

        # convert to delta sigma
        self.dSigma = np.zeros((self.zvec.size, Rp.size))

        if self.dsigma_method == 'direct':
            has_cached_ext = (
                self._sigma_ext is not None
                and self._r_ext is not None
                and self._sigma_ext.shape[0] == self.zvec.size
                and self._r_ext[0] <= float(np.min(Rp)) * (1.0 + 1e-12)
                and self._r_ext[-1] >= float(np.max(Rp)) * (1.0 - 1e-12)
            )
            if has_cached_ext:
                for i in range(self.zvec.size):
                    self.dSigma[i] = self._dsigma_direct(self._r_ext, self._sigma_ext[i], Rp)
            else:
                r_ext = self._make_r_ext(Rp)
                for i in range(self.zvec.size):
                    sigma_ext = ct.deltasigma.Sigma_at_R(
                        r_ext, self.Rfix, self._xi_rfix[i], self.Md, self.cd, self.omega_m)
                    self.dSigma[i] = self._dsigma_direct(r_ext, sigma_ext, Rp)
        else:
            # 'sandwich': add an analytic NFW so cluster_toolkit's interior
            # extrapolation in DeltaSigma_at_R is NFW-dominated (hence valid),
            # then subtract the same halo's analytic DeltaSigma. Consistent
            # (Md, cd) throughout makes the dummy halo cancel exactly; the
            # two-halo term's own interior mass below Rp.min() is NOT
            # recovered by this method (use 'direct' for that).
            sig_nfw = sigmaNFW_Analytical(Rp, self.Md, self.cd, rho_c=self.RHO_C*self.omega_m)/1e12
            dsig_nfw = deltaSigmaNFW_Analytical(Rp, self.Md, self.cd, rho_c=self.RHO_C*self.omega_m)/1e12
            for i in range(self.zvec.size):
                self.dSigma[i] = self._to_dsigma(Rp, self.Sigma[i] + sig_nfw) - dsig_nfw

        self.sigma_bar = self.Sigma + self.dSigma
        return


def scaleShiftCosmo(znew, cosmo, eps=1e-9):
    """Scale Shift Cosmology

    To adapt to a new cosmology we can re-scale the distances by taking
    into account the fiducial cosmolgoy.

    scaleShiftCosmo is basically the ratio of the comoving distance
    and the hubble factor
        scaleShiftCosmo = (dist_c/h) / (dist_c_fid/h_fid)

    the fiducial cosmology was set to Omega_m = 0.3 and H0 = 70

    Args:
        znew (array): redshift vector
        cosmo (astropy.cosmology): astropy cosmology

    Returns:
        scale_shift: scale shift factor = ratio of comoving distances/H(z)
        hubble_shift: the hubble flow is the shift on the parallel direction of the los
    """
    import astropy.cosmology
    cosmo_fid = astropy.cosmology.FlatLambdaCDM(H0=70, Om0=0.3, Tcmb0=2.725)

    # cosmological quantities
    # h0 = block[cosmo, "h0"]

    # fiducical cosmology
    Hz_fid = cosmo_fid.H(znew).value
    dc_fid = cosmo_fid.comoving_distance(znew).value

    # current cosmology
    Hz = cosmo.H(znew).value
    dc = cosmo.comoving_distance(znew).value

    # scale shift
    scale_shift = dc/(dc_fid+eps)
    scale_shift[0] = 1.

    # hubble shift
    hubble_shift = Hz/Hz_fid

    return scale_shift, hubble_shift


# ===========================================================================
# CosmoSIS module entry points
# ===========================================================================
# Port of y3_buzzard/halo_model_cosmosis.py onto this library (the pipelines
# copy of the same physics), so a pipeline ini can source its [halo_model]
# stage from src/pipelines/cosmology directly. Same options, same datablock
# contract: haloModel/{m_h, lnM, z, rhoc, rho_m_ref,
# one_halo_physical_density, bias}, xi_nl/{r, z, xi_nl}, and the optional
# 1h/2h lensing tables. Entry points live in the owning physics module
# (the src/pipelines/cosmology convention: sigma_crit_inv.py, prj_params.py).

_GSL_HANDLER_DISABLED = False


def _disable_gsl_abort_handler():
    """Swap GSL's abort-on-error handler for the no-op handler.

    cluster_toolkit links libgsl; at extreme cosmologies the qag integrator
    inside cluster_toolkit.peak_height.nu_at_M can fail with a roundoff
    error and the default GSL handler calls abort(), killing the worker.
    With the handler off, GSL returns non-zero status codes and
    cluster_toolkit raises a Python exception the sampler can absorb.
    """
    global _GSL_HANDLER_DISABLED
    if _GSL_HANDLER_DISABLED:
        return
    import ctypes
    try:
        import ctypes.util
        lib_path = ctypes.util.find_library("gsl")
        if lib_path is None:
            # Fallback: rely on cluster_toolkit having loaded libgsl already.
            lib_path = "libgsl.so.25"
        gsl = ctypes.CDLL(lib_path, mode=ctypes.RTLD_GLOBAL)
        gsl.gsl_set_error_handler_off.restype = ctypes.c_void_p
        gsl.gsl_set_error_handler_off()
        _GSL_HANDLER_DISABLED = True
        print("[cosmology.halo_model] GSL abort-on-error handler disabled "
              f"(via {lib_path})", flush=True)
    except OSError as exc:
        print(f"[cosmology.halo_model] WARNING: could not disable GSL "
              f"abort handler: {exc}", flush=True)


def setup(options):
    from cosmosis.datablock import option_section

    _disable_gsl_abort_handler()

    section = option_section
    # Mpc/h comoving distance, distance on the sky
    R_perp_min = options[section, "R_perp_min"]
    R_perp_max = options[section, "R_perp_max"]
    R_perp_bins = int(options[section, "R_perp_bins"])

    # radii of xi_hm, in Mpc/h
    Radii_min = options[section, "Radii_min"]
    Radii_max = options[section, "Radii_max"]
    Radii_bins = int(options[section, "Radii_bins"])

    # mass (float): Halo mass Msun/h.
    M_min = options[section, "M_min"]
    M_max = options[section, "M_max"]
    M_bins = int(options[section, "M_bins"])

    # Two independent toggles for the lensing stack: 1h publishes
    # Sigma_nfw/dSigma_nfw/concentration (cheap analytic NFW tables); 2h
    # publishes Sigma_hh/dSigma_hh (cluster_toolkit Hankel transforms,
    # the dominant cost). Backward-compat: the old single `compute_lensing`
    # knob maps to both when set; defaults are (1h=T, 2h=T).
    def _bool(key, default):
        try:
            return bool(options.get_bool(section, key, default=default))
        except Exception:
            return default
    compute_lensing = _bool("compute_lensing", True)
    compute_lensing_1h = _bool("compute_lensing_1h", compute_lensing)
    compute_lensing_2h = _bool("compute_lensing_2h", compute_lensing)

    # z_halo: the FIXED redshift at which the 1h concentration is evaluated
    # (owner-ratified convention, issue #3): c(M, z_halo) with z_halo an ini
    # parameter, default 0.4. Density normalisation stays comoving rho_m0
    # regardless (see execute()). `one_halo_z` is a deprecated alias.
    try:
        one_halo_z = float(options.get_double(section, "z_halo",
                                              default=np.nan))
    except Exception:
        one_halo_z = np.nan
    if not np.isfinite(one_halo_z):
        try:
            one_halo_z = float(options.get_double(section, "one_halo_z",
                                                  default=0.4))
        except Exception:
            one_halo_z = 0.4

    # concentration_amplitude: multiply Child18 c(M, z_halo) by this factor
    # (Buzzard clusters are ~1.25x more concentrated than Child18). Applied
    # to BOTH the 1-halo term and the published concentration.
    try:
        c_amp = float(options.get_double(section, "concentration_amplitude",
                                         default=1.0))
    except Exception:
        c_amp = 1.0

    # one_halo_z_density: redshift at which the 1-halo DENSITY normalisation
    # is evaluated. Default 0.0 = frozen comoving rho_m0. Set >0 for the
    # physical rho_m(z) = rho_m0 (1+z)^3 APPROXIMATION (issue #22): the
    # (1+z)^3 lands outside the C++ z-integral, at the bin centre.
    try:
        z_density = float(options.get_double(section, "one_halo_z_density",
                                             default=0.0))
    except Exception:
        z_density = 0.0

    # one_halo_physical_density: the RIGOROUS in-integrand treatment of the
    # physical mean density via the exact fixed-c NFW identity
    # DSigma_phys(R | z) = (1+z)^2 DSigma_com(R (1+z)); consumers fold the
    # (1+z)^2 into the shear z-weight and rescale the query radius. NUMBER
    # COUNTS ARE NEVER TOUCHED. Requires z_density = 0 (comoving tables).
    try:
        physical_density = bool(options.get_bool(
            section, "one_halo_physical_density", default=False))
    except Exception:
        physical_density = False
    if physical_density and z_density != 0.0:
        raise ValueError(
            "halo_model: one_halo_physical_density=T requires "
            "one_halo_z_density = 0 (comoving tables); combining both "
            "double-counts the (1+z)^3 density evolution")

    # conc_model: mass-concentration relation ("Child18" default, or "Duffy08").
    try:
        conc_model = options.get_string(section, "conc_model",
                                        default="Child18")
    except Exception:
        conc_model = "Child18"

    # conc_mdef: mass definition for the c(M) relation ("200m" default,
    # or "200c" legacy behaviour).
    try:
        conc_mdef = options.get_string(section, "conc_mdef",
                                       default="200m").strip().lower()
    except Exception:
        conc_mdef = "200m"
    if conc_mdef not in CONC_MDEFS:
        raise ValueError(
            f"halo_model: conc_mdef must be one of {CONC_MDEFS}, got {conc_mdef!r}"
        )

    return (R_perp_min, R_perp_max, R_perp_bins,
            Radii_min, Radii_max, Radii_bins,
            M_min, M_max, M_bins,
            compute_lensing_1h, compute_lensing_2h, one_halo_z, c_amp,
            z_density, physical_density, conc_mdef, conc_model)


def execute(block, config):
    import astropy.cosmology
    from cosmosis.datablock import names

    cosmo_names = names.cosmological_parameters
    section_name = "haloModel"

    (R_perp_min, R_perp_max, R_perp_bins,
     Radii_min, Radii_max, Radii_bins,
     M_min, M_max, M_bins,
     compute_lensing_1h, compute_lensing_2h, one_halo_z, c_amp,
     z_density, physical_density, conc_mdef, conc_model) = config

    # cosmo parameters
    omega_m = block[cosmo_names, "omega_m"]
    omega_b = block[cosmo_names, "omega_b"]
    H0 = block[cosmo_names, "H0"]

    cosmology = astropy.cosmology.FlatLambdaCDM(
        H0*100, omega_m, Ob0=omega_b, Tcmb0=2.725)

    # linear matter P(k) -- used for the bias
    k_h = block["matter_power_lin", "k_h"]
    P_k = block["matter_power_lin", "p_k"]
    z_k = block["matter_power_lin", "z"]

    # nonlinear P(k) -- fall back to linear if cp_camb's nonlinear emulator
    # is not plugged in (wiring test only; physics approximate).
    if block.has_section("matter_power_nl"):
        P_k_nl = block["matter_power_nl", "p_k"]
        k_nl   = block["matter_power_nl", "k_h"]
        z_nl   = block["matter_power_nl", "z"]
    else:
        P_k_nl, k_nl, z_nl = P_k, k_h, z_k

    z = z_k

    if block.has_section("growth_parameters"):
        z_az = block["growth_parameters", "z"]
        daz  = block["growth_parameters", "d_z"]
        # CosmoSIS publishes an un-normalised growth factor (D -> a at
        # early times, so D(0) != 1). bias(M, z) needs the ratio
        # sigma(M, z)/sigma(M, 0) = D(z)/D(0), so renormalise here.
        daz  = np.interp(z, z_az, daz) / np.interp(0.0, z_az, daz)
    else:
        # cp_camb mode without growth_parameters: D(z)=1 keeps the wiring
        # testable but Bias(M, z>0) is wrong -- publish growth_parameters
        # upstream for physics runs.
        daz = np.ones_like(z)

    # compute overdensities; physical not comoving
    rho_c0 = float(cosmology.critical_density0.to('Msun/Mpc^3').value)
    rho_m = omega_m*rho_c0
    rho_mz = rho_m*(1.+z)**3

    # setup bins
    R_perp = np.logspace(np.log10(R_perp_min), np.log10(R_perp_max), R_perp_bins)
    M = np.logspace(np.log10(M_min), np.log10(M_max), M_bins)
    logM = np.log(M)

    # Bias(M, z): peak height at z=0 from cluster_toolkit, evolved with the
    # growth function D(z). Shape (z.size, M.size).
    bM = biasModel(k_h, P_k[0], omega_m, odelta=200)
    nu = bM.nu_at_M(M)
    Bias = np.array([bM.bias_at_nu(nu/dazi) for dazi in daz])

    # xi_NL(r, z) pre-tabulated on a fixed 128-pt log-r grid for the C++
    # b_sel_marg / sigma_prj integrands. When 2-halo lensing is enabled,
    # evaluate xi_mm_at_r once per z on the sorted union with ct_2hTerm.Rfix
    # (NSIZE=50) so both tables are bit-for-bit identical without a second
    # per-z xi_mm_at_r pass inside second_halo_term.
    r_xi = np.logspace(-3.0, 3.0, 128)  # Mpc/h comoving
    xi_NL = np.zeros((z.size, r_xi.size))
    if compute_lensing_2h:
        r_fix_2h = np.logspace(-3.0, 3.0, 50)
        r_union, inv_idx = np.unique(
            np.concatenate([r_xi, r_fix_2h]), return_inverse=True
        )
        idx_xi = inv_idx[:r_xi.size]
        idx_rfix = inv_idx[r_xi.size:]
        xi_rfix_2h = np.zeros((z.size, r_fix_2h.size))
        for iz in range(z.size):
            xi_u = ct.xi.xi_mm_at_r(r_union, k_nl, P_k_nl[iz])
            xi_NL[iz] = xi_u[idx_xi]
            xi_rfix_2h[iz] = xi_u[idx_rfix]
    else:
        r_fix_2h = None
        xi_rfix_2h = None
        for iz in range(z.size):
            xi_NL[iz] = ct.xi.xi_mm_at_r(r_xi, k_nl, P_k_nl[iz])

    # ----- always-on datablock writes (consumed by bsel + shear_prj) -----
    block[section_name, "m_h"] = M
    block[section_name, "lnM"] = logM
    block[section_name, "z"] = z
    block[section_name, "rhoc"] = rho_mz
    # rho_m_ref: THE single NFW reference density every profile consumer
    # uses for BOTH the halo boundary r_200 = [3M/(800 pi rho_m_ref)]^(1/3)
    # and the amplitude rho_s = delta_c * rho_m_ref (unified-convention
    # decision 2026-08-24). h-unit convention: masses Msun/h, radii Mpc/h,
    # so rho_ref is the h-unit critical density -- the SAME constant
    # lensingModel.rhoc0 uses for the centred tables.
    RHOC_HUNITS = 2.77533742639e+11
    block[section_name, "rho_m_ref"] = (omega_m * RHOC_HUNITS
                                        * (1.0 + z_density) ** 3)
    rho_m_comoving = omega_m * RHOC_HUNITS
    int_r2_xi_nl = ct_2hTerm.m3d_at_r(r_xi, xi_NL, rho_m=1.0)
    m3d_hh = rho_m_comoving * int_r2_xi_nl
    # 0/1 flag for the rigorous physical-density treatment (see setup).
    block[section_name, "one_halo_physical_density"] = int(physical_density)
    block[section_name, "bias"] = Bias
    # xi_NL(r, z) table for the b_sel_marg / sigma_prj integrands
    block["xi_nl", "r"]            = r_xi
    block["xi_nl", "z"]            = z
    block["xi_nl", "xi_nl"]        = xi_NL
    block["xi_nl", "int_r2_xi_nl"] = int_r2_xi_nl
    block["xi_nl", "m3d_nl"]       = m3d_hh
    block[section_name, "m3d_hh"]  = m3d_hh

    # ----- lensing section: optional -------------------------------------
    if compute_lensing_1h or compute_lensing_2h:
        lensModel = lensingModel(R_perp, omega_m, 200, conc_mdef=conc_mdef)
        scaleShift, hubbleShift = scaleShiftCosmo(z, cosmology)
        block[section_name, "r_sigma"] = R_perp
        block[section_name, "scale_shift"] = scaleShift
        block[section_name, "hubble_shift"] = hubbleShift
        block[section_name, "k"] = k_h

    if compute_lensing_1h:
        # one_halo_z enters ONLY the Child18 concentration. The density
        # normalisation stays the COMOVING rho_m0 (z_density=0 default);
        # setting self.c first makes first_halo_term skip its own z=0
        # recompute.
        lensModel.concentration_at_M(M, z=one_halo_z,
                                     model_name=conc_model,
                                     conc_mdef=conc_mdef)
        if block.has_value("concentration", "c_amp"):
            c_amp_eff = float(block["concentration", "c_amp"])
        elif block.has_value("halo_model", "concentration_amplitude"):
            c_amp_eff = float(block["halo_model", "concentration_amplitude"])
        else:
            c_amp_eff = c_amp
        if not (np.isfinite(c_amp_eff) and c_amp_eff > 0.0):
            raise ValueError(
                f"halo_model: c_amp must be finite and > 0, got {c_amp_eff}"
            )
        if c_amp_eff != 1.0:
            lensModel.c = lensModel.c * c_amp_eff
        lensModel.first_halo_term(M, z=z_density, conc_model_name=conc_model)
        block[section_name, "Sigma_nfw"]     = lensModel.Sigma['1h']
        block[section_name, "dSigma_nfw"]    = lensModel.dSigma['1h']
        block[section_name, "Sigma_bar_nfw"] = lensModel.sigma_bar['1h']
        block[section_name, "concentration"] = lensModel.c

    if compute_lensing_2h:
        lensModel.second_halo_term(z, k_nl, P_k_nl, r_xi=r_fix_2h, xi_mm=xi_rfix_2h)
        block[section_name, "Sigma_hh"]     = lensModel.Sigma['2h']
        block[section_name, "dSigma_hh"]    = lensModel.dSigma['2h']
        block[section_name, "Sigma_bar_hh"] = lensModel.sigma_bar['2h']

    # ----- max(1h, 2h) piecewise approximation terms: optional ------------
    # How to compute unified DeltaSigma and Sigma from these terms:
    #   r_trans(M, z): 3D crossing scale where xi_1h(r) = b * xi_nl(r).
    #   c0_trans(M, z): [M_3D,1h(<r_trans) - b * M_3D,2h(<r_trans)] / pi.
    #   delta_gap_0(M, z): b * Sigma_hh(r_trans) - Sigma_1h(r_trans).
    #   delta_gap_1(M, z): b * dSigma_hh(r_trans) + c0 / (pi * r_trans^2) - dSigma_1h(r_trans).
    #
    # Unified Surface Density Sigma(R | M, z):
    #   R <= r_trans : Sigma(R) = Sigma_1h(R, M)
    #   R >  r_trans : Sigma(R) = b * Sigma_hh(R, z) - delta_gap_0
    #
    # Unified Excess Surface Density DeltaSigma(R | M, z):
    #   R <= r_trans : DeltaSigma(R) = dSigma_1h(R, M)
    #   R >  r_trans : DeltaSigma(R) = b * dSigma_hh(R, z) + c0 / (pi * R^2) - delta_gap_1 * (r_trans / R)^2
    #
    # Both profiles are strictly C^0 continuous at R = r_trans:
    #   Sigma(r_trans^+) = b * Sigma_hh(r_trans) - delta_gap_0 = Sigma_1h(r_trans)
    #   DeltaSigma(r_trans^+) = b * dSigma_hh(r_trans) + c0 / (pi * r_trans^2) - delta_gap_1 = dSigma_1h(r_trans).
    if compute_lensing_1h and compute_lensing_2h:
        ops = max1h2hOperators(lensModel)
        r_trans = ops.compute_rtrans(M, z, Bias, r_xi, xi_NL)
        c0_trans = ops.compute_c0(r_trans, M, z, Bias, r_xi, m3d_hh)
        delta_gap_0 = ops.compute_delta_gap_0(r_trans, M, z, Bias, z_density=z_density)
        delta_gap_1 = ops.compute_delta_gap_1(r_trans, c0_trans, M, z, Bias, z_density=z_density)

        block[section_name, "r_trans"]     = r_trans
        block[section_name, "c0_trans"]    = c0_trans
        block[section_name, "delta_gap_0"] = delta_gap_0
        block[section_name, "delta_gap_1"] = delta_gap_1

    return 0


def cleanup(config):
    return 0
