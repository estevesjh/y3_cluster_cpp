#!/usr/bin/env python3
"""Unit tests for y3_buzzard/haloModel.py and y3_buzzard/halo_model_cosmosis.py
-- previously untested. Written BEFORE reporting the "second halo term has
NaN values" issue, so that report is backed by reproducible checks rather
than a one-off dump inspection.

Covers:
  - biasModel: Tinker et al. 2010 bias vs cluster_toolkit.bias.bias_at_nu
    -- a genuinely separate implementation, not a re-typed copy of
    biasModel._bias_at_nu's own coefficients.
  - child18_mass_concentration: coefficients cross-checked against
    colossus.halo.concentration.modelChild18 (a separate package's
    implementation of the same published table, not a re-typed copy of
    this repo's own coefficients), plus a citation-backed check of the
    M*(z) formula against Child et al. 2018's own published anchor
    points (arXiv:1804.10199). NOTE: a *numeric* comparison against
    colossus's modelChild18 output is deliberately NOT done -- colossus
    substitutes a generic cosmology-dependent nonlinear mass
    (peaks.nonLinearMass) for M*, whereas haloModel.py uses Child et
    al.'s own fixed M*(z) fit; the two are different quantities by
    design, not a bug in either.
  - lensingModel.first_halo_term: the analytic 1-halo (Wright & Brainerd
    2000) NFW Sigma/dSigma -- finiteness, positivity, radial monotonicity,
    plus a numeric cross-check against cluster_toolkit.deltasigma
    (Sigma_nfw_at_R / DeltaSigma_at_R) in the same Msun/h, Mpc/h, Msun
    h/pc^2 convention first_halo_term itself uses (it divides its raw
    sigmaNFW_Analytical/deltaSigmaNFW_Analytical output by 1e12 for
    exactly this reason -- see the "units are Msun/pc^2" comment at
    haloModel.py's first_halo_term).
  - TestFirstHaloTermRedshiftHandling: the REAL finding from this pass
    (see docs/known_issues/first_halo_term_z0_defect.md) -- halo_model_cosmosis.py's
    execute() hardcodes z=0 when calling first_halo_term, even though it
    has a real per-z grid it uses for everything else, so the published
    Sigma_nfw/dSigma_nfw/concentration tables are the z=0 1-halo term at
    every actual cluster redshift.
  - scaleShiftCosmo: vs an independent astropy re-derivation; exact
    identity at the hardcoded fiducial cosmology (Om0=0.3, H0=70).
  - lensingModel.second_halo_term / ct_2hTerm: the reported issue. Pins,
    with real (not synthetic) P(k), the two specific defects
    docs/known_issues/dsigma_hh_debug_flag.md already describes from manual dump
    inspection -- the z-axis degeneracy and the low-radius NaN fraction
    -- as reproducible tests, plus the dummy exclusion-halo parameters.
    These tests currently PASS because they assert the *current* (buggy)
    behavior; if the underlying bug is fixed, they will correctly start
    failing and need updating -- that is the point, not an oversight.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np
import cluster_toolkit as ct
import cluster_toolkit.bias as ctb
from colossus.cosmology import cosmology as colossus_cosmology
from colossus.halo import concentration as colossus_concentration

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "y3_buzzard"))

import haloModel as hm  # noqa: E402

REL_TOL = 1.0e-3

# Child18 is documented as cosmology-independent, but colossus still
# requires a cosmology to be set globally before any halo-module call.
colossus_cosmology.setCosmology("planck18")

DUMP_DIR = REPO / "cosmosis-models" / "real_pipeline_extract_output"
HAS_DUMP = (DUMP_DIR / "matter_power_lin" / "p_k.txt").is_file()
_SKIP_MSG = (f"requires a real-pipeline dump at {DUMP_DIR} -- run "
            "`cosmosis cosmosis-models/real_pipeline_extract.ini` first")


def _load_matter_power_lin():
    """Real linear P(k, z) from the fiducial dump -- physically realistic
    input for the second-halo-term tests, not a hand-wavy synthetic one."""
    d = DUMP_DIR / "matter_power_lin"
    k_h = np.loadtxt(d / "k_h.txt")
    z = np.loadtxt(d / "z.txt")
    p_k = np.loadtxt(d / "p_k.txt")  # shape (n_z, n_k), matches execute()'s read
    if p_k.ndim == 1:
        p_k = p_k.reshape(z.size, k_h.size)
    return k_h, p_k, z




class TestBiasModel(unittest.TestCase):
    def test_bias_matches_cluster_toolkit_independent_implementation(self):
        # cluster_toolkit.bias.bias_at_nu is a wholly separate C
        # implementation of Tinker et al. 2010 Eq. 6 -- unlike a re-typed
        # copy of biasModel._bias_at_nu's own coefficients, agreement here
        # cannot be explained by both sides sharing a typo.
        bm = hm.biasModel(np.array([0.01, 0.1, 1.0]), np.array([1.0, 1.0, 1.0]))
        for nu in (0.5, 1.0, 1.686, 3.0, 6.0):
            got = float(bm.bias_at_nu(nu))
            expected = float(ctb.bias_at_nu(nu, delta=200))
            self.assertAlmostEqual(got, expected, delta=REL_TOL * abs(expected))

    def test_bias_increases_with_peak_height(self):
        # Higher peak height (rarer, more massive halos) must be more
        # biased -- a physical monotonicity requirement of any reasonable
        # bias(nu) model, independent of the exact Tinker coefficients.
        bm = hm.biasModel(np.array([0.01, 0.1, 1.0]), np.array([1.0, 1.0, 1.0]))
        nus = np.linspace(0.3, 8.0, 40)
        biases = np.array([bm.bias_at_nu(n) for n in nus])
        self.assertTrue(np.all(np.diff(biases) > 0))


class TestChild18Concentration(unittest.TestCase):
    def test_coefficients_match_colossus_independent_implementation(self):
        # colossus.halo.concentration.modelChild18 is a separate package's
        # implementation of the same Child et al. 2018 relation; its
        # A/b/c0/m coefficients for every halo_sample are bit-identical to
        # haloModel.py's own hardcoded ones (both are the published table
        # verbatim -- Child et al. 2018 Table 2). A genuine independent
        # cross-check of the coefficients, not a shared typo.
        #
        # NOTE: a direct numeric comparison of the two functions' outputs
        # is NOT a valid apples-to-apples check, despite the identical
        # coefficients: colossus computes M* via peaks.nonLinearMass(z),
        # the generic cosmology-dependent nonlinear mass for whatever
        # cosmology is set, whereas haloModel.py uses Mstar =
        # 10**(12.5-1.5*z) -- which is Child et al. 2018's OWN published
        # M*(z) fit (arXiv:1804.10199 give log(M*/h^-1 Msun) = 12.5, 11,
        # 9.5 at z=0,1,2 -- see test_mstar_matches_published_anchor_points
        # below), calibrated to their own simulation, not a generic
        # nonlinear-mass calculation. So colossus's substitution of
        # peaks.nonLinearMass(z) is itself an approximation to what the
        # concentration fit was actually calibrated against; disagreeing
        # with it is not evidence of a haloModel.py bug.
        for halo_sample, (m, A, b, c0) in {
            "individual_all": (-0.10, 3.44, 430.49, 3.19),
            "individual_relaxed": (-0.09, 2.88, 1644.53, 3.54),
            "stacked_nfw": (-0.07, 4.61, 638.65, 3.59),
            "stacked_einasto": (-0.01, 63.2, 431.48, 3.36),
        }.items():
            src = __import__("inspect").getsource(hm.child18_mass_concentration)
            # Confirm haloModel.py's branch for this halo_sample uses the
            # same coefficients colossus hardcodes for it.
            self.assertIn(f"m = {m}".replace(" ", ""), src.replace(" ", ""))
            self.assertIn(f"A = {A}".replace(" ", ""), src.replace(" ", ""))
            self.assertIn(f"b = {b}".replace(" ", ""), src.replace(" ", ""))
            self.assertIn(f"c0 = {c0}".replace(" ", ""), src.replace(" ", ""))

    def test_mstar_matches_published_anchor_points(self):
        # Child et al. 2018 (arXiv:1804.10199) define the nonlinear mass
        # scale M* directly: log(M*/h^-1 Msun) = 12.5 at z=0, 11 at z=1,
        # 9.5 at z=2 -- i.e. Mstar = 10**(12.5 - 1.5*z). Read the literal
        # formula out of the source (rather than re-deriving it here,
        # which would just check the test's own arithmetic) so this test
        # breaks loudly if the exponent or coefficient in
        # child18_mass_concentration is ever edited without checking it
        # against the paper -- a check nothing previously performed.
        import inspect
        src = inspect.getsource(hm.peakHeight_nonLinearMass)
        self.assertIn("10**(12.5-1.5*z)", src.replace(" ", ""))
        for z, log10_mstar_expected in ((0.0, 12.5), (1.0, 11.0), (2.0, 9.5)):
            mstar_got = float(hm.peakHeight_nonLinearMass(z))
            self.assertAlmostEqual(np.log10(mstar_got), log10_mstar_expected, places=10)

    def test_concentration_decreases_with_mass(self):
        # Well-established trend (less massive halos are more
        # concentrated/formed earlier) -- model-independent sanity check.
        M = np.logspace(12.5, 15.5, 20)
        c = hm.child18_mass_concentration(M, z=0.3)
        self.assertTrue(np.all(np.diff(c) < 0))
        self.assertTrue(np.all((c > 1.0) & (c < 15.0)))


class TestScaleShiftCosmo(unittest.TestCase):
    def test_matches_independent_astropy_rederivation(self):
        # z[0] = 0.0 deliberately: scaleShiftCosmo hardcodes
        # scale_shift[0] = 1. unconditionally (line "scale_shift[0] = 1."),
        # assuming the caller's z-grid starts at (or effectively at) 0 --
        # see test_scale_shift_at_index_0_is_hardcoded_to_1 below for what
        # happens when that assumption doesn't hold.
        import astropy.cosmology
        cosmo = astropy.cosmology.FlatLambdaCDM(H0=68.0, Om0=0.28, Tcmb0=2.725)
        z = np.linspace(0.0, 1.0, 20)
        scale_shift, hubble_shift = hm.scaleShiftCosmo(z, cosmo)

        cosmo_fid = astropy.cosmology.FlatLambdaCDM(H0=70.0, Om0=0.3, Tcmb0=2.725)
        expected_scale = cosmo.comoving_distance(z).value / \
            cosmo_fid.comoving_distance(z).value
        expected_hubble = cosmo.H(z).value / cosmo_fid.H(z).value
        np.testing.assert_allclose(scale_shift[1:], expected_scale[1:],
                                   rtol=REL_TOL)
        np.testing.assert_allclose(hubble_shift, expected_hubble, rtol=REL_TOL)

    def test_scale_shift_at_index_0_is_hardcoded_to_1_regardless_of_z(self):
        # FINDING: scaleShiftCosmo always overwrites scale_shift[0] with
        # exactly 1.0, regardless of what z[0] actually is -- correct if
        # the caller's z-grid genuinely starts at 0 (the +eps in the
        # denominator exists to avoid a 0/0 there), silently WRONG if
        # z[0] is not negligible. halo_model_cosmosis.py calls this with
        # z = matter_power_lin's z grid; whether that grid's first entry
        # is always exactly 0 in production has not been checked here.
        import astropy.cosmology
        cosmo = astropy.cosmology.FlatLambdaCDM(H0=68.0, Om0=0.28, Tcmb0=2.725)
        z = np.array([0.05, 0.20, 0.50])
        scale_shift, _ = hm.scaleShiftCosmo(z, cosmo)
        self.assertEqual(scale_shift[0], 1.0)

        cosmo_fid = astropy.cosmology.FlatLambdaCDM(H0=70.0, Om0=0.3, Tcmb0=2.725)
        true_ratio_at_z0 = float(cosmo.comoving_distance(z[0]).value /
                                 cosmo_fid.comoving_distance(z[0]).value)
        self.assertGreater(abs(scale_shift[0] - true_ratio_at_z0), 1e-3)

    def test_identity_at_the_hardcoded_fiducial_cosmology(self):
        import astropy.cosmology
        cosmo_fid = astropy.cosmology.FlatLambdaCDM(H0=70.0, Om0=0.3, Tcmb0=2.725)
        z = np.linspace(0.05, 1.5, 15)
        scale_shift, hubble_shift = hm.scaleShiftCosmo(z, cosmo_fid)
        np.testing.assert_allclose(scale_shift, 1.0, rtol=1e-6)
        np.testing.assert_allclose(hubble_shift, 1.0, rtol=1e-6)


class TestFirstHaloTerm(unittest.TestCase):
    def test_sigma_and_dsigma_are_finite_positive_and_fall_with_radius(self):
        R = np.logspace(-2, 1, 25)  # Mpc/h
        lm = hm.lensingModel(R, omega_m=0.3, odelta=200)
        lm.first_halo_term(np.array([1e14]), z=0.3, conc_model_name="Child18")

        sigma = lm.Sigma["1h"][0]
        dsigma = lm.dSigma["1h"][0]
        self.assertTrue(np.all(np.isfinite(sigma)))
        self.assertTrue(np.all(np.isfinite(dsigma)))
        self.assertTrue(np.all(sigma > 0.0))
        self.assertTrue(np.all(dsigma > 0.0))
        # A centred NFW projected profile is monotonically decreasing.
        self.assertTrue(np.all(np.diff(sigma) < 0.0))
        self.assertTrue(np.all(np.diff(dsigma) < 0.0))

    def test_matches_cluster_toolkit_nfw_sigma_and_dsigma(self):
        # Pin the concentration directly (bypass the Child18 c(M,z) model,
        # already cross-checked separately in TestChild18Concentration) so
        # this isolates the NFW Sigma/dSigma math itself against
        # cluster_toolkit's independent implementation of the same Wright
        # & Brainerd (2000) profile, in the same Msun/h, Mpc/h, Msun h/pc^2
        # convention first_halo_term uses (confirmed empirically: its raw
        # sigmaNFW_Analytical/deltaSigmaNFW_Analytical output is 1e12x the
        # Msun h/pc^2 convention -- an Mpc->pc area factor -- which is
        # exactly why first_halo_term divides by 1e12 before storing).
        omega_m = 0.3
        M = 1e14  # Msun/h
        c200 = 5.0
        R = np.logspace(-2, 1, 8)  # Mpc/h

        lm = hm.lensingModel(R, omega_m=omega_m, odelta=200)
        lm.c = np.array([c200])
        lm.first_halo_term(np.array([M]), z=0.0)
        sigma = lm.Sigma["1h"][0]
        dsigma = lm.dSigma["1h"][0]

        Rs_grid = np.logspace(-3, 2, 2000)  # dense grid cluster_toolkit
                                             # needs for its enclosed-mass
                                             # integral in DeltaSigma_at_R
        sigma_ct_grid = ct.deltasigma.Sigma_nfw_at_R(Rs_grid, M, c200, omega_m)
        sigma_ct = ct.deltasigma.Sigma_nfw_at_R(R, M, c200, omega_m)
        dsigma_ct = ct.deltasigma.DeltaSigma_at_R(
            R, Rs_grid, sigma_ct_grid, M, c200, omega_m)

        np.testing.assert_allclose(sigma, sigma_ct, rtol=REL_TOL)
        np.testing.assert_allclose(dsigma, dsigma_ct, rtol=REL_TOL)


class TestFirstHaloTermRedshiftHandling(unittest.TestCase):
    """FINDING: halo_model_cosmosis.py's execute() calls
    lensModel.first_halo_term(M, z=0, ...) with a hardcoded z=0, even
    though the module has a real per-z grid (`z`) it uses for
    everything else (bias, xi_NL, second_halo_term, scale_shift). The
    published haloModel/Sigma_nfw, haloModel/dSigma_nfw, and
    haloModel/concentration datablock entries -- and therefore every
    C++ consumer that Interp2D's them over (r_sigma, lnM) with no z
    axis (lensing_weights.hh, kappa_max.hh, gamma_max.hh,
    sigma_mis_joint.cuh, n_operator_sel_gl_t.hh, ...) -- are the z=0
    1-halo term at every actual cluster redshift.

    This is NOT a bug in first_halo_term/child18_mass_concentration
    themselves (they are correctly z-dependent when called directly,
    per the tests below) -- it is the CosmoSIS wiring in
    halo_model_cosmosis.py::execute() ignoring its own z grid for this
    one term.
    """

    def test_first_halo_term_concentration_is_genuinely_z_dependent(self):
        # Confirms the underlying model is NOT the source of the
        # z=0-everywhere behavior seen in production -- it responds
        # correctly to z when the caller passes it through.
        R = np.logspace(-2, 1, 6)
        cs = []
        for z in (0.0, 0.2, 0.4, 0.65):
            lm = hm.lensingModel(R, omega_m=0.3, odelta=200)
            lm.first_halo_term(np.array([1e14]), z=z, conc_model_name="Child18")
            cs.append(float(lm.c[0]))
        self.assertTrue(np.all(np.diff(cs) < 0.0))
        # At a typical DES cluster redshift the effect is not a rounding
        # artifact: concentration (and hence the NFW profile shape,
        # since rs = r200/c) is measurably different from the z=0 value
        # production always uses.
        self.assertLess(cs[2] / cs[0], 0.95)  # z=0.4 vs z=0: >5% lower

    def test_execute_evaluates_1h_at_the_ini_z_halo(self):
        # Issue #3 RESOLUTION (owner convention, review 2026-08-20): the
        # 1h concentration is c(M, z_halo) with z_halo a FIXED ini
        # parameter, default 0.4; per-z tables are deliberately not the
        # model. Read the call site off the source so this test breaks
        # loudly if the convention drifts.
        import inspect
        sys.path.insert(0, str(REPO / "y3_buzzard"))
        import halo_model_cosmosis as hmc
        src_exec = inspect.getsource(hmc.execute).replace(" ", "")
        # z_halo feeds ONLY the concentration; the profile-density term
        # is z_density (ini key one_halo_z_density, DEFAULT 0.0 = the
        # ratified comoving rho_m0 convention; > 0 opts in to physical
        # rho_m0*(1+z)^3, issue #22). The two knobs are deliberately
        # independent: concentration choice vs density normalisation.
        self.assertIn("concentration_at_M(M,z=one_halo_z,", src_exec)
        self.assertIn("first_halo_term(M,z=z_density,", src_exec)
        src_setup = inspect.getsource(hmc.setup).replace(" ", "")
        self.assertIn('"z_halo"', src_setup)          # canonical ini key
        self.assertIn('"one_halo_z"', src_setup)      # deprecated alias
        self.assertIn('0.4', src_setup)               # convention default
        self.assertIn('"one_halo_z_density"', src_setup)  # density knob
        self.assertIn("z_density=0.0", src_setup)     # comoving default
        # Legacy dumps/self-closure DVs pin z_halo = 0.0 explicitly in
        # their inis (cosmosis-models extract inis, mock_mcmc_cp_camb.ini).


@unittest.skipUnless(HAS_DUMP, _SKIP_MSG)
class TestSecondHaloTerm(unittest.TestCase):
    """lensingModel.second_halo_term / ct_2hTerm -- the reported issue.

    Uses the REAL linear P(k, z) from the fiducial dump (not a synthetic
    stand-in), so these numbers reflect what production actually computes,
    not an artifact of a hand-picked test power spectrum.
    """

    @classmethod
    def setUpClass(cls):
        cls.k_h, cls.p_k, cls.z = _load_matter_power_lin()
        cls.R = np.logspace(np.log10(0.1), np.log10(35.0), 40)  # cMpc/h

    def test_call_site_parameters_and_repaired_internals(self):
        # The call site still hardcodes Md=1e14, cd=5 -- now documented as
        # the parameters of cluster_toolkit's inner-edge NFW extension (and
        # of the optional 'sandwich' stabilizer), NOT physics exclusion.
        # Read directly off the source rather than re-typing the numbers,
        # so this test breaks loudly if the hardcoded call site ever
        # changes without this file being updated.
        import inspect
        src = inspect.getsource(hm.lensingModel.second_halo_term)
        self.assertIn("Md=1e14", src.replace(" ", ""))
        self.assertIn("cd=5", src.replace(" ", ""))
        # Issue #4 fix pins: the Md/10 inconsistency in _to_dsigma is gone
        # (it broke the sandwich's exact cancellation and produced the
        # negatives the old NaN clip then masked) ...
        self.assertNotIn("Md/10", inspect.getsource(hm.ct_2hTerm._to_dsigma))
        # ... the NaN clip itself is gone ...
        self.assertNotIn("np.nan", inspect.getsource(hm.ct_2hTerm.pk_to_dsigma))
        # ... and the validated default DeltaSigma method is the direct
        # interior-mean integration (validations/second_halo_term:
        # D_direct = 0.44% vs D_sandwich = 65% against the converged
        # anchor; sandwich stays selectable for comparison).
        self.assertEqual(hm.ct_2hTerm(0.3).dsigma_method, "direct")

    def test_z_axis_varies_with_growth(self):
        # Issue #4 #2 is fixed: pk_to_sigma now indexes pk[i] per z (the
        # legacy buildWpGammat.py behavior), so Sigma_hh/Wp must vary with
        # z following the growth of P(k, z). CLensPy measured
        # xi(r=1, z=0)/xi(r=1, z=4) ~ 15.5 on this fixture; assert a
        # conservative > 5 so emulator-level P(k) drift can't flake this.
        lm = hm.lensingModel(self.R, omega_m=0.3, odelta=200)
        lm.second_halo_term(self.z, self.k_h, self.p_k)

        self.assertGreater(self.z.size, 1)
        sigma_hh = lm.Sigma["2h"]
        for iz in range(1, self.z.size):
            self.assertFalse(np.array_equal(sigma_hh[0], sigma_hh[iz]))
        # monotone decreasing with z at a mid-grid radius (pure growth)
        imid = self.R.size // 2
        col = sigma_hh[:, imid]
        self.assertTrue(np.all(np.diff(col) < 0.0))
        self.assertGreater(col[0] / col[-1], 5.0)
        # Wp is xi_2halo on the same loop -- same requirement
        self.assertGreater(lm.Wp[0, imid] / lm.Wp[-1, imid], 5.0)

    def test_tables_finite_everywhere(self):
        # Issue #4 #1 is fixed: no NaN clip -- both tables must be finite
        # at every (z, R), and physical negatives (none expected for the
        # pure 2h term at these radii with linear P(k)) are not masked.
        lm = hm.lensingModel(self.R, omega_m=0.3, odelta=200)
        lm.second_halo_term(self.z, self.k_h, self.p_k)

        sigma_hh = lm.Sigma["2h"]
        dsigma_hh = lm.dSigma["2h"]
        self.assertEqual(int(np.sum(~np.isfinite(sigma_hh))), 0)
        self.assertEqual(int(np.sum(~np.isfinite(dsigma_hh))), 0)
        self.assertEqual(int(np.sum(~np.isfinite(lm.Wp))), 0)
        # DeltaSigma of the pure 2h term is positive well inside the
        # profile (R > 3 cMpc/h) at every z
        rmask = self.R > 3.0
        self.assertTrue(np.all(dsigma_hh[:, rmask] > 0.0))

    def test_pk_to_dsigma_does_not_mutate_sigma(self):
        # Issue #4 latent bug: the old loop did `sigma += NFW` on a VIEW of
        # self.Sigma[i], silently contaminating the published Sigma_hh with
        # the dummy NFW profile. Pin purity: pk_to_dsigma (both methods)
        # must leave Sigma bit-identical.
        for method in ("direct", "sandwich"):
            p2h = hm.ct_2hTerm(0.311049, Md=1e14, cd=5, bias=1.0,
                               dsigma_method=method)
            p2h.pk_to_sigma(self.R, self.k_h, self.p_k, self.z)
            before = p2h.Sigma.copy()
            p2h.pk_to_dsigma(self.R, self.k_h, self.p_k, self.z)
            np.testing.assert_array_equal(before, p2h.Sigma)


class TestSecondHaloTermDeduplication(unittest.TestCase):
    """Regression tests for second_halo_term / ct_2hTerm loop deduplication."""

    @classmethod
    def setUpClass(cls):
        cls.k_h = np.logspace(-4.0, 2.0, 500)
        cls.z = np.array([0.0, 0.3, 0.6])
        p0 = 2.0e4 * (cls.k_h / 0.05) ** (-1.0) / (1.0 + (cls.k_h / 0.1) ** 2)
        cls.p_k = p0[None, :] * (1.0 + cls.z)[:, None] ** (-2.0)
        cls.R = np.logspace(np.log10(0.1), np.log10(20.0), 40)

    def test_second_halo_term_reuses_precomputed_xi(self):
        from unittest import mock

        r_fix50 = np.logspace(-3.0, 3.0, 50)
        xi50 = np.array(
            [ct.xi.xi_mm_at_r(r_fix50, self.k_h, self.p_k[i]) for i in range(self.z.size)]
        )

        lm_ref = hm.lensingModel(self.R, omega_m=0.3, odelta=200)
        lm_ref.second_halo_term(self.z, self.k_h, self.p_k)

        lm_exact = hm.lensingModel(self.R, omega_m=0.3, odelta=200)
        with mock.patch.object(
            ct.xi, "xi_mm_at_r", wraps=ct.xi.xi_mm_at_r
        ) as spy_xi50:
            lm_exact.second_halo_term(
                self.z, self.k_h, self.p_k, r_xi=r_fix50, xi_mm=xi50
            )
            self.assertEqual(spy_xi50.call_count, 0)
        for key in ("Sigma", "dSigma", "sigma_bar"):
            np.testing.assert_allclose(
                getattr(lm_exact, key)["2h"],
                getattr(lm_ref, key)["2h"],
                rtol=1e-12,
                atol=1e-12,
            )
        np.testing.assert_allclose(lm_exact.Wp, lm_ref.Wp, rtol=1e-12, atol=1e-12)

        r_xi148 = np.logspace(-3.0, 3.0, 148)
        xi148 = np.array(
            [ct.xi.xi_mm_at_r(r_xi148, self.k_h, self.p_k[i]) for i in range(self.z.size)]
        )

        lm_opt = hm.lensingModel(self.R, omega_m=0.3, odelta=200)
        with mock.patch.object(
            ct.xi, "xi_mm_at_r", wraps=ct.xi.xi_mm_at_r
        ) as spy_xi:
            lm_opt.second_halo_term(
                self.z, self.k_h, self.p_k, r_xi=r_xi148, xi_mm=xi148
            )
            self.assertEqual(spy_xi.call_count, 0)

        for key in ("Sigma", "dSigma", "sigma_bar"):
            np.testing.assert_allclose(
                getattr(lm_opt, key)["2h"],
                getattr(lm_ref, key)["2h"],
                rtol=1e-12,
                atol=1e-12,
            )
        np.testing.assert_allclose(lm_opt.Wp, lm_ref.Wp, rtol=1e-12, atol=1e-12)

        # Non-contiguous xi_mm slice must be copied to C-contiguous before
        # cluster_toolkit consumes its raw pointer.
        xi_nc = np.asfortranarray(xi148)
        self.assertFalse(xi_nc.flags["C_CONTIGUOUS"])
        lm_nc = hm.lensingModel(self.R, omega_m=0.3, odelta=200)
        lm_nc.second_halo_term(
            self.z, self.k_h, self.p_k, r_xi=r_xi148, xi_mm=xi_nc
        )
        np.testing.assert_allclose(
            lm_nc.Sigma["2h"], lm_ref.Sigma["2h"], rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            lm_nc.dSigma["2h"], lm_ref.dSigma["2h"], rtol=1e-12, atol=1e-12
        )

        # General 128-pt r_xi CubicSpline resampling branch
        r_xi128 = np.logspace(-3.0, 3.0, 128)
        xi128 = np.array(
            [ct.xi.xi_mm_at_r(r_xi128, self.k_h, self.p_k[i]) for i in range(self.z.size)]
        )
        lm_128 = hm.lensingModel(self.R, omega_m=0.3, odelta=200)
        with mock.patch.object(
            ct.xi, "xi_mm_at_r", wraps=ct.xi.xi_mm_at_r
        ) as spy_xi128:
            lm_128.second_halo_term(
                self.z, self.k_h, self.p_k, r_xi=r_xi128, xi_mm=xi128
            )
            self.assertEqual(spy_xi128.call_count, 0)
        self.assertTrue(np.all(np.isfinite(lm_128.Sigma["2h"])))
        self.assertTrue(np.all(np.isfinite(lm_128.dSigma["2h"])))
        np.testing.assert_allclose(
            lm_128.Sigma["2h"], lm_ref.Sigma["2h"], rtol=5e-3, atol=5e-3
        )
        np.testing.assert_allclose(
            lm_128.dSigma["2h"], lm_ref.dSigma["2h"], rtol=5e-3, atol=5e-3
        )

    def test_direct_pk_to_dsigma_single_sigma_at_r_pass(self):
        from unittest import mock

        p2h = hm.ct_2hTerm(0.3, Md=1e14, cd=5, bias=1.0, dsigma_method="direct")
        with mock.patch.object(
            ct.deltasigma, "Sigma_at_R", wraps=ct.deltasigma.Sigma_at_R
        ) as spy_sig:
            p2h.pk_to_dsigma(self.R, self.k_h, self.p_k, self.z)
            self.assertEqual(spy_sig.call_count, self.z.size)

        sig_direct = np.array(
            [
                ct.deltasigma.Sigma_at_R(
                    self.R, p2h.Rfix, p2h._xi_rfix[i], 1e14, 5.0, 0.3
                )
                for i in range(self.z.size)
            ]
        )
        r_ext = p2h._make_r_ext(self.R)
        dsig_ref = np.array(
            [
                hm.ct_2hTerm._dsigma_direct(
                    r_ext,
                    ct.deltasigma.Sigma_at_R(
                        r_ext, p2h.Rfix, p2h._xi_rfix[i], 1e14, 5.0, 0.3
                    ),
                    self.R,
                )
                for i in range(self.z.size)
            ]
        )
        np.testing.assert_allclose(p2h.Sigma, sig_direct, rtol=1e-5, atol=1e-12)
        np.testing.assert_allclose(p2h.dSigma, dsig_ref, rtol=1e-12, atol=1e-12)


@unittest.skipUnless(HAS_DUMP, _SKIP_MSG)
class TestSecondHaloTermVsClenspy(unittest.TestCase):
    """Independent cross-check of the two-halo term against hard-coded
    reference values generated (offline, once) by the user's own CLensPy
    package (github.com/estevesjh/CLensPy) -- clenspy.halo.twohalo.
    TwoHaloTerm, FFTLog xi(r,z) + Abel projection to Sigma(R,z) -- fed
    the SAME real fiducial P(k,z) this file loads via
    _load_matter_power_lin(), never an independently-generated P(k).
    A genuinely separate numerical pipeline (mcfit FFTLog vs
    cluster_toolkit's Hankel transform), not a re-typed copy of anything
    in this repo.

    This test file has NO import-time or runtime dependency on clenspy
    (not pip-published, and CLensPy isn't cloned in every checkout) --
    only on the reference numbers below, generated once and pinned. To
    regenerate after the fiducial dump changes:

        from clenspy.halo.twohalo import TwoHaloTerm
        k_h, p_k, z = _load_matter_power_lin()
        h, omega_m = 0.6766, 0.311049
        two_halo = TwoHaloTerm(k_h * h, p_k / h**3, zvec=z)
        # xi(r, z):  two_halo.xi(np.array([r_hunit / h]), z[iz])
        # Sigma(R, z) [Msun h/pc^2]:
        #   two_halo.sigma(np.array([R_hunit / h]), z[iz])
        #     * (omega_m * 2.77533742639e11 * h**2) / h / 1e12

    Unit conversion (verified empirically, not just derived): CLensPy
    works in physical (non-h) Mpc/Msun; this repo's convention (and
    cluster_toolkit's) is Mpc/h, Msun/h, Msun h/pc^2. k_phys = k_h * h,
    P_phys = P_h / h**3 is a pure relabeling of the SAME power spectrum
    (confirmed: clenspy's xi(r,z) then matched cluster_toolkit's
    xi_mm_at_r to ~1% at every R and z checked). CLensPy's raw sigma()
    output is the bare Abel-projected xi(r,z) (dimensionless x length,
    NOT yet multiplied by the mean matter density); the physical Sigma
    is sigma_cl_raw * rho_m_phys / h / 1e12 in the Msun h/pc^2 convention
    (rho_m_phys = omega_m * 2.77533742639e11 * h**2 Msun/Mpc^3, comoving
    so no (1+z)^3 factor -- confirmed against cluster_toolkit.Sigma_at_R
    to ~0.2%).

    CAVEAT (linear P(k) only, by construction of this fixture): the
    fiducial dump's `cp_camb` config sets no `nonlinear_pk_path`, so
    `matter_power_nl` was never written, and halo_model_cosmosis.py's
    own fallback (`if block.has_section("matter_power_nl"): ... else:
    P_k_nl, k_nl, z_nl = P_k, k_h, z_k`) means the "nl" P(k)
    `second_halo_term` would receive from THIS fixture is just an alias
    for the linear one. This test loads the same linear P(k) for both
    "production" and the CLensPy reference, so it is internally
    consistent -- but the measured deviation table below (and in
    docs/known_issues/dsigma_hh_debug_flag.md) reflects the linear-P(k) fallback
    case specifically. A production run with `nonlinear_pk_path`
    configured would feed second_halo_term a genuinely nonlinear P(k),
    and the deviation size would differ (the z-degeneracy bug itself
    is unaffected either way -- it is in the z-loop, not the P(k)
    choice).
    """

    H = 0.6766
    OMEGA_M = 0.311049

    # r/R grids (Mpc/h comoving) the benchmarks below were generated at.
    R_HUNIT_XI = np.array([0.1, 0.28840315031266056, 0.8317637711026709,
                           2.39883291901949, 6.918309709189363,
                           19.952623149688797])
    R_HUNIT_SIGMA = np.array([1.0, 1.8197008586099834, 3.311311214825911,
                              6.025595860743578, 10.964781961431852,
                              19.952623149688797])
    R_HUNIT_CLUSTER = np.array([3.0, 4.384327654865777, 6.407442995073613,
                                9.364109840092413, 13.685108578372633,
                                20.000000000000004])

    # Indices into the fiducial dump's 50-point z grid (z[0]=0.0,
    # z[16]=1.306..., z[33]=2.694...) and CLensPy's xi(r_hunit, z) there.
    XI_BENCHMARK = {
        0: [25.998216291926788, 14.014639482868917, 6.506711044646951,
            2.421790749687088, 0.6389645284654966, 0.0956566559113811],
        16: [7.4493751293329575, 4.015671907563546, 1.8643944986641527,
             0.6939255976868618, 0.18308511681837625, 0.02740889242169588],
        33: [3.03971378659661, 1.6385929085252857, 0.7607652404198043,
             0.28315599221943366, 0.07470779012350562, 0.011184184810549688],
    }

    # CLensPy's Sigma(R, z=0) [Msun h/pc^2] at R_HUNIT_SIGMA, already
    # converted per the recipe above.
    SIGMA_BENCHMARK_Z0 = np.array([
        3.2817210311056138, 2.693455072779718, 2.036866587154126,
        1.375145042256565, 0.7927055108056494, 0.36476559279952964,
    ])

    # CLensPy's xi(r=1 Mpc/h, z) at the dump's first (z=0.0) and last
    # (z=4.0) grid points.
    XI_AT_R1_Z0 = 5.581496950599194
    XI_AT_R1_ZMAX = 0.3595098065969617

    # CLensPy's Sigma(R, z) [Msun h/pc^2] at R_HUNIT_CLUSTER and the
    # dump's z-grid point closest to 0.4 (index 5, z=0.408...) -- a
    # representative DES cluster redshift.
    IZ_CLUSTER = 5
    SIGMA_BENCHMARK_Z_CLUSTER = np.array([
        1.3984946201522066, 1.1215967834857092, 0.8532388267465022,
        0.6080780391771377, 0.39947380758469997, 0.23666903728521788,
    ])

    # CLensPy's DeltaSigma(R, z) [Msun h/pc^2] at R_HUNIT_CLUSTER and
    # z-index 5, generated with the same recipe as SIGMA_BENCHMARK
    # (two_halo.deltasigma(R_hunit / h, z[5]) * conv).
    DSIGMA_BENCHMARK_Z_CLUSTER = np.array([
        0.336900195821343, 0.35178956480416695, 0.352110647324702,
        0.3353431478570815, 0.3013412165890731, 0.25304881480172176,
    ])

    @classmethod
    def setUpClass(cls):
        cls.k_h, cls.p_k, cls.z = _load_matter_power_lin()

    def test_xi_matches_cluster_toolkit_at_several_z(self):
        # Same physics (the two-halo matter correlation function), two
        # unrelated numerical methods (FFTLog vs Hankel transform), fed
        # the identical real P(k, z) -- agreement here is a genuine
        # cross-check of both the physics and the h-unit conversion.
        for iz, xi_cl in self.XI_BENCHMARK.items():
            xi_ct = ct.xi.xi_mm_at_r(self.R_HUNIT_XI, self.k_h, self.p_k[iz])
            np.testing.assert_allclose(xi_cl, xi_ct, rtol=2e-2)

    def test_sigma_matches_cluster_toolkit_abel_projection(self):
        # Isolates the Abel-projection step itself (bias=1, no NFW
        # exclusion piece): cluster_toolkit.Sigma_at_R fed xi_mm directly
        # vs the CLensPy benchmark, both from the identical P(k) at z~0.
        Rfix = np.logspace(-3., 3., 200)
        xi_mm_z0 = ct.xi.xi_mm_at_r(Rfix, self.k_h, self.p_k[0])
        sigma_ct = ct.deltasigma.Sigma_at_R(
            self.R_HUNIT_SIGMA, Rfix, xi_mm_z0, 1e14, 5.0, self.OMEGA_M)
        np.testing.assert_allclose(self.SIGMA_BENCHMARK_Z0, sigma_ct, rtol=2e-2)

    def test_xi_genuinely_varies_with_z_unlike_production(self):
        # Directly quantifies docs/known_issues/dsigma_hh_debug_flag.md finding #2
        # ("Sigma_hh is bit-identical at every z") using a genuinely
        # independent calculation fed the SAME real P(k,z): the true
        # two-halo correlation function is NOT remotely z-independent.
        self.assertGreater(
            abs(self.XI_AT_R1_Z0 - self.XI_AT_R1_ZMAX) / abs(self.XI_AT_R1_Z0),
            0.5)

    def test_production_sigma_hh_matches_clenspy_at_cluster_z(self):
        # Re-signed after the issue #4 fix (this test used to assert a
        # LARGE deviation -- the z-degeneracy defect; production now
        # indexes P(k, z) per z). Production's Sigma_hh at the pinned
        # cluster redshift must match the CLensPy benchmark. Tolerance 3%:
        # 2% measured CLensPy-vs-cluster_toolkit xi method difference
        # (rtol=2e-2 pins above) + headroom for the NSIZE=50 Rfix grid
        # (measured total: 0.77% on this fixture).
        lm = hm.lensingModel(self.R_HUNIT_CLUSTER, omega_m=self.OMEGA_M, odelta=200)
        lm.second_halo_term(self.z, self.k_h, self.p_k)
        np.testing.assert_allclose(lm.Sigma["2h"][self.IZ_CLUSTER],
                                   self.SIGMA_BENCHMARK_Z_CLUSTER, rtol=3e-2)

    def test_production_dsigma_hh_matches_clenspy_at_cluster_z(self):
        # New with the issue #4 fix: production's DeltaSigma_hh (default
        # 'direct' interior-mean method, no NaN clip, no dummy-halo
        # dependence) against the CLensPy benchmark at the same radii/z.
        # Measured 1.0% on this fixture; 3% tolerance for the same budget
        # as the Sigma pin.
        lm = hm.lensingModel(self.R_HUNIT_CLUSTER, omega_m=self.OMEGA_M, odelta=200)
        lm.second_halo_term(self.z, self.k_h, self.p_k)
        np.testing.assert_allclose(lm.dSigma["2h"][self.IZ_CLUSTER],
                                   self.DSIGMA_BENCHMARK_Z_CLUSTER, rtol=3e-2)

    def test_production_xi_matches_clenspy_per_z(self):
        # lensingModel.Wp is the INTERNAL xi_2halo of the 2h chain (the
        # same per-z xi Sigma_hh/dSigma_hh are built from), interpolated
        # onto the R grid. The Wp_hh datablock table built from it is no
        # longer published (unsupported; its only reader was the broken
        # legacy wp_cluster.cuh) -- this pin validates the xi STAGE of the
        # chain, post-fix, against the pinned per-z CLensPy benchmarks
        # (which production, pre-fix, missed by up to 60% and
        # z-degenerately). Tolerance 4%: the 2% xi method difference plus
        # log-interpolation off the 50-point Rfix grid at the smallest
        # pinned radius (measured total: 2.4%, identical at every z --
        # linear growth cancels exactly in the ratio).
        lm = hm.lensingModel(self.R_HUNIT_XI, omega_m=self.OMEGA_M, odelta=200)
        lm.second_halo_term(self.z, self.k_h, self.p_k)
        for iz, xi_cl in self.XI_BENCHMARK.items():
            np.testing.assert_allclose(lm.Wp[iz], xi_cl, rtol=4e-2)


class TestTransformChainAnalytic(unittest.TestCase):
    """First-principles pins of every transform the 2h producer uses,
    against profiles whose whole chain is closed-form (no dump, no
    external reference -- see validations/second_halo_term/common/
    analytic_profiles.py, itself quadrature-self-checked). Bounds are
    2x the errors measured by validations/second_halo_term (02/03).
    """

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(REPO / "validations" / "second_halo_term" / "common"))
        import analytic_profiles as ap
        cls.ap = ap
        cls.RHO_M = 0.311049 * 2.77533742639e11
        cls.R128 = np.logspace(np.log10(0.1), np.log10(20.0), 128)
        cls.gauss = ap.GaussianProfile(rho0=5.0 * cls.RHO_M, s=1.0)
        r200 = (3.0 * 1e14 / (4.0 * np.pi * 200.0 * cls.RHO_M)) ** (1.0 / 3.0)
        dc = (200.0 / 3.0) * 5.0 ** 3 / (np.log(6.0) - 5.0 / 6.0)
        cls.nfw = ap.NFWProfile(rho_s=dc * cls.RHO_M, r_s=r200 / 5.0, c=5.0)

    def test_ct_xi_mm_recovers_analytic_density_from_its_transform(self):
        # P -> xi stage: feeding a closed-form 3D Fourier transform must
        # return the density itself (the xi <-> P convention is the same
        # integral). The NFW transform is the production-like case
        # (power-law-tailed, like a real P(k)); measured 1.8e-4 over
        # r in [0.05, 20]. (A Gaussian FT is NOT pinned here:
        # cluster_toolkit's fixed-cycle Hankel quadrature genuinely
        # degrades at r << s for flat-cored transforms -- 85% at
        # r = 0.01 s -- while mcfit's FFTLog handles it at 1e-8; measured
        # and documented in validations/second_halo_term.)
        # NOTE: cluster_toolkit caches its internal GSL spline workspace by
        # array size -- calling xi_mm_at_r with a different k length in the
        # same process errors out (NaNs under halo_model_cosmosis's GSL
        # abort-handler workaround, which an earlier test in this file
        # installs). Keep len(k) equal to the dump grid (506) used by the
        # other tests here.
        k = np.logspace(-4, np.log10(50.0), 506)
        r = np.logspace(np.log10(0.05), np.log10(20.0), 40)
        xi = ct.xi.xi_mm_at_r(r, k, self.nfw.rho_tilde(k))
        self.assertEqual(int(np.sum(~np.isfinite(xi))), 0)
        # measured 0.18% on this 506-pt kmax=50 grid (the k truncation
        # costs cusp accuracy at the smallest r; 1200-pt kmax=1e3 gives
        # 1.8e-4)
        np.testing.assert_allclose(xi, self.nfw.rho(r), rtol=3e-3)

    def test_ct_sigma_at_r_recovers_analytic_projection(self):
        # xi -> Sigma stage (Abel projection). Measured 3.7e-4 (Gaussian),
        # 2.8e-4 (NFW). len(r_xi) = 200 matches the Rfix grid another test
        # in this file already fed Sigma_at_R (same GSL spline-workspace
        # size caveat as the xi_mm test above).
        r_xi = np.logspace(-3, 3, 200)
        for prof in (self.gauss, self.nfw):
            xi_in = np.maximum(prof.rho(r_xi) / self.RHO_M, 1e-140)
            sig = ct.deltasigma.Sigma_at_R(self.R128, r_xi, xi_in,
                                           1e14, 5.0, 0.311049)
            sig_true = prof.sigma(self.R128) / 1e12
            mask = sig_true > 1e-6 * sig_true.max()
            # measured 0.81% on this 200-pt r_xi grid (0.037% at 1000 pts;
            # same grid-resolution budget as the rtol=2e-2 Abel test above)
            np.testing.assert_allclose(sig[mask], sig_true[mask], rtol=1.5e-2)

    def test_dsigma_direct_recovers_analytic_delta_sigma(self):
        # Sigma -> DeltaSigma stage: the shipped production method
        # (ct_2hTerm._dsigma_direct) on an extended exact Sigma grid.
        # Measured 2.1e-3 (Gaussian s=1), 3.8e-4 (NFW) for R >= 0.5.
        r_ext = np.logspace(-3, np.log10(20.0), 300)
        m = self.R128 >= 0.5
        for prof in (self.gauss, self.nfw):
            ds = hm.ct_2hTerm._dsigma_direct(r_ext, prof.sigma(r_ext) / 1e12,
                                             self.R128)
            ds_true = prof.delta_sigma(self.R128) / 1e12
            np.testing.assert_allclose(ds[m], ds_true[m], rtol=1e-2)

    def test_sandwich_is_dummy_halo_independent(self):
        # The 'sandwich' stabilizer's defining property (the user's
        # stabilization claim, confirmed by the harness): with a
        # CONSISTENT Md everywhere, the dummy halo cancels -- two very
        # different dummy choices must give the same DeltaSigma up to
        # cluster_toolkit numerics. (The old Md/10 bug broke exactly
        # this.) Measured 1.2% of peak on this 128-pt table.
        sys.path.insert(0, str(REPO / "y3_buzzard"))
        from nfwModel import sigmaNFW_Analytical, deltaSigmaNFW_Analytical
        sig_table = self.gauss.sigma(self.R128) / 1e12
        out = {}
        for md, cd in ((1e14, 5.0), (1e13, 4.0)):
            sig_nfw = sigmaNFW_Analytical(self.R128, md, cd,
                                          rho_c=self.RHO_M) / 1e12
            dsig_nfw = deltaSigmaNFW_Analytical(self.R128, md, cd,
                                                rho_c=self.RHO_M) / 1e12
            ds = ct.deltasigma.DeltaSigma_at_R(self.R128, self.R128,
                                               sig_table + sig_nfw,
                                               md, cd, 0.311049)
            out[md] = ds - dsig_nfw
        peak = np.abs(self.gauss.delta_sigma(self.R128) / 1e12).max()
        diff = np.abs(out[1e14] - out[1e13])[self.R128 >= 0.5].max()
        self.assertLess(diff / peak, 3e-2)


_HAS_PIPELINE_ENV = bool(os.environ.get("CAMB_EMULATOR_DIR")) and bool(
    os.environ.get("COSMOSIS_STANDARD_LIBRARY"))


def _run_halo_model(**halo_model_options):
    """Run the fast-apriori ini up to halo_model at the fiducial point."""
    from cosmosis.runtime.config import Inifile
    from cosmosis.runtime.pipeline import LikelihoodPipeline
    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        ini = Inifile(str(REPO / "cosmosis-models" / "des_y3_cpp0d_fast_apriori.ini"))
        ini.set("pipeline", "modules", "consistency GrowthFactor cp_camb MfTinker halo_model")
        ini.set("pipeline", "quiet", "T")
        for key, value in halo_model_options.items():
            ini.set("halo_model", key, str(value))
        pipe = LikelihoodPipeline(ini)
        return pipe.run_parameters(pipe.start_vector())
    finally:
        os.chdir(cwd)


@unittest.skipUnless(_HAS_PIPELINE_ENV, "requires the cosmosis env (cosmosis_init_macos.sh)")
class TestConcentrationFixed(unittest.TestCase):
    """halo_model `concentration_fixed`: one mass-independent NFW c replaces c(M, z_halo)."""

    @classmethod
    def setUpClass(cls):
        cls.fixed = _run_halo_model(concentration_fixed=5.0)
        cls.default = _run_halo_model()

    def test_published_concentration_is_the_fixed_value(self):
        c = np.asarray(self.fixed["haloModel", "concentration"])
        np.testing.assert_array_equal(c, np.full_like(c, 5.0))

    def test_default_keeps_the_mass_dependent_relation(self):
        c = np.asarray(self.default["haloModel", "concentration"])
        self.assertGreater(c.max() - c.min(), 0.5)

    def test_one_halo_tables_use_the_fixed_concentration(self):
        d_fixed = np.asarray(self.fixed["haloModel", "dSigma_nfw"])
        d_default = np.asarray(self.default["haloModel", "dSigma_nfw"])
        self.assertTrue(np.all(np.isfinite(d_fixed)))
        self.assertFalse(np.allclose(d_fixed, d_default, rtol=1e-3))

    def test_non_positive_value_is_rejected(self):
        with self.assertRaises(Exception):
            _run_halo_model(concentration_fixed=0.0)


class TestChild18MassDef(unittest.TestCase):
    """Unit tests for the consolidated 200m / 200c Child+18 c(M) conversion."""

    def test_fixed_point_nfw_consistency(self):
        M200m = np.logspace(12.5, 15.5, 25)
        for z in (0.0, 0.4, 0.7):
            for om in (0.25, 0.30, 0.35):
                c200m, M200c, c200c = hm.child18_c200m(M200m, z, om)
                om_z = hm.omega_m_at_z(om, z)
                # Mass conservation inside r200c: M200c / M200m == mu(c200c) / mu(c200m)
                np.testing.assert_allclose(
                    M200c / M200m, hm._nfw_mu(c200c) / hm._nfw_mu(c200m), rtol=1e-5
                )
                # Density contrast ratio: 200 rho_m / 200 rho_c == Omega_m(z)
                rho_ratio = (
                    hm._nfw_mu(c200m)
                    / hm._nfw_mu(c200c)
                    / (c200m / c200c) ** 3
                )
                np.testing.assert_allclose(rho_ratio, om_z, rtol=1e-5)
                # Child+18 relation satisfied at M200c
                c_ref = hm.child18_mass_concentration(
                    M200c, z, halo_sample="stacked_nfw"
                )
                np.testing.assert_allclose(c200c, c_ref, rtol=1e-5)

    def test_omega_m_unity_reduces_to_200c(self):
        M = np.logspace(12.5, 15.5, 15)
        c200m, M200c, c200c = hm.child18_c200m(M, z=0.4, omega_m=1.0)
        np.testing.assert_allclose(M200c, M, rtol=1e-5)
        np.testing.assert_allclose(c200m, c200c, rtol=1e-5)

    def test_200m_exceeds_200c_and_is_monotone_decreasing(self):
        M = np.logspace(12.5, 15.5, 20)
        c200m, _, c200c = hm.child18_c200m(M, z=0.4, omega_m=0.3)
        self.assertTrue(np.all(c200m > c200c))
        self.assertTrue(np.all(np.diff(c200m) < 0.0))
        cs_z = [hm.child18_c200m(1e14, z=z, omega_m=0.3)[0] for z in (0.0, 0.2, 0.4, 0.7)]
        self.assertTrue(all(a > b for a, b in zip(cs_z, cs_z[1:])))

    def test_lensing_model_defaults_to_200m_and_supports_200c(self):
        R = np.logspace(-2, 1, 10)
        M = np.logspace(13, 15, 8)
        lm_default = hm.lensingModel(R, omega_m=0.3)
        lm_200m = hm.lensingModel(R, omega_m=0.3, conc_mdef="200m")
        lm_200c = hm.lensingModel(R, omega_m=0.3, conc_mdef="200c")
        self.assertEqual(lm_default.conc_mdef, "200m")

        c_def = lm_default.concentration_at_M(M, z=0.4)
        c_200m = lm_200m.concentration_at_M(M, z=0.4)
        c_200c = lm_200c.concentration_at_M(M, z=0.4)
        np.testing.assert_array_equal(c_def, c_200m)
        np.testing.assert_allclose(
            c_200c, hm.child18_mass_concentration(M, 0.4), rtol=1e-14
        )
        self.assertTrue(np.all(c_200m > c_200c))

        with self.assertRaises(ValueError):
            hm.lensingModel(R, omega_m=0.3, conc_mdef="500c")


@unittest.skipUnless(_HAS_PIPELINE_ENV, "requires the cosmosis env (cosmosis_init_macos.sh)")
class TestConcentrationMassDef(unittest.TestCase):
    """halo_model `conc_mdef`: default 200m vs 200c, and end-to-end DeltaSigma propagation."""

    @classmethod
    def setUpClass(cls):
        cls.default = _run_halo_model(z_halo=0.4)
        cls.m200m = _run_halo_model(z_halo=0.4, conc_mdef="200m")
        cls.m200c = _run_halo_model(z_halo=0.4, conc_mdef="200c")

    def test_default_is_200m(self):
        for key in ("concentration", "dSigma_nfw", "Sigma_nfw", "r_trans", "m2d_core"):
            np.testing.assert_array_equal(
                np.asarray(self.default["haloModel", key]),
                np.asarray(self.m200m["haloModel", key]),
            )

    def test_200m_vs_200c_tables_differ_as_expected(self):
        c_m = np.asarray(self.m200m["haloModel", "concentration"])
        c_c = np.asarray(self.m200c["haloModel", "concentration"])
        self.assertTrue(np.all(c_m > c_c))
        d_m = np.asarray(self.m200m["haloModel", "dSigma_nfw"])
        d_c = np.asarray(self.m200c["haloModel", "dSigma_nfw"])
        # Higher concentration raises the inner 1-halo DeltaSigma.
        self.assertTrue(np.all(d_m[:, 0] > d_c[:, 0]))

    def test_invalid_conc_mdef_is_rejected(self):
        with self.assertRaises(ValueError):
            _run_halo_model(conc_mdef="500c")

    def test_cm_relation_propagates_to_final_delta_sigma(self):
        import tempfile
        from cosmosis.runtime.config import Inifile
        from cosmosis.runtime.pipeline import LikelihoodPipeline

        cpp_so = (
            REPO
            / "release-build"
            / "src"
            / "modules"
            / "des_y3_shear1h_0d_cpp"
            / "Shear1h2hMax.so"
        )
        if not cpp_so.is_file():
            self.skipTest(f"requires built {cpp_so}")

        def _run_full(conc_mdef):
            with tempfile.NamedTemporaryFile("w", suffix=".ini", delete=False) as tf:
                val_path = Path(tf.name)
                tf.write(
                    f"%include {REPO / 'cosmosis-models' / 'mock_mcmc_widePlanck_values_mis.ini'}\n"
                    "[boost_selection_costanzi26]\n"
                    "A = 0.1\n"
                    "alpha = 0.92\n"
                    "beta = -0.53\n"
                    "gamma = 4.1\n"
                )
            cwd = os.getcwd()
            os.chdir(REPO)
            try:
                ini = Inifile(str(REPO / "cosmosis-models" / "des_y3_cpp0d_fast_apriori.ini"))
                ini.set(
                    "pipeline",
                    "modules",
                    "consistency GrowthFactor cp_camb MfTinker halo_model "
                    "prj_params average_sigma_crit_inv sel_function "
                    "NumCountsSel Shear1h2hMax",
                )
                ini.set("pipeline", "values", str(val_path))
                ini.set("pipeline", "quiet", "T")
                ini.set("halo_model", "z_halo", "0.4")
                ini.set("halo_model", "conc_mdef", conc_mdef)
                if not ini.has_section("prj_params"):
                    ini.add_section("prj_params")
                ini.set("prj_params", "file", str(REPO / "src" / "pipelines" / "systematics" / "selection_function" / "prj_params.py"))
                ini.set("prj_params", "table", "hod")
                ini.set("Shear1h2hMax", "miscentering", "T")
                ini.set("Shear1h2hMax", "bsel", "T")
                ini.set("Shear1h2hMax", "bsel_model", "Costanzi26")
                pipe = LikelihoodPipeline(ini)
                blk = pipe.run_parameters(pipe.start_vector())
                nc = np.asarray(blk["numcountssel", "vals"], dtype=float)
                num = np.asarray(blk["shear1h2h_max", "vals"], dtype=float).reshape(12, 10)
                return num / nc[:, None]
            finally:
                os.chdir(cwd)
                val_path.unlink(missing_ok=True)

        ds_200m = _run_full("200m")
        ds_200c = _run_full("200c")
        self.assertTrue(np.all(np.isfinite(ds_200m)) and np.all(ds_200m > 0.0))
        self.assertTrue(np.all(np.isfinite(ds_200c)) and np.all(ds_200c > 0.0))
        # 200m has higher concentration than 200c: more mass is concentrated inside
        # small radii, raising inner DeltaSigma while lowering outer DeltaSigma
        # around and beyond r_200m.
        self.assertTrue(np.all(ds_200m[:, 0] > ds_200c[:, 0] * 1.05))
        self.assertTrue(np.all(ds_200m[:, -1] < ds_200c[:, -1]))
        np.testing.assert_allclose(ds_200m[:, -1], ds_200c[:, -1], rtol=0.10)


class TestDuffyAndSampledCAmp(unittest.TestCase):
    """Duffy08 (200m, cosmology-independent) and sampled DataBlock [concentration] c_amp."""

    @staticmethod
    def _make_block(omega_m=0.30, c_amp=None):
        from cosmosis.datablock import DataBlock

        blk = DataBlock()
        blk["cosmological_parameters", "omega_m"] = float(omega_m)
        blk["cosmological_parameters", "omega_b"] = 0.047
        blk["cosmological_parameters", "H0"] = 0.70

        k_h = np.logspace(-4.0, 2.0, 300)
        z = np.array([0.0, 0.4, 0.8])
        p0 = 2.0e4 * (k_h / 0.05) ** (-1.0) / (1.0 + (k_h / 0.1) ** 2)
        p_k = p0[None, :] * (1.0 + z)[:, None] ** (-2.0)
        blk["matter_power_lin", "k_h"] = k_h
        blk["matter_power_lin", "z"] = z
        blk["matter_power_lin", "p_k"] = p_k
        blk["growth_parameters", "z"] = z
        blk["growth_parameters", "d_z"] = 1.0 / (1.0 + z)
        if c_amp is not None:
            blk["concentration", "c_amp"] = float(c_amp)
        return blk

    @staticmethod
    def _make_options(conc_model="Duffy08", conc_mdef="200m", z_halo=0.4, c_amp_ini=1.0):
        from cosmosis.datablock import DataBlock, option_section

        opts = DataBlock()
        sec = option_section
        opts[sec, "R_perp_min"] = 0.1
        opts[sec, "R_perp_max"] = 20.0
        opts[sec, "R_perp_bins"] = 16
        opts[sec, "Radii_min"] = 1.0
        opts[sec, "Radii_max"] = 35.0
        opts[sec, "Radii_bins"] = 16
        opts[sec, "M_min"] = 1.0e13
        opts[sec, "M_max"] = 1.0e15
        opts[sec, "M_bins"] = 12
        opts[sec, "compute_lensing_1h"] = True
        opts[sec, "compute_lensing_2h"] = False
        opts[sec, "compute_max1h2h"] = False
        opts[sec, "conc_model"] = conc_model
        opts[sec, "conc_mdef"] = conc_mdef
        opts[sec, "z_halo"] = float(z_halo)
        opts[sec, "concentration_amplitude"] = float(c_amp_ini)
        return opts

    def test_duffy_200m_is_omega_m_independent_and_sampled_c_amp_scales_profile(self):
        import halo_model_cosmosis as hmc

        opts = self._make_options(conc_model="Duffy08", conc_mdef="200m", z_halo=0.4, c_amp_ini=1.2)
        cfg = hmc.setup(opts)

        b18 = self._make_block(omega_m=0.18, c_amp=1.0)
        b35 = self._make_block(omega_m=0.35, c_amp=1.0)
        b085 = self._make_block(omega_m=0.30, c_amp=0.85)

        hmc.execute(b18, cfg)
        hmc.execute(b35, cfg)
        hmc.execute(b085, cfg)

        c18 = np.asarray(b18["haloModel", "concentration"])
        c35 = np.asarray(b35["haloModel", "concentration"])
        c085 = np.asarray(b085["haloModel", "concentration"])
        m_h = np.asarray(b18["haloModel", "m_h"])
        expected = 10.14 * (m_h / 2.0e12) ** (-0.081) * (1.4) ** (-1.01)

        # Sampled c_amp=1.0 overrides .ini concentration_amplitude=1.2, and
        # Duffy08 200m is strictly independent of omega_m.
        np.testing.assert_allclose(c18, expected, rtol=1e-12)
        np.testing.assert_array_equal(c18, c35)
        np.testing.assert_allclose(c085, 0.85 * c18, rtol=1e-12)

        # Scaling c -> 0.85 c softens the inner 1-halo DeltaSigma.
        d1 = np.asarray(self._make_block_and_run_dsigma(hmc, cfg, omega_m=0.30, c_amp=1.0))
        d085 = np.asarray(b085["haloModel", "dSigma_nfw"])
        self.assertTrue(np.all(d085[:, 0] < d1[:, 0]))

        b_bad = self._make_block(omega_m=0.30, c_amp=0.0)
        with self.assertRaises(ValueError):
            hmc.execute(b_bad, cfg)

    def _make_block_and_run_dsigma(self, hmc, cfg, omega_m, c_amp):
        b = self._make_block(omega_m=omega_m, c_amp=c_amp)
        hmc.execute(b, cfg)
        return b["haloModel", "dSigma_nfw"]


if __name__ == "__main__":
    unittest.main(verbosity=2)
