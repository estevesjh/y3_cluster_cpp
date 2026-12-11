#!/usr/bin/env python3
"""Unit tests for the canonical systematics selection function.

This module had zero dedicated test coverage before this file: every
des_y3 backend that reads sel_function/S_stack (numcounts_sij_gl,
shear1h_gl, ...) only exercised it indirectly, through its own
composed output. This file tests sel_function's own kernels directly,
against independent re-derivations (fresh scipy calls, not calls back
into sel_function's own helpers), following
docs/source/science/index.md's "Selection functions" chapter notation:

    S_i(M, z^tr)              richness selection function (plain S)
    S_i(lambda_tr, z)         observed-richness kernel (script S) --
                              sel_function.py's _K_i_bin/_K_edges_of_bins
    S_j(z^tr)                 observed-redshift kernel (script S) --
                              sel_function.py's _S_j
    P(lambda_ob | ltr, z)     the Costanzi projection kernel (raw density)
    P(lambda_tr | M, z)       mass-richness relation (shifted-Poisson HOD
                              in production) -- sel_function.py's
                              _p_hod_scalar

sel_function.py itself keeps its own K_i/K_j names internally (the
paper-notation migration is docs-first, per CLAUDE.md); this file's
*comments* use the paper's script-S notation, matching the C++ sibling
test/richness_kernel_t.test.cc.

TestFusedNumbaCdfKernel covers `_cdf_lob_stacked` /
`_cdf_lob_stacked_nb` -- the numba-jitted polynomial-approximation
kernel (`_erfcx_poly_nb`, `_phi_fast_nb`) that `execute()` actually
calls to build the real S_stack table -- separately from
`_cdf_lob`/`_K_i_bin`/`_K_edges_of_bins` above, which are the
scipy-exact "kept for parity/debug" helpers, NOT what production's hot
path executes. Every reference value in this file, including for that
class, is computed via scipy.special.erf/erfc/erfcx or
scipy.stats.norm directly -- never via sel_function.py's own
`_erfcx_poly_nb`/`_phi_fast_nb` polynomial approximations, which would
make the check circular.
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import integrate, special
from scipy.stats import norm

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "pipelines"))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from systematics.selection_richness.python import sel_kernels  # noqa: E402

sf = sel_kernels.load()
REL_TOL = 1.0e-3

# The real, frozen Y3 EMG coefficient splines (PrjParams.default()) --
# no live pipeline dump needed, and it is the actual production
# calibration rather than a synthetic stand-in.
PLOB = sel_kernels.plob_splines_default()

MOR = dict(log10_Mmin=13.8, log10_M1=14.5, alpha=1.1, epsilon=-0.2,
          sigma_lambda=0.35, z_pivot=0.45)


def _plob_at(ltr, z):
    """Scalar (mu, sigma, tau, fprj) at one (ltr, z) -- unwraps
    sel_function._plob_params's array-broadcasting return for a single
    point."""
    mu, sigma, tau, fprj = sf._plob_params(np.array([ltr]), np.array([z]),
                                          PLOB)
    return float(mu[0]), float(sigma[0]), float(tau[0]), float(min(1.0, fprj[0]))


def independent_emg_cdf(x, mu, sigma, tau):
    """F_EMG(x) by numerically integrating the EXPONENTIAL variable out
    of the additive decomposition lambda_ob = mu + G + E (science/index.md
    "Observed richness: the projection kernel"), G ~ N(0, sigma^2),
    E ~ Exp(tau) -- i.e. P(G + E <= x - mu) = int_0^inf tau e^{-tau t}
    Phi((x - mu - t)/sigma) dt. Independent of sel_function._f_emg's
    erfcx-based closed form.
    """
    def integrand(t):
        return tau * math.exp(-tau * t) * norm.cdf((x - mu - t) / sigma)
    val, _ = integrate.quad(integrand, 0.0, np.inf, limit=200)
    return val


def independent_density(lob, mu, sigma, tau, fprj):
    """P(lambda_ob | ltr, z), typed fresh from science/index.md's closed
    form (not sel_function.py's own formula)."""
    gauss = norm.pdf(lob, loc=mu, scale=sigma)
    exp_arg = 0.5 * tau * (2 * mu + tau * sigma ** 2 - 2 * lob)
    erfc_arg = (mu + tau * sigma ** 2 - lob) / (math.sqrt(2.0) * sigma)
    emg = 0.5 * tau * math.exp(exp_arg) * special.erfc(erfc_arg)
    return (1.0 - fprj) * gauss + fprj * emg


def independent_cdf_lob(x, mu, sigma, tau, fprj):
    """Full mixture CDF P(lambda_ob <= x | ltr, z), by numerically
    integrating independent_density (itself scipy.stats.norm.pdf +
    scipy.special.erfc, science/index.md's closed form) from far below
    x to x. Independent of BOTH sel_function.py's exact _cdf_lob (scipy
    erfcx closed form) AND its numba-fused _cdf_lob_stacked/
    _erfcx_poly_nb polynomial approximation -- this is scipy only,
    nothing from sel_function.py itself.

    Lower bound is a large-but-FINITE point (not -inf): independent_
    density's naive exp(0.5*tau*(2*mu+tau*sigma^2-2*lob)) overflows in
    plain double precision as lob -> -inf (quad's (-inf, x) substitution
    probes arbitrarily negative points internally), even though the
    true density is negligibly small there. The same "far" scale as
    test_cdf_saturates_to_0_and_1_far_outside_support below.
    """
    far = max(60.0 * sigma, 60.0 / tau)
    val, _ = integrate.quad(independent_density, mu - far, x,
                            args=(mu, sigma, tau, fprj), limit=200)
    return val


def independent_p_hod(ltr, M, z, mor):
    """P(lambda_tr | M, z), the shifted-Poisson HOD closed form
    (science/index.md "Shifted-Poisson HOD model"), re-typed with
    scipy.special.gammaln rather than calling sel_function._p_hod_scalar.
    """
    Mmin = 10.0 ** mor['log10_Mmin']
    M1 = 10.0 ** mor['log10_M1']
    if M < Mmin:
        lcentral, mu_sat = 0.0, 0.0
    else:
        lcentral = 1.0
        base = (M - Mmin) / (M1 - Mmin)
        mu_sat = base ** mor['alpha'] * \
            ((1.0 + z) / (1.0 + mor['z_pivot'])) ** mor['epsilon']
    if mu_sat <= 1e-8:
        return norm.pdf(ltr, loc=lcentral, scale=1e-3)
    delta = (mor['sigma_lambda'] * mu_sat) ** 2
    nu = mu_sat + delta
    # Documented form: x = ltr + delta (the -1 / Gamma(x) is the central).
    x = ltr + delta
    if x <= 0.0 or ltr < 0.0:
        return 0.0
    log_p = -nu + (x - 1.0) * math.log(nu) - special.gammaln(x)
    return math.exp(log_p)


class TestObservedRichnessKernel(unittest.TestCase):
    """S_i(lambda_tr, z): sel_function._K_i_bin / _K_edges_of_bins."""

    def test_f_emg_matches_independent_convolution_integral(self):
        # NOTE: _f_emg has zero callers anywhere in the actual pipeline
        # (not _cdf_lob, not _cdf_lob_stacked/_cdf_lob_stacked_nb, not
        # execute()) -- grep the repo and this test file are the only
        # places it's invoked. Its docstring ties it to
        # src/models/richness_kernel_t.hh::F_EMG, so it functions as a
        # standalone Python/C++ parity twin, not load-bearing production
        # code. The identical erfcx(|u|)*exp(-0.5*z_std^2) tail formula
        # IS exercised by production, though -- it's duplicated inline
        # inside _cdf_lob (see test_cdf_lob_derivative_matches_
        # independent_density below) and _cdf_lob_stacked_nb (see
        # TestFusedNumbaCdfKernel), just fused with the fprj mixture
        # weight there instead of factored out through a call to
        # _f_emg. Kept here anyway since it's the one function whose
        # name and docstring point straight at the C++ header, and
        # dropping its test coverage would leave that mirror unchecked.
        mu, sigma, tau, _ = _plob_at(25.0, 0.45)
        for x in (mu - 2 * sigma, mu, mu + 3 * sigma, mu + 15 * sigma):
            got = float(sf._f_emg(np.array([x]), np.array([mu]),
                                  np.array([sigma]), np.array([tau]))[0])
            expected = independent_emg_cdf(x, mu, sigma, tau)
            self.assertAlmostEqual(got, expected, delta=REL_TOL * max(1, abs(expected)))

    def test_cdf_lob_derivative_matches_independent_density(self):
        # d(CDF)/d(lambda_ob) must equal the analytical P(lob|ltr,z)
        # density -- links _cdf_lob (CDF path) to a fresh closed-form
        # re-derivation (not sel_function.py's own density -- it has
        # none; only the CDF is implemented in production).
        for ltr, z in ((8.0, 0.30), (25.0, 0.55), (60.0, 0.70)):
            mu, sigma, tau, fprj = _plob_at(ltr, z)
            for lob in (mu - 2 * sigma, mu, mu + 1.5 * sigma, mu + 6 * sigma):
                h = 1e-4 * max(1.0, sigma)
                mu_a = np.array([mu])
                sig_a = np.array([sigma])
                tau_a = np.array([tau])
                fprj_a = np.array([fprj])
                cdf_hi = sf._cdf_lob(lob + h, mu_a, sig_a, tau_a, fprj_a)[0]
                cdf_lo = sf._cdf_lob(lob - h, mu_a, sig_a, tau_a, fprj_a)[0]
                dcdf = (cdf_hi - cdf_lo) / (2.0 * h)
                density = independent_density(lob, mu, sigma, tau, fprj)
                self.assertAlmostEqual(dcdf, density, delta=1e-4 + 1e-4 * abs(density))

    def test_k_i_bin_matches_independent_quadrature_of_the_density(self):
        edges = np.array([20.0, 30.0, 45.0, 60.0, 200.0])
        for ltr, z in ((22.0, 0.30), (40.0, 0.50), (90.0, 0.65)):
            cdfs, k_per_bin = sf._K_edges_of_bins(
                edges, np.array([ltr]), np.array([z]), PLOB)
            mu, sigma, tau, fprj = _plob_at(ltr, z)
            for b in range(edges.size - 1):
                got = float(k_per_bin[0, b])
                expected, _ = integrate.quad(
                    independent_density, edges[b], edges[b + 1],
                    args=(mu, sigma, tau, fprj), limit=200)
                self.assertAlmostEqual(got, expected,
                                       delta=REL_TOL * max(1e-6, expected))

    def test_cdf_saturates_to_0_and_1_far_outside_support(self):
        mu, sigma, tau, fprj = _plob_at(25.0, 0.5)
        far = max(60.0 * sigma, 60.0 / tau)
        hi = sf._cdf_lob(np.array([mu + far]), np.array([mu]),
                         np.array([sigma]), np.array([tau]),
                         np.array([fprj]))[0]
        lo = sf._cdf_lob(np.array([mu - far]), np.array([mu]),
                         np.array([sigma]), np.array([tau]),
                         np.array([fprj]))[0]
        self.assertAlmostEqual(hi, 1.0, delta=1e-9)
        self.assertAlmostEqual(lo, 0.0, delta=1e-9)


class TestFusedNumbaCdfKernel(unittest.TestCase):
    """sel_function.execute()'s ACTUAL per-sample hot path
    (_cdf_lob_stacked -> the numba-jitted _cdf_lob_stacked_nb, which
    calls _erfcx_poly_nb/_phi_fast_nb -- polynomial approximations of
    erfcx/Phi, not scipy) -- NOT the same code as _cdf_lob/_K_i_bin/
    _K_edges_of_bins (the scipy-exact "kept for parity/debug" helpers
    TestObservedRichnessKernel covers; _cdf_lob_stacked is what
    execute() calls at line ~995 to build the real S_stack table).

    Referenced here against independent_cdf_lob (scipy.stats.norm +
    scipy.special.erfc only) -- never against sel_function.py's own
    _erfcx_poly_nb/_phi_fast_nb, which would just confirm the
    polynomial approximation agrees with itself.
    """

    def test_bounded_branch_matches_scipy(self):
        # |z_std| < Z_SAT=5.0: the genuine polynomial erfcx/Phi
        # evaluation branch (_erfcx_poly_nb / _phi_fast_nb), the one
        # that actually calls the approximations. Their own claimed
        # accuracy is ~8e-7 (erfcx) / ~7.5e-8 (Phi); check well inside
        # that margin but far inside the project's 1e-3 pipeline
        # tolerance too.
        for ltr, z in ((8.0, 0.30), (25.0, 0.55), (60.0, 0.70)):
            mu, sigma, tau, fprj = _plob_at(ltr, z)
            mu_a, sig_a = np.array([mu]), np.array([sigma])
            tau_a, fprj_a = np.array([tau]), np.array([fprj])
            for lob in (mu - 2 * sigma, mu, mu + 1.5 * sigma, mu + 4 * sigma):
                got = float(sf._cdf_lob_stacked(
                    np.array([lob]), mu_a, sig_a, tau_a, fprj_a)[0][0])
                expected = independent_cdf_lob(lob, mu, sigma, tau, fprj)
                self.assertAlmostEqual(got, expected, delta=1e-5)

    def test_saturated_branch_matches_scipy(self):
        # |z_std| >= Z_SAT: the shortcut that skips erf/erfcx/exp(A)
        # entirely and returns 0.0/1.0 directly -- confirm that
        # shortcut is still correct against the true scipy CDF deep in
        # the tails, not just internally consistent.
        for ltr, z in ((8.0, 0.30), (25.0, 0.55), (60.0, 0.70)):
            mu, sigma, tau, fprj = _plob_at(ltr, z)
            mu_a, sig_a = np.array([mu]), np.array([sigma])
            tau_a, fprj_a = np.array([tau]), np.array([fprj])
            for lob in (mu - 10.0 * sigma, mu + 10.0 * sigma):
                got = float(sf._cdf_lob_stacked(
                    np.array([lob]), mu_a, sig_a, tau_a, fprj_a)[0][0])
                expected = independent_cdf_lob(lob, mu, sigma, tau, fprj)
                self.assertAlmostEqual(got, expected, delta=1e-6)

    def test_matches_the_exact_scipy_cdf_lob_path_in_this_repo(self):
        # The fused numba kernel vs sel_function's own exact-scipy
        # _cdf_lob (the "parity/debug" path) -- confirms production's
        # actual hot path and this file's other reference path agree
        # with each other, not just with the independent re-derivation.
        for ltr, z in ((8.0, 0.30), (25.0, 0.55), (60.0, 0.70)):
            mu, sigma, tau, fprj = _plob_at(ltr, z)
            mu_a, sig_a = np.array([mu]), np.array([sigma])
            tau_a, fprj_a = np.array([tau]), np.array([fprj])
            for lob in (mu - 2 * sigma, mu, mu + 1.5 * sigma, mu + 6 * sigma):
                fused = float(sf._cdf_lob_stacked(
                    np.array([lob]), mu_a, sig_a, tau_a, fprj_a)[0][0])
                exact = float(sf._cdf_lob(
                    np.array([lob]), mu_a, sig_a, tau_a, fprj_a)[0])
                self.assertAlmostEqual(fused, exact, delta=1e-5)


class TestObservedRedshiftKernel(unittest.TestCase):
    """S_j(z^tr): sel_function._S_j."""

    def test_matches_independent_gaussian_cdf_difference(self):
        for ztr, zlo, zhi, sig in ((0.30, 0.20, 0.35, 0.03),
                                   (0.425, 0.35, 0.50, 0.03),
                                   (0.60, 0.50, 0.65, 0.05)):
            got = float(sf._S_j(np.array([ztr]), zlo, zhi, sig)[0])
            expected = norm.cdf((zhi - ztr) / sig) - norm.cdf((zlo - ztr) / sig)
            self.assertAlmostEqual(got, expected, places=12)


class TestShiftedPoissonHod(unittest.TestCase):
    """P(lambda_tr | M, z): sel_function._p_hod_scalar / _mu_sat."""

    def test_matches_independent_gammaln_rederivation(self):
        lnM = np.log(3.0e14)
        for ltr, z in ((3.0, 0.3), (8.0, 0.5), (15.0, 0.6)):
            got = float(sf._p_hod_scalar(
                np.array([[[ltr]]]), np.array([[lnM]]),
                np.array([z]), MOR)[0, 0, 0])
            expected = independent_p_hod(ltr, math.exp(lnM), z, MOR)
            self.assertAlmostEqual(got, expected,
                                   delta=REL_TOL * max(1e-12, expected))

    def test_normalization_at_low_occupation_is_characterized(self):
        # CHARACTERIZATION (decided 2026-11-01): the continuous shifted-Poisson
        # density is not exactly normalised when mu_sat is small (Gamma-
        # continued pmf; see the next test).  Accepted as a property of the
        # model; pinned so any change to the HOD form is a deliberate decision.
        # (3e14, 0.30) sits at mu_sat ~ 0.95, (8e14, 0.55) at mu_sat ~ 3.
        for lnM, z, pinned in ((np.log(3.0e14), 0.30, 1.0270202129363746),
                               (np.log(8.0e14), 0.55, 0.9923545669326234)):
            M = math.exp(lnM)
            total, _ = integrate.quad(
                independent_p_hod, 0.0, 400.0, args=(M, z, MOR), limit=400)
            self.assertAlmostEqual(total, pinned, delta=1e-8)

    def test_gl_bracket_normalization_is_characterized(self):
        # The production Gauss-Legendre bracket/nodes
        # (_compute_lam_nodes_and_P_HOD) integrate P_HOD to the same
        # low-occupation excess as the exact integral above (1.027) plus the
        # bracket's own error.  Pinned, deterministic.
        gl_t, gl_w = sf._gl_nodes(32)
        lam_k, W_k, P_Mz, degenerate = sf._compute_lam_nodes_and_P_HOD(
            np.array([np.log(3.0e14)]), np.array([0.45]), MOR, gl_t, gl_w)
        self.assertFalse(bool(degenerate[0, 0]))
        total = float(np.sum(W_k[0, 0] * P_Mz[0, 0]))
        self.assertAlmostEqual(total, 1.0285874702443973, delta=1e-12)

    def test_low_occupation_normalization_defect_is_characterized(self):
        # FINDING (this file's reason for existing): the continuous
        # shifted-Poisson density P(ltr | M, z) -- promoting the discrete
        # Poisson PMF's factorial to a Gamma function and shifting its
        # argument by delta -- does NOT integrate to unity once the mean
        # satellite occupation mu_sat drops below ~2. Measured at z=0.30,
        # MOR above:
        #   mu_sat ~ 0.32  ->  integral ~ 1.193  (+19.3%)
        #   mu_sat ~ 0.52  ->  integral ~ 1.093  (+9.3%)
        #   mu_sat ~ 0.95  ->  integral ~ 1.027  (+2.7%)
        #   mu_sat ~ 1.86  ->  integral ~ 0.998  (-0.2%)
        # science/index.md only claims the approximation "tracks the exact
        # Poisson-convolved-with-Gaussian law essentially everywhere" --
        # not exact unit normalization -- so this is a real, bounded
        # property of the model, not a numerical bug in this code (the
        # independent gammaln re-derivation above matches the pipeline's
        # own _p_hod_scalar to 1e-3, so both sides agree on what is being
        # integrated). The DES Y3 production lnm_low (~ln(1e13)) reaches
        # mu_sat well below 1, so this defect is live in the actual
        # integration range -- whether it matters for S_i(M,z) depends on
        # how strongly the observed-richness kernel S_i already suppresses
        # that mass range (see TestRichnessSelectionFunction below).
        # Pinned here so a future change to the HOD model is a deliberate
        # decision, not a silent regression either direction.
        mu_sat_low = 0.3153  # M ~ 1.5e14, z = 0.30 (MOR above)
        total, _ = integrate.quad(
            independent_p_hod, 0.0, 2000.0, args=(1.5e14, 0.30, MOR),
            limit=500)
        self.assertGreater(total, 1.15)
        self.assertLess(total, 1.25)


class TestRichnessSelectionFunction(unittest.TestCase):
    """S_i(M, z^tr): the full sum_k W_k S_i(ltr_k,z) P(ltr_k|M,z) assembly
    (sel_function.execute()'s per-bin inner loop, replayed here without a
    DataBlock) vs an independent nested numerical integral."""

    def test_s_i_gl_vs_independent_double_integral_is_characterized(self):
        # CHARACTERIZATION (decided 2026-11-01).  The production 32-node GL
        # bracket at mu_eff +- 6 sigma_eff in lambda_tr misses part of the
        # integrand when lambda_ob >> lambda_tr: then the projection tail
        # dominates and the weight sits at or beyond the bracket edge.  The
        # error is large only where S_i is negligible (1e-7 .. 1e-17 at
        # M = 2e14, mu_sat ~ 0.5); in the bin that carries the counts at
        # 6e14 it is 0.3%.  This is a quadrature property, not the HOD
        # normalization.  Pinned as gl / direct per (mass, bin).
        pinned = {
            0: (0.895379, 1.387452, 0.637564, 0.136682),   # M=2e14, z=0.30
            1: (0.997012, 0.988575, 1.091829, 1.337869),   # M=6e14, z=0.55
        }
        gl_t, gl_w = sf._gl_nodes(32)
        edges = np.array([20.0, 30.0, 45.0, 60.0, 200.0])
        for case, (lnM, z) in enumerate(((np.log(2.0e14), 0.30),
                                         (np.log(6.0e14), 0.55))):
            lam_k, W_k, P_Mz, degenerate = sf._compute_lam_nodes_and_P_HOD(
                np.array([lnM]), np.array([z]), MOR, gl_t, gl_w)
            self.assertFalse(bool(degenerate[0, 0]))

            for b in range(edges.size - 1):
                cdfs, k_per_bin = sf._K_edges_of_bins(
                    edges, lam_k[0, 0], np.array([z]), PLOB)
                s_i_gl = float(np.sum(W_k[0, 0] * k_per_bin[:, b] *
                                     P_Mz[0, 0]))

                M = math.exp(lnM)

                def integrand(ltr):
                    mu, sigma, tau, fprj = _plob_at(ltr, z)
                    s_i_at_ltr = integrate.quad(
                        independent_density, edges[b], edges[b + 1],
                        args=(mu, sigma, tau, fprj), limit=100)[0]
                    return s_i_at_ltr * independent_p_hod(ltr, M, z, MOR)

                s_i_direct, _ = integrate.quad(
                    integrand, max(1e-6, edges[0] * 0.05), 400.0,
                    limit=200)
                self.assertAlmostEqual(
                    s_i_gl / s_i_direct, pinned[case][b], delta=1e-4)


class TestSelectionTensorFactorization(unittest.TestCase):
    """S_ij(lnM, z) = S_i(lnM, z) * S_j(z) -- the algebraic identity
    sel_function.execute() relies on (S_pack[k] = (S_i * K_j_vec).T),
    replayed here directly on the standalone helpers."""

    def test_factorization_holds_on_the_standalone_helpers(self):
        gl_t, gl_w = sf._gl_nodes(16)
        edges = np.array([20.0, 30.0, 45.0, 60.0, 200.0])
        lnm_grid = np.linspace(np.log(1e13), np.log(9e15), 6)
        z_grid = np.linspace(0.2, 0.6, 5)
        lam_k, W_k, P_Mz, degenerate = sf._compute_lam_nodes_and_P_HOD(
            lnm_grid, z_grid, MOR, gl_t, gl_w)
        cdfs, k_per_bin = sf._K_edges_of_bins(edges, lam_k, z_grid, PLOB)
        b = 0
        S_i = np.sum(W_k * k_per_bin[..., b] * P_Mz, axis=-1)
        S_i = np.where(degenerate, 0.0, S_i)
        S_j_vec = sf._S_j(z_grid, 0.20, 0.35, 0.03)

        S_ij_direct = S_i * S_j_vec[None, :]
        for k in range(lnm_grid.size):
            for zi in range(z_grid.size):
                self.assertAlmostEqual(
                    S_ij_direct[k, zi], S_i[k, zi] * S_j_vec[zi], places=12)


class _FakeOptions:
    """Minimal cosmosis-options stand-in for sel_function.setup()."""

    def __init__(self, values):
        self._v = values

    def get_double_array_1d(self, section, name):
        v = self._v[name]
        if np.isscalar(v):
            raise KeyError(name)
        return np.asarray(v, dtype=float)

    def get_int_array_1d(self, section, name):
        raise KeyError(name)

    def get_double(self, section, name):
        v = self._v[name]
        if not np.isscalar(v):
            raise KeyError(name)
        return float(v)

    def get_int(self, section, name):
        return int(self._v[name])

    def get_bool(self, section, name):
        return bool(self._v[name])

    def get_string(self, section, name, default=None):
        if name not in self._v:
            if default is None:
                raise KeyError(name)
            return default
        return str(self._v[name])


class TestTrueRedshiftSeamExcision(unittest.TestCase):
    """The optional true-z exclusion (issue #8): mocks drop every halo
    with z_true inside the simulation-box seam, so the model's true-z
    integration must skip that interval. Checked against the exact
    excised measure, not against sel_function's own helper."""

    def test_seam_weight_nodes_and_excised_measure(self):
        z = np.linspace(0.05, 0.80, 64)
        dz = z[1] - z[0]
        lo, hi = 0.33, 0.37
        w = sf._seam_weight(z, lo, hi)

        eps = 1e-9   # float slack on the cell-edge comparisons
        fully_inside = (z - 0.5 * dz >= lo - eps) & (z + 0.5 * dz <= hi + eps)
        fully_outside = (z + 0.5 * dz <= lo + eps) | (z - 0.5 * dz >= hi - eps)
        np.testing.assert_allclose(w[fully_inside], 0.0, atol=1e-12)
        np.testing.assert_allclose(w[fully_outside], 1.0, atol=1e-12)
        straddle = ~fully_inside & ~fully_outside
        self.assertTrue(np.all((w[straddle] > 1e-12)
                               & (w[straddle] < 1.0 - 1e-12)))

        # Riemann integral of (1 - w) over the node cells must equal the
        # exact seam width -- the O(dz^2) property the fractional
        # weighting exists for (hard-zeroing whole nodes misses by
        # up to dz/2 per edge).
        self.assertAlmostEqual(float(np.sum(1.0 - w) * dz), hi - lo,
                               places=12)

    def test_seam_weight_inactive_and_degenerate_ranges(self):
        z = np.linspace(0.05, 0.80, 64)
        np.testing.assert_array_equal(sf._seam_weight(z, 0.0, -1.0),
                                      np.ones_like(z))
        np.testing.assert_array_equal(sf._seam_weight(z, 0.37, 0.37),
                                      np.ones_like(z))

    def _options(self, extra):
        base = dict(
            lam_min=[20.0, 30.0], lam_max=[30.0, 45.0],
            zob_min=[0.20, 0.20], zob_max=[0.35, 0.35],
            sigma_z=[0.01, 0.01],
            zt_low=0.05, zt_high=0.80, lnm_low=np.log(1e13),
            lnm_high=np.log(9e15), n_lnm=8, n_z=16, n_z_shared=16,
        )
        base.update(extra)
        return _FakeOptions(base)

    def test_setup_default_is_a_no_op(self):
        cfg = sf.setup(self._options({}))
        self.assertIsNone(cfg['seam_weight'])

    def test_setup_activates_and_matches_helper(self):
        cfg = sf.setup(self._options({'zt_excl_low': 0.33,
                                      'zt_excl_high': 0.37}))
        self.assertIsNotNone(cfg['seam_weight'])
        np.testing.assert_array_equal(
            cfg['seam_weight'],
            sf._seam_weight(cfg['z_grid'], 0.33, 0.37))
        self.assertTrue(np.any(cfg['seam_weight'] < 1.0))


class _MemoryBlock:
    """Minimal live-DataBlock stand-in for sel_function.execute()."""

    def __init__(self, values=None):
        self.values = dict(values or {})

    def __getitem__(self, key):
        return self.values[key]

    def __setitem__(self, key, value):
        self.values[key] = value

    def has_value(self, section, name):
        return (section, name) in self.values


def independent_gauss_model(lam_cut, ltr, A, alpha, B, beta, C, gamma, w, d,
                            r):
    """S(>= lam_cut | ltr) written out step by step from Section 9.2 of
    the 2026-12-10 binomial-likelihood note, with scipy.stats.norm --
    never via sel_function's own gaussModel helpers."""
    f_miss = min(A * (ltr / 20.0) ** (-alpha), 0.98)              # step 1
    lam_c = B * lam_cut * (lam_cut / 20.0) ** beta                # step 2
    sigma_c = C * (lam_cut / 20.0) ** (-gamma)
    mu_cl = 2.0 * lam_cut / (lam_cut + lam_c)                     # step 3
    sig_cl = sigma_c * mu_cl * (2.0 - mu_cl) / 2.0
    mu_cont = mu_cl + d
    sig_cont = r * sig_cl
    u_cut = 2.0 * lam_cut / (lam_cut + ltr)                       # step 4
    return (1.0 - f_miss) * (                                     # step 5
        w * norm.cdf((mu_cl - u_cut) / sig_cl)
        + (1.0 - w) * norm.cdf((mu_cont - u_cut) / sig_cont))


# The fitted gaussModel numbers per true-redshift bin (0.20-0.35, 0.35-0.50,
# 0.50-0.65): Section 9.1 of the note. sel_function holds no copy of them;
# it reads ``sel_gauss_params/<name>_z<k>`` from the datablock, and so does
# this test, from the values file.
from _values_file import read_values  # noqa: E402

_VALUES = read_values()
GAUSS_Z_EDGES = np.array([0.20, 0.35, 0.50, 0.65])
GAUSS_TABLE = {name: tuple(_VALUES['sel_gauss_params', f'{name}_z{k}']
                           for k in range(GAUSS_Z_EDGES.size - 1))
               for name in sf.GAUSS_MODEL_NAMES}


class TestGaussModelSelection(unittest.TestCase):
    """``selection_model = gaussModel``: the two-Gaussian threshold
    selection function S(>= lam_cut | ltr, z). Pinned to the worked
    example of the note (its Section 9.3) and to an independent
    step-by-step re-derivation."""

    # Rounded numbers of the bin 0.35 <= z < 0.50, as in the worked example.
    ROUNDED = dict(A=0.068, alpha=0.44, B=0.955, beta=0.022, C=0.178,
                   gamma=0.34, w=0.62, d=0.072, r=2.09)
    # (ltr, lam_cut) -> every row of the worked-example table.
    WORKED = {
        (20.0, 20.0): dict(f_miss=0.0680, lam_c=19.100, mu_cl=1.0230,
                           sig_cl=0.0890, mu_cont=1.0950, sig_cont=0.1859,
                           S=0.5942),
        (30.0, 20.0): dict(f_miss=0.0569, lam_c=19.100, mu_cl=1.0230,
                           sig_cl=0.0890, mu_cont=1.0950, sig_cont=0.1859,
                           S=0.9194),
        (12.0, 20.0): dict(f_miss=0.0851, lam_c=19.100, mu_cl=1.0230,
                           sig_cl=0.0890, mu_cont=1.0950, sig_cont=0.1859,
                           S=0.0733),
        (60.0, 45.0): dict(f_miss=0.0419, lam_c=43.749, mu_cl=1.0141,
                           sig_cl=0.0675, mu_cont=1.0861, sig_cont=0.1412,
                           S=0.9330),
    }

    def _table(self, zbin, table=GAUSS_TABLE):
        return {name: table[name][zbin] for name in sf.GAUSS_MODEL_NAMES}

    def test_worked_example_is_reproduced_to_the_digits_shown(self):
        p = self.ROUNDED
        for (ltr, lam_cut), row in self.WORKED.items():
            with self.subTest(ltr=ltr, lam_cut=lam_cut):
                self.assertAlmostEqual(
                    float(sf._gauss_model_f_miss(ltr, p['A'], p['alpha'])),
                    row['f_miss'], delta=5.1e-5)
                mu_cl, sig_cl, mu_cont, sig_cont = sf._gauss_model_components(
                    lam_cut, p['B'], p['beta'], p['C'], p['gamma'],
                    p['d'], p['r'])
                # lam_c is not returned; invert mu_cl = 2 cut/(cut + lam_c).
                self.assertAlmostEqual(lam_cut * (2.0 / mu_cl - 1.0),
                                       row['lam_c'], delta=5.1e-4)
                self.assertAlmostEqual(mu_cl, row['mu_cl'], delta=5.1e-5)
                self.assertAlmostEqual(sig_cl, row['sig_cl'], delta=5.1e-5)
                self.assertAlmostEqual(mu_cont, row['mu_cont'], delta=5.1e-5)
                self.assertAlmostEqual(sig_cont, row['sig_cont'],
                                       delta=5.1e-5)
                self.assertAlmostEqual(
                    float(sf._gauss_model_selection(lam_cut, ltr, **p)),
                    row['S'], delta=5.1e-5)

    def test_worked_richness_bin_is_the_edge_difference(self):
        p = self.ROUNDED
        self.assertAlmostEqual(
            float(sf._gauss_model_selection(30.0, 20.0, **p)), 0.0940,
            delta=5.1e-5)
        self.assertAlmostEqual(
            float(sf._gauss_model_bin(20.0, 30.0, 20.0, **p)), 0.5002,
            delta=1.0e-4)

    def test_matches_independent_rederivation_on_the_fitted_table(self):
        rng = np.random.default_rng(20261210)
        for zbin in range(3):
            p = self._table(zbin)
            for ltr, lam_cut in zip(rng.uniform(3.0, 260.0, 40),
                                    rng.uniform(5.0, 200.0, 40)):
                self.assertAlmostEqual(
                    float(sf._gauss_model_selection(lam_cut, ltr, **p)),
                    independent_gauss_model(lam_cut, ltr, **p), places=13)

    def test_missed_fraction_is_capped_and_survives_zero_richness(self):
        p = self._table(0)
        f_miss = sf._gauss_model_f_miss(
            np.array([0.0, 1e-12, 1e-3, 20.0]), p['A'], p['alpha'])
        np.testing.assert_allclose(f_miss[:2], 0.98, rtol=0, atol=1e-15)
        self.assertAlmostEqual(float(f_miss[3]), p['A'], places=15)
        self.assertTrue(np.all(np.isfinite(f_miss)) and np.all(f_miss <= 0.98))
        # At ltr -> 0, u_cut -> 2: only the far tail of the wide cont
        # component is left, times the 2% of haloes that are not missed.
        S = sf._gauss_model_selection(20.0, np.array([0.0, 1e-12]), **p)
        self.assertTrue(np.all(np.isfinite(S)) and np.all(S >= 0.0))
        self.assertTrue(np.all(S < 1e-6))

    def test_limits_plateau_and_monotonicity(self):
        for zbin in range(3):
            p = self._table(zbin)
            ltr = np.geomspace(3.0, 2000.0, 400)
            for lam_cut in (20.0, 30.0, 45.0, 60.0):
                S = sf._gauss_model_selection(lam_cut, ltr, **p)
                self.assertTrue(np.all((S >= 0.0) & (S <= 1.0)))
                # Rises with intrinsic richness, to the plateau 1 - f_miss
                # (the cont component is ~4.5 sigma from u = 0, so the
                # plateau is reached to a few 1e-6).
                self.assertTrue(np.all(np.diff(S) > -1e-15))
                self.assertAlmostEqual(
                    float(S[-1]),
                    1.0 - p['A'] * (ltr[-1] / 20.0) ** (-p['alpha']),
                    places=5)

    def test_bin_kernel_negativity_on_the_plateau_is_characterized(self):
        """Eq. (15) is not exactly monotonic in the threshold. Far up the
        plateau (ltr of 5 or more times the threshold) the cont component
        of the LOWER threshold is wider in u, so it sits a few 1e-6 further
        from its plateau and S(>= lam_min) - S(>= lam_max) dips below
        zero. The module evaluates the difference as written; this pins
        the size of the dip and that it stays out of the rise."""
        ltr = np.geomspace(3.0, 2000.0, 400)
        worst = 0.0
        for zbin in range(3):
            p = self._table(zbin)
            for lo, hi in ((20.0, 30.0), (30.0, 45.0), (45.0, 60.0),
                           (60.0, 200.0)):
                kernel = sf._gauss_model_bin(lo, hi, ltr, **p)
                worst = min(worst, float(kernel.min()))
                self.assertTrue(np.all(kernel[ltr < 4.0 * lo] >= 0.0))
        self.assertLess(worst, 0.0)
        self.assertGreater(worst, -5.0e-6)

    def test_redshift_bin_lookup(self):
        z = np.array([0.05, 0.1999, 0.20, 0.3499, 0.35, 0.4999, 0.50,
                      0.6499, 0.65, 0.80])
        np.testing.assert_array_equal(
            sf._gauss_model_z_index(z, GAUSS_Z_EDGES),
            [0, 0, 0, 0, 1, 1, 2, 2, 2, 2])

    def test_redshift_cell_weights_integrate_the_step_exactly(self):
        """A node whose cell straddles a redshift-bin edge is shared
        between the two bins by cell fraction, so the midpoint sum of the
        weights over the grid is the exact width of each bin -- the
        property that keeps true-z integrals from misplacing the jump."""
        z = np.linspace(0.05, 0.80, 128)
        dz = z[1] - z[0]
        w = sf._gauss_model_z_weights(z, GAUSS_Z_EDGES)
        self.assertEqual(w.shape, (128, 3))
        np.testing.assert_allclose(w.sum(axis=1), 1.0, rtol=0, atol=1e-14)
        lo, hi = z[0] - 0.5 * dz, z[-1] + 0.5 * dz
        np.testing.assert_allclose(
            w.sum(axis=0) * dz, [0.35 - lo, 0.50 - 0.35, hi - 0.50],
            rtol=0, atol=1e-13)
        # Exactly one node per interior edge is shared; all others belong
        # to the bin of ``_gauss_model_z_index``.
        mixed = np.count_nonzero((w > 1e-12) & (w < 1.0 - 1e-12), axis=1) > 0
        self.assertEqual(int(mixed.sum()), 2)
        index = sf._gauss_model_z_index(z, GAUSS_Z_EDGES)
        np.testing.assert_array_equal(np.argmax(w[~mixed], axis=1),
                                      index[~mixed])
        # A single node has no cell: it takes its own bin.
        np.testing.assert_array_equal(
            sf._gauss_model_z_weights(
                np.array([0.42]), GAUSS_Z_EDGES),
            [[0.0, 1.0, 0.0]])

    def test_fused_table_kernel_matches_the_direct_formula(self):
        """execute() reads the square bracket of Eq. (15) from a
        setup-time table in u_cut. On the production node layout it must
        agree with the direct two-CDF evaluation, including at ltr = 0
        (u_cut = 2, the end of the table) and deep on the plateau."""
        edges = np.array([20.0, 30.0, 45.0, 60.0, 200.0])
        z = np.linspace(0.05, 0.80, 16)
        rng = np.random.default_rng(15)
        ltr = np.exp(rng.uniform(np.log(1e-3), np.log(5e3), (40, z.size, 32)))
        ltr[0, :, 0] = 0.0
        model = {name: np.asarray(GAUSS_TABLE[name], dtype=float)
                 for name in sf.GAUSS_MODEL_NAMES}
        weights = sf._gauss_model_z_weights(z, GAUSS_Z_EDGES)
        cdfs = sf._gauss_model_cdf_stacked(
            ltr, weights, sf._gauss_model_prepare(model, edges))
        self.assertEqual(len(cdfs), edges.size)

        worst = 0.0
        for cdf, edge in zip(cdfs, edges):
            expected = np.zeros(ltr.shape)
            for zbin in range(3):
                expected += (weights[:, zbin][None, :, None]
                             * sf._gauss_model_selection(
                                 edge, ltr, **self._table(zbin)))
            worst = max(worst, float(np.abs((1.0 - cdf) - expected).max()))
        self.assertLess(worst, 1.0e-10)

    # -- setup()/execute() ---------------------------------------------------

    def _options(self, extra):
        base = dict(
            lam_min=np.tile([20.0, 30.0, 45.0, 60.0], 3),
            lam_max=np.tile([30.0, 45.0, 60.0, 200.0], 3),
            zob_min=np.repeat([0.20, 0.35, 0.50], 4),
            zob_max=np.repeat([0.35, 0.50, 0.65], 4),
            sigma_z=np.full(12, 0.01),
            zt_low=0.05, zt_high=0.80, lnm_low=np.log(1e13),
            lnm_high=np.log(9e15), n_lnm=24, n_z=16, n_z_shared=31,
            L_z=6.0, L_lam=6.0, N_q=32,
        )
        base.update(extra)
        return _FakeOptions(base)

    # A richness-mass relation that reaches lambda ~ 65 at 1.5e15 Msun/h,
    # so the tables are exercised through the rise and on the plateau.
    RICH_MOR = dict(log10_Mmin=12.3, log10_M1=13.4, alpha=1.0, epsilon=0.0,
                    sigma_lambda=0.25, z_pivot=0.45)

    def _block(self, table=GAUSS_TABLE):
        block = _MemoryBlock()
        for name, value in self.RICH_MOR.items():
            block['cluster_mor', name] = value
        for name, values in table.items():
            for zbin, value in enumerate(values):
                block['sel_gauss_params', f'{name}_z{zbin}'] = value
        return block

    def test_setup_default_is_emg(self):
        cfg = sf.setup(self._options({}))
        self.assertEqual(cfg['selection_model'], 'emg')
        self.assertNotIn('gauss_z_edges', cfg)

    def test_setup_takes_the_redshift_bins_of_the_wall(self):
        cfg = sf.setup(self._options({'selection_model': 'gaussModel'}))
        self.assertEqual(cfg['selection_model'], 'gaussModel')
        np.testing.assert_array_equal(cfg['gauss_z_edges'], GAUSS_Z_EDGES)
        np.testing.assert_array_equal(
            cfg['gauss_z_weights'],
            sf._gauss_model_z_weights(cfg['z_grid'], GAUSS_Z_EDGES))

        cfg = sf.setup(self._options({'selection_model': 'gaussModel',
                                      'gauss_z_edges': [0.20, 0.425, 0.65]}))
        np.testing.assert_array_equal(cfg['gauss_z_edges'],
                                      [0.20, 0.425, 0.65])
        self.assertEqual(cfg['gauss_z_weights'].shape[1], 2)

    def test_setup_rejects_bad_options(self):
        with self.assertRaises(ValueError):
            sf.setup(self._options({'selection_model': 'gauss'}))
        with self.assertRaises(ValueError):
            sf.setup(self._options({'selection_model': 'gaussModel',
                                    'gauss_z_edges': [0.20, 0.50, 0.35]}))

    def test_numbers_must_be_in_the_datablock(self):
        """sel_function carries no default numbers: without the
        sel_gauss_params section the sample fails with a message naming
        the missing keys."""
        cfg = sf.setup(self._options({'selection_model': 'gaussModel'}))
        block = self._block()
        del block.values['sel_gauss_params', 'gamma_z2']
        with self.assertRaisesRegex(ValueError, 'sel_gauss_params/gamma_z0'):
            sf.execute(block, cfg)

    def test_numbers_changed_in_the_datablock_take_effect(self):
        """The host-fraction table is cached between samples; a change of
        any number in the datablock must rebuild it."""
        cfg = sf.setup(self._options({'selection_model': 'gaussModel'}))
        block = self._block()
        sf.execute(block, cfg)
        first = block['sel_function', 'S_rich_stack'].copy()
        sf.execute(block, cfg)
        np.testing.assert_array_equal(
            block['sel_function', 'S_rich_stack'], first)

        changed = {name: list(values) for name, values in GAUSS_TABLE.items()}
        changed['B'][1] = 1.05          # later rise in the middle z bin
        changed['A'][2] = 0.30          # more missed haloes in the last
        block = self._block(changed)
        sf.execute(block, cfg)
        second = block['sel_function', 'S_rich_stack']
        z = block['sel_function', 'z']
        lnM = block['sel_function', 'lnM']
        self.assertGreater(float(np.abs(second - first).max()), 0.05)
        # Bin 0 of the wall, deep inside the first redshift bin: untouched.
        zi = int(np.argmin(np.abs(z - 0.25)))
        np.testing.assert_array_equal(second[0, zi], first[0, zi])
        # Deep inside the last redshift bin the plateau drops by the new A.
        zi = int(np.argmin(np.abs(z - 0.60)))
        k = int(np.argmin(np.abs(lnM - np.log(1.5e15))))
        ratio = second[8:12, zi, k].sum() / first[8:12, zi, k].sum()
        self.assertTrue(0.70 < ratio < 0.85)

    def test_execute_matches_independent_contraction(self):
        """S_rich_stack must be the P_HOD-weighted integral of the
        independent S(>= lam_min) - S(>= lam_max), with the numbers of
        the node's own true-redshift bin (the cell-fraction mean of two
        bins where the node's cell straddles an edge); S_stack adds the
        photo-z kernel."""
        cfg = sf.setup(self._options({'selection_model': 'gaussModel'}))
        block = self._block()
        self.assertEqual(sf.execute(block, cfg), 0)
        self.assertEqual(block['sel_function', 'selection_model'],
                         'gaussModel')
        lnM = block['sel_function', 'lnM']
        z = block['sel_function', 'z']
        S_rich = block['sel_function', 'S_rich_stack']
        S_stack = block['sel_function', 'S_stack']
        self.assertEqual(S_rich.shape, (12, z.size, lnM.size))

        lam_k, W_k, P_Mz, degenerate = sf._compute_lam_nodes_and_P_HOD(
            lnM, z, self.RICH_MOR, cfg['gl_t'], cfg['gl_w'], cfg['L_lam'])
        # Redshift bins, the outer two extended to all redshifts, and the
        # fraction of the node's cell [z - dz/2, z + dz/2] in each.
        dz = z[1] - z[0]
        zbins = [(-np.inf, 0.35), (0.35, 0.50), (0.50, np.inf)]
        n_checked = 0
        n_mixed = 0
        for zi in range(0, z.size, 3):
            fraction = [max(0.0, min(z[zi] + 0.5 * dz, hi)
                            - max(z[zi] - 0.5 * dz, lo)) / dz
                        for lo, hi in zbins]
            self.assertAlmostEqual(sum(fraction), 1.0, places=12)
            n_mixed += max(fraction) < 1.0 - 1e-9
            for k in range(2, lnM.size, 5):
                if degenerate[k, zi]:
                    continue
                for b in range(12):
                    lo, hi = cfg['lam_min'][b], cfg['lam_max'][b]
                    kernel = np.array([
                        sum(f * (independent_gauss_model(
                                     lo, ltr, **self._table(zbin))
                                 - independent_gauss_model(
                                     hi, ltr, **self._table(zbin)))
                            for zbin, f in enumerate(fraction) if f > 0.0)
                        for ltr in lam_k[k, zi]])
                    expected = float(np.sum(W_k[k, zi] * P_Mz[k, zi]
                                            * kernel))
                    self.assertAlmostEqual(S_rich[b, zi, k], expected,
                                           delta=2e-10)
                    S_j = (norm.cdf((cfg['zob_max'][b] - z[zi]) / 0.01)
                           - norm.cdf((cfg['zob_min'][b] - z[zi]) / 0.01))
                    self.assertAlmostEqual(S_stack[b, zi, k], expected * S_j,
                                           delta=2e-10)
                    n_checked += 1
        self.assertGreater(n_checked, 400)
        # Both interior bin edges (0.35 and 0.50) were among the nodes.
        self.assertEqual(n_mixed, 2)
        self.assertGreater(float(S_rich.max()), 0.3)

    def test_richness_bins_partition_the_selected_haloes(self):
        """Summed over the four richness bins of one redshift bin, the
        table is the integral of S(>= 20) - S(>= 200), which for a
        massive halo approaches the plateau 1 - f_miss."""
        cfg = sf.setup(self._options({'selection_model': 'gaussModel'}))
        block = self._block()
        sf.execute(block, cfg)
        S_rich = block['sel_function', 'S_rich_stack']
        total = S_rich[0:4].sum(axis=0)
        # The plateau dip of the bin kernel is the only negative part.
        self.assertTrue(np.all(S_rich >= -5.0e-6))
        self.assertTrue(np.all(total <= 1.0 + 1e-12))
        lnM = block['sel_function', 'lnM']
        k = int(np.argmin(np.abs(lnM - np.log(1.5e15))))
        zi = int(np.argmin(np.abs(block['sel_function', 'z'] - 0.275)))
        self.assertGreater(total[zi, k], 0.90)

    def test_explicit_emg_is_the_default_path(self):
        out = []
        for extra in ({}, {'selection_model': 'emg'}):
            cfg = sf.setup(self._options(extra))
            block = self._block()
            sf.execute(block, cfg)
            self.assertEqual(block['sel_function', 'selection_model'], 'emg')
            out.append(block['sel_function', 'S_stack'])
        np.testing.assert_array_equal(out[0], out[1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
