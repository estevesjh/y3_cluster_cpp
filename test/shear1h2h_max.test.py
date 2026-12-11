#!/usr/bin/env python3
"""Unit tests for ``src/pipelines/des_y3/shear_1h2h/python/0d/shear1h2h_max.py``,
the Python twin of the C++ ``Shear1h2hMax`` (shear1h2h_max_t.hh).

1. Option contract of the ``Shear1h2hMax`` class (self-contained).
2. Real-pipeline parity (skipped unless the macOS/NERSC cosmosis env and the
   built ``Shear1h2hMax.so`` are available): ``des_y3_python0d_fast_apriori.ini``
   vs ``des_y3_cpp0d_fast_apriori.ini`` at the fiducial point, for
   profile_method = piecewise_approx and gauss_legendre:
     - Python == C++ (piecewise to 1e-12; GL to 1e-6, scipy vs GSL bicubic);
     - GL default nodes (64/32) vs doubled (128/64) within 1e-4;
     - piecewise_approx vs gauss_legendre within 0.5% (the approximation).
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PIPELINES = REPO / "src" / "pipelines"
MODULE_DIR = PIPELINES / "des_y3" / "shear_1h2h" / "python" / "0d"
sys.path.insert(0, str(PIPELINES))
sys.path.insert(0, str(MODULE_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import shear1h2h_max as mod                              # noqa: E402
from _dump_datablock import make_options                # noqa: E402

ENVELOPE = dict(zt_low=0.05, zt_high=0.80, lnm_low=29.9336, lnm_high=36.7300)
R_PERP = np.array([0.20000, 0.28599, 0.40896, 0.58480, 0.83625,
                   1.19581, 1.70998, 2.44521, 3.49658, 5.00000])
BIN_INDEX = np.arange(12)

CPP_SO = (REPO / "release-build" / "src" / "modules" / "des_y3_shear1h_0d_cpp"
          / "Shear1h2hMax.so")
HAS_PIPELINE = (CPP_SO.is_file() and bool(os.environ.get("CAMB_EMULATOR_DIR"))
                and bool(os.environ.get("COSMOSIS_STANDARD_LIBRARY")))
_SKIP_MSG = ("requires the cosmosis env (cosmosis_init_macos.sh) and a built "
             f"{CPP_SO}")
UPSTREAM = ("consistency GrowthFactor cp_camb MfTinker halo_model "
            "average_sigma_crit_inv sel_function")


def _base_options():
    return dict(ENVELOPE, bin_index=BIN_INDEX, r_perp=R_PERP)


def _run_pipeline_block(backend, **overrides):
    """Run the fast_apriori ini (python or cpp module) at the fiducial point."""
    from cosmosis.runtime.config import Inifile
    from cosmosis.runtime.pipeline import LikelihoodPipeline
    if backend == "python":
        ini_name, sec = "des_y3_python0d_fast_apriori.ini", "shear1h2h_max"
    else:
        ini_name, sec = "des_y3_cpp0d_fast_apriori.ini", "Shear1h2hMax"
    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        ini = Inifile(str(REPO / "cosmosis-models" / ini_name))
        ini.set("pipeline", "modules", f"{UPSTREAM} {sec}")
        ini.set("pipeline", "quiet", "T")
        for key, value in overrides.items():
            ini.set(sec, key, str(value))
        pipe = LikelihoodPipeline(ini)
        return pipe.run_parameters(pipe.start_vector())
    finally:
        os.chdir(cwd)


class TestOptionContract(unittest.TestCase):
    def test_defaults(self):
        m = mod.setup(make_options(_base_options()))
        self.assertIsInstance(m, mod.Shear1h2hMax)
        self.assertEqual((m.n_lnm, m.n_z), (96, 64))
        self.assertEqual(m.profile_method, "piecewise_approx")
        self.assertEqual((m.n_los, m.n_aperture), (64, 32))
        self.assertFalse(m.bsel_enabled)
        np.testing.assert_array_equal(m.bin_index, BIN_INDEX)
        np.testing.assert_allclose(m.r_perp, R_PERP)

    def test_overrides(self):
        m = mod.setup(make_options(dict(
            _base_options(), n_lnm=48, n_z=32, profile_method="gauss_legendre",
            n_los=128, n_aperture=64, bsel=True, bsel_model="Costanzi26")))
        self.assertEqual((m.n_lnm, m.n_z), (48, 32))
        self.assertEqual(m.profile_method, "gauss_legendre")
        self.assertEqual((m.n_los, m.n_aperture), (128, 64))
        self.assertTrue(m.bsel_enabled)
        self.assertEqual(m.bsel_model, "Costanzi26")

    def test_unknown_profile_method_raises(self):
        with self.assertRaises(ValueError):
            mod.setup(make_options(dict(_base_options(), profile_method="bad")))

    def test_miscentering_options(self):
        m = mod.setup(make_options(_base_options()))
        self.assertFalse(m.mis_enabled)
        self.assertIsNone(m.mis)
        m = mod.setup(make_options(dict(_base_options(), miscentering=True)))
        self.assertEqual((m.mis.n_offset, m.mis.n_theta, m.mis.n_aperture, m.mis.n_r),
                         (32, 32, 32, 1024))
        self.assertEqual(m.mis.method, "gauss_legendre")
        m = mod.setup(make_options(dict(_base_options(), miscentering=True,
                                        n_r_mis=512, n_mis_theta=48)))
        self.assertEqual((m.mis.n_r, m.mis.n_theta), (512, 48))

    def test_mis_method_cuhre_is_cpp_only(self):
        with self.assertRaises(NotImplementedError):
            mod.setup(make_options(dict(_base_options(), mis_method="cuhre")))
        with self.assertRaises(ValueError):
            mod.setup(make_options(dict(_base_options(), mis_method="bad")))

    def test_missing_bin_index_or_r_perp_fails_loudly(self):
        for missing in ("bin_index", "r_perp"):
            entries = {k: v for k, v in _base_options().items() if k != missing}
            with self.assertRaises(Exception, msg=f"missing {missing}"):
                mod.setup(make_options(entries))

    def test_cleanup_is_a_no_op(self):
        self.assertEqual(mod.cleanup({}), 0)


@unittest.skipUnless(HAS_PIPELINE, _SKIP_MSG)
class TestMiscenteringPythonMatchesCpp(unittest.TestCase):
    """miscentering = T (f_mis = 0.22, tau_mis = 0.17 from the values file):
    systematics.miscentering.Miscentering (Python) vs y3_cluster::Miscentering
    (C++), mis_method = gauss_legendre, both profile methods."""

    @staticmethod
    def _run(backend, **overrides):
        block = _run_pipeline_block(backend, miscentering="T", **overrides)
        return np.array(block["shear1h2h_max", "vals"]).reshape(12, 10)

    @classmethod
    def setUpClass(cls):
        cls.py_pw = cls._run("python", profile_method="piecewise_approx")
        cls.cpp_pw = cls._run("cpp", profile_method="piecewise_approx")
        cls.py_gl = cls._run("python", profile_method="gauss_legendre")
        cls.cpp_gl = cls._run("cpp", profile_method="gauss_legendre")
        cls.cpp_cen = TestPythonMatchesCpp._run("cpp", profile_method="piecewise_approx")

    def test_piecewise_python_equals_cpp(self):
        # measured 5.3e-15.
        np.testing.assert_allclose(self.py_pw, self.cpp_pw, rtol=1e-12, atol=0)

    def test_gauss_legendre_python_equals_cpp(self):
        # measured 1.0e-7 (scipy vs GSL bicubic xi_nl, as without miscentering).
        np.testing.assert_allclose(self.py_gl, self.cpp_gl, rtol=1e-6, atol=0)

    def test_miscentering_suppresses_small_radii_only(self):
        # O = 0.78 O_cen + 0.22 O_mis with O_mis / O_cen ~ 0.14-0.22 at
        # R = 0.2 and ~0.998 at R = 5 (measured).
        ratio = self.cpp_pw / self.cpp_cen
        self.assertTrue(np.all(ratio[:, 0] < 0.85))
        np.testing.assert_allclose(ratio[:, -1], 1.0, rtol=2e-3, atol=0)


@unittest.skipUnless(HAS_PIPELINE, _SKIP_MSG)
class TestPythonMatchesCpp(unittest.TestCase):
    """Same ini envelope, same fiducial point, both backends."""

    @staticmethod
    def _run(backend, **overrides):
        block = _run_pipeline_block(backend, **overrides)
        return np.array(block["shear1h2h_max", "vals"]).reshape(12, 10)

    @classmethod
    def setUpClass(cls):
        cls.py_pw = cls._run("python", profile_method="piecewise_approx")
        cls.cpp_pw = cls._run("cpp", profile_method="piecewise_approx")
        cls.py_gl = cls._run("python", profile_method="gauss_legendre")
        cls.cpp_gl = cls._run("cpp", profile_method="gauss_legendre")
        cls.py_gl2 = cls._run("python", profile_method="gauss_legendre",
                              n_los=128, n_aperture=64)

    def test_piecewise_python_equals_cpp(self):
        np.testing.assert_allclose(self.py_pw, self.cpp_pw, rtol=1e-12, atol=0)

    def test_gauss_legendre_python_equals_cpp(self):
        # measured 1.0e-7: scipy RectBivariateSpline vs GSL bicubic for xi_nl.
        np.testing.assert_allclose(self.py_gl, self.cpp_gl, rtol=1e-6, atol=0)

    def test_gauss_legendre_default_vs_doubled_nodes(self):
        # measured 5.8e-5.
        np.testing.assert_allclose(self.py_gl, self.py_gl2, rtol=1e-4, atol=0)

    def test_piecewise_within_half_percent_of_gauss_legendre(self):
        # measured 4.3e-3 (piecewise low at R = 1.7-5 Mpc/h).
        np.testing.assert_allclose(self.py_pw, self.py_gl2, rtol=5e-3, atol=0)


B_LAMBDA_PY = (REPO / "src" / "pipelines" / "systematics"
               / "selection_richness" / "python" / "b_lambda.py")
UBSEL_SECTIONS = ("sel_gauss_params", "boost_selection_ubsel")


def _run_ubsel(backend, values=None, **overrides):
    """The fast_apriori ini with selection_model = gaussModel, the b_lambda
    table module after sel_function and bsel_model = uBsel (unless
    overridden). The model numbers come from the paper-baseline values file
    through the datablock; ``values`` replaces some. Returns (pipe, block)."""
    from cosmosis.runtime.config import Inifile
    from cosmosis.runtime.pipeline import LikelihoodPipeline
    from _values_file import read_values
    if backend == "python":
        ini_name, sec = "des_y3_python0d_fast_apriori.ini", "shear1h2h_max"
    else:
        ini_name, sec = "des_y3_cpp0d_fast_apriori.ini", "Shear1h2hMax"
    numbers = {key: value for key, value in read_values().items()
               if key[0] in UBSEL_SECTIONS}
    numbers.update(values or {})
    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        ini = Inifile(str(REPO / "cosmosis-models" / ini_name))
        ini.set("pipeline", "modules", f"{UPSTREAM} b_lambda {sec}")
        ini.set("pipeline", "quiet", "T")
        ini.set("sel_function", "selection_model", "gaussModel")
        if not ini.has_section("b_lambda"):
            ini.add_section("b_lambda")
        ini.set("b_lambda", "file", str(B_LAMBDA_PY))
        settings = dict(bsel="T", bsel_model="uBsel")
        settings.update(overrides)
        for key, value in settings.items():
            ini.set(sec, key, str(value))
        pipe = LikelihoodPipeline(ini, override={
            key: repr(float(value)) for key, value in numbers.items()})
        return pipe, pipe.run_parameters(pipe.start_vector())
    finally:
        os.chdir(cwd)


def _vals(block):
    return np.array(block["shear1h2h_max", "vals"]).reshape(12, 10)


@unittest.skipUnless(HAS_PIPELINE, _SKIP_MSG)
class TestUBselSelectionBias(unittest.TestCase):
    """bsel_model = uBsel: the amplitude of the selection bias comes
    from the table b_lambda(M, z), the radial factor Bsel(R) from the
    lensing module,

        stack = sum (W - W_b) D[1] + sum W_b D[1 + Bsel(R)],

    W_b the weights built from b_lambda in place of S."""

    B0 = ("boost_selection_ubsel", "b0")

    @classmethod
    def setUpClass(cls):
        run = lambda backend, **kw: _vals(_run_ubsel(backend, **kw)[1])
        cls.py_pw = run("python")
        cls.cpp_pw = run("cpp")
        cls.py_gl = run("python", profile_method="gauss_legendre")
        cls.cpp_gl = run("cpp", profile_method="gauss_legendre")
        cls.py_mis = run("python", miscentering="T")
        cls.cpp_mis = run("cpp", miscentering="T")
        cls.py_mis_gl = run("python", miscentering="T",
                            profile_method="gauss_legendre")
        cls.cpp_mis_gl = run("cpp", miscentering="T",
                             profile_method="gauss_legendre")
        cls.cpp_off = run("cpp", bsel="F")
        cls.cpp_zero = run("cpp", values={cls.B0: 0.0})
        from _values_file import read_values
        cls.b0 = read_values()[cls.B0]
        cls.cpp_double = run("cpp", values={cls.B0: 2.0 * cls.b0})
        cls.cpp_mis_off = run("cpp", miscentering="T", bsel="F")
        cls.cpp_mis_zero = run("cpp", miscentering="T", values={cls.B0: 0.0})
        cls.cpp_mis_double = run("cpp", miscentering="T",
                                 values={cls.B0: 2.0 * cls.b0})
        red = dict(reduced_shear="T",
                   scrit_inv_bins="3.077e-4 4.004e-4 4.428e-4")
        cls.cpp_red = run("cpp", **red)
        cls.cpp_red_off = run("cpp", bsel="F", **red)
        cls.cpp_red_zero = run("cpp", values={cls.B0: 0.0}, **red)

    def test_python_equals_cpp(self):
        np.testing.assert_allclose(self.py_pw, self.cpp_pw, rtol=1e-12, atol=0)
        np.testing.assert_allclose(self.py_gl, self.cpp_gl, rtol=1e-6, atol=0)

    def test_python_equals_cpp_with_miscentering(self):
        np.testing.assert_allclose(self.py_mis, self.cpp_mis, rtol=1e-12,
                                   atol=0)
        np.testing.assert_allclose(self.py_mis_gl, self.cpp_mis_gl, rtol=1e-6,
                                   atol=0)

    def test_zero_amplitude_is_no_selection_bias(self):
        np.testing.assert_allclose(self.cpp_zero, self.cpp_off, rtol=1e-13,
                                   atol=0)
        np.testing.assert_allclose(self.cpp_mis_zero, self.cpp_mis_off,
                                   rtol=1e-13, atol=0)
        np.testing.assert_allclose(self.cpp_red_zero, self.cpp_red_off,
                                   rtol=1e-13, atol=0)

    def test_stack_is_linear_in_the_amplitude(self):
        # Differences of nearly equal stacks: round-off 2e-10 (measured).
        np.testing.assert_allclose(self.cpp_double - self.cpp_off,
                                   2.0 * (self.cpp_pw - self.cpp_off),
                                   rtol=1e-8, atol=0)
        np.testing.assert_allclose(self.cpp_mis_double - self.cpp_mis_off,
                                   2.0 * (self.cpp_mis - self.cpp_mis_off),
                                   rtol=1e-8, atol=0)

    def test_selection_bias_changes_the_profile(self):
        ratio = self.cpp_pw / self.cpp_off
        self.assertGreater(float(ratio[:, -1].min()), 1.02)
        self.assertLess(float(np.abs(ratio - 1.0).max()), 0.5)
        self.assertGreater(float(np.abs(self.cpp_red / self.cpp_red_off
                                        - 1.0).max()), 0.02)

    def test_table_proportional_to_the_selection_is_the_plain_operator(self):
        """With b_lambda = c S every halo carries the factor 1 + c Bsel(R):
        the stack is (1 - c) [no bias] + c [the plain Bsel operator with
        the unit-amplitude factor 1 + Bsel(R)]. The plain operator is the
        path the other bsel models use (no table)."""
        from systematics.selection_boost.Bsel import BselModels
        for extra in ({}, {"miscentering": "T"},
                      {"profile_method": "gauss_legendre"}):
            with self.subTest(**extra):
                pipe, block = _run_ubsel("python", **extra)
                lensing = pipe.modules[-1]
                S = np.array(block["sel_function", "S_rich_stack"])

                def stack(c):
                    block["b_lambda", "b_lambda_rich_stack"] = c * S
                    self.assertEqual(lensing.execute(block), 0)
                    return _vals(block)

                none, half, full = stack(0.0), stack(0.4), stack(1.0)
                np.testing.assert_allclose(half, 0.6 * none + 0.4 * full,
                                           rtol=1e-12, atol=0)
                original = BselModels.amplitude_from_table
                BselModels.amplitude_from_table = property(lambda self: False)
                try:
                    self.assertEqual(lensing.execute(block), 0)
                    plain = _vals(block)
                finally:
                    BselModels.amplitude_from_table = original
                np.testing.assert_allclose(full, plain, rtol=1e-12, atol=0)
                _, off = _run_ubsel("python", bsel="F", **extra)
                np.testing.assert_allclose(none, _vals(off), rtol=1e-12,
                                           atol=0)


@unittest.skipUnless(HAS_PIPELINE, _SKIP_MSG)
class TestGaussLegendreVsAdaptiveQuad(unittest.TestCase):
    """OperatorMax1h2h_gl against an independent adaptive integral.

    Real pipeline tables (halomodel bias/concentration/rho_m_ref, xi_nl read
    bicubic -- the same inputs the module feeds the operator).  Reference:
    scipy.integrate.quad for Sigma(R) along the line of sight with a
    breakpoint at the 1h/2h crossing, and for barSigma(<R) = 2/R^2 int R'
    Sigma(R') dR' (epsrel 1e-8 / 1e-7).  Per halo, no stacking, so this is
    the strict per-profile accuracy (mixed-sign errors partly cancel in
    the stack, where 64/32 is within 5.8e-5 of doubled nodes).
    Measured: 64/32 -> 1.5e-4, 128/64 -> 3.4e-5 (2 halos x 3 radii).
    """

    R = np.array([0.3, 1.71, 5.0])
    HALOS = ((32.0, 0.3), (35.0, 0.3))

    @classmethod
    def setUpClass(cls):
        from scipy.integrate import quad
        from scipy.optimize import brentq
        from cosmology.operator_max1h2h_gl import OperatorMax1h2h_gl
        from shared import datablock_models as dm
        cls.OperatorMax1h2h_gl = OperatorMax1h2h_gl

        block = _run_pipeline_block("python", profile_method="gauss_legendre")
        s = dm.DataBlockSource(block)
        rho_m = s.scalar("halomodel", "rho_m_ref")
        lnm_c, conc = s.array("halomodel", "lnm"), s.array("halomodel", "concentration")

        def xi_nfw(r, lnM):
            c = np.interp(lnM, lnm_c, conc)
            r200 = np.cbrt(3.0 * np.exp(lnM) / (800.0 * np.pi * rho_m))
            x = r * c / r200
            return ((200.0 / 3.0) * c ** 3 / (np.log1p(c) - c / (1.0 + c))
                    / (x * (1.0 + x) ** 2) - 1.0)

        bias = dm.Bilinear2D(s, "halomodel", "lnm", "z", "bias")
        xi_nl = dm.Bilinear2D(s, "xi_nl", "r", "z", "xi_nl", cubic=True)
        r_max = s.array("xi_nl", "r")[-1]
        cls.inputs = (xi_nfw, bias, xi_nl, rho_m, r_max)

        def delta_sigma_quad(R, lnM, z):
            b = float(np.squeeze(bias(lnM, z)))
            xi_2h = lambda r: b * float(np.squeeze(xi_nl(r, z)))
            r_t = brentq(lambda r: xi_nfw(r, lnM) - xi_2h(r), 0.05, 50.0)

            def sigma(Rp):
                f = lambda l: max(xi_nfw(np.hypot(Rp, l), lnM), xi_2h(np.hypot(Rp, l)))
                edges = ([0.0] + ([np.sqrt(r_t ** 2 - Rp ** 2)] if r_t > Rp else [])
                         + [10.0, np.sqrt(r_max ** 2 - Rp ** 2)])
                return 2.0 * rho_m * 1e-12 * sum(
                    quad(f, a, c, limit=200, epsabs=0, epsrel=1e-8)[0]
                    for a, c in zip(edges[:-1], edges[1:]))

            edges = [0.0] + ([r_t] if r_t < R else []) + [R]
            mean = 2.0 / R ** 2 * sum(
                quad(lambda x: x * sigma(x), a, c, limit=100, epsabs=0, epsrel=1e-7)[0]
                for a, c in zip(edges[:-1], edges[1:]))
            return mean - sigma(R)

        cls.ref = {h: np.array([delta_sigma_quad(r, *h) for r in cls.R])
                   for h in cls.HALOS}

    def _max_rel(self, n_los, n_aperture):
        op = self.OperatorMax1h2h_gl(*self.inputs, n_los=n_los, n_aperture=n_aperture)
        return max(np.abs(op.excess_surface_density(self.R, [m], [z])[:, 0, 0]
                          / self.ref[(m, z)] - 1.0).max() for m, z in self.HALOS)

    def test_default_nodes_within_2e_4_of_quad(self):
        self.assertLess(self._max_rel(64, 32), 2e-4)      # measured 1.5e-4

    def test_doubled_nodes_within_1e_4_of_quad(self):
        self.assertLess(self._max_rel(128, 64), 1e-4)     # measured 3.4e-5


if __name__ == "__main__":
    unittest.main(verbosity=2)
