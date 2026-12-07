#!/usr/bin/env python3
"""Tests for McClintock et al. (2019) multiplicative shear systematics.

Covers:
1. Correlated per-z-bin A_m(z) = 1 + m + delta(z) in likelihood_cp.py and
   likelihood_cp_selfcheck.py (McClintock+19 Eqs. 17 & 32).
2. Boost-factor covariance propagation (propagate_boost_cov = T).
3. Cosmology-dependent xpipe geometry and radial rescaling
   (apply_cosmo_rescale = T), including exact h-cancellation at Om = 0.30.
4. End-to-end CosmoSIS + C++ Shear1h2hMax.so reduced shear G(R) = (1 - kappa)^-1
   with Wave-0 Child18 200m c(M), bsel = T (Costanzi26), and miscentering = T,
   comparing piecewise_approx vs gauss_legendre.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import numpy as np
from cosmosis.datablock import DataBlock, option_section

REPO = Path(__file__).resolve().parents[1]
N_BINS = 12
N_R = 10
R_PERP = np.array([
    0.20000, 0.28599, 0.40896, 0.58480, 0.83625,
    1.19581, 1.70998, 2.44521, 3.49658, 5.00000,
])
CPP_SO = (REPO / "release-build" / "src" / "modules" / "des_y3_shear1h_0d_cpp"
          / "Shear1h2hMax.so")
HAS_PIPELINE = (
    CPP_SO.is_file()
    and bool(os.environ.get("CAMB_EMULATOR_DIR"))
    and bool(os.environ.get("COSMOSIS_STANDARD_LIBRARY"))
)
_SKIP_MSG = (
    f"requires the cosmosis env (cosmosis_init_macos.sh) and built {CPP_SO}"
)


def _load_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _flat_lcdm_chi_h(z: np.ndarray, om: float) -> np.ndarray:
    """Comoving distance chi_h(z) in h^-1 Mpc for flat LCDM."""
    _trapz = getattr(np, "trapezoid", None) or np.trapz
    z_arr = np.atleast_1d(np.asarray(z, dtype=float))
    out = np.empty_like(z_arr)
    for idx, zv in enumerate(z_arr):
        zp = np.linspace(0.0, zv, 2000)
        out[idx] = 2997.92458 * _trapz(
            1.0 / np.sqrt(om * (1.0 + zp) ** 3 + (1.0 - om)), zp)
    return out


class TestPhotozAndAmSystematics(unittest.TestCase):
    """McClintock+19 Eq. 32: A_m(z) = 1 + m + delta(z), 100% correlated."""

    @classmethod
    def setUpClass(cls):
        cls.lk = _load_module(
            "src/pipelines/buzzard/likelihoods/likelihood_cp.py",
            "likelihood_cp_mc19")
        cls.lk_sc = _load_module(
            "src/pipelines/buzzard/likelihoods/likelihood_cp_selfcheck.py",
            "likelihood_cp_selfcheck_mc19")
        rng = np.random.default_rng(42)
        cls.NC = rng.uniform(100.0, 1500.0, N_BINS)
        cls.base_shear = rng.uniform(0.5, 40.0, (N_BINS, N_R))
        cls.tmp = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _make_dv(self, name: str, data_shear: np.ndarray, **extra) -> Path:
        p = Path(self.tmp.name) / f"{name}.npz"
        np.savez(
            p,
            data_NC=self.NC,
            invcov_NC=np.ones(N_BINS),
            data_Shear=data_shear.ravel(),
            invcov_Shear=np.full(data_shear.size, 100.0),
            **extra,
        )
        return p

    def _options(self, dv: Path, **kw) -> DataBlock:
        o = DataBlock()
        o[option_section, "filename"] = str(dv)
        o[option_section, "num_counts_section"] = "numcounts"
        o[option_section, "shear_max_section"] = "shear1h2h_max"
        for k, v in kw.items():
            o[option_section, k] = v
        return o

    def _block(self, m_val: float = 0.0, u_pz: float = 0.0) -> DataBlock:
        b = DataBlock()
        b["numcounts", "vals"] = self.NC
        b["shear1h2h_max", "vals"] = (
            self.base_shear * self.NC[:, None]
        ).ravel()
        b["shear_calibration_parameters", "m"] = m_val
        b["shear_calibration_parameters", "u_pz"] = u_pz
        return b

    def test_default_unchanged_when_photoz_off(self):
        dv = self._make_dv("base", self.base_shear)
        cfg_base = self.lk.setup(self._options(dv, apply_shear_m=True))
        cfg_explicit = self.lk.setup(
            self._options(dv, apply_shear_m=True, apply_photoz_delta=False))
        b1 = self._block(m_val=0.012, u_pz=2.5)
        b2 = self._block(m_val=0.012, u_pz=-2.5)
        self.lk.execute(b1, cfg_base)
        self.lk.execute(b2, cfg_explicit)
        self.assertEqual(
            b1["likelihoods", "likelihoods_like"],
            b2["likelihoods", "likelihoods_like"],
        )

    def test_am_mean_correlation_and_mc_width(self):
        # Eq. 32 central values: [1.021, 1.014, 1.016]
        am_mean = np.array([1.021, 1.014, 1.016])
        target = self.base_shear * np.repeat(am_mean, 4)[:, None]
        dv = self._make_dv("am_mean", target)

        for mod in (self.lk, self.lk_sc):
            for log_space in (False, True):
                cfg = mod.setup(self._options(
                    dv, apply_shear_m=True, apply_photoz_delta=True,
                    log_space=log_space))
                b = self._block(m_val=0.012, u_pz=0.0)
                mod.execute(b, cfg)
                self.assertAlmostEqual(
                    b["likelihoods", "likelihoods_like"], 0.0, places=10)

        # +1 sigma u_pz shifts all 12 bins coherently by [0.021, 0.020, 0.022]
        am_p1 = np.array([1.021 + 0.021, 1.014 + 0.020, 1.016 + 0.022])
        dv_p1 = self._make_dv(
            "am_p1", self.base_shear * np.repeat(am_p1, 4)[:, None])
        for mod in (self.lk, self.lk_sc):
            cfg = mod.setup(self._options(
                dv_p1, apply_shear_m=True, apply_photoz_delta=True))
            b = self._block(m_val=0.012, u_pz=1.0)
            mod.execute(b, cfg)
            self.assertAlmostEqual(
                b["likelihoods", "likelihoods_like"], 0.0, places=10)

        # Monte Carlo variance under m ~ N(0.012, 0.013), u_pz ~ N(0, 1)
        rng = np.random.default_rng(7)
        m_draw = rng.normal(0.012, 0.013, 100_000)
        u_draw = rng.normal(0.0, 1.0, 100_000)
        d_mean = np.array([0.009, 0.002, 0.004])
        d_sig = np.array([0.021, 0.020, 0.022])
        am_draws = (1.0 + m_draw[:, None]
                    + d_mean[None, :] + u_draw[:, None] * d_sig[None, :])
        np.testing.assert_allclose(am_draws.mean(axis=0), am_mean, atol=5e-4)
        np.testing.assert_allclose(
            am_draws.std(axis=0), [0.025, 0.024, 0.025], atol=1e-3)

    def test_photoz_delta_without_shear_m(self):
        # With apply_shear_m=F and apply_photoz_delta=T, only 1 + delta(z) applies.
        d_mean = np.array([0.009, 0.002, 0.004])
        d_sig = np.array([0.021, 0.020, 0.022])
        for u_pz, delta in [(0.0, d_mean), (1.0, d_mean + d_sig)]:
            factor = np.repeat(1.0 + delta, 4)[:, None]
            dv = self._make_dv(f"pz_only_u{u_pz:.0f}", self.base_shear * factor)
            for mod in (self.lk, self.lk_sc):
                cfg = mod.setup(self._options(
                    dv, apply_shear_m=False, apply_photoz_delta=True))
                # m present and large -> must be ignored
                b_with_m = self._block(m_val=0.5, u_pz=u_pz)
                mod.execute(b_with_m, cfg)
                self.assertAlmostEqual(
                    b_with_m["likelihoods", "likelihoods_like"], 0.0, places=10)
                # m absent -> must not be read
                b_no_m = DataBlock()
                b_no_m["numcounts", "vals"] = self.NC
                b_no_m["shear1h2h_max", "vals"] = (
                    self.base_shear * self.NC[:, None]
                ).ravel()
                b_no_m["shear_calibration_parameters", "u_pz"] = u_pz
                mod.execute(b_no_m, cfg)
                self.assertAlmostEqual(
                    b_no_m["likelihoods", "likelihoods_like"], 0.0, places=10)

    def test_cosmosis_float_array_options_accepted(self):
        # CosmoSIS Inifile converts multi-float ini values into double_1d arrays.
        dv = self._make_dv("float1d_opts", self.base_shear)
        r_grid = np.array([0.20000, 0.28599, 0.40896, 0.58480, 0.83625,
                           1.19581, 1.70998, 2.44521, 3.49658, 5.00000])
        for mod in (self.lk, self.lk_sc):
            opts = self._options(
                dv,
                apply_shear_m=True,
                apply_photoz_delta=True,
                apply_cosmo_rescale=True,
                photoz_delta_mean=np.array([0.009, 0.002, 0.004]),
                photoz_delta_sigma=np.array([0.021, 0.020, 0.022]),
                shear_r_perp=r_grid,
                cosmo_rescale_z=np.array([0.275, 0.425, 0.575]),
                cosmo_rescale_zsrc=np.array([0.5883, 0.7487, 0.8824]),
            )
            cfg = mod.setup(opts)
            np.testing.assert_allclose(cfg["photoz_delta_mean"], [0.009, 0.002, 0.004])
            np.testing.assert_allclose(cfg["cosmo_rescale"]["zs"], [0.5883, 0.7487, 0.8824])


class TestMcClintockJointBoostLikelihood(unittest.TestCase):
    """Test McClintock+19 joint boost likelihood and data-side apply_boost_model."""

    @classmethod
    def setUpClass(cls):
        cls.lk = _load_module(
            "src/pipelines/buzzard/likelihoods/likelihood_cp.py",
            "likelihood_cp_boost")
        cls.lk_sc = _load_module(
            "src/pipelines/buzzard/likelihoods/likelihood_cp_selfcheck.py",
            "likelihood_cp_sc_boost")
        cls.bf = _load_module(
            "src/pipelines/systematics/boost_factor/bf_likelihood_improved.py",
            "bf_likelihood_improved_test")
        cls.tmp = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(9)
        cls.NC = rng.uniform(100.0, 500.0, N_BINS)
        cls.R_10 = np.array([
            0.20000, 0.28599, 0.40896, 0.58480, 0.83625,
            1.19581, 1.70998, 2.44521, 3.49658, 5.00000,
        ])
        cls.R_8 = cls.R_10[:8]
        cls.logrs = rng.uniform(-0.35, 0.15, N_BINS)
        cls.logb0 = rng.uniform(-1.3, -0.6, N_BINS)
        cls.B_10 = np.array([
            cls.bf.boost_factor_model(cls.R_10, 10.0**cls.logrs[i], 10.0**cls.logb0[i])
            for i in range(N_BINS)
        ]).ravel()
        cls.theory_raw_10 = rng.uniform(2.0, 20.0, N_BINS * 10)
        cls.data_shear_raw_10 = cls.theory_raw_10 / cls.B_10 + 0.15
        cls.cov_s_10 = np.diag(rng.uniform(0.05, 0.25, N_BINS * 10))
        a = rng.normal(0.0, 0.03, (N_BINS * 10, N_BINS * 10))
        cls.cov_s_10_dense = (a @ a.T / (N_BINS * 10)) + cls.cov_s_10

        # Synthetic 8x8 boost bundle for self-contained testing
        cls.z_eff = np.array([0.275, 0.275, 0.275, 0.275,
                              0.425, 0.425, 0.425, 0.425,
                              0.575, 0.575, 0.575, 0.575])
        R_pMpc = np.zeros((N_BINS, 8))
        R_cMpch = np.zeros((N_BINS, 8))
        B_data = np.zeros((N_BINS, 8))
        cov_B = np.zeros((N_BINS, 8, 8))
        for i in range(N_BINS):
            scale = 0.70 * (1.0 + cls.z_eff[i])
            R_cMpch[i] = cls.R_8
            R_pMpc[i] = cls.R_8 / scale
            B_true_8 = cls.bf.boost_factor_model(
                cls.R_8, 10.0**cls.logrs[i], 10.0**cls.logb0[i])
            B_data[i] = B_true_8 + rng.normal(0.0, 0.005, size=8)
            m8 = rng.normal(0.0, 0.004, (8, 8))
            cov_B[i] = (m8 @ m8.T / 8.0) + np.diag(np.full(8, 2e-5))
        cls.bundle_path = Path(cls.tmp.name) / "boost_bundle_synth.npz"
        np.savez(
            cls.bundle_path,
            R_pMpc=R_pMpc, R_cMpch=R_cMpch, B_data=B_data, cov_B=cov_B,
            z_eff=cls.z_eff,
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _opts(self, dv: Path, **kw) -> DataBlock:
        o = DataBlock()
        o[option_section, "filename"] = str(dv)
        o[option_section, "num_counts_section"] = "numcounts"
        o[option_section, "shear_max_section"] = "shear1h2h_max"
        o[option_section, "shear_r_perp"] = self.R_10
        for k, v in kw.items():
            o[option_section, k] = v
        return o

    def _block(self, n_r: int, theory_vec: np.ndarray) -> DataBlock:
        b = DataBlock()
        b["numcounts", "vals"] = self.NC
        b["shear1h2h_max", "vals"] = theory_vec * np.repeat(self.NC, n_r)
        for z in range(3):
            for l in range(4):
                ij = z * 4 + l
                b["boost_factor_params", f"logrs_l{l}_z{z}"] = float(self.logrs[ij])
                b["boost_factor_params", f"logb0_l{l}_z{z}"] = float(self.logb0[ij])
        return b

    def test_propagate_boost_cov_removed_and_mutual_exclusivity(self):
        dv = Path(self.tmp.name) / "dv_err.npz"
        np.savez(
            dv, data_NC=self.NC, invcov_NC=np.ones(N_BINS),
            data_Shear=self.data_shear_raw_10,
            invcov_Shear=1.0 / np.diag(self.cov_s_10),
            boost_B=self.B_10,
        )
        for mod in (self.lk, self.lk_sc):
            with self.assertRaises(ValueError):
                mod.setup(self._opts(dv, apply_boost=True, propagate_boost_cov=True))
            with self.assertRaises(ValueError):
                mod.setup(self._opts(dv, propagate_boost_cov=True))
            with self.assertRaises(ValueError):
                mod.setup(self._opts(dv, apply_boost=True, apply_boost_model=True))

    def test_apply_boost_model_exact_data_side_math_1d_2d_log_cuts_dropbins(self):
        dv_1d = Path(self.tmp.name) / "dv_1d.npz"
        np.savez(
            dv_1d, data_NC=self.NC, invcov_NC=np.ones(N_BINS),
            data_Shear=self.data_shear_raw_10,
            invcov_Shear=1.0 / np.diag(self.cov_s_10),
        )
        dv_2d = Path(self.tmp.name) / "dv_2d.npz"
        invcov_2d = np.linalg.inv(self.cov_s_10_dense)
        np.savez(
            dv_2d, data_NC=self.NC, invcov_NC=np.ones(N_BINS),
            data_Shear=self.data_shear_raw_10,
            invcov_Shear=invcov_2d,
        )

        # Reference chi2 on raw data with th/B: identically equal to (B*d_raw - th)^T [B^{-1} C^{-1} B^{-1}] (B*d_raw - th)
        delta_ref = self.data_shear_raw_10 - (self.theory_raw_10 / self.B_10)
        ll_1d_ref = -0.5 * float(np.sum((delta_ref ** 2) / np.diag(self.cov_s_10)))
        ll_2d_ref = -0.5 * float(delta_ref @ invcov_2d @ delta_ref)

        # Scale cut R in [0.4, 2.5]
        keep_r = (self.R_10 >= 0.4) & (self.R_10 <= 2.5)
        mask = np.tile(keep_r, N_BINS)
        invcov_cut = np.linalg.inv(self.cov_s_10_dense[np.ix_(mask, mask)])
        delta_cut = delta_ref[mask]
        ll_cut_ref = -0.5 * float(delta_cut @ invcov_cut @ delta_cut)

        # Log space
        delta_log = np.log(self.data_shear_raw_10 * self.B_10) - np.log(self.theory_raw_10)
        ic_log = invcov_2d * np.outer(self.data_shear_raw_10, self.data_shear_raw_10)
        ll_log_ref = -0.5 * float(delta_log @ ic_log @ delta_log)

        for mod in (self.lk, self.lk_sc):
            for opts_kw, dvp, ref in [
                (dict(apply_boost_model=True), dv_1d, ll_1d_ref),
                (dict(apply_boost_model=True), dv_2d, ll_2d_ref),
                (dict(apply_boost_model=True, shear_r_min=0.4, shear_r_max=2.5), dv_2d, ll_cut_ref),
                (dict(apply_boost_model=True, log_space=True), dv_2d, ll_log_ref),
            ]:
                cfg = mod.setup(self._opts(dvp, **opts_kw))
                b = self._block(10, self.theory_raw_10)
                mod.execute(b, cfg)
                self.assertAlmostEqual(b["likelihoods", "likelihoods_like"], ref, places=11)

        # Selfcheck drop_bins = [0, 4, 8]
        drop = [0, 4, 8]
        keep_bins = np.ones(N_BINS, dtype=bool)
        keep_bins[drop] = False
        keep_s = np.repeat(keep_bins, 10)
        ic_drop = np.linalg.inv(self.cov_s_10_dense[np.ix_(keep_s, keep_s)])
        delta_drop = delta_ref[keep_s]
        ll_drop_ref = -0.5 * float(delta_drop @ ic_drop @ delta_drop)
        cfg_sc = self.lk_sc.setup(
            self._opts(dv_2d, apply_boost_model=True, drop_bins=np.array(drop)))
        b_sc = self._block(10, self.theory_raw_10)
        self.lk_sc.execute(b_sc, cfg_sc)
        self.assertAlmostEqual(b_sc["likelihoods", "likelihoods_like"], ll_drop_ref, places=11)

    def test_boost_likelihood_bundle_and_unit_invariance(self):
        # Verify cMpc/h vs pMpc unit equivalence + joint execution with likelihood_cp
        o_c = DataBlock()
        o_c[option_section, "boost_data_file"] = str(self.bundle_path)
        o_c[option_section, "r_units"] = "cMpc/h"
        o_c[option_section, "n_radial_points"] = 8
        cfg_c = self.bf.setup(o_c)

        o_p = DataBlock()
        o_p[option_section, "boost_data_file"] = str(self.bundle_path)
        o_p[option_section, "r_units"] = "pMpc"
        o_p[option_section, "n_radial_points"] = 8
        cfg_p = self.bf.setup(o_p)

        b_c = self._block(10, self.theory_raw_10)
        b_p = self._block(10, self.theory_raw_10)
        for z in range(3):
            for l in range(4):
                ij = z * 4 + l
                shift = np.log10(0.70 * (1.0 + self.z_eff[ij]))
                b_p["boost_factor_params", f"logrs_l{l}_z{z}"] = float(self.logrs[ij] - shift)

        self.bf.execute(b_c, cfg_c)
        self.bf.execute(b_p, cfg_p)
        ll_c = b_c["likelihoods", "boost_factor_likelihood_like"]
        ll_p = b_p["likelihoods", "boost_factor_likelihood_like"]
        self.assertAlmostEqual(ll_c, ll_p, places=11)

        # Verify joint pass with likelihood_cp on the same datablock
        dv_joint = Path(self.tmp.name) / "dv_joint.npz"
        invcov_2d = np.linalg.inv(self.cov_s_10_dense)
        np.savez(
            dv_joint, data_NC=self.NC, invcov_NC=np.ones(N_BINS),
            data_Shear=self.data_shear_raw_10, invcov_Shear=invcov_2d,
        )
        cfg_lk = self.lk.setup(self._opts(dv_joint, apply_boost_model=True))
        self.lk.execute(b_c, cfg_lk)
        self.assertTrue(np.isfinite(b_c["likelihoods", "boost_factor_likelihood_like"]))
        self.assertTrue(np.isfinite(b_c["likelihoods", "likelihoods_like"]))

        # Also validate local staged real bundles if present
        for name in ("boost_data_y1g6p.npz", "boost_data_y1_bpz_tamas.npz"):
            p = REPO / "data" / "y1_real" / "boost_data" / name
            if p.exists():
                bdata = self.bf.load_boost_bundle(str(p), r_units="cMpc/h", n_points=8)
                self.assertEqual(len(bdata), N_BINS)


class TestCosmoRescaleXpipe(unittest.TestCase):
    """Test apply_cosmo_rescale = T: h-cancellation at Om=0.30 and Om shifts."""

    @classmethod
    def setUpClass(cls):
        cls.lk = _load_module(
            "src/pipelines/buzzard/likelihoods/likelihood_cp.py",
            "likelihood_cp_cosmo")
        cls.lk_sc = _load_module(
            "src/pipelines/buzzard/likelihoods/likelihood_cp_selfcheck.py",
            "likelihood_cp_sc_cosmo")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.zl = np.array([0.275, 0.425, 0.575])
        cls.zs = np.array([0.75, 0.85, 0.95])
        cls.NC = np.full(N_BINS, 500.0)
        # Power-law profile is linear in log-log, so log-log interp is exact
        cls.R_data = np.tile(np.array([0.4, 0.65, 1.0, 1.6, 2.5, 4.0]), (N_BINS, 1))
        cls.amp = np.linspace(10.0, 35.0, N_BINS)[:, None]
        cls.slope = -1.1

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _dist_block(self, om: float, h0: float) -> DataBlock:
        z_grid = np.linspace(0.0, 1.2, 121)
        chi_h = _flat_lcdm_chi_h(z_grid, om)
        d_a = chi_h / (h0 * (1.0 + z_grid))
        b = DataBlock()
        b["distances", "z"] = z_grid
        b["distances", "d_a"] = d_a
        b["cosmological_parameters", "h0"] = h0
        b["numcounts", "vals"] = self.NC
        # Theory on the 10-point r_perp grid
        th = self.amp * (R_PERP[None, :] ** self.slope)
        b["shear1h2h_max", "vals"] = (th * self.NC[:, None]).ravel()
        return b

    def test_fiducial_h_cancellation(self):
        # At Om = 0.30, h0 = 0.65 and h0 = 0.75 must both give s_R = 1, s_Sigma = 1
        data_fid = (self.amp * (self.R_data ** self.slope)).ravel()
        dv = Path(self.tmp.name) / "dv_fid.npz"
        np.savez(
            dv, data_NC=self.NC, invcov_NC=np.ones(N_BINS),
            data_Shear=data_fid, invcov_Shear=np.full(data_fid.size, 1e4),
            shear_R_data=self.R_data, z_src_eff=self.zs,
        )
        o = DataBlock()
        o[option_section, "filename"] = str(dv)
        o[option_section, "num_counts_section"] = "numcounts"
        o[option_section, "shear_max_section"] = "shear1h2h_max"
        o[option_section, "apply_cosmo_rescale"] = True

        for mod in (self.lk, self.lk_sc):
            cfg = mod.setup(o)
            for h0 in (0.65, 0.70, 0.75):
                b = self._dist_block(om=0.30, h0=h0)
                mod.execute(b, cfg)
                self.assertAlmostEqual(
                    b["likelihoods", "likelihoods_like"], 0.0, places=9,
                    msg=f"h0={h0} failed h-cancellation")

    def test_nonfiducial_om_closure_and_magnitude(self):
        chi_l_fid = _flat_lcdm_chi_h(self.zl, 0.30)
        chi_s_fid = _flat_lcdm_chi_h(self.zs, 0.30)
        sci_fid = chi_l_fid * (1.0 - chi_l_fid / chi_s_fid)

        for om, r_exp, s_exp in [
            (0.20, [1.0209, 1.0320, 1.0424], [1.0435, 1.0661, 1.0869]),
            (0.40, [0.9807, 0.9717, 0.9637], [0.9625, 0.9460, 0.9322]),
        ]:
            chi_l = _flat_lcdm_chi_h(self.zl, om)
            chi_s = _flat_lcdm_chi_h(self.zs, om)
            s_R = chi_l / chi_l_fid
            s_Sigma = (chi_l * (1.0 - chi_l / chi_s)) / sci_fid
            np.testing.assert_allclose(s_R, r_exp, atol=2e-4)
            np.testing.assert_allclose(s_Sigma, s_exp, atol=2e-4)

            s_R_bin = np.repeat(s_R, 4)[:, None]
            s_Sig_bin = np.repeat(s_Sigma, 4)[:, None]
            data_shifted = (
                s_Sig_bin * self.amp * ((self.R_data * s_R_bin) ** self.slope)
            ).ravel()
            dv = Path(self.tmp.name) / f"dv_om{om:.2f}.npz"
            np.savez(
                dv, data_NC=self.NC, invcov_NC=np.ones(N_BINS),
                data_Shear=data_shifted,
                invcov_Shear=np.full(data_shifted.size, 1e4),
                shear_R_data=self.R_data, z_src_eff=self.zs,
            )
            o = DataBlock()
            o[option_section, "filename"] = str(dv)
            o[option_section, "num_counts_section"] = "numcounts"
            o[option_section, "shear_max_section"] = "shear1h2h_max"
            o[option_section, "apply_cosmo_rescale"] = True

            for mod in (self.lk, self.lk_sc):
                cfg = mod.setup(o)
                b = self._dist_block(om=om, h0=0.72)
                mod.execute(b, cfg)
                self.assertAlmostEqual(
                    b["likelihoods", "likelihoods_like"], 0.0, places=9)

    def test_cosmo_rescale_with_scale_cuts_no_R_data(self):
        # Without shear_R_data, apply_cosmo_rescale=T uses R_PERP and can be
        # combined with shear_r_min / shear_r_max scale cuts.
        r_min, r_max = 0.4, 2.5
        keep_r = (R_PERP >= r_min) & (R_PERP <= r_max)
        self.assertEqual(int(keep_r.sum()), 6)

        chi_l_fid = _flat_lcdm_chi_h(self.zl, 0.30)
        chi_s_fid = _flat_lcdm_chi_h(self.zs, 0.30)
        sci_fid = chi_l_fid * (1.0 - chi_l_fid / chi_s_fid)

        om = 0.20
        chi_l = _flat_lcdm_chi_h(self.zl, om)
        chi_s = _flat_lcdm_chi_h(self.zs, om)
        s_R = chi_l / chi_l_fid
        s_Sigma = (chi_l * (1.0 - chi_l / chi_s)) / sci_fid
        s_R_bin = np.repeat(s_R, 4)[:, None]
        s_Sig_bin = np.repeat(s_Sigma, 4)[:, None]

        # Exact on the kept radii; deliberately corrupted outside the cut
        data_full = s_Sig_bin * self.amp * ((R_PERP[None, :] * s_R_bin) ** self.slope)
        data_full[:, ~keep_r] += 999.0

        rng = np.random.default_rng(123)
        a = rng.normal(0.0, 0.05, (data_full.size, data_full.size))
        cov_dense = a @ a.T / data_full.size + np.eye(data_full.size) * 1e-3
        invcov_dense = np.linalg.inv(cov_dense)

        for tag, ic in [("diag", np.full(data_full.size, 1e4)),
                        ("dense", invcov_dense)]:
            dv = Path(self.tmp.name) / f"dv_cut_{tag}.npz"
            np.savez(
                dv, data_NC=self.NC, invcov_NC=np.ones(N_BINS),
                data_Shear=data_full.ravel(), invcov_Shear=ic,
                z_src_eff=self.zs,
            )
            o = DataBlock()
            o[option_section, "filename"] = str(dv)
            o[option_section, "num_counts_section"] = "numcounts"
            o[option_section, "shear_max_section"] = "shear1h2h_max"
            o[option_section, "apply_cosmo_rescale"] = True
            o[option_section, "shear_r_min"] = r_min
            o[option_section, "shear_r_max"] = r_max

            for mod in (self.lk, self.lk_sc):
                cfg = mod.setup(o)
                self.assertEqual(cfg["data_Shear"].size, N_BINS * int(keep_r.sum()))
                b = self._dist_block(om=om, h0=0.72)
                mod.execute(b, cfg)
                self.assertAlmostEqual(
                    b["likelihoods", "likelihoods_like"], 0.0, places=8)


@unittest.skipUnless(HAS_PIPELINE, _SKIP_MSG)
class TestReducedShearCosmosisPipeline(unittest.TestCase):
    """End-to-end CosmoSIS + C++ Shear1h2hMax.so reduced shear G(R)."""

    # Realistic Y1 xpipe <Sigma_crit^-1>_phys in pc^2 / M_sun -> comoving h pc^2 / M_sun
    Z_BINS = np.array([0.275, 0.425, 0.575])
    SCRIT_PHYS = np.array([2.25e-4, 2.05e-4, 1.55e-4])
    H_FID = 0.70
    SCRIT_COM = SCRIT_PHYS * H_FID * (1.0 + Z_BINS) ** 2

    @staticmethod
    def _run_shear(**overrides) -> np.ndarray:
        from cosmosis.runtime.config import Inifile
        from cosmosis.runtime.pipeline import LikelihoodPipeline

        ini_path = REPO / "cosmosis-models" / "des_y3_cpp0d_fast_apriori.ini"
        vals_path = (REPO / "paper_selfcheck_runs" / "step1_baseline_cM"
                     / "values_Y1_real_cM.ini")
        cwd = os.getcwd()
        os.chdir(REPO)
        try:
            ini = Inifile(str(ini_path))
            ini.set("pipeline", "modules",
                    "consistency GrowthFactor cp_camb MfTinker halo_model "
                    "average_sigma_crit_inv sel_function NumCountsSel Shear1h2hMax")
            ini.set("pipeline", "values", str(vals_path))
            ini.set("pipeline", "quiet", "T")
            # Wave-0 Child18 200m c(M)
            ini.set("halo_model", "conc_model", "Child18")
            ini.set("halo_model", "conc_mdef", "200m")
            ini.set("halo_model", "z_halo", "0.4")
            # Y1-like Shear1h2hMax settings
            ini.set("Shear1h2hMax", "bsel", "T")
            ini.set("Shear1h2hMax", "bsel_model", "Costanzi26")
            ini.set("Shear1h2hMax", "miscentering", "T")
            for k, v in overrides.items():
                ini.set("Shear1h2hMax", k, str(v))
            pipe = LikelihoodPipeline(ini)
            block = pipe.run_parameters(pipe.start_vector())
            nc = np.asarray(block["numcountssel", "vals"], dtype=float).ravel()
            ds = np.asarray(
                block["shear1h2h_max", "vals"], dtype=float).reshape(N_BINS, N_R)
            return ds / nc[:, None]
        finally:
            os.chdir(cwd)

    @classmethod
    def setUpClass(cls):
        sc_str = " ".join(f"{x:.8e}" for x in cls.SCRIT_COM)
        cls.ds_lin_pw = cls._run_shear(
            profile_method="piecewise_approx", reduced_shear="F")
        cls.ds_zero_pw = cls._run_shear(
            profile_method="piecewise_approx", reduced_shear="T",
            scrit_inv_bins="0.0 0.0 0.0")
        cls.ds_red_pw = cls._run_shear(
            profile_method="piecewise_approx", reduced_shear="T",
            scrit_inv_bins=sc_str)
        cls.ds_lin_gl = cls._run_shear(
            profile_method="gauss_legendre", reduced_shear="F")
        cls.ds_red_gl = cls._run_shear(
            profile_method="gauss_legendre", reduced_shear="T",
            scrit_inv_bins=sc_str)

    def test_zero_scrit_matches_linear_exact(self):
        np.testing.assert_allclose(self.ds_zero_pw, self.ds_lin_pw, rtol=1e-14, atol=0)

    def test_reduced_shear_properties_and_magnitude(self):
        g_pw = self.ds_red_pw / self.ds_lin_pw
        # G(R) > 1 everywhere and monotonically decreasing with R
        self.assertTrue(np.all(g_pw > 1.0))
        self.assertTrue(np.all(np.diff(g_pw, axis=1) < 0.0))
        # Richest z0 bin (index 3) at R = 0.2 cMpc/h has ~3-9% boost, <0.5% at R = 5
        self.assertGreater(g_pw[3, 0], 1.03)
        self.assertLess(g_pw[3, 0], 1.12)
        self.assertTrue(np.all(g_pw[:, -1] < 1.005))

    def test_piecewise_matches_gauss_legendre_reduced_shear(self):
        g_pw = self.ds_red_pw / self.ds_lin_pw
        g_gl = self.ds_red_gl / self.ds_lin_gl
        np.testing.assert_allclose(g_pw, g_gl, rtol=5e-3, atol=0)

    def test_scrit_inv_length12_parity_and_invalid_length(self):
        sc12_str = " ".join(f"{x:.8e}" for x in np.repeat(self.SCRIT_COM, 4))
        ds_red_pw_12 = self._run_shear(
            profile_method="piecewise_approx", reduced_shear="T",
            scrit_inv_bins=sc12_str)
        np.testing.assert_allclose(
            ds_red_pw_12, self.ds_red_pw, rtol=1e-14, atol=0)
        # Shear1h2hMax.so throws std::invalid_argument across extern "C" execute(),
        # so isolate the invalid-length invocation in a child process.
        probe = textwrap.dedent(f"""
            import os
            from cosmosis.runtime.config import Inifile
            from cosmosis.runtime.pipeline import LikelihoodPipeline
            os.chdir({str(REPO)!r})
            ini = Inifile("cosmosis-models/des_y3_cpp0d_fast_apriori.ini")
            ini.set("pipeline", "modules",
                    "consistency GrowthFactor cp_camb MfTinker halo_model "
                    "average_sigma_crit_inv sel_function NumCountsSel Shear1h2hMax")
            ini.set("pipeline", "values",
                    "paper_selfcheck_runs/step1_baseline_cM/values_Y1_real_cM.ini")
            ini.set("pipeline", "quiet", "T")
            ini.set("halo_model", "conc_model", "Child18")
            ini.set("halo_model", "conc_mdef", "200m")
            ini.set("halo_model", "z_halo", "0.4")
            ini.set("Shear1h2hMax", "reduced_shear", "T")
            ini.set("Shear1h2hMax", "scrit_inv_bins", "1.0e-4 2.0e-4")
            pipe = LikelihoodPipeline(ini)
            pipe.run_parameters(pipe.start_vector())
        """)
        proc = subprocess.run(
            [sys.executable, "-"], input=probe, text=True,
            capture_output=True, check=False)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn(
            "scrit_inv_bins size must match n_bins or n_bins/4", proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
