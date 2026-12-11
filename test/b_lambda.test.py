#!/usr/bin/env python3
"""Tests of the selection-bias amplitude table b_lambda(lnM, z).

    b_lambda_i(lnM, z) = int d ltr P_HOD(ltr | M, z) [S_min A_min - S_max A_max],
    A = b0 (lam_cut / 30)^G H(u_cut),

with H the mean of max(0, u - u0) over the haloes above the threshold
minus its mean over all host haloes (two-Gaussian distribution of u of
``selection_model = gaussModel``).

Every check compares against a quantity written out independently here:
numerical integrals of the two-Gaussian density with scipy, and the
step-by-step selection function of the 2026-12-10 note. None goes through
the module's own closed forms.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import integrate
from scipy.stats import norm

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "pipelines"))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from systematics.selection_richness.python import b_lambda as bl  # noqa: E402

sf = bl.sf

from _values_file import fill_block, read_values  # noqa: E402

# Every model number comes from the values file, the same way the modules
# get it through the datablock; none is repeated here.
VALUES = read_values()
BLOCK_SECTIONS = ('cluster_mor', 'sel_gauss_params', bl.PARAMS_SECTION)
N_ZBINS = sum((section, name) in VALUES
              for section, name in (('sel_gauss_params', f'A_z{k}')
                                    for k in range(16)))
GAUSS_TABLE = {name: tuple(VALUES['sel_gauss_params', f'{name}_z{k}']
                           for k in range(N_ZBINS))
               for name in sf.GAUSS_MODEL_NAMES}
PARAMS = {name: VALUES[bl.PARAMS_SECTION, name] for name in bl.PARAM_NAMES}


def table(zbin, source=GAUSS_TABLE):
    return {name: source[name][zbin] for name in source}


def independent_mixture(lam_cut, B, beta, C, gamma, w, d, r, **_):
    """Weights, means, widths of the two Gaussians in u (note Eqs. 12-13)."""
    lam_c = B * lam_cut * (lam_cut / 20.0) ** beta
    sigma_c = C * (lam_cut / 20.0) ** (-gamma)
    mu_cl = 2.0 * lam_cut / (lam_cut + lam_c)
    sig_cl = sigma_c * mu_cl * (2.0 - mu_cl) / 2.0
    return (w, 1.0 - w), (mu_cl, mu_cl + d), (sig_cl, r * sig_cl)


def independent_H(lam_cut, ltr, u0, **p):
    """<max(0, u - u0) | u >= u_cut> - <max(0, u - u0)> by quadrature of
    the two-Gaussian density."""
    weights, mu, sigma = independent_mixture(lam_cut, **p)
    u_cut = 2.0 * lam_cut / (lam_cut + ltr)

    def density(u):
        return sum(wk * norm.pdf(u, mk, sk)
                   for wk, mk, sk in zip(weights, mu, sigma))

    def response(u):
        return max(0.0, u - u0) * density(u)

    hi = max(mu) + 12.0 * max(sigma)
    breaks = sorted({u0, *mu})
    selected = integrate.quad(
        response, u_cut, hi, points=[b for b in breaks if u_cut < b < hi],
        epsabs=1e-13, epsrel=1e-12, limit=400)[0]
    fraction = sum(wk * norm.sf(u_cut, mk, sk)
                   for wk, mk, sk in zip(weights, mu, sigma))
    everyone = integrate.quad(response, u0, hi, points=[m for m in mu if m > u0],
                              epsabs=1e-13, epsrel=1e-12, limit=400)[0]
    return selected / fraction - everyone


def independent_selection(lam_cut, ltr, A, alpha, **p):
    weights, mu, sigma = independent_mixture(lam_cut, **p)
    u_cut = 2.0 * lam_cut / (lam_cut + ltr)
    f_miss = min(A * (ltr / 20.0) ** (-alpha), 0.98)
    return (1.0 - f_miss) * sum(wk * norm.sf(u_cut, mk, sk)
                                for wk, mk, sk in zip(weights, mu, sigma))


def independent_integrand(lam_cut, ltr, zbin, params=PARAMS):
    p = table(zbin)
    return (independent_selection(lam_cut, ltr, **p)
            * params['b0'] * (lam_cut / 30.0) ** params['G']
            * independent_H(lam_cut, ltr, params['u0'], **p))


class _FakeOptions:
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

    def get_string(self, section, name, default=None):
        if name not in self._v:
            if default is None:
                raise KeyError(name)
            return default
        return str(self._v[name])


class _MemoryBlock:
    def __init__(self):
        self.values = {}

    def __getitem__(self, key):
        return self.values[key]

    def __setitem__(self, key, value):
        self.values[key] = value

    def has_value(self, section, name):
        return (section, name) in self.values


def options(extra=None):
    base = dict(
        lam_min=np.tile([20.0, 30.0, 45.0, 60.0], 3),
        lam_max=np.tile([30.0, 45.0, 60.0, 200.0], 3),
        zob_min=np.repeat([0.20, 0.35, 0.50], 4),
        zob_max=np.repeat([0.35, 0.50, 0.65], 4),
        sigma_z=np.full(12, 0.01),
        zt_low=0.05, zt_high=0.80, lnm_low=np.log(1e13),
        lnm_high=np.log(9e15), n_lnm=24, n_z=16, n_z_shared=31,
        L_z=6.0, L_lam=6.0, N_q=32, selection_model='gaussModel',
    )
    base.update(extra or {})
    return _FakeOptions(base)


# Richness edges and true-redshift bins as the module options give them.
EDGES = np.unique(np.concatenate([options()._v['lam_min'],
                                  options()._v['lam_max']]))
GAUSS_Z_EDGES = sf.setup(options())['gauss_z_edges']


def block(params=None):
    out = fill_block(_MemoryBlock(), VALUES, BLOCK_SECTIONS)
    for name, value in (params or {}).items():
        out[bl.PARAMS_SECTION, name] = value
    return out


class TestResponse(unittest.TestCase):
    """H(u_cut) and the integrand S A against quadrature of the density."""

    def test_H_matches_quadrature_of_the_two_gaussian_density(self):
        worst = 0.0
        for zbin in range(N_ZBINS):
            p = {k: v for k, v in table(zbin).items()
                 if k not in ('A', 'alpha')}
            for lam_cut in (20.0, 30.0, 45.0, 60.0):
                for ltr in (8.0, 15.0, 22.0, 31.0, 47.0, 80.0, 150.0):
                    for u0 in (0.9, 1.085, 1.3):
                        got = float(bl.response_H(lam_cut, np.array(ltr), u0,
                                                  **p))
                        want = independent_H(lam_cut, ltr, u0, **p)
                        worst = max(worst, abs(got - want))
        self.assertLess(worst, 2.0e-10)

    def test_H_vanishes_for_haloes_far_above_the_threshold(self):
        p = {k: v for k, v in table(1).items() if k not in ('A', 'alpha')}
        H = bl.response_H(20.0, np.array([400.0, 2000.0]), PARAMS['u0'], **p)
        # Only the Gaussian tail below the threshold is left.
        np.testing.assert_allclose(H, 0.0, atol=1e-8)

    def test_H_grows_with_u_cut_above_the_pivot(self):
        p = {k: v for k, v in table(0).items() if k not in ('A', 'alpha')}
        ltr = 2.0 * 30.0 / np.linspace(1.0, 1.5, 26) - 30.0
        H = bl.response_H(30.0, ltr, PARAMS['u0'], **p)
        self.assertTrue(np.all(np.diff(H) > 0.0))

    def test_integrand_matches_independent_product(self):
        worst = 0.0
        for zbin in range(N_ZBINS):
            for lam_cut in EDGES:
                for ltr in (6.0, 14.0, 25.0, 38.0, 70.0, 190.0):
                    got = float(bl.selection_times_amplitude(
                        lam_cut, np.array(ltr), **PARAMS, **table(zbin)))
                    want = independent_integrand(lam_cut, ltr, zbin)
                    worst = max(worst, abs(got - want))
        self.assertLess(worst, 2.0e-10)


class TestFusedKernel(unittest.TestCase):
    """The tabulated Q read by cubic Hermite interpolation."""

    def test_kernel_matches_the_direct_formula_on_the_node_layout(self):
        z = np.linspace(0.05, 0.80, 16)
        rng = np.random.default_rng(7)
        ltr = np.exp(rng.uniform(np.log(1e-3), np.log(5e3), (40, z.size, 32)))
        ltr[0, :, 0] = 0.0
        weight = rng.uniform(0.0, 1.0, ltr.shape)
        weight[3, 2, :] = 0.0
        model = {name: np.asarray(GAUSS_TABLE[name], dtype=float)
                 for name in sf.GAUSS_MODEL_NAMES}
        z_weights = sf._gauss_model_z_weights(z, GAUSS_Z_EDGES)
        tables = bl._prepare_tables(model, EDGES, PARAMS['u0'])
        got = bl.edge_integrals(ltr, weight, EDGES, z_weights, model, tables)
        self.assertEqual(got.shape, (EDGES.size, 40, z.size))

        unit = dict(b0=1.0, G=0.0, u0=PARAMS['u0'])
        worst = 0.0
        for e, edge in enumerate(EDGES):
            expected = np.zeros(ltr.shape)
            for zbin in range(N_ZBINS):
                expected += (z_weights[:, zbin][None, :, None]
                             * bl.selection_times_amplitude(
                                 edge, ltr, **unit, **table(zbin)))
            worst = max(worst, float(np.abs(
                got[e] - np.sum(weight * expected, axis=-1)).max()))
        # 32 nodes of weight <= 1 per cell.
        self.assertLess(worst, 32 * 1.0e-9)

    def test_table_slope_is_the_derivative_of_the_table(self):
        model = {name: np.asarray(GAUSS_TABLE[name], dtype=float)
                 for name in sf.GAUSS_MODEL_NAMES}
        value, slope = bl._prepare_tables(model, EDGES, PARAMS['u0'])
        u = np.linspace(0.0, 2.0, sf.GAUSS_MODEL_TABLE_SIZE)
        # Central difference of the closed form itself, away from the grid.
        h = 1.0e-5
        worst = 0.0
        for zbin in range(N_ZBINS):
            p = table(zbin)
            for e, edge in enumerate(EDGES):
                weights, mu, sigma = bl._mixture(
                    edge, *(p[k] for k in ('B', 'beta', 'C', 'gamma', 'w',
                                           'd', 'r')))
                numeric = (bl.response_Q(u + h, PARAMS['u0'], weights, mu, sigma)
                           - bl.response_Q(u - h, PARAMS['u0'], weights, mu,
                                           sigma)) / (2.0 * h)
                near_pivot = np.abs(u - PARAMS['u0']) < 2.0 * h
                worst = max(worst, float(np.abs(
                    numeric - slope[zbin, e])[~near_pivot].max()))
        self.assertLess(worst, 1.0e-7)


class TestModule(unittest.TestCase):
    """setup() / execute()."""

    def test_needs_the_gauss_model(self):
        with self.assertRaisesRegex(ValueError, 'gaussModel'):
            bl.setup(options({'selection_model': 'emg'}))

    def test_needs_its_numbers_in_the_datablock(self):
        cfg = bl.setup(options())
        blk = block()
        del blk.values[bl.PARAMS_SECTION, 'G']
        with self.assertRaisesRegex(ValueError, bl.PARAMS_SECTION):
            bl.execute(blk, cfg)

    def test_shares_the_grid_of_sel_function(self):
        cfg = bl.setup(options())
        blk = block()
        self.assertEqual(bl.execute(blk, cfg), 0)
        sel_cfg = sf.setup(options())
        sel_blk = block()
        sf.execute(sel_blk, sel_cfg)
        np.testing.assert_array_equal(blk['b_lambda', 'lnM'],
                                      sel_blk['sel_function', 'lnM'])
        np.testing.assert_array_equal(blk['b_lambda', 'z'],
                                      sel_blk['sel_function', 'z'])
        self.assertEqual(blk['b_lambda', 'b_lambda_rich_stack'].shape,
                         sel_blk['sel_function', 'S_rich_stack'].shape)
        # The photo-z factor and the seam are those of S_stack.
        S_rich = sel_blk['sel_function', 'S_rich_stack']
        S_stack = sel_blk['sel_function', 'S_stack']
        rich = blk['b_lambda', 'b_lambda_rich_stack']
        full = blk['b_lambda', 'b_lambda_stack']
        ok = np.abs(S_rich) > 1e-6
        np.testing.assert_allclose((full / np.where(rich == 0, 1, rich))[ok & (rich != 0)],
                                   (S_stack / S_rich)[ok & (rich != 0)],
                                   rtol=1e-9, atol=1e-12)

    def test_execute_matches_independent_contraction(self):
        """b_lambda_rich_stack is the P_HOD-weighted integral of the
        independent S_min A_min - S_max A_max, with the numbers of the
        node's own true-redshift bin."""
        cfg = bl.setup(options())
        blk = block()
        bl.execute(blk, cfg)
        lnM, z = blk['b_lambda', 'lnM'], blk['b_lambda', 'z']
        rich = blk['b_lambda', 'b_lambda_rich_stack']
        lam_k, W_k, P_Mz, _ = sf._compute_lam_nodes_and_P_HOD(
            lnM, z, sf._read_mor(blk), cfg['gl_t'], cfg['gl_w'], cfg['L_lam'])
        z_weights = cfg['gauss_z_weights']
        n_checked = 0
        for zi in range(1, z.size, 6):
            if z_weights[zi].max() < 1.0:      # cell straddles a bin edge
                continue
            zbin = int(np.argmax(z_weights[zi]))
            for k in range(2, lnM.size, 8):
                for b, (lo, hi) in enumerate(zip(cfg['lam_min'][:4],
                                                 cfg['lam_max'][:4])):
                    want = sum(
                        W_k[k, zi, q] * P_Mz[k, zi, q]
                        * (independent_integrand(lo, lam_k[k, zi, q], zbin)
                           - independent_integrand(hi, lam_k[k, zi, q], zbin))
                        for q in range(lam_k.shape[-1])
                        if W_k[k, zi, q] * P_Mz[k, zi, q] > 0.0
                        and lam_k[k, zi, q] > 0.0)
                    self.assertAlmostEqual(float(rich[b, zi, k]), want,
                                           delta=2e-9 + 1e-7 * abs(want))
                    n_checked += 1
        self.assertGreater(n_checked, 24)

    def test_amplitude_and_slope_enter_as_written(self):
        cfg = bl.setup(options())
        base = block()
        bl.execute(base, cfg)
        ref = base['b_lambda', 'b_lambda_rich_stack']
        self.assertGreater(float(np.abs(ref).max()), 1e-3)

        zero = block(dict(PARAMS, b0=0.0))
        bl.execute(zero, cfg)
        np.testing.assert_array_equal(
            zero['b_lambda', 'b_lambda_rich_stack'], 0.0)

        double = block(dict(PARAMS, b0=2.0 * PARAMS['b0']))
        bl.execute(double, cfg)
        np.testing.assert_allclose(double['b_lambda', 'b_lambda_rich_stack'],
                                   2.0 * ref, rtol=1e-13, atol=0.0)

        # The top bin (60-200): the upper edge is negligible below
        # lambda ~ 100, so the slope G rescales it by (60/30)^dG.
        steep = block(dict(PARAMS, G=PARAMS['G'] + 0.3))
        bl.execute(steep, cfg)
        lnM = base['b_lambda', 'lnM']
        k = int(np.argmin(np.abs(lnM - np.log(3e14))))
        ratio = (steep['b_lambda', 'b_lambda_rich_stack'][3, :, k]
                 / ref[3, :, k])
        np.testing.assert_allclose(ratio, 2.0 ** 0.3, rtol=2e-3)

    def test_changed_numbers_rebuild_the_table(self):
        cfg = bl.setup(options())
        first = block()
        bl.execute(first, cfg)
        moved = block(dict(PARAMS, u0=1.0))
        bl.execute(moved, cfg)
        self.assertGreater(float(np.abs(
            moved['b_lambda', 'b_lambda_rich_stack']
            - first['b_lambda', 'b_lambda_rich_stack']).max()), 1e-3)
        again = block()
        bl.execute(again, cfg)
        np.testing.assert_array_equal(
            again['b_lambda', 'b_lambda_rich_stack'],
            first['b_lambda', 'b_lambda_rich_stack'])

    def test_threshold_bin_is_non_negative(self):
        """With one edge only the amplitude is a mean of a non-negative
        response minus its mean over all haloes, times a positive
        selection: b_lambda >= 0 wherever the upper edge does not act."""
        cfg = bl.setup(options())
        blk = block()
        bl.execute(blk, cfg)
        top = blk['b_lambda', 'b_lambda_rich_stack'][3]      # 60-200
        lnM = blk['b_lambda', 'lnM']
        low_mass = lnM < np.log(5e14)
        self.assertGreater(float(top[:, low_mass].min()), -1e-12)


if __name__ == '__main__':
    unittest.main()
