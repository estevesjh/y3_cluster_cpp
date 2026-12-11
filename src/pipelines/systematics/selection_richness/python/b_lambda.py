"""Tabulate the selection-bias amplitude b_lambda(lnM, z) once per sample.

The uBsel selection bias multiplies the surface density of a halo
of intrinsic richness ``ltr`` that passes the threshold ``lam_cut`` by

    1 + A(lam_cut, ltr, z) B_sel(R),
    A = b0 (lam_cut / 30)^G H(u_cut),      u_cut = 2 lam_cut / (lam_cut + ltr),

with B_sel(R) the radial shape owned by the lensing module (``bsel_model =
uBsel``; one at the aperture radius). Only A depends on the
intrinsic richness, so the richness integral of a bin [lam_min, lam_max)

    int d ltr P_HOD(ltr | M, z) [S_min (1 + A_min B_sel) - S_max (1 + A_max B_sel)]
        = S_i(lnM, z) + b_lambda_i(lnM, z) B_sel(R)

separates into the selection function S_i, which ``sel_function`` already
tabulates, and

    b_lambda_i(lnM, z) = int d ltr P_HOD(ltr | M, z) [S_min A_min - S_max A_max].

This module tabulates b_lambda on the grid of ``sel_function`` so that the
lensing module can keep one (lnM, z) table per bin and apply the radius
afterwards.

H is the mean of max(0, u - u0) over the haloes above the threshold minus
its mean over all host haloes, with the two-Gaussian distribution of
u = 2 lam_ob / (lam_ob + ltr) of ``selection_model = gaussModel``
(weights w_k, means mu_k, widths sigma_k at that threshold, Phi and phi the
normal CDF and density):

    N(v)     = sum_k w_k [(mu_k - u0) Phi(t_k) + sigma_k phi(t_k)],
               t_k = (mu_k - v) / sigma_k
    host(u)  = sum_k w_k Phi((mu_k - u) / sigma_k)
    H(u_cut) = N(max(u_cut, u0)) / host(u_cut) - N(u0)

S = (1 - f_miss) host, so the integrand is the closed form

    S A = (1 - f_miss) b0 (lam_cut / 30)^G Q(u_cut),
    Q(u) = N(max(u, u0)) - N(u0) host(u).

Q depends on the halo only through u_cut, so it is tabulated per
(true-redshift bin, edge) on a uniform u grid and read by cubic Hermite
interpolation, like the host fraction in ``sel_function``.

Requires ``selection_model = gaussModel`` in the selection-function section.
The module has no grid options of its own: it reads the ini section of
``sel_function`` (bins, grid, quadrature, true-redshift bins of the
gaussModel numbers), so the two tables always share one grid.

Reads (ini options):
    b_lambda/sel_function_section   ini section of sel_function
                                    (default 'sel_function')

Reads (datablock):
    cluster_mor/*                           the HOD, as sel_function
    sel_gauss_params/{A, ..., r}_z<k>       the nine gaussModel numbers
    boost_selection_ubsel/{b0, G, u0}
                                            amplitude at lam_cut = 30, its
                                            slope with the threshold, and the
                                            pivot in u (values file)

Writes to datablock (section "b_lambda"):
    lnM                  (n_lnm,)             mass grid of sel_function
    z                    (n_z,)               true-redshift grid of sel_function
    b_lambda_rich_stack  (n_bins, n_z, n_lnm) b_lambda_i, richness factor
                                              alone; the counterpart of
                                              sel_function/S_rich_stack
    b_lambda_stack       (n_bins, n_z, n_lnm) the same times the photo-z
                                              factor S_j(z) and the seam; the
                                              counterpart of S_stack
"""
from __future__ import annotations
import math
from pathlib import Path
import sys
import time
import numpy as np
from cosmosis.datablock import option_section
from numba import njit
from scipy.special import ndtr

for _parent in Path(__file__).resolve().parents:
    if ((_parent / "shared" / "datablock_models.py").is_file()
            and (_parent / "systematics").is_dir()):
        _PIPELINES_DIR = str(_parent)
        break
else:
    raise ImportError("could not locate src/pipelines")
if _PIPELINES_DIR not in sys.path:
    sys.path.insert(0, _PIPELINES_DIR)
from shared import datablock_models as dm
from systematics.selection_richness.python import sel_function as sf


SECTION = 'b_lambda'
PARAMS_SECTION = 'boost_selection_ubsel'
PARAM_NAMES = ('b0', 'G', 'u0')
LAMBDA_PIVOT = 30.0
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_F_MISS_MAX = sf.GAUSS_MODEL_FMISS_MAX
_F_MISS_PIVOT = sf.GAUSS_MODEL_LAMBDA_PIVOT


def _phi(x):
    return _INV_SQRT_2PI * np.exp(-0.5 * x * x)


# ---------------------------------------------------------------------------
# Closed forms
# ---------------------------------------------------------------------------

def _mixture(lam_cut, B, beta, C, gamma, w, d, r):
    """Weights, means and widths of the two Gaussians in u at one threshold."""
    mu_cl, sig_cl, mu_cont, sig_cont = sf._gauss_model_components(
        lam_cut, B, beta, C, gamma, d, r)
    return (np.array([w, 1.0 - w]), np.array([mu_cl, mu_cont]),
            np.array([sig_cl, sig_cont]))


def _partial_mean(v, u0, weights, mu, sigma):
    """N(v): integral of (u - u0) p(u) over u >= v, for v >= u0."""
    v = np.asarray(v, dtype=np.float64)[..., None]
    t = (mu - v) / sigma
    return np.sum(weights * ((mu - u0) * ndtr(t) + sigma * _phi(t)), axis=-1)


def response_Q(u_cut, u0, weights, mu, sigma):
    """Q(u_cut) = host(u_cut) H(u_cut) = N(max(u_cut, u0)) - N(u0) host(u_cut)."""
    u_cut = np.asarray(u_cut, dtype=np.float64)
    host = np.sum(weights * ndtr((mu - u_cut[..., None]) / sigma), axis=-1)
    return (_partial_mean(np.maximum(u_cut, u0), u0, weights, mu, sigma)
            - _partial_mean(u0, u0, weights, mu, sigma) * host)


def response_H(lam_cut, ltr, u0, B, beta, C, gamma, w, d, r):
    """H(u_cut): mean of max(0, u - u0) over the haloes above ``lam_cut``
    minus its mean over all host haloes of intrinsic richness ``ltr``."""
    weights, mu, sigma = _mixture(lam_cut, B, beta, C, gamma, w, d, r)
    u_cut = 2.0 * lam_cut / (lam_cut + np.asarray(ltr, dtype=np.float64))
    host = np.sum(weights * ndtr((mu - u_cut[..., None]) / sigma), axis=-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(host > 0.0,
                        response_Q(u_cut, u0, weights, mu, sigma) / host, 0.0)


def selection_times_amplitude(lam_cut, ltr, b0, G, u0, A, alpha, B, beta, C,
                              gamma, w, d, r):
    """S(>= lam_cut | ltr) A(lam_cut, ltr): the integrand of b_lambda at one
    threshold, evaluated directly (reference for the tabulated kernel)."""
    weights, mu, sigma = _mixture(lam_cut, B, beta, C, gamma, w, d, r)
    u_cut = 2.0 * lam_cut / (lam_cut + np.asarray(ltr, dtype=np.float64))
    return ((1.0 - sf._gauss_model_f_miss(ltr, A, alpha))
            * b0 * (lam_cut / LAMBDA_PIVOT) ** G
            * response_Q(u_cut, u0, weights, mu, sigma))


# ---------------------------------------------------------------------------
# Production evaluation: Q table + fused Numba kernel
# ---------------------------------------------------------------------------

def _prepare_tables(model, lam_edges, u0):
    """Q and dQ/du per (true-redshift bin, edge) on the uniform u grid."""
    n_zbins = model['A'].size
    u = np.linspace(0.0, 2.0, sf.GAUSS_MODEL_TABLE_SIZE)
    value = np.empty((n_zbins, lam_edges.size, u.size))
    slope = np.empty_like(value)
    for zbin in range(n_zbins):
        p = {name: model[name][zbin] for name in sf.GAUSS_MODEL_NAMES}
        for edge_index, edge in enumerate(lam_edges):
            weights, mu, sigma = _mixture(
                edge, p['B'], p['beta'], p['C'], p['gamma'], p['w'], p['d'],
                p['r'])
            density = np.sum(
                weights * _phi((mu - u[:, None]) / sigma) / sigma, axis=-1)
            above = np.sum(
                weights * _phi((mu - u[:, None]) / sigma)
                * (u0 - u[:, None]) / sigma, axis=-1)
            value[zbin, edge_index] = response_Q(u, u0, weights, mu, sigma)
            # dN(max(u, u0))/du vanishes below the pivot and is continuous
            # across it; d host/du = -density.
            slope[zbin, edge_index] = (
                np.where(u > u0, above, 0.0)
                + _partial_mean(u0, u0, weights, mu, sigma) * density)
    return value, slope


def _tables(model, lam_edges, u0, cache):
    """Q tables, rebuilt only when the numbers that enter them change."""
    fingerprint = (b''.join(model[name].tobytes()
                            for name in sf.GAUSS_MODEL_NAMES)
                   + np.float64(u0).tobytes())
    if cache.get('fingerprint') != fingerprint:
        cache['fingerprint'] = fingerprint
        cache['tables'] = _prepare_tables(model, lam_edges, u0)
    return cache['tables']


@njit(cache=False, error_model='numpy')
def _edge_integrals_nb(ltr, weight, lam_edges, z_weights, A, alpha,
                       table, slope, out):
    """out[e, k, zi] = sum_q weight[k, zi, q] (1 - f_miss) Q_e(u_cut), with
    the numbers of each node's true-redshift bin (cell-weighted)."""
    n_lnm, n_z, n_q = ltr.shape
    n_edges = lam_edges.shape[0]
    n_zbins = z_weights.shape[1]
    n_u = table.shape[2]
    du = 2.0 / (n_u - 1)
    inv_du = 1.0 / du
    f_max = _F_MISS_MAX
    pivot = _F_MISS_PIVOT
    for k in range(n_lnm):
        for zi in range(n_z):
            for e in range(n_edges):
                out[e, k, zi] = 0.0
            for q in range(n_q):
                wq = weight[k, zi, q]
                if wq == 0.0:
                    continue
                x = ltr[k, zi, q]
                if x < 0.0:
                    x = 0.0
                log_x = math.log(x / pivot) if x > 0.0 else 0.0
                for b in range(n_zbins):
                    wz = z_weights[zi, b]
                    if wz <= 0.0:
                        continue
                    if x > 0.0:
                        f_miss = A[b] * math.exp(-alpha[b] * log_x)
                    elif alpha[b] > 0.0:
                        f_miss = f_max
                    elif alpha[b] == 0.0:
                        f_miss = A[b]
                    else:
                        f_miss = 0.0
                    if f_miss > f_max:
                        f_miss = f_max
                    found = wq * wz * (1.0 - f_miss)
                    for e in range(n_edges):
                        t = 2.0 * lam_edges[e] / (lam_edges[e] + x) * inv_du
                        i = int(t)
                        if i > n_u - 2:
                            i = n_u - 2
                        s = t - i
                        s1 = 1.0 - s
                        out[e, k, zi] += found * (
                            (1.0 + 2.0 * s) * s1 * s1 * table[b, e, i]
                            + s * s * (3.0 - 2.0 * s) * table[b, e, i + 1]
                            + du * s * s1 * (s1 * slope[b, e, i]
                                             - s * slope[b, e, i + 1]))


def edge_integrals(lam_k, weighted_hod, lam_edges, z_weights, model, tables):
    """int d ltr P_HOD (1 - f_miss) Q_e(u_cut) at every edge, (n_edges, n_lnm, n_z)."""
    out = np.empty((lam_edges.size,) + lam_k.shape[:2], dtype=np.float64)
    _edge_integrals_nb(
        np.ascontiguousarray(lam_k, dtype=np.float64),
        np.ascontiguousarray(weighted_hod, dtype=np.float64),
        np.ascontiguousarray(lam_edges, dtype=np.float64),
        np.ascontiguousarray(z_weights, dtype=np.float64),
        model['A'], model['alpha'], tables[0], tables[1], out)
    return out


def read_params(source):
    """b0, G and u0 from the values file."""
    try:
        return {name: float(source.scalar(PARAMS_SECTION, name))
                for name in PARAM_NAMES}
    except Exception as error:
        raise ValueError(
            f"b_lambda: needs {PARAMS_SECTION}/b0, G and u0 in the datablock; "
            "set them in the values file") from error


def b_lambda_rich(config, phod, model, params, cache=None):
    """b_lambda_i(lnM, z) of every bin, richness factor alone, layout
    (n_bins, n_lnm, n_z)."""
    lam_k, W_k, P_Mz, _ = sf._compute_lam_nodes_and_P_HOD(
        config['lnm_grid'], config['z_grid'], phod, config['gl_t'],
        config['gl_w'], config['L_lam'])
    edges = sf._unique_edges(config['lam_min'], config['lam_max'])
    tables = _tables(model, edges, params['u0'], {} if cache is None else cache)
    integrals = edge_integrals(lam_k, W_k * P_Mz, edges,
                               config['gauss_z_weights'], model, tables)
    integrals *= (params['b0'] * (edges / LAMBDA_PIVOT) ** params['G'])[
        :, None, None]
    lower = np.searchsorted(edges, config['lam_min'])
    upper = np.searchsorted(edges, config['lam_max'])
    return integrals[lower] - integrals[upper]


# ---------------------------------------------------------------------------
# CosmoSIS module entry points
# ---------------------------------------------------------------------------

class _SectionView:
    """Present another ini section as the module's own, so that
    ``sel_function.setup`` parses the selection-function options unchanged."""

    def __init__(self, options, section):
        self._options = options
        self._section = section

    def __getattr__(self, name):
        method = getattr(self._options, name)

        def call(section, *args, **kwargs):
            if section == option_section:
                section = self._section
            return method(section, *args, **kwargs)
        return call


def setup(options):
    try:
        sel_section = options.get_string(
            option_section, 'sel_function_section', default='sel_function')
    except Exception:
        sel_section = 'sel_function'
    config = sf.setup(_SectionView(options, sel_section))
    if config['selection_model'] != 'gaussModel':
        raise ValueError(
            "b_lambda: the uBsel selection bias needs "
            f"selection_model = gaussModel in [{sel_section}], got "
            f"{config['selection_model']!r}")
    config['_b_lambda_cache'] = {}
    # JIT-compile the kernel on arrays typed as in execute().
    one = np.ones(1, dtype=np.float64)
    _edge_integrals_nb(
        np.ones((1, 1, 1)), np.ones((1, 1, 1)), one, np.ones((1, 1)), one,
        one, np.ones((1, 1, 2)), np.ones((1, 1, 2)), np.empty((1, 1, 1)))
    print(f"[b_lambda] uBsel selection-bias amplitude on the grid of "
          f"[{sel_section}]", flush=True)
    return config


def execute(block, config):
    t_start = time.perf_counter()
    source = dm.DataBlockSource(block)
    phod = dm.PHOD.from_source(source)
    model = sf._read_gauss_model(source, config['gauss_z_edges'].size - 1)
    params = read_params(source)
    rich = b_lambda_rich(config, phod, model, params,
                         config['_b_lambda_cache'])

    z_grid = config['z_grid']
    sigma_z = config['sigma_z'][:, None]
    if config.get('sigma_z_evolution', 'constant') == 'one_plus_z':
        sigma_z = sigma_z * (1.0 + z_grid[None, :])
    redshift_selection = sf._S_j(
        z_grid[None, :], config['zob_min'][:, None],
        config['zob_max'][:, None], sigma_z)
    if config.get('seam_weight') is not None:
        redshift_selection = redshift_selection * config['seam_weight'][None, :]

    block[SECTION, 'lnM'] = config['lnm_grid']
    block[SECTION, 'z'] = z_grid
    block[SECTION, 'b_lambda_rich_stack'] = np.ascontiguousarray(
        rich.transpose(0, 2, 1))
    block[SECTION, 'b_lambda_stack'] = np.ascontiguousarray(
        (rich * redshift_selection[:, None, :]).transpose(0, 2, 1))

    dt_ms = 1000.0 * (time.perf_counter() - t_start)
    print(f"[b_lambda] {config['n_bins']} b_lambda tables "
          f"({config['n_lnm']}x{config['n_z_shared']}) — total {dt_ms:.0f} ms",
          flush=True)
    return 0


def cleanup(config):
    return 0
