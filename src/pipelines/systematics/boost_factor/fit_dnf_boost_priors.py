#!/usr/bin/env python3
"""Fit Arwa's McClintock et al. (2019) NFW boost-factor model B(R; rs, b0) to DES DNF Y3 and Y6
P(z)-decomposition boost measurements across all 12 cosmology bins (l=0..3 x z=0..2) and export
a YAML prior specification.

Key conventions handled explicitly:
1. Cosmology bin indexing: DES Y1 redMaPPer cosmology runs use 4 richness bins
   lambda in [20, 30), [30, 45), [45, 60), [60, 200) (l_cosmo = 0..3), which correspond to
   xpipe / Tamas richness indices l_xpipe = l_cosmo + 3 (indices 3..6). Both bin keys (`l{l}_z{z}`)
   and flattened DataVector indices (`ij = 4 * z + l_cosmo`) are recorded.
2. Radial units: xpipe and Tamas 2018 boost files are tabulated in physical Mpc (H0 = 70), whereas
   y3_cluster_cpp (`shear_R_data`, `r_perp`) operates in comoving h^-1 Mpc. Both `logrs_pMpc` and
   `logrs_cMpch = logrs_pMpc + log10(h_fid * (1 + z_eff))` are provided per bin.
3. Full 8x8 jackknife covariance: Perlmutter *_pzboost.dat files contain only diagonal errors, so
   this script reconstructs the full correlated 8x8 jackknife covariance from the leave-one-out
   weighted z histograms (*_pzhist.npz). When the standard a >= 0 bound clamps noisy z2 bins to
   a = 0 across patches (producing singular covariances), the bin is refitted cleanly with
   a >= -0.5 using the same Tamas Gaussian-mean prior.
4. Prior box: logrs_pMpc in [-1.0, 1.0] (matching Arwa's bf_values_all_bins.ini) and logb0 in
   [-3.0, 1.0] (widened below -1.0 so z1/z2 amplitudes b0 < 0.1 are not clipped).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import emcee
import numpy as np
from scipy import optimize
from scipy.special import erf
import yaml

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from bf_likelihood_improved import (  # noqa: E402
    boost_factor_model,
    compute_likelihood_standalone,
)

# ---------------------------------------------------------------------------
# Bin definitions & unit conversion constants
# ---------------------------------------------------------------------------
N_LAMBDA_COSMO = 4
N_Z_COSMO = 3
XPIPE_L_OFFSET = 3
N_RADIAL_FIT = 8  # xpipe rbin 3..10: R_phys ~ 0.165 .. 4.03 pMpc (same as Arwa n_points=8)

LAMBDA_EDGES_COSMO = [(20, 30), (30, 45), (45, 60), (60, 200)]
Z_EDGES_COSMO = [(0.20, 0.35), (0.35, 0.50), (0.50, 0.65)]

# Effective cluster redshifts inverted from dv_y1_real.npz `shear_R_data / rr_phys[5:11] / 0.70 - 1`
H_FID = 0.70
Z_EFF_BINS = {
    (0, 0): 0.2750, (1, 0): 0.2751, (2, 0): 0.2745, (3, 0): 0.2735,
    (0, 1): 0.4251, (1, 1): 0.4258, (2, 1): 0.4253, (3, 1): 0.4248,
    (0, 2): 0.5755, (1, 2): 0.5738, (2, 2): 0.5747, (3, 2): 0.5735,
}

# P(z)-decomposition settings (exact mirror of xpipe pz_boost_fit.py)
WKEY = "H_wr"
RFIT = np.arange(3, 14)
RREF = 14
MU_PRIOR = {0: (0.30, 0.55), 1: (0.40, 0.60), 2: (0.50, 0.75)}

# Sampling box in (log10(rs / pMpc), log10(b0))
LOGRS_BOUNDS_PMPC = (-1.0, 1.0)
LOGB0_BOUNDS = (-3.0, 1.0)

CATALOG_SPECS = {
    "y3dnf": {
        "group": "dnf_y3",
        "description": "DES Y1 redMaPPer x Y3 Metacal + Y3 DNF (ZMC_SOF, Tamas mu prior)",
        "kind": "pzhist",
        "fit_prefix": "y3dnfznp",
        "has_znp_dat": True,
    },
    "y1d3": {
        "group": "dnf_y3_common_footprint",
        "description": "DES Y1 redMaPPer x Y1 Metacal + Y3 Gold DNF common footprint (Tamas mu prior)",
        "kind": "pzhist",
        "fit_prefix": "y1d3znp",
        "has_znp_dat": True,
    },
    "y3d3": {
        "group": "dnf_y3_common_footprint",
        "description": "DES Y1 redMaPPer x Y3 Metacal + Y3 Gold DNF common footprint (Tamas mu prior)",
        "kind": "pzhist",
        "fit_prefix": "y3d3znp",
        "has_znp_dat": True,
    },
    "y1g6p": {
        "group": "dnf_y6",
        "description": "DES Y1 redMaPPer x Y1 Metacal + Y6 Gold 2.2 DNF fallback (Tamas mu prior)",
        "kind": "pzhist",
        "fit_prefix": "y1g6pznp",
        "has_znp_dat": True,
    },
    "y3g6p": {
        "group": "dnf_y6",
        "description": "DES Y1 redMaPPer x Y3 Metacal + Y6 Gold 2.2 DNF fallback (Tamas mu prior)",
        "kind": "pzhist",
        "fit_prefix": "y3g6pznp",
        "has_znp_dat": True,
    },
    "y6": {
        "group": "dnf_y6",
        "description": "DES Y1 redMaPPer x Y6 Metadetect + Y6 Gold DNF (DNF_ZN refit with Tamas mu prior)",
        "kind": "pzhist",
        "fit_prefix": "y6zn",
        "has_znp_dat": False,  # Perlmutter fit_zn lacked --mu-prior; refit cleanly here
    },
    "y1_bpz_tamas": {
        "group": "reference_y1_bpz",
        "description": "DES Y1 redMaPPer x Y1 Metacal + BPZ full PDFs (McClintock+19 / Tamas 2018)",
        "kind": "tamas_dat",
        "fit_prefix": None,
        "has_znp_dat": False,
    },
}


def _r5(x: float) -> float:
    return round(float(x), 5)


def _r6g(x: float) -> float:
    return float(f"{float(x):.6g}")


# ---------------------------------------------------------------------------
# P(z)-decomposition jackknife reconstruction (matches Perlmutter pz_boost_fit.py)
# ---------------------------------------------------------------------------
def _gauss_bins(zedges: np.ndarray, mu: float, sig: float) -> np.ndarray:
    cdf = 0.5 * (1.0 + erf((zedges - mu) / (np.sqrt(2.0) * sig)))
    prob = np.diff(cdf)
    return prob / max(float(prob.sum()), 1e-300)


def _fit_patch(
    P: np.ndarray,
    Pref: np.ndarray,
    zedges: np.ndarray,
    mu_bounds: tuple[float, float],
    a_min: float = 0.0,
) -> np.ndarray | None:
    def resid(x: np.ndarray) -> np.ndarray:
        g = _gauss_bins(zedges, x[0], x[1])
        return (x[2:, None] * g[None, :] + (1.0 - x[2:, None]) * Pref[None, :] - P).ravel()

    mu0 = 0.5 * (mu_bounds[0] + mu_bounds[1])
    a0 = 0.05 if a_min < 0.0 else 0.5
    x0 = np.concatenate(([mu0, 0.1], np.full(len(P), a0)))
    lo = np.concatenate(([mu_bounds[0], 1e-4], np.full(len(P), a_min)))
    hi = np.concatenate(([mu_bounds[1], np.inf], np.ones(len(P))))
    res = optimize.least_squares(resid, x0, bounds=(lo, hi))
    return res.x if res.success else None


def _run_jk_pz_fits(
    H: np.ndarray,
    zedges: np.ndarray,
    mu_bounds: tuple[float, float],
    a_min: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tot = H.sum(1)
    has = H.sum(0)[:, list(RFIT) + [RREF]].min(1) > 0
    pars_list = []
    for k in np.where(has)[0]:
        loo = tot - H[:, k, :]
        P = loo[:, RFIT].T
        P = P / P.sum(1, keepdims=True)
        Pref = loo[:, RREF] / loo[:, RREF].sum()
        xk = _fit_patch(P, Pref, zedges, mu_bounds, a_min=a_min)
        if xk is not None:
            pars_list.append(xk)
    pars = np.asarray(pars_list, dtype=float)
    n_jk = len(pars)
    if n_jk < N_RADIAL_FIT + 3:
        raise RuntimeError(f"Insufficient valid jackknife patches: n_jk={n_jk}")
    a_k = pars[:, 2 : 2 + N_RADIAL_FIT]
    a_mean = a_k.mean(axis=0)
    delta = a_k - a_mean
    cov = (delta.T @ delta) * (n_jk - 1.0) / n_jk
    cov = 0.5 * (cov + cov.T)
    return 1.0 + a_mean, cov, a_k, pars[:, :2]


def load_bin_boost_data(
    data_root: Path,
    catalog: str,
    l_cosmo: int,
    z_bin: int,
) -> dict[str, Any]:
    """Load or reconstruct 8-point B(R) data vector and 8x8 covariance for one (catalog, l, z) bin."""
    spec = CATALOG_SPECS[catalog]
    xpipe_l = l_cosmo + XPIPE_L_OFFSET

    if spec["kind"] == "tamas_dat":
        tamas_dir = data_root / "y1_bpz_tamas"
        dfile = tamas_dir / f"full-unblind-v2-mcal-zmix_y1clust_l{xpipe_l}_z{z_bin}_zpdf_boost.dat"
        cfile = tamas_dir / f"full-unblind-v2-mcal-zmix_y1clust_l{xpipe_l}_z{z_bin}_zpdf_boost_cov.dat"
        dat = np.loadtxt(dfile)
        cov_full = np.loadtxt(cfile)
        R_pMpc = np.asarray(dat[:N_RADIAL_FIT, 0], dtype=float)
        B_data = np.asarray(dat[:N_RADIAL_FIT, 1], dtype=float)
        cov = 0.5 * (cov_full[:N_RADIAL_FIT, :N_RADIAL_FIT] + cov_full[:N_RADIAL_FIT, :N_RADIAL_FIT].T)
        eigs = np.linalg.eigvalsh(cov)
        return {
            "R_pMpc": R_pMpc,
            "B_data": B_data,
            "cov": cov,
            "pz_fit_mode": "tamas_full_bpz_pdf",
            "clamped_r_indices_under_a0": [],
            "n_jk": None,
            "cov_cond": float(eigs.max() / max(eigs.min(), 1e-30)),
            "dat_parity_max_diff": None,
        }

    cat_dir = data_root / catalog
    hfile = cat_dir / "hist" / f"fullrepro_qbin-{z_bin}-{xpipe_l}_pzhist.npz"
    bfile = cat_dir / "boostnpz" / f"fullrepro_qbin-{z_bin}-{xpipe_l}_wboost_sub.npz"

    with np.load(hfile) as hnpz:
        H = np.asarray(hnpz[WKEY], dtype=float)
        zedges = np.asarray(hnpz["zedges"], dtype=float)
    with np.load(bfile) as bnpz:
        rr = np.asarray(bnpz["rr"], dtype=float)
    R_pMpc = rr[RFIT[:N_RADIAL_FIT]]

    mu_bounds = (0.40, 0.53) if (xpipe_l, z_bin) == (6, 1) else MU_PRIOR[z_bin]

    # Step A: Exact pz_boost_fit.py mode (a >= 0) + parity check against Perlmutter fit_znp
    B0, cov0, a_k0, _ = _run_jk_pz_fits(H, zedges, mu_bounds, a_min=0.0)
    err0 = np.sqrt(np.clip(np.diag(cov0), 0.0, None))
    n_jk = int(a_k0.shape[0])

    dat_parity_max_diff = None
    if spec["has_znp_dat"]:
        pfile = cat_dir / "fit" / f"{spec['fit_prefix']}_l{xpipe_l}_z{z_bin}_pzboost.dat"
        dat = np.loadtxt(pfile)
        diff_b = float(np.max(np.abs(B0 - dat[:N_RADIAL_FIT, 1])))
        diff_e = float(np.max(np.abs(err0 - dat[:N_RADIAL_FIT, 2])))
        dat_parity_max_diff = max(diff_b, diff_e)
        if dat_parity_max_diff >= 1e-4:
            raise AssertionError(
                f"Parity mismatch for {catalog} l{l_cosmo}_z{z_bin} (xpipe l{xpipe_l}): "
                f"diff_b={diff_b:.2e}, diff_e={diff_e:.2e}"
            )

    clamped_idx = [
        int(i)
        for i in range(N_RADIAL_FIT)
        if err0[i] < 5e-4 or float(np.mean(a_k0[:, i] < 1e-5)) > 0.5
    ]
    eigs0 = np.linalg.eigvalsh(cov0)
    cond0 = float(eigs0.max() / max(eigs0.min(), 1e-30)) if eigs0.min() > 0 else float("inf")

    if len(clamped_idx) == 0 and eigs0.min() > 1e-12 and cond0 < 1e6:
        return {
            "R_pMpc": R_pMpc,
            "B_data": B0,
            "cov": cov0,
            "pz_fit_mode": "clamped_a>=0",
            "clamped_r_indices_under_a0": clamped_idx,
            "n_jk": n_jk,
            "cov_cond": cond0,
            "dat_parity_max_diff": dat_parity_max_diff,
        }

    # Step B: Unclamped refit (a >= -0.5) when a >= 0 hits the zero floor
    Bu, covu, a_ku, _ = _run_jk_pz_fits(H, zedges, mu_bounds, a_min=-0.5)
    eigsu = np.linalg.eigvalsh(covu)
    if eigsu.min() <= 0.0:
        raise RuntimeError(
            f"Covariance still non-positive-definite under a>=-0.5 for {catalog} l{l_cosmo}_z{z_bin}: "
            f"min_eig={eigsu.min():.3e}"
        )
    condu = float(eigsu.max() / eigsu.min())
    if condu >= 1e6:
        raise RuntimeError(
            f"Covariance ill-conditioned under a>=-0.5 for {catalog} l{l_cosmo}_z{z_bin}: cond={condu:.2e}"
        )
    return {
        "R_pMpc": R_pMpc,
        "B_data": Bu,
        "cov": covu,
        "pz_fit_mode": "unclamped_a>=-0.5",
        "clamped_r_indices_under_a0": clamped_idx,
        "n_jk": int(a_ku.shape[0]),
        "cov_cond": condu,
        "dat_parity_max_diff": dat_parity_max_diff,
    }


# ---------------------------------------------------------------------------
# MAP + 2D emcee Posterior Fitter (using Arwa's boost_factor_model)
# ---------------------------------------------------------------------------
def _fit_bin_task(args: tuple[str, str, int, int, int, int, int]) -> tuple[str, int, int, dict[str, Any], dict[str, Any]]:
    data_root_str, catalog, l_cosmo, z_bin, n_walkers, n_steps, n_burn = args
    data_root = Path(data_root_str)
    loaded = load_bin_boost_data(data_root, catalog, l_cosmo, z_bin)

    R_pMpc = loaded["R_pMpc"]
    B_data = loaded["B_data"]
    cov = loaded["cov"]
    inv_cov = np.linalg.inv(cov)
    B_err = np.sqrt(np.diag(cov))
    snr_per_pt = (B_data - 1.0) / np.maximum(B_err, 1e-12)
    max_snr = float(np.max(snr_per_pt))

    scale_p_to_c = H_FID * (1.0 + Z_EFF_BINS[(l_cosmo, z_bin)])
    shift_log_p_to_c = math.log10(scale_p_to_c)
    R_cMpch = R_pMpc * scale_p_to_c

    lo_rs, hi_rs = LOGRS_BOUNDS_PMPC
    lo_b0, hi_b0 = LOGB0_BOUNDS

    def chi2_of(theta: np.ndarray) -> float:
        logrs, logb0 = float(theta[0]), float(theta[1])
        if not (lo_rs <= logrs <= hi_rs and lo_b0 <= logb0 <= hi_b0):
            return 1e30
        B_mod = boost_factor_model(R_pMpc, 10.0**logrs, 10.0**logb0)
        diff = B_mod - B_data
        return float(diff @ (inv_cov @ diff))

    # Stage 1: Coarse 41x41 grid + bounded L-BFGS-B + Nelder-Mead polish
    grid_rs = np.linspace(lo_rs, hi_rs, 41)
    grid_b0 = np.linspace(lo_b0, hi_b0, 41)
    grid_pts = []
    for gr in grid_rs:
        for gb in grid_b0:
            c2 = chi2_of(np.array([gr, gb]))
            grid_pts.append((c2, gr, gb))
    grid_pts.sort(key=lambda t: t[0])

    best_x = np.array([grid_pts[0][1], grid_pts[0][2]], dtype=float)
    best_chi2 = float(grid_pts[0][0])

    for _, gr, gb in grid_pts[:5]:
        x_start = np.array([gr, gb], dtype=float)
        res_b = optimize.minimize(
            chi2_of,
            x0=x_start,
            method="L-BFGS-B",
            bounds=[LOGRS_BOUNDS_PMPC, LOGB0_BOUNDS],
            options={"ftol": 1e-12, "gtol": 1e-10},
        )
        x_cand = np.clip(res_b.x, [lo_rs, lo_b0], [hi_rs, hi_b0])
        res_nm = optimize.minimize(
            chi2_of,
            x0=x_cand,
            method="Nelder-Mead",
            options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 4000},
        )
        if res_nm.fun < best_chi2 and lo_rs <= res_nm.x[0] <= hi_rs and lo_b0 <= res_nm.x[1] <= hi_b0:
            best_chi2 = float(res_nm.fun)
            best_x = np.asarray(res_nm.x, dtype=float)
        elif res_b.fun < best_chi2:
            best_chi2 = float(res_b.fun)
            best_x = x_cand

    # Parity check against Arwa's exact compute_likelihood_standalone()
    logL_check, chi2_check, _ = compute_likelihood_standalone(
        R_pMpc, B_data, cov, 10.0 ** float(best_x[0]), 10.0 ** float(best_x[1])
    )
    if abs(chi2_check - best_chi2) > 1e-9 or abs(logL_check + 0.5 * best_chi2) > 1e-9:
        raise AssertionError(
            f"Likelihood parity failure for {catalog} l{l_cosmo}_z{z_bin}: "
            f"{chi2_check} vs {best_chi2}"
        )

    # Stage 2: 2D emcee MCMC over uniform box [-1, 1] x [-3, 1]
    def log_prob(theta: np.ndarray) -> float:
        logrs, logb0 = float(theta[0]), float(theta[1])
        if not (lo_rs <= logrs <= hi_rs and lo_b0 <= logb0 <= hi_b0):
            return -np.inf
        B_mod = boost_factor_model(R_pMpc, 10.0**logrs, 10.0**logb0)
        diff = B_mod - B_data
        return -0.5 * float(diff @ (inv_cov @ diff))

    seed = (abs(hash(catalog)) % 100000) * 100 + l_cosmo * 10 + z_bin
    rng = np.random.default_rng(seed)

    p0 = np.zeros((n_walkers, 2), dtype=float)
    n_tight = n_walkers - 4
    p0[:n_tight, 0] = best_x[0] + rng.normal(0.0, 0.03, size=n_tight)
    p0[:n_tight, 1] = best_x[1] + rng.normal(0.0, 0.05, size=n_tight)
    sig_wide = (0.25, 0.40) if max_snr < 3.0 else (0.12, 0.20)
    p0[n_tight:, 0] = best_x[0] + rng.normal(0.0, sig_wide[0], size=4)
    p0[n_tight:, 1] = best_x[1] + rng.normal(0.0, sig_wide[1], size=4)
    p0[:, 0] = np.clip(p0[:, 0], lo_rs + 1e-4, hi_rs - 1e-4)
    p0[:, 1] = np.clip(p0[:, 1], lo_b0 + 1e-4, hi_b0 - 1e-4)

    sampler = emcee.EnsembleSampler(n_walkers, 2, log_prob)
    sampler.run_mcmc(p0, n_steps, progress=False)

    accept_frac = float(np.mean(sampler.acceptance_fraction))
    try:
        tau = sampler.get_autocorr_time(discard=n_burn, quiet=True)
        tau_max = float(np.max(tau))
    except Exception:
        tau_max = float("nan")

    chain_p = sampler.get_chain(discard=n_burn, flat=True)
    logrs_p_samples = chain_p[:, 0]
    logb0_samples = chain_p[:, 1]
    logrs_c_samples = logrs_p_samples + shift_log_p_to_c

    cov_p = np.cov(chain_p, rowvar=False)
    corr = float(cov_p[0, 1] / np.sqrt(cov_p[0, 0] * cov_p[1, 1]))

    rs_p_samples = 10.0**logrs_p_samples
    rs_c_samples = 10.0**logrs_c_samples
    b0_samples = 10.0**logb0_samples

    def _stats(arr: np.ndarray, map_val: float) -> dict[str, float]:
        q16, q50, q84 = np.percentile(arr, [16.0, 50.0, 84.0])
        return {
            "mean": _r5(np.mean(arr)),
            "std": _r5(np.std(arr)),
            "median": _r5(q50),
            "q16": _r5(q16),
            "q84": _r5(q84),
            "map": _r5(map_val),
        }

    logrs_p_stats = _stats(logrs_p_samples, float(best_x[0]))
    logrs_p_stats["bounds"] = [float(lo_rs), float(hi_rs)]

    logrs_c_stats = _stats(logrs_c_samples, float(best_x[0] + shift_log_p_to_c))
    logrs_c_stats["bounds"] = [_r5(lo_rs + shift_log_p_to_c), _r5(hi_rs + shift_log_p_to_c)]

    logb0_stats = _stats(logb0_samples, float(best_x[1]))
    logb0_stats["bounds"] = [float(lo_b0), float(hi_b0)]

    rs_p_stats = _stats(rs_p_samples, 10.0 ** float(best_x[0]))
    rs_c_stats = _stats(rs_c_samples, 10.0 ** float(best_x[0] + shift_log_p_to_c))
    b0_stats = _stats(b0_samples, 10.0 ** float(best_x[1]))
    b0_stats["upper_95"] = _r5(np.percentile(b0_samples, 95.0))

    dof = N_RADIAL_FIT - 2
    chi2_red = best_chi2 / dof
    n_jk = loaded["n_jk"]
    hartlap = float((n_jk - N_RADIAL_FIT - 2.0) / (n_jk - 1.0)) if n_jk is not None else None
    is_weak = bool(max_snr < 2.0 or float(np.percentile(logb0_samples, 16.0)) < -2.6)

    # CosmoSIS helper blocks
    def _cosmosis_bounds(stats: dict[str, float]) -> dict[str, str]:
        lo_b, hi_b = stats["bounds"]
        mn, sd = stats["mean"], stats["std"]
        return {
            f"logrs_l{l_cosmo}_z{z_bin}_values": f"{lo_b:.4f} {mn:.4f} {hi_b:.4f}",
            f"logrs_l{l_cosmo}_z{z_bin}_prior": f"gaussian {mn:.5f} {sd:.5f}",
        }

    def _cosmosis_b0_bounds(stats: dict[str, float]) -> dict[str, str]:
        lo_b, hi_b = stats["bounds"]
        mn, sd = stats["mean"], stats["std"]
        return {
            f"logb0_l{l_cosmo}_z{z_bin}_values": f"{lo_b:.4f} {mn:.4f} {hi_b:.4f}",
            f"logb0_l{l_cosmo}_z{z_bin}_prior": f"gaussian {mn:.5f} {sd:.5f}",
        }

    cosmo_ready_c = {**_cosmosis_bounds(logrs_c_stats), **_cosmosis_b0_bounds(logb0_stats)}
    cosmo_ready_p = {**_cosmosis_bounds(logrs_p_stats), **_cosmosis_b0_bounds(logb0_stats)}

    # Model predictions (MAP + posterior quantiles across subsample of 2000 draws for plot band)
    sub_idx = rng.choice(len(chain_p), size=min(2000, len(chain_p)), replace=False)
    r_dense_p = np.logspace(math.log10(R_pMpc[0] * 0.85), math.log10(R_pMpc[-1] * 1.15), 80)
    B_draws = np.array(
        [boost_factor_model(R_pMpc, 10.0**th[0], 10.0**th[1]) for th in chain_p[sub_idx]]
    )
    B_dense_draws = np.array(
        [boost_factor_model(r_dense_p, 10.0**th[0], 10.0**th[1]) for th in chain_p[sub_idx]]
    )
    B_map = boost_factor_model(R_pMpc, 10.0 ** float(best_x[0]), 10.0 ** float(best_x[1]))
    B_dense_map = boost_factor_model(r_dense_p, 10.0 ** float(best_x[0]), 10.0 ** float(best_x[1]))

    yaml_entry = {
        "cosmo_ij": int(z_bin * N_LAMBDA_COSMO + l_cosmo),
        "xpipe_bin": f"l{l_cosmo + XPIPE_L_OFFSET}_z{z_bin}",
        "lambda_range": list(LAMBDA_EDGES_COSMO[l_cosmo]),
        "z_range": list(Z_EDGES_COSMO[z_bin]),
        "z_eff": _r5(Z_EFF_BINS[(l_cosmo, z_bin)]),
        "logrs_pMpc": logrs_p_stats,
        "logrs_cMpch": logrs_c_stats,
        "logb0": logb0_stats,
        "corr_logrs_logb0": _r5(corr),
        "cov_logrs_logb0": [[_r6g(cov_p[0, 0]), _r6g(cov_p[0, 1])], [_r6g(cov_p[1, 0]), _r6g(cov_p[1, 1])]],
        "linear": {
            "rs_pMpc": rs_p_stats,
            "rs_cMpch": rs_c_stats,
            "b0": b0_stats,
        },
        "cosmosis_cMpch": cosmo_ready_c,
        "cosmosis_pMpc": cosmo_ready_p,
        "diagnostics": {
            "pz_fit_mode": loaded["pz_fit_mode"],
            "clamped_r_indices_under_a0": loaded["clamped_r_indices_under_a0"],
            "n_jk": int(n_jk) if n_jk is not None else None,
            "hartlap_factor": _r5(hartlap) if hartlap is not None else None,
            "cov_cond": _r6g(loaded["cov_cond"]),
            "chi2_map": _r5(best_chi2),
            "dof": int(dof),
            "chi2_red": _r5(chi2_red),
            "max_snr": _r5(max_snr),
            "is_weak_signal": bool(is_weak),
            "mcmc_accept_frac": _r5(accept_frac),
            "mcmc_tau_max": _r5(tau_max) if np.isfinite(tau_max) else None,
        },
    }

    diag_entry = {
        **yaml_entry,
        "R_pMpc": [float(v) for v in R_pMpc],
        "R_cMpch": [float(v) for v in R_cMpch],
        "B_data": [float(v) for v in B_data],
        "B_err": [float(v) for v in B_err],
        "cov_B": cov.tolist(),
        "B_model_map": [float(v) for v in B_map],
        "B_model_q16": [float(v) for v in np.percentile(B_draws, 16.0, axis=0)],
        "B_model_q84": [float(v) for v in np.percentile(B_draws, 84.0, axis=0)],
        "R_dense_pMpc": [float(v) for v in r_dense_p],
        "B_dense_map": [float(v) for v in B_dense_map],
        "B_dense_q16": [float(v) for v in np.percentile(B_dense_draws, 16.0, axis=0)],
        "B_dense_q84": [float(v) for v in np.percentile(B_dense_draws, 84.0, axis=0)],
    }

    return catalog, l_cosmo, z_bin, yaml_entry, diag_entry


def _load_bin_task(args: tuple[str, str, int, int]) -> tuple[str, int, int, dict[str, Any]]:
    data_root_str, catalog, l_cosmo, z_bin = args
    loaded = load_bin_boost_data(Path(data_root_str), catalog, l_cosmo, z_bin)
    return catalog, l_cosmo, z_bin, loaded


def export_boost_bundles(
    export_dir: Path,
    catalogs: list[str],
    per_bin_data: dict[tuple[str, int, int], dict[str, Any]],
) -> None:
    """Write boost_data_<catalog>.npz bundles with (12, 8) R/B_data and full (12, 8, 8) cov_B."""
    export_dir.mkdir(parents=True, exist_ok=True)
    n_bins = N_LAMBDA_COSMO * N_Z_COSMO
    for cat in catalogs:
        R_pMpc = np.zeros((n_bins, N_RADIAL_FIT), dtype=np.float64)
        R_cMpch = np.zeros((n_bins, N_RADIAL_FIT), dtype=np.float64)
        B_data = np.zeros((n_bins, N_RADIAL_FIT), dtype=np.float64)
        cov_B = np.zeros((n_bins, N_RADIAL_FIT, N_RADIAL_FIT), dtype=np.float64)
        z_eff = np.zeros(n_bins, dtype=np.float64)
        bin_labels = []
        pz_fit_modes = []
        for z_bin in range(N_Z_COSMO):
            for l_cosmo in range(N_LAMBDA_COSMO):
                ij = z_bin * N_LAMBDA_COSMO + l_cosmo
                entry = per_bin_data[(cat, l_cosmo, z_bin)]
                zeff = float(Z_EFF_BINS[(l_cosmo, z_bin)])
                rp = np.asarray(entry["R_pMpc"], dtype=np.float64)
                bd = np.asarray(entry["B_data"], dtype=np.float64)
                cb = np.asarray(entry["cov_B"] if "cov_B" in entry else entry["cov"], dtype=np.float64)
                R_pMpc[ij] = rp
                R_cMpch[ij] = rp * (H_FID * (1.0 + zeff))
                B_data[ij] = bd
                cov_B[ij] = cb
                z_eff[ij] = zeff
                bin_labels.append(f"l{l_cosmo}_z{z_bin}")
                mode = entry["diagnostics"]["pz_fit_mode"] if "diagnostics" in entry else entry["pz_fit_mode"]
                pz_fit_modes.append(str(mode))

        out_path = export_dir / f"boost_data_{cat}.npz"
        np.savez(
            out_path,
            R_pMpc=R_pMpc,
            R_cMpch=R_cMpch,
            B_data=B_data,
            cov_B=cov_B,
            z_eff=z_eff,
            bin_labels=np.asarray(bin_labels),
            pz_fit_mode=np.asarray(pz_fit_modes),
            catalog=np.asarray(cat),
            description=np.asarray(CATALOG_SPECS[cat]["description"]),
        )
        print(f"Exported boost bundle to {out_path}")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Root directory containing staged DNF and Tamas boost files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("paper_baseline/boost_priors_dnf.yaml"),
        help="Output YAML path for per-bin priors.",
    )
    parser.add_argument(
        "--diagnostics-json",
        type=Path,
        default=None,
        help="Optional output JSON path with radial profiles & posterior curves for plotting.",
    )
    parser.add_argument(
        "--export-boost-dir",
        type=Path,
        default=None,
        help="Optional directory to write boost_data_<catalog>.npz bundles with full 8x8 covariances.",
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Only reconstruct 8x8 boost data/covariances and export .npz bundles (skip MCMC & YAML).",
    )
    parser.add_argument(
        "--catalogs",
        type=str,
        default="y3dnf,y1d3,y3d3,y1g6p,y3g6p,y6,y1_bpz_tamas",
        help="Comma-separated list of catalogs to fit.",
    )
    parser.add_argument("--nproc", type=int, default=8, help="Worker processes.")
    parser.add_argument("--n-walkers", type=int, default=32, help="emcee walkers.")
    parser.add_argument("--n-steps", type=int, default=6000, help="emcee steps.")
    parser.add_argument("--n-burn", type=int, default=1500, help="emcee burn-in steps.")
    args = parser.parse_args()

    catalogs = [c.strip() for c in args.catalogs.split(",") if c.strip()]
    for c in catalogs:
        if c not in CATALOG_SPECS:
            raise ValueError(f"Unknown catalog '{c}'. Valid: {list(CATALOG_SPECS.keys())}")

    if args.export_only:
        if args.export_boost_dir is None:
            raise ValueError("--export-only requires --export-boost-dir")
        load_tasks = [
            (str(args.data_root), cat, l_cosmo, z_bin)
            for cat in catalogs
            for z_bin in range(N_Z_COSMO)
            for l_cosmo in range(N_LAMBDA_COSMO)
        ]
        print(f"Reconstructing 8x8 boost data & covariances for {len(load_tasks)} bins with nproc={args.nproc}...")
        if args.nproc > 1:
            with ProcessPoolExecutor(max_workers=args.nproc) as pool:
                load_results = list(pool.map(_load_bin_task, load_tasks))
        else:
            load_results = [_load_bin_task(t) for t in load_tasks]
        per_bin = {(cat, l_c, z_b): dat for cat, l_c, z_b, dat in load_results}
        export_boost_bundles(args.export_boost_dir, catalogs, per_bin)
        return

    tasks = []
    for cat in catalogs:
        for z_bin in range(N_Z_COSMO):
            for l_cosmo in range(N_LAMBDA_COSMO):
                tasks.append((str(args.data_root), cat, l_cosmo, z_bin, args.n_walkers, args.n_steps, args.n_burn))

    print(f"Running Arwa boost-factor fits across {len(tasks)} bins ({len(catalogs)} catalogs) with nproc={args.nproc}...")
    if args.nproc > 1:
        with ProcessPoolExecutor(max_workers=args.nproc) as pool:
            results = list(pool.map(_fit_bin_task, tasks))
    else:
        results = [_fit_bin_task(t) for t in tasks]

    yaml_doc: dict[str, Any] = {
        "metadata": {
            "model": "McClintock+19 NFW boost factor (Arwa bf_likelihood_improved.py)",
            "formula": "B(R; rs, b0) = 1 + b0 * (1 - F(x)) / (x^2 - 1), x = R / rs; B(x=1) = 1 + b0/3",
            "source_module": "src/pipelines/systematics/boost_factor/bf_likelihood_improved.py",
            "reference_repo": "https://github.com/arwa-mq/Boost_factor_cosmosis",
            "r_fit_bins_xpipe_indices": [int(i) for i in RFIT[:N_RADIAL_FIT]],
            "r_fit_range_pMpc": [0.1654, 4.0273],
            "fiducial_h0": float(H_FID),
            "unit_conversion": "logrs_cMpch = logrs_pMpc + log10(0.70 * (1 + z_eff))",
            "bin_ordering_note": "Cosmology bins l0..l3 correspond to xpipe l3..l6 (lambda >= 20); cosmo_ij = 4*z + l.",
            "prior_box_pMpc": {
                "logrs_pMpc": list(LOGRS_BOUNDS_PMPC),
                "logb0": list(LOGB0_BOUNDS),
            },
            "mcmc": {
                "sampler": "emcee",
                "n_walkers": int(args.n_walkers),
                "n_steps": int(args.n_steps),
                "n_burn": int(args.n_burn),
                "n_post_samples": int(args.n_walkers * (args.n_steps - args.n_burn)),
            },
        },
        "catalogs": {},
    }
    diag_doc: dict[str, Any] = {"metadata": yaml_doc["metadata"], "catalogs": {}}

    for cat in catalogs:
        spec = CATALOG_SPECS[cat]
        cat_meta = {
            "group": spec["group"],
            "description": spec["description"],
            "bins": {},
        }
        yaml_doc["catalogs"][cat] = cat_meta
        diag_doc["catalogs"][cat] = {
            "group": spec["group"],
            "description": spec["description"],
            "bins": {},
        }

    per_bin_diag: dict[tuple[str, int, int], dict[str, Any]] = {}
    for cat, l_cosmo, z_bin, y_entry, d_entry in results:
        bkey = f"l{l_cosmo}_z{z_bin}"
        yaml_doc["catalogs"][cat]["bins"][bkey] = y_entry
        diag_doc["catalogs"][cat]["bins"][bkey] = d_entry
        per_bin_diag[(cat, l_cosmo, z_bin)] = d_entry

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        yaml.safe_dump(yaml_doc, f, sort_keys=False, default_flow_style=False)
    print(f"Wrote YAML priors to {args.output}")

    if args.diagnostics_json is not None:
        args.diagnostics_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.diagnostics_json, "w") as f:
            json.dump(diag_doc, f, indent=1)
        print(f"Wrote diagnostics JSON to {args.diagnostics_json}")

    if args.export_boost_dir is not None:
        export_boost_bundles(args.export_boost_dir, catalogs, per_bin_diag)


if __name__ == "__main__":
    main()
