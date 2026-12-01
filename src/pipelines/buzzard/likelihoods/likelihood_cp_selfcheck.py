
# likelihood_cp_selfcheck.py: a COPY of likelihood_cp.py (paper self-check runs) with three extra
# options, all off by default (so with none of them set it gives the same logL as likelihood_cp.py):
#   use_NC    = F        drop the number-counts term (lensing-only run, "no N_c")
#   use_Shear = F        drop the Delta-Sigma term (counts-only run, "no Delta Sigma")
#   drop_bins = 0 4 8    remove these z-major bins (bin = 4*iz + il) from BOTH counts and shear,
#                        e.g. 0 4 8 = lambda in [20,30) in all three z bins. The covariances are
#                        cut by cov-slicing (invert -> slice -> invert), i.e. the removed bins are
#                        marginalized. The model is still evaluated on all 12 bins.

from __future__ import annotations

import numpy as np
from cosmosis.datablock import option_section

_NC_N_BINS = 12


def _chi2(delta: np.ndarray, invcov: np.ndarray) -> float:
    if invcov.ndim == 1:
        return float(np.sum(delta * delta * invcov))
    if invcov.ndim == 2:
        return float(delta @ invcov @ delta)
    raise ValueError(f"invcov ndim must be 1 or 2, got {invcov.ndim}")


def _to_log_space(d: np.ndarray, ic: np.ndarray) -> np.ndarray:
    """Delta-method invcov for y = ln(d), linearized about fixed d.

    invcov_y[i,j] = d_i d_j invcov[i,j]  (dense)
                  = d_i^2  invcov[i]      (diagonal)
    Requires d > 0 (true for NC counts and Delta-Sigma shear).
    """
    if np.any(d <= 0.0):
        raise ValueError("likelihood_cp: log_space requires data > 0; "
                         f"found min(data)={d.min():.3e}")
    if ic.ndim == 1:
        return ic * d * d
    return ic * np.outer(d, d)


def setup(options):
    fname = options[option_section, "filename"]
    vec = np.load(fname, allow_pickle=False)
    log_space = bool(options.get_bool(option_section, "log_space",
                                      default=False))
    data_shear = np.asarray(vec["data_Shear"]).ravel()
    if data_shear.size % _NC_N_BINS:
        raise ValueError(
            "likelihood_cp: data_Shear size must be a multiple of "
            f"{_NC_N_BINS}, got {data_shear.size}")
    config = {"filename": fname,
              "log_space": log_space,
              "num_counts_section": options.get_string(
                  option_section, "num_counts_section",
                  default="numcountssel"),
              "shear_1h_section": options.get_string(
                  option_section, "shear_1h_section",
                  default="shear1hmissel"),
              "shear_prj_section": options.get_string(
                  option_section, "shear_prj_section",
                  default="shear_prj"),
              "shear_n_r": data_shear.size // _NC_N_BINS,
              "verbose": bool(options.get_bool(option_section, "verbose",
                                                default=False))}
    # Max-model mode: theory = shear_max_section/vals / NC, no projection
    # term (see module docstring). Empty (default) keeps 1h + prj.
    config["shear_max_section"] = options.get_string(
        option_section, "shear_max_section", default="")

    # Optional boost-factor dilution (apply_boost = T): the data vector is the raw,
    # boost-uncorrected shear, Delta_Sigma_obs = Delta_Sigma / B(R), so the theory is
    # divided by the same B(R), read per (bin, R) from the data file key "boost_B"
    # (same layout as data_Shear). Default F: no change to existing runs.
    config["boost_B"] = None
    if bool(options.get_bool(option_section, "apply_boost", default=False)):
        if "boost_B" not in vec.files:
            raise ValueError(f"likelihood_cp: apply_boost = T but {fname} has no 'boost_B'")
        config["boost_B"] = np.asarray(vec["boost_B"], dtype=float).ravel()
        if config["boost_B"].shape != data_shear.shape:
            raise ValueError("likelihood_cp: boost_B must have the shape of data_Shear")
        print(f"[likelihood_cp] apply_boost: theory shear divided by boost_B "
              f"(range {config['boost_B'].min():.3f} - {config['boost_B'].max():.3f})")

    # Optional multiplicative shear bias (apply_shear_m = T): the measured profiles carry
    # gamma_meas = (1 + m) gamma_true (no m correction baked in, e.g. Johnny's DES Y1 xpipe
    # profiles), so the theory is multiplied by (1 + m), m read from the values section
    # [shear_calibration_parameters] m (e.g. Gaussian prior 0.012 +- 0.013 for Y1).
    # Default F: no change to existing runs.
    config["apply_shear_m"] = bool(options.get_bool(option_section, "apply_shear_m",
                                                    default=False))
    if config["apply_shear_m"]:
        print("[likelihood_cp] apply_shear_m: theory shear multiplied by "
              "(1 + shear_calibration_parameters--m)")

    # Optional shear scale cut (the Buzzard scale-split runs): keep only
    # radii with shear_r_min <= r_perp <= shear_r_max [cMpc/h]. The full
    # shear vector is loaded and validated first, then cut; the dense
    # inverse covariance is cut by COV-slicing (invert -> slice ->
    # invert), i.e. the removed radii are marginalized, not conditioned.
    # Defaults keep everything. NOTE: this option previously existed
    # only as an uncommitted NERSC working-tree patch -- the committed
    # scale-split run scripts silently ignored it on a fresh checkout
    # (des-nersc-cluster-scripts#3); this is the reproducible version.
    shear_r_min = float(options.get_double(option_section, "shear_r_min",
                                           default=0.0))
    shear_r_max = float(options.get_double(option_section, "shear_r_max",
                                           default=np.inf))
    r_grid = np.array([float(x) for x in options.get_string(
        option_section, "shear_r_perp",
        default="0.20000 0.28599 0.40896 0.58480 0.83625 "
                "1.19581 1.70998 2.44521 3.49658 5.00000").split()])
    keep_r = (r_grid >= shear_r_min) & (r_grid <= shear_r_max)

    # Optional data-radius mode (data file key "shear_R_data", shape (12, n_d) in cMpc/h):
    # the data stay on their own measured radii (e.g. DES Y1 xpipe bins, which differ per
    # z bin in comoving units), and the theory, computed on the r_perp grid above, is
    # log-log interpolated onto each bin's radii. Avoids interpolating the data, which
    # makes a jackknife covariance singular when the data have fewer radii than the grid.
    # Select the radii when building the data file; shear_r_min/max must stay unset.
    config["shear_R_data_interp"] = None
    if "shear_R_data" in vec.files:
        Rd = np.asarray(vec["shear_R_data"], dtype=float)
        if Rd.ndim != 2 or Rd.shape[0] != _NC_N_BINS or Rd.size != data_shear.size:
            raise ValueError("likelihood_cp: shear_R_data must have shape (12, n) "
                             "matching data_Shear")
        if shear_r_min > 0.0 or np.isfinite(shear_r_max):
            raise ValueError("likelihood_cp: with shear_R_data, select the radii in the "
                             "data file; do not set shear_r_min/shear_r_max")
        lr, ld = np.log(r_grid), np.log(Rd)
        if ld.min() < lr[0] - 1e-9 or ld.max() > lr[-1] + 1e-9:
            raise ValueError("likelihood_cp: shear_R_data outside the r_perp grid "
                             f"[{r_grid[0]}, {r_grid[-1]}]")
        j = np.clip(np.searchsorted(lr, ld) - 1, 0, lr.size - 2)
        config["shear_R_data_interp"] = (j, (ld - lr[j]) / (lr[j + 1] - lr[j]))
        config["shear_n_r"] = r_grid.size
        keep_r = np.ones(r_grid.size, dtype=bool)
        print(f"[likelihood_cp] data-radius mode: theory interpolated onto "
              f"{Rd.shape[1]} radii per bin")
    config["shear_cut_active"] = not keep_r.all()
    if config["shear_cut_active"] and config["shear_n_r"] != r_grid.size:
        raise ValueError(
            "likelihood_cp: shear scale cut assumes the "
            f"{r_grid.size}-point r_perp grid, but data_Shear implies "
            f"{config['shear_n_r']} radii per bin")
    config["shear_mask"] = np.tile(keep_r, _NC_N_BINS)
    if config["shear_cut_active"] and not keep_r.any():
        raise ValueError("likelihood_cp: shear scale cut removes every "
                         f"radius ({shear_r_min}, {shear_r_max})")

    # rho_m(z) density-evolution factor on the shear theory: multiply the
    # per-bin DeltaSigma by (1+z_bin)^shear_1pz_power. The 1-halo term is
    # built with the COMOVING rho_m0 (frozen z=0, halo_model_cosmosis.py),
    # so a comoving-vs-physical surface-density mismatch with the Buzzard DV
    # shows up as a coherent z-tilt (data/theory grows with z); a single
    # power of (1+z) absorbs it (chi2 121080->30862 on the Buzzard DV).
    # This lives here, not in halo_model, because halo_model publishes one
    # z-agnostic 1-halo table consumed by all z-bins -- only the likelihood
    # sees the per-bin redshift. Default power 0.0 => factor 1 (no change).
    # Bins are z-major: index = z*4 + lambda; shear index = bin*shear_n_r+r.
    z_power = float(options.get_double(option_section, "shear_1pz_power",
                                      default=0.0))
    try:
        zreps_str = options.get_string(option_section, "shear_zbin_reps",
                                       default="0.275 0.435 0.575")
    except Exception:
        zreps_str = "0.275 0.435 0.575"
    if z_power != 0.0:
        zreps = np.array([float(x) for x in zreps_str.split()])
        if zreps.size != _NC_N_BINS // 4:
            raise ValueError("likelihood_cp: shear_zbin_reps needs "
                             f"{_NC_N_BINS // 4} redshifts, got {zreps.size}")
        fac_bin = (1.0 + np.repeat(zreps, 4)) ** z_power      # (12,)
        config["shear_1pz_factor"] = np.repeat(
            fac_bin, config["shear_n_r"])                     # (shear,)
        print(f"[likelihood_cp] shear rho_m(z) factor (1+z)^{z_power} "
              f"with z_bins={zreps.tolist()}")
    else:
        config["shear_1pz_factor"] = np.ones(_NC_N_BINS * config["shear_n_r"])

    expected = [("NC", _NC_N_BINS), ("Shear", data_shear.size)]
    for name, expected_n in expected:
        d = np.asarray(vec[f"data_{name}"]).ravel()
        ic = np.asarray(vec[f"invcov_{name}"])
        if d.size != expected_n:
            raise ValueError(
                f"likelihood_cp: data_{name} has size {d.size}, "
                f"expected {expected_n}")
        if ic.ndim == 1 and ic.size != expected_n:
            raise ValueError(
                f"likelihood_cp: invcov_{name} diagonal has size {ic.size}, "
                f"expected {expected_n}")
        if ic.ndim == 2 and ic.shape != (expected_n, expected_n):
            raise ValueError(
                f"likelihood_cp: invcov_{name} dense has shape {ic.shape}, "
                f"expected ({expected_n},{expected_n})")
        if name == "Shear" and config["shear_cut_active"]:
            m = config["shear_mask"]
            d = d[m]
            if ic.ndim == 1:
                ic = ic[m]
            else:
                cov = np.linalg.inv(ic)
                ic = np.linalg.inv(cov[np.ix_(m, m)])
        if log_space:
            # store ln(data) and the delta-method invcov; both fixed
            # across the chain (linearized about the data, not theory).
            config[f"data_{name}"] = np.log(d)
            config[f"invcov_{name}"] = _to_log_space(d, ic)
        else:
            config[f"data_{name}"] = d
            config[f"invcov_{name}"] = ic
    # ---- self-check options (see header) ----
    config["use_NC"] = bool(options.get_bool(option_section, "use_NC", default=True))
    config["use_Shear"] = bool(options.get_bool(option_section, "use_Shear", default=True))
    if not (config["use_NC"] or config["use_Shear"]):
        raise ValueError("likelihood_cp_selfcheck: use_NC = F and use_Shear = F leaves nothing")
    # cosmosis reads "0 4 8" as an int array (not a string), so take whatever type it has
    if options.has_value(option_section, "drop_bins"):
        raw = options[option_section, "drop_bins"]
        drop = sorted({int(x) for x in (raw.split() if isinstance(raw, str) else np.atleast_1d(raw))})
    else:
        drop = []
    if any(b < 0 or b >= _NC_N_BINS for b in drop):
        raise ValueError(f"likelihood_cp_selfcheck: drop_bins must be in 0..{_NC_N_BINS - 1}")
    if drop and config["shear_cut_active"]:
        raise ValueError("likelihood_cp_selfcheck: drop_bins cannot be combined with shear_r_min/max")
    keep_bin = np.ones(_NC_N_BINS, dtype=bool); keep_bin[drop] = False
    n_per_bin = config["data_Shear"].size // _NC_N_BINS
    config["keep_NC"] = keep_bin
    config["keep_Shear"] = np.repeat(keep_bin, n_per_bin)
    def _cut(ic, m):
        if ic.ndim == 1:
            return ic[m]
        return np.linalg.inv(np.linalg.inv(ic)[np.ix_(m, m)])
    if drop:
        config["data_NC"] = config["data_NC"][config["keep_NC"]]
        config["invcov_NC"] = _cut(config["invcov_NC"], config["keep_NC"])
        config["data_Shear"] = config["data_Shear"][config["keep_Shear"]]
        config["invcov_Shear"] = _cut(config["invcov_Shear"], config["keep_Shear"])
    print(f"[likelihood_cp_selfcheck] use_NC={config['use_NC']}  use_Shear={config['use_Shear']}  "
          f"drop_bins={drop}  -> NC points {config['data_NC'].size if config['use_NC'] else 0}, "
          f"Shear points {config['data_Shear'].size if config['use_Shear'] else 0}")

    print(f"[likelihood_cp] loaded mock DV from {fname}: "
          f"NC={config['data_NC'].size}, Shear={config['data_Shear'].size}, "
          f"log_space={log_space}")
    return config


def _shear_theory(block, config) -> np.ndarray:
    """Build the tangential-shear theory vector.

    Default:   gamma_t^theory(R | i,j) = <gamma_t^1h>_i(R) + gamma_t^prj(R | i,j)
    Max model: gamma_t^theory(R | i,j) = <gamma_t^max>_i(R)   (shear_max_section)

    shear1hsel/vals and shear1h2h_max/vals are N_i-weighted; divide
    entry-wise by the number-count integral (shape 12, broadcast across
    the R points per bin) to get the per-cluster average, then (default
    only) add the projection piece.
    """
    NC = np.asarray(block[config["num_counts_section"], "vals"]).ravel()
    if NC.size != _NC_N_BINS:
        raise ValueError(
            f"likelihood_cp: numcountssel/vals size {NC.size} != "
            f"{_NC_N_BINS}")
    shear_n = _NC_N_BINS * config["shear_n_r"]
    NC_tile = np.repeat(NC, config["shear_n_r"])
    bad = NC_tile <= 0.0
    if config["shear_max_section"]:
        Smax_Ni = np.asarray(
            block[config["shear_max_section"], "vals"]).ravel()
        if Smax_Ni.size != shear_n:
            raise ValueError(
                f"likelihood_cp: {config['shear_max_section']}/vals size "
                f"{Smax_Ni.size} != {shear_n}")
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(bad, 0.0, Smax_Ni / NC_tile)
    S1h_Ni = np.asarray(block[config["shear_1h_section"], "vals"]).ravel()
    # DeltaSigma_prj: use the CLUSTERED component only. shear_prj/vals = rnd + cl,
    # but for a *differential* DeltaSigma the mean-field (rnd) term must cancel to
    # zero -- verified: cl converges to b_large*rho_m*xi (=shear1h2hMax) at large R
    # while total (rnd+cl) diverges (RichnessSelection#1). Fall back to vals if the
    # module doesn't publish the rnd/cl split.
    prj_sec = config["shear_prj_section"]
    if block.has_value(prj_sec, "cl"):
        Sprj = np.asarray(block[prj_sec, "cl"]).ravel()
    else:
        Sprj = np.asarray(block[prj_sec, "vals"]).ravel()
    if S1h_Ni.size != shear_n:
        raise ValueError(
            f"likelihood_cp: shear1h/vals size {S1h_Ni.size} != "
            f"{shear_n}")
    if Sprj.size != shear_n:
        raise ValueError(
            f"likelihood_cp: shear_prj/vals size {Sprj.size} != "
            f"{shear_n}")
    # shear1hsel wall = (bin_index fast, r_perp slow) for Cartesian
    # product; NumCountsSel wall is just bin_index.  The two module
    # outputs share the same 12-bin ordering, so we can tile NC across
    # the configured R-per-bin axis.
    with np.errstate(divide="ignore", invalid="ignore"):
        S1h_avg = np.where(bad, 0.0, S1h_Ni / NC_tile)
    return S1h_avg + Sprj


def _residual(data, theory, log_space):
    """delta = data - theory, in ln-space if requested.

    In log_space, config[data_*] already holds ln(data); take ln of the
    theory here.  theory is clipped at a tiny floor so a transient
    non-positive prediction can't blow up the log (it just produces a
    large finite chi2 that the sampler rejects).
    """
    if not log_space:
        return data - theory
    return data - np.log(np.maximum(theory, 1e-300))


def execute(block, config):
    logL = 0.0
    parts = {}
    log_space = config["log_space"]

    # NumCounts — direct Gaussian on the 12-bin vector.
    NC_theory = np.asarray(
        block[config["num_counts_section"], "vals"]).ravel()
    NC_theory = NC_theory[config["keep_NC"]]
    delta_NC = _residual(config["data_NC"], NC_theory, log_space)
    parts["NC"] = -0.5 * _chi2(delta_NC, config["invcov_NC"])
    if config["use_NC"]:
        logL += parts["NC"]

    # Shear — theory = <gamma_t^1h> + gamma_t^prj, with the optional max
    # model; scale-cut to match the data when shear_r_min/max is set.
    Shear_theory = _shear_theory(block, config)
    Shear_theory = Shear_theory * config["shear_1pz_factor"]   # rho_m(z) (1+z)^p
    if config["shear_R_data_interp"] is not None:              # theory -> data radii
        j, t = config["shear_R_data_interp"]
        lth = np.log(np.maximum(Shear_theory.reshape(_NC_N_BINS, -1), 1e-300))
        b = np.arange(_NC_N_BINS)[:, None]
        Shear_theory = np.exp((1.0 - t) * lth[b, j] + t * lth[b, j + 1]).ravel()
    if config["apply_shear_m"]:                                # multiplicative shear bias
        Shear_theory = Shear_theory * (1.0 + block["shear_calibration_parameters", "m"])
    if config["boost_B"] is not None:                          # boost dilution (apply_boost)
        Shear_theory = Shear_theory / config["boost_B"]
    if config["shear_cut_active"]:
        Shear_theory = Shear_theory[config["shear_mask"]]
    Shear_theory = Shear_theory[config["keep_Shear"]]
    delta_Shear = _residual(config["data_Shear"], Shear_theory, log_space)
    parts["Shear"] = -0.5 * _chi2(delta_Shear, config["invcov_Shear"])
    if config["use_Shear"]:
        logL += parts["Shear"]

    if config["verbose"]:
        print(f"[likelihood_cp] logL={logL:.4e}  "
              f"(NC={parts['NC']:.3e}, Shear={parts['Shear']:.3e})")

    block["likelihoods", "likelihoods_like"] = float(logL)
    return 0


def cleanup(config):
    return 0
