# Author: Arwa (improved version)

import numpy as np
import os
from pathlib import Path

# CosmoSIS import - only needed when running within CosmoSIS
try:
    from cosmosis.datablock import names, option_section
    HAS_COSMOSIS = True
except ImportError:
    HAS_COSMOSIS = False
    option_section = "boost_factor_likelihood"

N_LAMBDA_COSMO = 4
N_Z_COSMO = 3


# =============================================================================
# BOOST FACTOR MODEL
# =============================================================================

def boost_factor_model(R, rs, b0):
    """
    Parameters
    ----------
    R : array_like
        Radial distances (in Mpc/h or consistent units with rs)
    rs : float
        Scale radius parameter
    b0 : float
        Amplitude parameter

    Returns
    -------
    B : ndarray
        Boost factor values at each radius
    """
    x = np.atleast_1d(R / rs).astype(float)
    B = np.zeros_like(x, dtype=float)

    # Define tolerance for x ~ 1 (removable singularity)
    tol = 1e-6

    # Masks for different regimes
    mask_near1 = np.abs(x - 1) < tol
    mask_gt1 = (x > 1) & ~mask_near1
    mask_lt1 = (x < 1) & ~mask_near1

    # x > 1: arctan regime
    if np.any(mask_gt1):
        x_gt1 = x[mask_gt1]
        sqrt_term = np.sqrt(x_gt1**2 - 1)
        fx = np.arctan(sqrt_term) / sqrt_term
        B[mask_gt1] = 1 + b0 * (1 - fx) / (x_gt1**2 - 1)

    # x < 1: arctanh regime
    if np.any(mask_lt1):
        x_lt1 = x[mask_lt1]
        sqrt_term = np.sqrt(1 - x_lt1**2)
        fx = np.arctanh(sqrt_term) / sqrt_term
        B[mask_lt1] = 1 + b0 * (1 - fx) / (x_lt1**2 - 1)

    # x ~ 1: use the analytic limit (b0 + 3) / 3
    if np.any(mask_near1):
        B[mask_near1] = (b0 + 3) / 3

    # Handle any remaining NaN/inf values
    B = np.where(np.isnan(B) | np.isinf(B), (b0 + 3) / 3, B)

    return B


# =============================================================================
# DATA LOADING - DES Y1 ONLY
# =============================================================================

class BoostFactorData:
    """Container for boost factor data from a single bin."""

    def __init__(self, R, data_vector, covariance, richness_bin, redshift_bin):
        self.R = R
        self.data_vector = data_vector
        self.covariance = covariance
        self.inv_cov = np.linalg.inv(covariance)
        self.richness_bin = richness_bin
        self.redshift_bin = redshift_bin
        self.n_points = len(R)

    @property
    def bin_label(self):
        return f"l{self.richness_bin}_z{self.redshift_bin}"


def load_y1_data(data_path, richness_bin, redshift_bin, n_points=8):
    """
    Parameters
    ----------
    data_path : str
        Path to the directory containing the data files
    richness_bin : int
        Richness bin index (0-3)
    redshift_bin : int
        Redshift bin index (0-2)
    n_points : int
        Number of radial points to use (default: 8)

    Returns
    -------
    BoostFactorData
        Data container with loaded data
    """
    data_file = os.path.join(
        data_path,
        f"full-unblind-v2-mcal-zmix_y1clust_l{richness_bin}_z{redshift_bin}_zpdf_boost.dat"
    )
    cov_file = os.path.join(
        data_path,
        f"full-unblind-v2-mcal-zmix_y1clust_l{richness_bin}_z{redshift_bin}_zpdf_boost_cov.dat"
    )

    R, data_vector, sigma_B = np.genfromtxt(data_file, unpack=True)
    covariance = np.genfromtxt(cov_file)

    # Truncate to n_points
    R = R[:n_points]
    data_vector = data_vector[:n_points]
    covariance = covariance[:n_points, :n_points]

    return BoostFactorData(R, data_vector, covariance, richness_bin, redshift_bin)


def load_boost_bundle(npz_path, r_units="cMpc/h", n_points=8):
    """
    Load a multi-bin boost-factor .npz bundle with full within-bin covariance matrices.

    Expected keys: R_pMpc (12, n_r), R_cMpch (12, n_r), B_data (12, n_r), cov_B (12, n_r, n_r),
    ordered as ij = 4 * z + l (z in 0..2, l in 0..3).
    """
    if r_units == "cMpc/h":
        r_key = "R_cMpch"
    elif r_units == "pMpc":
        r_key = "R_pMpc"
    else:
        raise ValueError(f"Unsupported r_units '{r_units}'; expected 'cMpc/h' or 'pMpc'")

    n_expected = N_LAMBDA_COSMO * N_Z_COSMO
    bin_data = {}
    with np.load(npz_path, allow_pickle=False) as d:
        if r_key not in d.files:
            raise KeyError(f"{npz_path} missing '{r_key}'")
        R_all = np.asarray(d[r_key], dtype=float)
        B_all = np.asarray(d["B_data"], dtype=float)
        cov_all = np.asarray(d["cov_B"], dtype=float)

    if R_all.shape[0] != n_expected or B_all.shape[0] != n_expected or cov_all.shape[0] != n_expected:
        raise ValueError(
            f"{npz_path}: expected first dimension {n_expected}, got "
            f"R={R_all.shape}, B={B_all.shape}, cov={cov_all.shape}"
        )

    for z in range(N_Z_COSMO):
        for l in range(N_LAMBDA_COSMO):
            ij = z * N_LAMBDA_COSMO + l
            R = R_all[ij, :n_points]
            B = B_all[ij, :n_points]
            cov = 0.5 * (cov_all[ij, :n_points, :n_points] + cov_all[ij, :n_points, :n_points].T)
            eigs = np.linalg.eigvalsh(cov)
            if eigs.min() <= 0.0:
                raise ValueError(
                    f"{npz_path}: non-positive-definite covariance for bin l{l}_z{z} "
                    f"(min_eig={eigs.min():.3e})"
                )
            bin_data[(l, z)] = BoostFactorData(R, B, cov, l, z)
    return bin_data


def evaluate_boost_vector_on_radii(block, R_bins, param_section="boost_factor_params"):
    """
    Evaluate B(R; rs, b0) on data radii R_bins of shape (12, n_r) ordered ij = 4 * z + l.
    Returns flattened (12 * n_r,) float64 array matching data_Shear layout.
    """
    R_arr = np.asarray(R_bins, dtype=float)
    n_expected = N_LAMBDA_COSMO * N_Z_COSMO
    if R_arr.ndim != 2 or R_arr.shape[0] != n_expected:
        raise ValueError(
            f"evaluate_boost_vector_on_radii: expected R_bins shape ({n_expected}, n_r), "
            f"got {R_arr.shape}"
        )
    out = np.empty((n_expected, R_arr.shape[1]), dtype=float)
    for z in range(N_Z_COSMO):
        for l in range(N_LAMBDA_COSMO):
            ij = z * N_LAMBDA_COSMO + l
            suffix = f"l{l}_z{z}"
            logrs = float(block[param_section, f"logrs_{suffix}"])
            logb0 = float(block[param_section, f"logb0_{suffix}"])
            out[ij] = boost_factor_model(R_arr[ij], 10.0**logrs, 10.0**logb0)
    return out.ravel()


def discover_y1_bins(data_path):
    """
    Automatically discover available Y1 bins in the data directory.

    Parameters
    ----------
    data_path : str
        Path to the data directory

    Returns
    -------
    list of tuple
        List of (richness_bin, redshift_bin) tuples
    """
    bins = []
    path = Path(data_path)

    pattern = '*_l*_z*_zpdf_boost.dat'
    for f in path.glob(pattern):
        name = f.stem
        parts = name.split('_')
        l_val, z_val = None, None
        for p in parts:
            if p.startswith('l') and len(p) > 1 and p[1:].isdigit():
                l_val = int(p[1:])
            if p.startswith('z') and len(p) > 1 and p[1:].isdigit():
                z_val = int(p[1:])
        if l_val is not None and z_val is not None:
            bins.append((l_val, z_val))

    return sorted(bins)


# =============================================================================
# COSMOSIS INTERFACE - Y1 DATA
# =============================================================================

def setup(options):
    """
    CosmoSIS setup function - loads boost factor data + full covariances.

    Options (from .ini file):
    - boost_data_file: Path to boost_data_<catalog>.npz bundle (preferred; contains full 8x8 cov)
    - data_path: Legacy path to Y1 boost_factor .dat/_cov.dat directory
    - r_units: 'cMpc/h' (default for boost_data_file) or 'pMpc' (default for data_path)
    - param_section: DataBlock section holding logrs_l*_z*, logb0_l*_z* (default: boost_factor_params)
    - richness_offset: Integer offset added to cosmology l index when reading legacy data_path (default: 0)
    - richness_bins: Comma-separated list or 'all' (legacy data_path mode)
    - redshift_bins: Comma-separated list or 'all' (legacy data_path mode)
    - n_radial_points: Number of radial points to use (default: 8)
    """
    if options.has_value(option_section, "boost_data_file") or options.has_value(option_section, "data_path"):
        section = option_section
    else:
        section = "boost_factor_likelihood"

    n_radial_points = options.get_int(section, "n_radial_points", default=8)
    param_section = options.get_string(section, "param_section", default="boost_factor_params")

    if options.has_value(section, "boost_data_file"):
        boost_file = options.get_string(section, "boost_data_file")
        r_units = options.get_string(section, "r_units", default="cMpc/h")
        bin_data = load_boost_bundle(boost_file, r_units=r_units, n_points=n_radial_points)
        richness_bins_str = options.get_string(section, "richness_bins", default="all")
        redshift_bins_str = options.get_string(section, "redshift_bins", default="all")
        if richness_bins_str != "all":
            keep_l = set(int(x.strip()) for x in richness_bins_str.split(","))
            bin_data = {k: v for k, v in bin_data.items() if k[0] in keep_l}
        if redshift_bins_str != "all":
            keep_z = set(int(x.strip()) for x in redshift_bins_str.split(","))
            bin_data = {k: v for k, v in bin_data.items() if k[1] in keep_z}
        config = {
            "bin_data": bin_data,
            "bins": list(bin_data.keys()),
            "param_section": param_section,
            "r_units": r_units,
        }
        print(f"[boost_factor_likelihood] Loaded {len(bin_data)} bins from {boost_file} (r_units={r_units})")
        return config

    data_path = options.get_string(section, "data_path")
    r_units = options.get_string(section, "r_units", default="pMpc")
    if r_units != "pMpc":
        raise ValueError(
            "boost_factor_likelihood: legacy data_path mode only supports r_units='pMpc'; "
            "use boost_data_file for cMpc/h."
        )
    richness_offset = options.get_int(section, "richness_offset", default=0)

    # Determine which bins to use
    richness_bins_str = options.get_string(section, "richness_bins", default="all")
    redshift_bins_str = options.get_string(section, "redshift_bins", default="all")

    if richness_bins_str == "all" or redshift_bins_str == "all":
        available_bins = discover_y1_bins(data_path)
        if richness_bins_str == "all":
            richness_bins = sorted(set(b[0] for b in available_bins))
        else:
            richness_bins = [int(x.strip()) for x in richness_bins_str.split(',')]
        if redshift_bins_str == "all":
            redshift_bins = sorted(set(b[1] for b in available_bins))
        else:
            redshift_bins = [int(x.strip()) for x in redshift_bins_str.split(',')]
    else:
        richness_bins = [int(x.strip()) for x in richness_bins_str.split(',')]
        redshift_bins = [int(x.strip()) for x in redshift_bins_str.split(',')]

    # Load data for all requested bins
    bin_data = {}
    for l in richness_bins:
        for z in redshift_bins:
            try:
                data = load_y1_data(data_path, l + richness_offset, z, n_radial_points)
                data.richness_bin = l
                bin_data[(l, z)] = data
                print(f"Loaded data for bin l={l}, z={z} ({data.n_points} points)")
            except Exception as e:
                print(f"Warning: Could not load bin l={l}, z={z}: {e}")

    config = {
        'bin_data': bin_data,
        'bins': list(bin_data.keys()),
        'param_section': param_section,
        'r_units': r_units,
    }

    print(f"Successfully loaded {len(bin_data)} bins")
    print("Data format: B (boost factor) - DES Y1")
    return config


def execute(block, config):
    """
    CosmoSIS execute function - computes likelihood for all bins.
    """
    bin_data = config['bin_data']
    param_section = config.get('param_section', 'boost_factor_params')

    total_log_L = 0.0

    for (l, z), data in bin_data.items():
        # Read parameters for this bin from datablock
        param_suffix = f"l{l}_z{z}"

        if block.has_value(param_section, f"logrs_{param_suffix}"):
            logrs = float(block[param_section, f"logrs_{param_suffix}"])
            logb0 = float(block[param_section, f"logb0_{param_suffix}"])
        else:
            # Fallback to old naming convention
            logrs = float(block["Boost_Factor_Model_Values", f"logrs_{l}{z}"])
            logb0 = float(block["Boost_Factor_Model_Values", f"logb0_{l}{z}"])

        rs = 10.0**logrs
        b0 = 10.0**logb0

        # Compute model prediction (boost factor B)
        B_model = boost_factor_model(data.R, rs, b0)

        # Data is already in B units - compare directly using full covariance
        diff = B_model - data.data_vector
        chisq = float(diff @ (data.inv_cov @ diff))

        log_L = -0.5 * chisq
        total_log_L += log_L

        # Store individual bin likelihoods for diagnostics
        block["boost_factor_diagnostics", f"chisq_{param_suffix}"] = chisq
        block["boost_factor_diagnostics", f"logL_{param_suffix}"] = log_L

    # Store total likelihood
    block["likelihoods", "boost_factor_likelihood_like"] = float(total_log_L)

    return 0


def cleanup(config):
    return 0


# =============================================================================
# STANDALONE TESTING UTILITIES
# =============================================================================

def compute_likelihood_standalone(R, data_vector, covariance, rs, b0):
    """
    Compute the log-likelihood for given parameters (for testing outside CosmoSIS).

    Parameters
    ----------
    R : array_like
        Radial distances
    data_vector : array_like
        Observed boost factor B values (Y1 format)
    covariance : array_like
        Covariance matrix
    rs : float
        Scale radius
    b0 : float
        Amplitude

    Returns
    -------
    log_L : float
        Log-likelihood value
    chisq : float
        Chi-squared value
    model : ndarray
        Model predictions
    """
    inv_cov = np.linalg.inv(covariance)
    B_model = boost_factor_model(R, rs, b0)

    diff = B_model - data_vector
    chisq = np.dot(diff, np.dot(inv_cov, diff))
    log_L = -0.5 * chisq

    return log_L, chisq, B_model


def generate_values_ini(bins, output_file, prior_range=(-1.0, 0.0, 1.0)):
    """
    Generate a CosmoSIS values .ini file for the given bins.

    Parameters
    ----------
    bins : list of tuple
        List of (richness_bin, redshift_bin) tuples
    output_file : str
        Output file path
    prior_range : tuple
        (min, start, max) for log parameters
    """
    lines = ["[boost_factor_params]"]
    lines.append("# Parameter file for boost factor model - DES Y1")
    lines.append("# 4 richness bins (l=0-3) x 3 redshift bins (z=0-2) = 12 bins")
    lines.append("# Format: logrs_lX_zY = min start max")
    lines.append("")

    for l, z in sorted(bins):
        suffix = f"l{l}_z{z}"
        lines.append(f"logrs_{suffix} = {prior_range[0]} {prior_range[1]} {prior_range[2]}")
        lines.append(f"logb0_{suffix} = {prior_range[0]} {prior_range[1]} {prior_range[2]}")

    with open(output_file, 'w') as f:
        f.write('\n'.join(lines))

    print(f"Generated values file: {output_file}")


if __name__ == "__main__":
    print("Boost Factor Likelihood Module - DES Y1")
    print("=" * 45)

    # Test the model function
    print(f"Model test: B(R=1, rs=1, b0=0.3) = {boost_factor_model(np.array([1.0]), 1.0, 0.3)[0]:.4f}")
    print(f"Expected at x=1: (b0+3)/3 = {(0.3+3)/3:.4f}")
    print("\nY1 Data: 4 richness bins (l=0-3) x 3 redshift bins (z=0-2) = 12 bins")
    print("Data format: Boost factor B(R)")
