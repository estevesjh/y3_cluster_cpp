# `paper_baseline`: DES Y1 Real Baseline & Systematics Ablation Suite

Portable CosmoSIS configuration suite for the DES Y1 `redMaPPer` × Metacal Y1 + Y6 Gold 2.2 DNF (`y1g6p`, archive 07) baseline using the cosmology-independent **Duffy et al. (2008) `200m`** concentration relation (`conc_model = Duffy08`, `conc_mdef = 200m`, `z_halo = 0.4`) with a flat sampled concentration amplitude `[concentration] c_amp ~ U[0.4, 1.4]` (propagated via `use_halo_model_conc = 1`), and the full McClintock et al. (2019, `2019MNRAS.482.1352M`) multiplicative shear and `xpipe` geometry systematics enabled.

All emulator paths use `${CAMB_EMULATOR_DIR}`, and all repo paths use `${Y3_CLUSTER_CPP_DIR}`, so the same `.ini` files run on NERSC Perlmutter (`env_perlmutter.sh`) or locally.

---

## 1. Configuration Matrix

| Config | `reduced_shear` | `apply_photoz_delta` | Boost Likelihood (`bf` + `apply_boost_model`) | `apply_cosmo_rescale` | Values / Priors | Output / Chain Dir |
|---|---:|---:|---:|---:|---|---|
| `paper_baseline.ini` | `T` | `T` | `T` (`y1g6p` 8×8 joint) | `T` | `values_paper_baseline.ini` / `priors_paper_baseline.ini` (`c_amp`, `u_pz`, 24 boost flat) | `chains/paper_baseline` |
| `ablations/paper_baseline_noRedShear.ini` | `F` | `T` | `T` (`y1g6p` 8×8 joint) | `T` | `values_paper_baseline.ini` / `priors_paper_baseline.ini` | `chains/paper_baseline_noRedShear` |
| `ablations/paper_baseline_noPhotozDelta.ini` | `T` | `F` | `T` (`y1g6p` 8×8 joint) | `T` | `ablations/values_noPhotozDelta.ini` / `ablations/priors_noPhotozDelta.ini` (`c_amp`, no `u_pz`) | `chains/paper_baseline_noPhotozDelta` |
| `ablations/paper_baseline_noCosmoRescale.ini` | `T` | `T` | `T` (`y1g6p` 8×8 joint) | `F` | `values_paper_baseline.ini` / `priors_paper_baseline.ini` | `chains/paper_baseline_noCosmoRescale` |
| `ablations/paper_baseline_legacyY1.ini` | `F` | `F` | static `apply_boost = T` | `F` | `Y1_real_cM` values/priors (`Y1 BPZ`, `Child18`, fixed `c_amp = 1`, no `u_pz`) | `chains/paper_baseline_legacyY1` |

Common settings:
- Active 4 configs (`paper_baseline.ini` + 3 systematics ablations): `conc_model = Duffy08`, `conc_mdef = 200m`, `z_halo = 0.4`, `[concentration] c_amp ~ U[0.4, 1.4]`, `y1g6p` datavector (`dv_y1g6p_real.npz`), `scrit_inv_bins = 3.077e-4 4.004e-4 4.428e-4`, `photoz_delta_mean = 0.0 0.0 0.0`, `photoz_delta_sigma = 0.021 0.020 0.022`, `cosmo_rescale_zsrc = 0.6295 0.7914 0.9190`.
- McClintock+19 joint boost likelihood: separate `boost_factor_likelihood` (`src/pipelines/systematics/boost_factor/bf_likelihood_improved.py`) fitted jointly against `data/y1_real/boost_data/boost_data_y1g6p.npz` (full 8×8 jackknife covariances in `cMpc/h`) using `fast_slow = T` (`first_fast_module = boost_factor_likelihood`, `fast_fraction = 0.5`), while `[likelihoods] apply_boost_model = T` multiplies `data_Shear` by $B(R; r_s, b_0)$ and scales $C_{\mathrm{Shear}}^{-1}$ consistently without inflating $C_{\mathrm{Shear}}$. Flat boxes in `[boost_factor_params]` avoid double-counting.
- Legacy Y1 pin (`ablations/paper_baseline_legacyY1.ini`): preserves `dv_y1_real.npz` (Y1 BPZ `2.911e-4 3.741e-4 4.125e-4`, `z_src_eff = 0.5883 0.7487 0.8824`), static `apply_boost = T`, and `conc_model = Child18` (`c_amp = 1`).
- `apply_shear_m = T` ($m \sim \mathcal{N}(0.012, 0.013)$ for Y1), `bsel = T` (`Costanzi26`), `miscentering = T` (Zhang+19 DES Y1 Chandra/XMM X-ray prior: $f_{\mathrm{mis}} \sim \mathcal{N}(0.17, 0.05)$, $\tau_{\mathrm{mis}} \sim \mathcal{N}(0.17, 0.04)$).

---

## 2. NERSC `xpipe` Datavector Reference Table (`y1_xpipe_repro/`)

Uncontaminated background $\langle\Sigma_{\mathrm{crit}}^{-1}\rangle$ extracted on NERSC Perlmutter from `/pscratch/sd/j/jesteves/y1_xpipe_repro/*/xshear_out/fullrepro/merged/` outer radial bins `11–14` ($R \in [6.3, 25]\,\mathrm{pMpc}$, verified to $< 0.5\%$ against `y1rand`), converted to comoving $h$-scaled units $\Sigma_{\mathrm{crit,com}}^{-1} = h_{\mathrm{fid}}(1+z_b)^2\langle\Sigma_{\mathrm{crit}}^{-1}\rangle_{\mathrm{phys}}$ ($h_{\mathrm{fid}} = 0.70$, $\Omega_{m,\mathrm{fid}} = 0.30$):

| Dataset | NERSC Path (`/pscratch/sd/j/jesteves/y1_xpipe_repro/...`) | `scrit_inv_bins` $[\mathrm{pc}^2/(h\,M_\odot)]$ ($z_0, z_1, z_2$) | `cosmo_rescale_zsrc` ($z_0, z_1, z_2$) | Boost NPZ Dir (`pz/boostnpz/`) | Notes |
|---|---|---|---|---|---|
| **Y1 BPZ** *(paper_baseline)* | `data/` *(+ `tamas_y1_datavector/`)* | `2.911e-4 3.741e-4 4.125e-4` | `0.5883 0.7487 0.8824` | `tamas_y1` | Reproduces Tamas (2018); `m ~ N(0.012, 0.013)`. |
| **Y3 DNF** | `data_y3dnf/` | `3.006e-4 3.906e-4 4.288e-4` | `0.6111 0.7749 0.9016` | `y3dnfznp` | Agrees with Y1 BPZ ($1.004 \pm 0.010$) by cancellation; $m_{\mathrm{Y3}} \approx -0.021$. |
| **Y3 SOMPZ** | `data_y3sompz/` | `2.830e-4 3.491e-4 3.559e-4` | `0.5700 0.7119 0.8216` | `fullrepro_wboost` only | $5\text{–}7\%$ below Y3 DNF; agrees with Y6 $R$-corr at $2\mathrm{h}$ ($0.986 \pm 0.013$). |
| **Y6 Gold DNF** | `data_y6/` | `3.191e-4 4.223e-4 4.775e-4` | `0.6617 0.8313 0.9648` | `y6zn` | Needs $R_{\mathrm{eff}}$ divisors `[0.9805, 0.9769, 0.9720]`; no official per-object $m$. |
| **Y1 G6p** *(common fp)* | `data_y1g6p/` | `3.077e-4 4.004e-4 4.428e-4` | `0.6295 0.7914 0.9190` | `y1g6pznp` | Common footprint + Y6 Gold DNF (+ fallback). |
| **Y3 G6p** *(common fp)* | `data_y3g6p/` | `3.008e-4 3.923e-4 4.338e-4` | `0.6117 0.7778 0.9078` | `y3g6pznp` | $+4.1 \pm 0.9\%$ above `Y1 G6p` on shared lenses/photo-$z$. |
| **Y1 D3** *(common fp)* | `data_y1d3/` | `3.085e-4 3.993e-4 4.378e-4` | `0.6319 0.7897 0.9127` | `y1d3znp` | Common footprint + Y3 Gold DNF. |
| **Y3 D3** *(common fp)* | `data_y3d3/` | `3.007e-4 3.907e-4 4.288e-4` | `0.6115 0.7752 0.9017` | `y3d3znp` | $+5.6 \pm 0.9\%$ above `Y1 D3`. |

---

## 3. Prerequisites Before Submitting on NERSC Perlmutter

1. **Sync checkout and rebuild `Shear1h2hMax.so`:**
   The NERSC checkout at `/pscratch/sd/j/jesteves/y3_cluster_cpp` must be on `des-y1real-cosmology-runs` (currently on `master` at `3436ab8`) and rebuilt so `Shear1h2hMax.so` includes `reduced_shear` and `Miscentering::evaluate_sigma`:
   ```bash
   source /pscratch/sd/j/jesteves/desy1_nc_cosmology/nersc/env_perlmutter.sh
   cd "${Y3_CLUSTER_CPP_DIR}"
   git fetch origin && git checkout des-y1real-cosmology-runs && git pull
   ninja -C release-build Shear1h2hMax
   ```

2. **Build/stage `${Y3_CLUSTER_CPP_DIR}/data/y1_real/dv_y1_real.npz`:**
   Must include `data_NC` (12), `invcov_NC`, `data_Shear` (72, 6 radii per bin), `invcov_Shear`, `shear_R_data` (shape `(12, 6)` in $h^{-1}\,\mathrm{cMpc}$), `boost_B` (72), and `cov_boost` (72×72) or `boost_err` (72) for `propagate_boost_cov = T`.
   - **Note on Xin Tang's analytic covariance (`xtang126/cluster-lensing-cov`):** Commit `f7e9421d` (`results/cov_stacked_matrices_final.npz` and `results/cov_stacked_hod.npz`) currently contains only a **single-bin** `(15, 15)` stacked lensing covariance (`z = [0.20, 0.35]`, `lambda = [20, 30]`) with no cross-bin covariance or 12×12 counts covariance. Until all 12 `(z, lambda)` bins are generated, NERSC production runs should pair the 75-patch `xpipe` jackknife shear covariance with the DES Y1 counts covariance (`/global/cfs/cdirs/des/jesteves/data/y1_data/`).

3. **Preflight test & launch:**
   ```bash
   ./paper_baseline/run_preflight_test.sh paper_baseline/paper_baseline.ini
   sbatch paper_baseline/run_paper_baseline.sbatch
   sbatch paper_baseline/run_ablations_array.sbatch
   ```
   To resume an interrupted chain, submit with `RESUME=1 sbatch ...`.
