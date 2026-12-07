# Likelihood

`Python` · `y3_cluster_cpp` (`src/pipelines/buzzard/likelihoods/`) · `Likelihood` · module `likelihoods` ·
`<1 ms/sample`

Assembles the theory vector from the observable modules, compares it
with the data vector and inverse covariance from an `.npz` file, and
writes the Gaussian $\log L$ the sampler consumes.

## Script

- Source:
  [`src/pipelines/buzzard/likelihoods/likelihood_cp.py`][likelihood_cp_src]
  (moved from `y3_buzzard/likelihood_cp.py`; sibling-repo inis that
  still point at the old path must be updated), plus its self-check
  copy `likelihood_cp_selfcheck.py`, which shares every option below and
  adds `use_NC`, `use_Shear`, and `drop_bins` for ablation runs.
- Loaded by CosmoSIS as a Python module; matched to the sampler by
  `likelihoods = likelihoods` in `[pipeline]`.
- Tests: `test/likelihood_cp.test.py` (`likelihood_cp_test`) — closure of
  both shear modes — and `test/mcclintock19_shear_systematics.test.py` —
  McClintock+19 multiplicative shear calibration, correlated source
  photo-$z$ nuisance, boost dilution and covariance propagation, and
  cosmology-dependent `xpipe` rescaling.

## Numerical framework

Default (reference) composition, one-halo + projection:

$$\gamma_t^{\rm theory}(R \mid i) =
\frac{\mathtt{shear1h\_gl/vals}}{\mathrm{repeat}(\mathtt{numcounts\_sij\_gl/vals})}
+ \mathtt{shear\_prj\_gl/cl},
\qquad
\log L = -\tfrac12 \sum_{\rm obs \in \{NC,\, Shear\}}
\delta^{\mathsf T} C^{-1} \delta,$$

with zero-guarded division (bins with $N_i \le 0$ contribute 0 to the
one-halo average). The projection piece is the **clustered channel
`cl`** — $\Sigma^{\rm prj}$, the correlated excess a
random-point-subtracted measurement contains; the mean-field `rnd`
channel must integrate to zero for a differential $\Delta\Sigma$ and is
not added (verified: `cl` converges to $b\,\bar\rho_m\,\xi$ at large $R$
while `rnd + cl` diverges). The module falls back to `vals` only if the
projection module publishes no `cl`. The two shear pieces add linearly
because both are tangential shear, not reduced shear — the
$1/(1 - \kappa)$ denominator was retired ({doc}`../math/index`).

Max-model composition (`shear_max_section` set):

$$\gamma_t^{\rm theory}(R \mid i) =
\frac{\mathtt{shear1h2h\_max/vals}}{\mathrm{repeat}(N_i)},$$

no projection term ({doc}`second_halo_term`). `shear1h2h_max/vals` is the
$\Sigma_{\rm crit}^{-1}$-weighted stacked numerator (not normalised),
hence the division by the counts. Selection-bias corrections for this
profile are applied inside `Shear1h2hMax` (the Bsel operator,
{doc}`../systematics/bsel_profile`) when that module is configured with
`bsel = T`.

Two further multiplicative options act on either shear theory after
composition: a $\rho_m(z)$ density-evolution factor $(1+z_j)^p$ per
redshift bin (`shear_1pz_power`, default 0; absorbs the comoving-vs-
physical surface-density tilt against the Buzzard data vector, issue
#22), and a radial **scale cut** (`shear_r_min`/`shear_r_max`) that
drops radii from data, theory, and covariance — the dense inverse
covariance is cut by inverting, slicing, and re-inverting, so removed
radii are marginalised, not conditioned.

### McClintock+19 shear systematics (`likelihood_cp.py`, `likelihood_cp_selfcheck.py`)

Both likelihood scripts support opt-in McClintock et al. (2019)
multiplicative shear systematics (all `F` by default so existing runs are
unchanged), applied in the following order between the $(1+z_j)^p$ factor
and the radial scale cut:

1. **Data-radius interpolation and `xpipe` cosmology rescaling
   (`apply_cosmo_rescale = T`, or `shear_R_data` alone):**
   `xpipe` measures physical $R_{\rm fid}$ and $\Delta\Sigma_{\rm xpipe}$
   assuming a fixed flat-$\Lambda$CDM fiducial cosmology
   $(\Omega_{m,\rm fid}, h_{\rm fid})$. Using CosmoSIS distances
   `distances/{z, d_a}` and `cosmological_parameters/h0`, the module
   evaluates $\chi_h(z) = h_0 (1+z) d_A(z)$ (in $h^{-1}\,\mathrm{Mpc}$)
   and compares it to the flat-$\Lambda$CDM fiducial $\chi_{h,\rm fid}(z)$
   at $\Omega_{m,\rm fid}$ (`cosmo_rescale_om_fid`, default `0.30`). Because
   both `xpipe` radii (in $\mathrm{cMpc}/h$) and surface densities (in
   $M_\odot h / \mathrm{pc}^2$ via $\Sigma_{\rm crit}^{-1} \propto \chi_l(1 - \chi_l/\chi_s)$)
   carry $h$-scaled units, all $h / h_{\rm fid}$ factors cancel identically:

   $$s_R(z) = \frac{\chi_h(z_l)}{\chi_{h,\rm fid}(z_l)}, \qquad
   s_\Sigma(z) = \frac{\chi_h(z_l)\,[1 - \chi_h(z_l)/\chi_h(z_s)]}{\chi_{h,\rm fid}(z_l)\,[1 - \chi_{h,\rm fid}(z_l)/\chi_{h,\rm fid}(z_s)]},$$

   leaving pure $\Omega_m$-dependent ratios invariant under $h_0$. The
   theory is log-log interpolated from `shear_r_perp` onto
   $\operatorname{clip}(\ln R_{\rm data} + \ln s_R(z), \ln r_0, \ln r_{-1})$
   (using `.npz` key `shear_R_data` of shape `(12, n_d)` if present,
   else `shear_r_perp`, so `apply_cosmo_rescale = T` also works together
   with `shear_r_min`/`shear_r_max` when `shear_R_data` is absent) and
   multiplied per $z$-bin by $s_\Sigma(z)$. If `shear_R_data` is present
   with `apply_cosmo_rescale = F`, the theory is log-log interpolated onto
   `shear_R_data` without rescaling ($s_R = s_\Sigma = 1$).
2. **Multiplicative shear & correlated source photo-$z$ bias
   (`apply_shear_m = T`, `apply_photoz_delta = T`):**
   Following McClintock+19 Eqs. (17) and (32), each $(z, \lambda)$ bin
   is multiplied by the 100%-correlated per-$z$-bin factor

   $$\mathcal{A}_m(z) = 1 + m + \delta(z), \qquad
   \delta(z) = \delta_{\rm mean}(z) + \delta_\sigma(z)\,u_{\rm pz},$$

   where $m$ is read from `[shear_calibration_parameters] m` when
   `apply_shear_m = T` (taken as $0$ when `F`), and `u_pz` $\sim \mathcal{N}(0, 1)$
   is a single shared nuisance parameter read from
   `[shear_calibration_parameters] u_pz` when `apply_photoz_delta = T`
   ($\delta(z) = 0$ when `F`). `photoz_delta_mean` and
   `photoz_delta_sigma` default to the three DES Y1 redshift-bin values
   `"0.009 0.002 0.004"` and `"0.021 0.020 0.022"`.
3. **Boost-factor de-dilution applied to data
   (`apply_boost_model = T`, legacy `apply_boost = T`):**
   Following McClintock+19 Eqs. (11) & (26)–(28), the boost factor is applied
   to the **data** (not the theory model), while $C_{\rm Shear}$ remains purely
   the lensing covariance (boost uncertainties come from the separate
   `boost_factor_likelihood` module in a joint likelihood with `fast_slow = T`).
   With `apply_boost_model = T`, $B_k(R; r_{s,k}, b_{0,k})$ is evaluated on
   `shear_R_data` (`cMpc/h`) from `[boost_factor_params]` and applied as
   $\mathbf{d}_{\rm corr} = \mathbf{B} \odot \mathbf{d}_{\rm raw}$ with
   $C_{\rm corr}^{-1} = \mathrm{diag}(\mathbf{B}^{-1})\, C_{\rm raw}^{-1}\, \mathrm{diag}(\mathbf{B}^{-1})$
   (or $\mathbf{d}_{\rm eff} = \ln(\mathbf{B}\odot\mathbf{d}_{\rm raw})$ with
   unchanged delta-method $C_y^{-1}$ when `log_space = T`). Setting legacy
   `apply_boost = T` applies static `.npz` `boost_B` to the data the same way;
   setting `propagate_boost_cov = T` raises `ValueError`.

Shapes are hard-asserted at setup and on every DataBlock read, so
mismatches abort before an MCMC starts. In `log_space` mode the Gaussian
is evaluated on $\ln({\rm obs})$ with the delta-method inverse
covariance $C_y^{-1}[i,j] = d_i d_j C^{-1}[i,j]$ linearised about the
fixed data vector (constant across the chain), and the theory is
floored at $10^{-300}$ so a transient non-positive prediction gives a
large finite $\chi^2$ instead of a crash. The linear-vs-log A/B
({doc}`../variants`) found statistically identical posteriors, so
`log_space = F` is the default.

## CosmoSIS setup

```ini
[likelihoods]
file = ${Y3_CLUSTER_CPP_DIR}/src/pipelines/buzzard/likelihoods/likelihood_cp.py
filename = ${DES_CLUSTER_NERSC_DIR}/data/mock/mock_dv_buzzard.npz
num_counts_section = numcounts_sij_gl
shear_1h_section   = shear1h_gl
shear_prj_section  = shear_prj_gl
verbose = F
log_space = F
```

- Ordering: last module; needs the three observable sections named
  above (the defaults are the DES Y1 names `numcountssel`,
  `shear1hmissel`, `shear_prj`, so the DES Y1 pipeline runs unchanged).
- The number of radii per bin is derived from the length of
  `data_Shear`, so both layouts are valid: 15 radii (180 shear points)
  for the Buzzard pipeline and 10 radii (120 points) for the widePlanck
  self-closure variant ({doc}`../variants`).

## Configuration options

| Option | Meaning | Units | Reference value |
|---|---|---|---|
| `filename` | data vector + inverse covariance `.npz` (required) | — | `mock_dv_buzzard.npz` |
| `num_counts_section` | DataBlock section of number counts | — | `numcounts_sij_gl` |
| `shear_1h_section` | section of $N_i$-weighted 1h shear | — | `shear1h_gl` |
| `shear_prj_section` | section of projected shear | — | `shear_prj_gl` |
| `shear_max_section` | max-model mode: theory = `<section>/vals` / $N_i$ | — | unset (`shear1h2h_max`) |
| `shear_r_perp` | comoving radii of the shear wall | cMpc/$h$ | widePlanck grid |
| `shear_r_min`, `shear_r_max` | keep `shear_r_min ≤ R ≤ shear_r_max` | cMpc/$h$ | 0, ∞ (no cut) |
| `shear_1pz_power` | multiply bin $j$ of shear by $(1+z_j)^p$ | — | 0 |
| `shear_zbin_reps` | representative $z_j$ per redshift bin | — | `0.275 0.435 0.575` |
| `apply_shear_m` | multiply theory shear by $(1 + m)$ | — | F |
| `apply_photoz_delta` | add correlated per-$z$-bin $\delta(z) = \delta_{\rm mean}(z) + \delta_\sigma(z)\,u_{\rm pz}$ | — | F |
| `photoz_delta_mean` | 3-entry $\delta_{\rm mean}(z)$ per $z$ bin | — | `0.009 0.002 0.004` |
| `photoz_delta_sigma` | 3-entry $\delta_\sigma(z)$ per $z$ bin | — | `0.021 0.020 0.022` |
| `apply_boost` | multiply `data_Shear` by static `.npz` `boost_B` (and scale `invcov_Shear` consistently) | — | F |
| `apply_boost_model` | multiply `data_Shear` by parametric $B(R; r_s, b_0)$ from `[boost_param_section]` | — | F |
| `boost_param_section` | DataBlock section holding `logrs_l*_z*`, `logb0_l*_z*` for `apply_boost_model = T` | — | `boost_factor_params` |
| `apply_cosmo_rescale` | rescale theory radii and amplitude for `xpipe` fiducial cosmology | — | F |
| `cosmo_rescale_om_fid` | fiducial $\Omega_{m,\rm fid}$ for `apply_cosmo_rescale` | — | 0.30 |
| `cosmo_rescale_z` | 3-entry lens redshifts $z_l$ per $z$ bin | — | `0.275 0.425 0.575` |
| `cosmo_rescale_zsrc` | 3-entry effective source redshifts $z_s$ (overrides `.npz` `z_src_eff`) | — | `.npz` `z_src_eff`, else `0.75 0.85 0.95` |
| `log_space` | Gaussian on $\ln(\rm obs)$ with delta method | — | F |
| `verbose` | per-sample $\log L$ breakdown | — | F |

Expected `.npz` keys: `data_NC (12,)`, `invcov_NC`, `data_Shear`,
`invcov_Shear` — each `invcov` either 1-D (diagonal) or 2-D (dense).
Optional `.npz` keys consumed when present or enabled: `shear_R_data`
(shape `(12, n_d)` in cMpc/$h$ for data-radius log-log interpolation;
incompatible with `shear_r_min`/`shear_r_max`), `z_src_eff` (3-entry
source redshifts for `apply_cosmo_rescale`), and `boost_B` (required when
`apply_boost = T`). Extra keys (e.g. the embedded
`fiducial_param_*` truth in the Buzzard file) are ignored.

## DataBlock inputs

| DataBlock input | Meaning | Units / shape | Produced by |
|---|---|---|---|
| `numcounts_sij_gl/vals` | $N_i[1]$ | `(12,)` | `NumCountsSijGl` |
| `shear1h_gl/vals` | $N_i[\gamma_t^{1h}](R)$, count-weighted | `(N_{\rm shear},)` | `Shear1hGl` |
| `shear_prj_gl/cl` (fallback `vals`) | $\gamma_t^{\rm prj}(R)$ clustered channel | `(N_{\rm shear},)` | `ShearPrjGl` |
| `shear1h2h_max/vals` | $N_i[\gamma_t^{\max}](R)$ — max-model mode only | `(N_{\rm shear},)` | `Shear1h2hMax` |
| `shear_calibration_parameters/m` | multiplicative shear bias (`apply_shear_m = T`) | scalar | values file |
| `shear_calibration_parameters/u_pz` | unit-normal photo-$z$ nuisance (`apply_photoz_delta = T`) | scalar | values file |
| `distances/{z, d_a}`, `cosmological_parameters/h0` | $\chi_h(z) = h_0 (1+z) d_A(z)$ (`apply_cosmo_rescale = T`) | `(N_z,)`, scalar | `cp_camb` / `GrowthFactor` |

## DataBlock outputs

| DataBlock output | Meaning | Units / shape | Consumed by |
|---|---|---|---|
| `likelihoods/likelihoods_like` | Gaussian $\log L$ | scalar | sampler |

In joint-likelihood runs, boost-factor parameters are constrained by the
separate {doc}`../systematics/boost_factor` (`bf_likelihood_improved.py`)
module against full 8×8 jackknife covariances, while `likelihood_cp.py`
and `likelihood_cp_selfcheck.py` apply the same parametric $B(R; r_s, b_0)$
directly to `data_Shear` (via `apply_boost_model = T`) or fall back to
static `.npz` `boost_B` (`apply_boost = T`).

[likelihood_cp_src]:
  https://github.com/estevesjh/y3_cluster_cpp/blob/master/src/pipelines/buzzard/likelihoods/likelihood_cp.py
