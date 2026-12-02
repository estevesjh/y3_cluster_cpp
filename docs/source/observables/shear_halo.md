# One-Halo Lensing

`C++` · `y3_cluster_cpp` (`src/pipelines/des_y3`) · `Cluster observable` · module `Shear1hGl` · `~9 ms/sample`

Computes the population-integrated one-halo tangential shear
$N_i[\gamma_t^{1h,\rm full}](R)$ — the centred + miscentred NFW profile
weighted by the same halo population as the number counts. The likelihood
divides by `numcounts_sij_gl/vals` to form the stacked per-cluster
profile and adds the projection term.

## Script

- Model:
  [`src/pipelines/shared/sel_gl_weights.hh`](https://github.com/estevesjh/y3_cluster_cpp/blob/master/src/pipelines/shared/sel_gl_weights.hh)
  (`y3_pipelines::SelGlWeights`, shared with {doc}`number_counts` and
  identity-certified against the production `SelGLCore`) +
  [`src/pipelines/shared/lensing_helpers.hh`](https://github.com/estevesjh/y3_cluster_cpp/blob/master/src/pipelines/shared/lensing_helpers.hh)
  (pipeline-owned lensing helpers; production `Shear1hMisSel.so` keeps
  its own `SelGLCore` + `lensing_weights.hh` pair, untouched).
- Module driver:
  [`src/pipelines/des_y3/shear_1h2h/cpp/0d/Shear1hGl.cc`](https://github.com/estevesjh/y3_cluster_cpp/blob/master/src/pipelines/des_y3/shear_1h2h/cpp/0d/Shear1hGl.cc)
  (`DEFINE_COSMOSIS_SCALAR_EVALUATOR_MODULE`) — bitwise-equivalent to
  DES Y1's `Shear1hMisSel.so` ({doc}`../variants`), own module label
  and output section.
- Compiled library loaded by CosmoSIS:
  `${Y3_CLUSTER_CPP_DIR}/release-build/src/modules/des_y3_shear1h_0d_cpp/Shear1hGl.so`.
- Disk tables: `data/nfw_off_center/*gamma*` — $1000 \times 1000$ log-log
  grids of the gamma-kernel miscentred NFW in
  $(R/r_s, R_{\rm mis}/r_s)$, loaded once at module construction, built
  at a single **frozen $\rho_{\rm ref}=\rho_{m,0}$** — see "Evaluating the
  frozen table at any redshift" below for how a per-sample $z$ is folded
  in without rebuilding it.

## Numerical framework

The full integral — the population operator $N_i[f]$
({doc}`number_counts`) with the miscentering-mixture shear weight:

$$N_i[\gamma_t^{1h,\rm full}](R) = \int d\ln M \int dz\;
\Omega(z)\,\frac{dV}{d\Omega\,dz}\,\frac{dn}{d\ln M}(M,z)\,
S_{ij}(\ln M, z)\;\gamma_t^{1h,\rm full}(R; M, z),$$

$$\gamma_t^{1h,\rm full}(R; M, z) =
\Big[(1 - f_{\rm mis})\,\Delta\Sigma_{\rm NFW}(R, M)
+ f_{\rm mis}\,\Delta\Sigma_{\rm mis}\big(R, M;\, \tau_{\rm mis} R_\lambda\big)\Big]\,
\langle\Sigma_{\rm crit}^{-1}\rangle(z),$$

The count-weighted lensing operator and its miscentering treatment
follow
[DES Cluster et al. 2023](https://ui.adsabs.harvard.edu/abs/2023arXiv230906593A/abstract)
(arXiv:[2309.06593](https://arxiv.org/abs/2309.06593)), the reference
paper for this software suite, using the DES Y3 redMaPPer miscentring
calibration of
[Kelly et al. 2024, MNRAS 533, 572](https://ui.adsabs.harvard.edu/abs/2024MNRAS.533..572K/abstract)
(arXiv:[2310.13207](https://arxiv.org/abs/2310.13207)) — the Gamma
offset kernel, an updated analysis of the DES Y1 calibration of
[Zhang et al. 2019, MNRAS 487, 2578](https://ui.adsabs.harvard.edu/abs/2019MNRAS.487.2578Z/abstract)
(arXiv:[1901.07119](https://arxiv.org/abs/1901.07119)) —

with $R_\lambda = (\lambda/100)^{0.2}\,h^{-1}$Mpc per richness bin.
This is **target-cluster miscentering** — the assigned redMaPPer centre
offset from the true halo centre, with $(f_{\rm mis}, \tau_{\rm mis})$
as nuisance parameters — distinct from the parameter-free
neighbouring-halo offset inside the two-halo term
({doc}`shear_projection`). Both mixture pieces are linear in
$\Delta\Sigma$, so the one-halo + projection sum in the likelihood is
exact (tangential shear, not reduced shear —
{doc}`../math/index`).

Evaluation is fixed Gauss–Legendre with the redshift axis contracted
once per sample into mass weights $W_{ij}(\ln M)$; each of the 180 wall
points is then one 1-D mass sum ($\sim 16\times$ faster than the
retired per-(bin, $R$) Cuhre path, deterministic cost). **The complete
step-by-step recipe lives in {doc}`../numerics/index`,
§"The number-counts and one-halo lensing recipe, step by step".**

Setting `miscentering/f_mis = 0` recovers the centred-only `Shear1hSel`
result ({doc}`../variants`). Model derivation: {doc}`../math/index`;
miscentering model: {doc}`../math/index`.

### Evaluating the frozen table at any redshift (`one_halo_physical_density`)

The NFW disk tables are built once, at a single fixed reference density
$\rho_{\rm ref}=\rho_{m,0}$ (comoving, frozen at $z=0$). Rebuilding them
per-sample at the halo's actual physical mean density,
$\rho_m(z)=\rho_{m,0}(1+z)^3$ — the convention Buzzard's own halo
catalog uses (issue #22) — would mean tabulating over mass **and**
dozens of $z$ values instead of one table. NFW self-similarity avoids
that entirely: the profile has exactly one length scale, $r_s$, and
every lensing observable has the Wright & Brainerd (2000) form
$(\Sigma,\bar\Sigma) = \Sigma_0\cdot(\text{dimensionless function of }R/r_s)$
with the **same** prefactor $\Sigma_0 \equiv 2\rho_s r_s$ for both, so
$\Delta\Sigma(R) = \Sigma_0\cdot F(R/r_s)$ too. Only $\rho_{\rm ref}$
changes between conventions ($M$, $c$ are the same halo); at fixed
$(M,c)$,

$$r_{200}=\Big[\frac{3M}{4\pi\cdot200\cdot\rho_{\rm ref}}\Big]^{1/3},\quad
r_s=\frac{r_{200}}{c},\quad \rho_s=\delta_c(c)\,\rho_{\rm ref}
\;\;\Longrightarrow\;\;
\Sigma_0 = 2\rho_s r_s \propto \rho_{\rm ref}^{2/3}.$$

($\rho_s\propto\rho_{\rm ref}^{1}$, $r_s\propto\rho_{\rm ref}^{-1/3}$;
the product nets the $2/3$ power.) Plugging in the physical/frozen
density ratio, $\rho_{\rm ref,phys}/\rho_{\rm ref,frozen}=(1+z)^3$,
gives $\Sigma_0$'s redshift dependence directly:
$[(1+z)^3]^{2/3}=(1+z)^2$. Combined with the $r_s\propto\rho_{\rm
ref}^{-1/3}$ shrink — smaller $r_s$ at fixed physical $R$ is the same
argument as querying the **frozen**-table shape at a bigger radius,
$R(1+z)$ — the exact identity is

$$\Delta\Sigma_{\rm phys}(R\mid z) = (1+z)^2\;\Delta\Sigma_{\rm frozen}\big(R\,(1+z)\big).$$

So the physical-density evaluation costs **zero new tables**: query the
one frozen-$z{=}0$ disk table at $R(1+z)$ instead of $R$, multiply by
$(1+z)^2$. Opt-in via `[halo_model] one_halo_physical_density = T`
(incompatible with `one_halo_z_density \neq 0`); implemented as
`z_amp_power=2` folded into the $z$-integration weight
(`sel_gl_weights.hh::build_weights`) and the `R\to R(1+z)` query
rescale at the bin's $z_{\rm eff}$ (`shear1h_gl_t.hh::evaluate`). Not
yet implemented for `Shear1h2hMaxGpu` or the Python explicit
mirrors (fails loudly there); `Shear1h2hMax` (C++ and Python) does not
use it — its one-halo arm is the centred NFW table at the frozen
reference density. See GitHub issue #22 for the Buzzard
validation this identity answers.

## CosmoSIS setup

```ini
[Shear1hGl]
file = ${Y3_CLUSTER_CPP_DIR}/release-build/src/modules/des_y3_shear1h_0d_cpp/Shear1hGl.so
bin_index = 0 1 2 3 4 5 6 7 8 9 10 11
r_perp = 0.0426 0.0669 0.1045 0.1652 0.2607 0.4117 0.6505 1.0257 1.6181 2.5537 4.0265 6.3490 10.0107 15.7832 24.8771
zt_low  = 0.05
zt_high = 0.80
lnm_low  = 29.9336
lnm_high = 36.7300
n_lnm = 96
n_z   = 64
lob_centers = 25.0 37.5 52.5 130.0
```

- Ordering: after `sel_function`, `halo_model` (with
  `compute_lensing_1h = T` — it reads the NFW $\Delta\Sigma$ table),
  `average_sigma_crit_inv`, `MfTinker`, `cp_camb`.
- Grid: 12 bins × 15 radii = **180** points, matching the Y1 WL covariance
  layout (`wl_cov.txt`) asserted by the likelihood.
- No adaptive-Cuhre knobs — fixed Gauss-Legendre only, same `n_lnm`/`n_z`
  convention as {doc}`number_counts`.

## Configuration options

| Option | Meaning | Units | Reference value |
|---|---|---|---|
| `bin_index` × `r_perp` | Cartesian wall grid (bin slow, $R$ fast) | $R$: cMpc/$h$ | 12 × 15 |
| `zt_low`, `zt_high` | true-redshift limits | — | 0.05, 0.80 |
| `lnm_low`, `lnm_high` | mass limits | $\ln(M_\odot/h)$ | 29.9336, 36.7300 |
| `n_lnm`, `n_z` | GL nodes (`n_z`: `z_rule = global` only) | — | 96, 64 (defaults) |
| `z_rule` | true-$z$ quadrature: `composite` (panel breaks at the photo-$z$ steps, the seam and the $\Omega(z)$ breakpoints; see {doc}`../numerics/index`) or `global` (one GL panel of `n_z` nodes on the bilinear `S_stack`, the pre-2026-11 rule) | — | `composite` (default) |
| `n_z_panel`, `z_step_width` | GL nodes per composite panel; half-width $L$ of the panel around each step, in $\sigma_z$ | — | 8, 5.0 (defaults) |
| `sel_interp` | `S_rich_stack` interpolation in the composite rule: `spline` (tensor natural cubic) or `bilinear` | — | `spline` (default) |
| `lob_centers` | richness-bin centres driving $R_\lambda$ | — | 25 37.5 52.5 130 (default) |

DES Y1's `Shear1hMisSel.so` additionally supports `method = idea2` (a
2nd-order moment expansion); `Shear1hGl.so` always does the exact
GL mass sum ({doc}`../variants`).

## DataBlock inputs

Everything {doc}`NumCountsSijGl <number_counts>` reads, plus:

| DataBlock input | Meaning | Units / shape | Produced by |
|---|---|---|---|
| `haloModel/{r_sigma, lnM, dSigma_nfw}` | centred NFW $\Delta\Sigma(R, M)$ spline | cMpc/$h$; `(100, 128)` | `halo_model` (`compute_lensing_1h = T`) |
| `average_sigma_crit_inv/{zlense, sci_average}` | $\langle\Sigma_{\rm crit}^{-1}\rangle(z)$, folded into the $z$ weight | `(50,)` | `average_sigma_crit_inv` |
| `miscentering/f_mis`, `miscentering/tau_mis` | miscentred fraction and offset scale | scalars | values file — **required**, no in-code fallback (Y3 fiducial 0.22 / 0.17) |
| `haloModel/rho_m_ref` | reference density of the miscentred NFW boundary and amplitude (unified $\rho_m$ convention) | scalar | `halo_model` |

## DataBlock outputs

| DataBlock output | Meaning | Units / shape | Consumed by |
|---|---|---|---|
| `shear1h_gl/vals` | $N_i[\gamma_t^{1h,\rm full}](R)$, bin slow / radius fast | `(180,)` | `likelihoods` |

DES Y1's `Shear1hMisSel.so` writes `shear1hmissel/vals` instead — the
two sections never collide ({doc}`../variants`).

## DES Y3 implementations

This module is the `0d` $z$-contracted cell (zero adaptive dimensions;
formerly `fast_mass`) — the reference pipeline's choice per the
"Recommended methods" table of `src/pipelines/des_y3/README.md`. The
other cells under `src/pipelines/des_y3/shear_1h2h`
({doc}`../pipeline_organization`); costs are per sample on the
180-point wall (Perlmutter CPU, A100 for CUDA), precision is quoted
against the adaptive `3d` Python reference (reported integration error
$\le 10^{-6}$; the `3d` C++/CUDA rows were re-measured on the reduced
6-point corner wall):

| Dims | Backend | Implementation and status | Cost | Precision vs 3d |
|---|---|---|---:|---|
| `3d` | Python | `shear1h3d` — adaptive explicit $(\lambda_{\rm true},\ln M,z)$ one-halo miscentred reference | 35 s | reference |
| `3d` | C++ | `Shear1h3d.so`; adaptive Cuhre | 51 s | 2.6e-4 |
| `3d` | CUDA | `Shear1h3dGpu.so`; PAGANI on A100 | 32 s | 3.0e-4 (4.3e-5 vs the C++ twin) |
| `0d` | Python | `shear1h_explicit_gl.py` — explicit fixed-GL 3-dim grid | 149 ms | 4.9e-5 |
| `0d` | **C++ (this page)**, Python | `Shear1hGl.so` / `shear1h_gl.py` — exact redshift contraction, 1-dim GL mass sum; bitwise-equivalent to `Shear1hMisSel.so` | 9 ms (Python 74 ms) | 8.4e-4 (identity with production) |
| `0d` | Python, C++ | `Shear1h2hMax` — traditional 3D halo-exclusion max model, $z$-resolved 2-dim GL sum; `profile_method = piecewise_approx` (default) or `gauss_legendre` (full integral), with optional `bsel`, `miscentering`, and opt-in `reduced_shear` (C++ only); a model option, not in the reference pipeline ({doc}`second_halo_term`) | piecewise 3 ms (Python 14 ms); GL 64/32 0.12 s (Python 0.35 s); Apple M5 | not compared with 3d (the 3d max reference keeps miscentering); piecewise within 0.43% of GL, GL 5.8e-5 node convergence |
| `0d` | CUDA | `Shear1h2hMaxGpu.so` — older miscentred piecewise max model (no `profile_method`) | 8 ms | historical: agreed with the earlier miscentred C++ to 6.4e-15 |

### `Shear1h2hMax` reduced shear & `Miscentering` surface-density interface

In `Shear1h2hMax` (`src/pipelines/des_y3/shear_1h2h/cpp/0d/shear1h2h_max_t.hh`),
opt-in reduced shear (`reduced_shear = T`, default `F`) requires
`scrit_inv_bins` of length 3 (per-$z$-bin) or 12 (per-bin) in comoving
units $\mathrm{pc}^2 / (h\,M_\odot) = h_{\rm fid}(1+z_b)^2\langle\Sigma_{\rm crit}^{-1}\rangle_{\rm phys}$.
Matching McClintock+19 Eqs. (31)–(31b), the factor

$$\mathcal{G}_b(R) = \left[1 - \min\!\left(\langle\Sigma(R)\rangle_b\,\Sigma_{\rm crit,com}^{-1},\; 0.9\right)\right]^{-1}$$

is applied **outside** the $(\ln M, z)$ stacking integral and
miscentering convolution ($\Delta\Sigma_{\rm red} = \mathcal{G}_b(R)\,d_{\rm tot}$,
with $\langle\Sigma(R)\rangle_b = s_{\rm tot}/W_{\rm norm}[b]$).

When `miscentering = T`, the stacked miscentred surface density $s_{\rm mis}$
is supplied by [`Miscentering`][miscentering_src]
(`src/pipelines/systematics/miscentering/Miscentering.hh`) through
`MiscenteringOperator::surface_density_row` (which builds `LogRadialGrid`
row weights for $\Sigma_{\rm mis}(R) = \sum_m \mathrm{row}_m\,\Sigma(r_m)$
alongside `excess_surface_density_row`) and `Miscentering::evaluate_sigma`.
`Miscentering::evaluate_sigma` supports `mis_method = gauss_legendre` only
and throws `std::logic_error` for `mis_method = cuhre` (and `Shear1h2hMax`
rejects `reduced_shear = T` with `mis_method = cuhre` with
`std::invalid_argument`).

[miscentering_src]:
  https://github.com/estevesjh/y3_cluster_cpp/blob/master/src/pipelines/systematics/miscentering/Miscentering.hh

Validators:
`validate_fast_vs_production.py`,
`validate_explicit_vs_production.py`,
`validate_shear1h2h_max.py`; tests in
{doc}`../testing/src_pipelines_des_y3`.
