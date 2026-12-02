# Pipeline variants

The main walkthrough ({doc}`running`) documents the DES Y3 reference
pipeline (`des_y3.ini`), which swaps three DES Y1 production modules
for algorithmically-identical `src/pipelines/des_y3` fixed-GL (formerly `fast_mass`)
implementations. This page lists: the DES Y1 pipeline those modules
replace, and every other retained variant — what changes, which
observable changes, its status (comparative / validation-only), and how
its theory vector differs from the reference.

## DES Y1 pipeline — `mock_mcmc_buzzard.ini`

The production pipeline `des_y3.ini` mirrors, byte-identical except for
the three observable stages:

| DES Y3 reference (`des_y3.ini`) | DES Y1 pipeline (`mock_mcmc_buzzard.ini`) | Relationship |
|---|---|---|
| `NumCountsSijGl` | `NumCountsSel` | algorithmically identical ("by identity") |
| `Shear1hGl` | `Shear1hMisSel` | bitwise-equivalent |
| `ShearPrjGl` | `shear_prj_frozen_physics` | same `ShearPrjCore`/`ShearPrjFrozenPhysics` family, exact-$z$ instead of frozen |

Everything else — `consistency`, `GrowthFactor`, `cp_camb`, `MfTinker`,
`halo_model`, `average_sigma_crit_inv`, `sel_function`, `b_sel_marg`,
`bsel`, `likelihoods` — is the same module in both pipelines;
`des_y3.ini` passes the des_y3 output-section names to the likelihood
explicitly ({doc}`observables/likelihood`).

| Variant | Modules changed | Observable changed | Status |
|---|---|---|---|
| DES Y1 pipeline (`mock_mcmc_buzzard.ini`) | `NumCountsSijGl`/`Shear1hGl`/`ShearPrjGl` → `NumCountsSel`/`Shear1hMisSel`/`shear_prj_frozen_physics` | none (same theory vector) | previous-generation reference, see above |
| widePlanck self-closure (`mock_mcmc_cp_camb.ini`) | none (data + grids + `unity = T`) | $\Delta\Sigma$ on 10 radii instead of $\gamma_t$ on 15 | comparative (closure + sampler A/B) |
| Mock data-vector writer (`generate_mock_dv.ini`) | `likelihoods` → `generate_mock_dv` | none (writes the DV) | tooling |
| Full projection evaluator (`shear_prj`) | `shear_prj_frozen_physics` → `ShearPrjEvaluator` | same $\gamma_t^{\rm prj}$, exact $z$-resolved clustered channel | validation-only |
| Adaptive projection backends (`ShearPrjGsl`, `ShearPrjCuhre`, `ShearPrjFrozenCuhre`) | projection stage | same, adaptive quadrature | validation-only |
| Centred one-halo (`Shear1hSel`) | `Shear1hMisSel` → `Shear1hSel` | $\gamma_t^{1h}$ without miscentering | historical / validation |
| PAGANI selection-bias benchmarks (`P1/I1/I2PaganiIntegrand`) | `b_sel_marg` → 3 GPU modules | same $(P_1, I_1, I_2)$ | validation-only |
| `Shear1h2hMax` ($1h{+}2h$) | `+ halo_model` 2h | 3D exclusion $\max(\xi_{1h}, b\,\xi_{\rm mm})$ | **model option** |
| Population diagnostics (`MassWeightedSel`, `BiasWeightedSel`, `n_operator_ratios`) | added after `NumCountsSel` | adds $\langle M\rangle_i$, $\langle b\rangle_i$ | diagnostics |

## widePlanck self-closure — `mock_mcmc_cp_camb.ini`

The **module list is byte-identical** to the Buzzard reference; only data
and tuning differ:

- **Data vector**: `mock_dv_widePlanck_jkcov.npz` — the pipeline's own
  fiducial prediction (12 NC + **120** shear points, 10 radii
  $R \in [0.2, 5]$ cMpc/$h$), with diagonal Poisson number-count
  covariance and the Buzzard jackknife shear covariance. The test:
  $\log L \approx 0$ at the fiducial point and posterior recovery of the
  10 varied parameters. (The Buzzard run instead fits an external
  simulation measurement — recovery bias is the signal.)
- **Observable convention**: `average_sigma_crit_inv` runs with
  `unity = T`, so the "shear" vector is $\Delta\Sigma$ rather than
  $\gamma_t$.
- **Emulator files**: the `_s8_` artifact variants
  (`camb_linear_s8_v3c_emulator.npz`, `camb_linear_nonu_s8_v3c_…`).
- **Tuning**: `Shear1hMisSel.eps_rel = 5e-3` (legacy knob),
  `halo_model` `R_perp` grid 0.1–20, `[output] lock = F`, and a correct
  CosmoSIS `[polychord]` block (`live_points = 500`,
  `num_repeats = 60`, `tolerance`, `base_dir`, …) — the Buzzard ini's
  `[polychord]` keys are stale non-CosmoSIS names and must be overridden
  on the command line ({doc}`running`).
- This ini hosted the linear-vs-log-space likelihood A/B (PolyChord jobs
  55014977 / 55040404): statistically identical posteriors and identical
  convergence cost, so `log_space = F` stays the default.

`generate_mock_dv.ini` reuses the same 12 forward modules with the
likelihood replaced by the `generate_mock_dv` finisher, which writes the
self-closure `.npz`.

## Projection-stage backends

All share the physics of {doc}`observables/shear_projection`; each
hard-codes its own `module_label()`, so ini section names must match.
They also all write their outputs under distinct sections **except** that
`ShearPrjFrozenPhysics` aliases `shear_prj/*` — never co-load it with
`ShearPrjEvaluator`.

- **`ShearPrjEvaluator`** (section `shear_prj`,
  `src/models/sigma_prj_t.hh` over `sp_detail::ShearPrjCore`) — the
  full-fidelity fixed-GL evaluator: the clustered channel keeps
  $n(M,z)\,b(M,z)$ resolved in $z$ instead of frozen at $z^{\rm ob}$,
  and $\Omega(z)$ is hard-excluded. Outputs `shear_prj/{vals, rnd, cl}`.
  Sibling wrappers over the same core publish `sigma_prj/*`
  ($\Sigma^{\rm prj}$) and `dsigma_prj/*` ($\Delta\Sigma^{\rm prj}$) for
  diagnostics. The frozen module agrees to $< 0.2\%$ at the reference
  settings and is $\sim 3.2\times$ faster.
- **`ShearPrjGsl`** (section `shear_prj_gsl`, defined but not loaded in
  the Buzzard ini) — GSL QAGP outer-$z$ adaptive integration with an
  explicit breakpoint at $z = z^{\rm ob}$ for the
  $\xi_{\rm NL}(|\Delta\chi|)$ cusp; includes $\Omega(z)$.
- **`ShearPrjCuhre`** — adaptive Cuhre on the inner $(z, \ln M)$;
  $\sim 30\times$ slower; head-to-head convergence checks.
- **`ShearPrjFrozenCuhre`** ("Option E",
  `src/models/sigma_prj_frozen_interp_t.hh`) — the frozen-physics
  reduction driven by continuous Cuhre instead of the fixed grid.

## Centred one-halo — `Shear1hSel`

`NOperatorSelRadial<Shear1hWeight>` (Cuhre-driven,
`src/modules/num_counts_sel/Shear1h.cc`), writing `shear1hsel/vals`: the
$f_{\rm mis} = 0$ limit of `Shear1hMisSel`. Setting
`miscentering/f_mis = 0` in the reference module reproduces it — the
closure check used when the miscentering branch landed. Earlier mock data
vectors were generated against this branch.

## PAGANI selection-bias benchmarks

`P1PaganiIntegrand` / `I1PaganiIntegrand` / `I2PaganiIntegrand`
(`src/modules/b_sel_marg_cpu/`) run one adaptive GPU integral per
(bin, operator) over the same integrand as `b_sel_marg`. Reference-only:
the fixed-GL co-computing path is $\sim 10^3\times$ faster on the wall
grid (0.17 s vs 208 s), and PAGANI computes $I_2$ rather than $J$, so it
inherits the $I_2 - I_1$ cancellation the production module avoids.

## Traditional 1h+2h max model — `Shear1h2hMax`

The pre-projection shear model: run `halo_model` with
`compute_lensing_2h = T` ({doc}`observables/second_halo_term`), and
formulate the one-halo and biased two-halo terms via 3D halo exclusion and
piecewise approximation (rather than a 2D pointwise maximum or sum):

1. In 3D real space, halo exclusion is defined on the correlation function:
   $$\xi_{\rm hm}(r) = \max\left[\xi_{1h}(r),\; b(M, z)\,\xi_{\rm mm}(r, z)\right],$$
   with transition radius $r_{\rm trans}$ where $\xi_{1h}(r_{\rm trans}) = b(M, z)\,\xi_{\rm mm}(r_{\rm trans}, z)$.
2. The projected excess surface density $\Delta\Sigma_{\max}$ is approximated around transition radius and is assembled
   by building a piecewise function:
   $$\Delta\Sigma_{\max}(R \mid M, z) = \begin{cases}
   \Delta\Sigma_{1h}(R) + \Delta_{\rm gap}^1 \left(\frac{R}{r_{\rm trans}}\right)^2, & R < r_{\rm trans}, \\[6pt]
   b(M, z)\,\Delta\Sigma_{\rm hh}(R) + \frac{C_0}{R^2} \times 10^{-12}, & R \ge r_{\rm trans},
   \end{cases}$$
   where $C_0 = \Delta M_{\rm 3D}(r_{\rm trans}) / \pi$ (in $M_\odot/h$) and
   $\Delta_{\rm gap}^1 = \Delta\Sigma_{\max}(r_{\rm trans}) - \Delta\Sigma_{1h}(r_{\rm trans})$.
   This is `profile_method = piecewise_approx` (default), a fast and
   precise approximation; `profile_method = gauss_legendre` computes the
   full integral of $\xi_{\max}$ on Gauss–Legendre nodes (~1e-5
   precision at ~100× the cost; {doc}`observables/second_halo_term`).
   By default (`miscentering = F`), $\Delta\Sigma_{1h}$ is the centred
   NFW profile; opt-in `miscentering = T` applies gamma-kernel
   miscentering (`mis_method = gauss_legendre | cuhre`, reading
   `miscentering/{f_mis, tau_mis}`) to the full centred max-model
   profile (after `Bsel` when enabled).

$$\gamma_t^{\rm theory}(R \mid i) =
N_i[\Delta\Sigma_{\max}](R)\,\langle\Sigma_{\rm crit}^{-1}\rangle / N_i[1].$$

Opt-in reduced shear (`reduced_shear = T`, default `F`, C++
`Shear1h2hMax` only) multiplies the stacked (and optionally `Bsel`- and
miscentering-corrected) numerator $d_{\rm tot}$ by the McClintock+19
Eqs. (31)–(31b) boost factor **outside** the $(\ln M, z)$ stacking
integral and miscentering convolution:

$$\mathcal{G}_b(R) = \left[1 - \min\!\left(\langle\Sigma(R)\rangle_b\,\Sigma_{\rm crit,com}^{-1},\; 0.9\right)\right]^{-1},$$

with `scrit_inv_bins` supplied in comoving units
$\mathrm{pc}^2 / (h\,M_\odot) = h_{\rm fid}(1+z_b)^2\langle\Sigma_{\rm crit}^{-1}\rangle_{\rm phys}$
as a 3-entry per-$z$-bin or 12-entry per-bin vector (`gauss_legendre`
miscentering only; `mis_method = cuhre` with `reduced_shear = T` is
rejected).

Implemented by [`Shear1h2hMax`][shear1h2h_max_src] (C++ `Shear1h2hMax.cc` / `shear1h2h_max_t.hh`
and its Python twin `shear1h2h_max.py`, which write the same `shear1h2h_max/vals` and must
not both run in one pipeline; the CUDA `Shear1h2hMaxGpu.cu` still implements the older
miscentred piecewise model) — a **model option**, not part of the reference pipeline
({doc}`../running`, {doc}`observables/second_halo_term`).
Unlike the one-halo operator, the two-halo term is $z$-dependent, so the
redshift integral cannot be contracted past the profile the way the one-halo $z$-contracted `0d`
path does elsewhere — `Shear1h2hMax` (also `0d`: fixed-GL only) keeps a $z$-resolved
tabulated weight and does a double fixed-GL contraction instead.

[shear1h2h_max_src]:
  https://github.com/estevesjh/y3_cluster_cpp/blob/master/src/pipelines/des_y3/shear_1h2h/python/0d/shear1h2h_max.py

vs the reference's $1h^{\rm mis} + {\rm prj}$: no miscentering
suppression at small $R$ and no $b_{\rm sel}$ boost at large $R$
(quantified in {doc}`observables/second_halo_term`, once its comparison
figure is regenerated with this correct composition — see that page's
note). Status: **model option** — and the wired production
`SigmaTotSel`/`DSigmaTotSel` modules remain broken
({doc}`modules/historical`), which is why `Shear1h2hMax` reads
`haloModel/dSigma_hh` directly rather than through them.

Likelihood wiring: `src/pipelines/buzzard/likelihoods/likelihood_cp.py` consumes the max model
with `shear_max_section = shear1h2h_max` (theory =
`shear1h2h_max/vals` / $N_i$, no projection term). Selection-bias
corrections for the max profile are enabled with `bsel = T` and
`bsel_model = Costanzi26 | Sunayama23` on `Shear1h2hMax`
({doc}`systematics/bsel_profile`).

## Population diagnostics

`MassWeightedSel` ($f = M$) and `BiasWeightedSel` ($f = b(M,z)$) are
Cuhre-driven siblings of `NumCountsSel` producing $N_i[M]$ and $N_i[b]$;
the unregistered `n_operator_ratios` finisher turns them into
$\langle M\rangle_i$, $\langle b\rangle_i$. Not part of the reference
likelihood.

## Retired

Reduced shear $g_t = \gamma_t/(1-\kappa)$ in the linear $1h + {\rm prj}$
pipeline (denominator retired 2026-05-11 — required for the linear
1h + prj sum; `Shear1h2hMax` retains opt-in McClintock+19
`reduced_shear = T`), the standalone `prj_params` DataBlock module, the
`red_shear_prj` module name, and the per-(bin, $R$) Cuhre
`NOperatorSel*` evaluators. Inventory: {doc}`modules/historical`.
