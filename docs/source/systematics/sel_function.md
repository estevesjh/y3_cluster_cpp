# Selection Function

`Python` · `y3_cluster_cpp` (`src/pipelines/systematics/selection_richness/`) · `Systematics` · module `sel_function` · `197 ms/sample`

Pre-tabulates, once per sample, the joint richness + photo-$z$ selection
function $S_{ij}(\ln M, z)$ for all 12 observed bins on one shared grid.
`NumCountsSijGl`, `Shear1hGl` (and `Shear1h2hMax`) slice their bin's plane
from the packed tensor and contract it inside their population integrals.

## Script

- Source: [`src/pipelines/systematics/selection_richness/python/sel_function.py`](https://github.com/estevesjh/y3_cluster_cpp/blob/master/src/pipelines/systematics/selection_richness/python/sel_function.py).
- Loaded by CosmoSIS as a Python module.

`src/modules/sel_function/sel_function.py` remains a thin compatibility shim.
The DES Y3 configurations load the systematics file directly, and
`systematics/selection_richness/python/sel_kernels.py` uses the same module.
The HOD and lambda quadrature remain shared with the selection-bias module
through `shared/datablock_models.py`.

## Numerical framework

The full integral: the **richness selection function** — the probability
that a halo of mass $M$ at true redshift $z^{\rm tr}$ is observed inside
the $(i, j)$ bin — is the redMaPPer selection function
$\mathcal S_{ij}$ integrated against the intrinsic richness–mass
relation,

$$S_{ij}(M, z^{\rm tr}) =
\int_{\Delta\lambda_i}\! d\lambda^{\rm ob}
\int_{\Delta z_j}\! dz^{\rm ob}
\int_0^\infty\! d\lambda^{\rm tr}\;
P(\lambda^{\rm ob}\mid\lambda^{\rm tr}, z^{\rm tr})\,
P(z^{\rm ob}\mid z^{\rm tr}, \Delta\lambda_i)\,
P(\lambda^{\rm tr}\mid M, z^{\rm tr}).$$

Both bin integrals are analytic, so the tabulated tensor is

$$S_{ij}(\ln M, z) = S_i(\ln M, z)\,\mathcal S_j(z)
= \Big[\textstyle\sum_k W_k\,
\mathcal S_i(\lambda_k, z)\, P_{\rm HOD}(\lambda_k \mid M, z)\Big]\,
\mathcal S_j(z),$$

with the **observed-richness kernel** $\mathcal S_i$ (the closed-form
Gaussian + EMG CDF difference at the bin edges,
{doc}`../modules/richness_mass`), the **observed-redshift kernel**
$\mathcal S_j$ (a Gaussian CDF difference of width `sigma_z`,
{doc}`../modules/redshift_kernel`), and the shifted-Poisson
$P_{\rm HOD}$. Only the $\lambda^{\rm tr}$ integral is numerical.

The recipe, per sample:

1. Per $(\ln M, z)$ cell, place $N_q = 32$ Gauss–Legendre nodes in
   $\lambda^{\rm tr}$ on the adaptive bracket
   $[\mu_{\rm eff} - L\sigma_{\rm eff},\, \mu_{\rm eff} +
   L\sigma_{\rm eff}]$, with
   $\sigma_{\rm eff} = \sqrt{\mu_{\rm sat} +
   (\sigma_\lambda\mu_{\rm sat})^2}$ and $L = 6$; evaluate
   $P_{\rm HOD}$ on the full $(192, 64, 32)$ tensor with the continuous
   shifted-Poisson log-Gamma equation (narrow-Gaussian fallback where
   $\mu_{\rm sat} \le 10^{-8}$).
2. Evaluate the 8 EMG coefficient splines on the 1-D $z$ grid only
   (saves $\sim 130$ ms/sample), broadcast to
   $(\mu, \sigma, \tau, f^{\rm prj})$ at each node.
3. Compute the EMG CDF via `erfcx` at the **5 unique bin edges**
   $\{20, 30, 45, 60, 200\}$ and difference, giving all four
   $\mathcal S_i$ tables at once.
4. Contract the existing `PHOD * PLOB_LTR` integrand over true richness
   into one $(\ln M,z)$ surface per unique edge, subtract the lower-edge
   surface from the upper-edge surface for every configured richness bin,
   multiply by $\mathcal S_j(z)$, and pack into `S_stack`.

The Python kernels match the C++ models
(`src/models/mor_hod_t.hh`, `src/models/richness_kernel_t.hh`)
line-for-line. Full derivation: {doc}`../math/index`.

### Fast execution path

The refactor does not replace the production contraction with a generic
per-node Python implementation. `execute()` constructs one shared `PHOD`
datavector for the current sample and passes that object to the existing
fused `@njit` boundary. Only the normalized scalar fields cross into
`_compute_lam_nodes_and_P_HOD_nb`, because Numba cannot consume the Python
dataclass. That kernel computes the adaptive bracket, reuses the cell-level
HOD quantities across all true-richness nodes, and fills the preallocated
output arrays in place. The shared `PHOD` NumPy path is the
readable/reference implementation and is used by `bsel`; the tests compare
the fast selection path against it.

### Shared ownership and lifecycle

`setup()` owns only values that cannot change with a sampled datablock:
the configured bin edges, the common `lnM` and `z` grids, the canonical
Gauss–Legendre nodes, and the per-module projection-spline cache.
`execute()` reads the current datablock through `DataBlockSource`, constructs
the current `PHOD`, and runs the fast numerical contraction.

The compatibility helpers `_read_mor`, `_p_hod_scalar`, and `_mu_sat` remain
available to the full-ltmz reference code and unit tests, but they delegate to
`datablock_models.HODParameters` and `PHOD`; they do not carry a second HOD
implementation. The only intentionally separate HOD implementation is the
fused Numba kernel, retained for the production performance path.

The selection contraction is represented as a small set of 2-D datavectors
rather than a new observed-richness quadrature grid:

```text
weighted_hod              (lnM, z, ltr)
edge_integrals            (lambda_edge, lnM, z)
richness_selection        (bin, lnM, z)
S_stack                   (bin, z, lnM)
```

`edge_integrals` is the integrated `PHOD * PLOB_LTR` quantity. Since the
observed-richness integral is analytic, `PLOB_LTR` enters through its CDF at
the two bin edges. This avoids materializing a redundant
`(lambda_true, lambda_observed)` tensor.

## Gaussian threshold model (`selection_model = gaussModel`)

The default observed-richness kernel is the EMG projection kernel
(`selection_model = emg`). `gaussModel` replaces it by a two-Gaussian
threshold selection function fitted to the Buzzard halo catalogue with an
unbinned binomial likelihood: the probability that a halo of intrinsic
richness $\lambda^{\rm tr}$ at true redshift $z^{\rm tr}$ hosts a
redMaPPer cluster with $\lambda^{\rm ob}\ge\lambda_{\rm cut}$. With
$\Phi$ the normal cumulative distribution function,

$$
\begin{aligned}
f^{\rm miss} &= \min\!\left[A\left(\frac{\lambda^{\rm tr}}{20}\right)^{-\alpha},\,0.98\right],\\
\lambda_{\rm c} &= B\,\lambda_{\rm cut}\left(\frac{\lambda_{\rm cut}}{20}\right)^{\beta},
\qquad
\sigma_{\rm c} = C\left(\frac{\lambda_{\rm cut}}{20}\right)^{-\gamma},\\
\mu^{\rm cl} &= \frac{2\lambda_{\rm cut}}{\lambda_{\rm cut}+\lambda_{\rm c}},
\qquad
\sigma^{\rm cl} = \sigma_{\rm c}\,\frac{\mu^{\rm cl}(2-\mu^{\rm cl})}{2},
\qquad
\mu^{\rm cont} = \mu^{\rm cl}+d,
\qquad
\sigma^{\rm cont} = r\,\sigma^{\rm cl},\\
u_{\rm cut} &= \frac{2\lambda_{\rm cut}}{\lambda_{\rm cut}+\lambda^{\rm tr}},\\
\mathcal S(\ge\lambda_{\rm cut}\mid\lambda^{\rm tr},z^{\rm tr})
&= \left(1-f^{\rm miss}\right)\left[
w\,\Phi\!\left(\frac{\mu^{\rm cl}-u_{\rm cut}}{\sigma^{\rm cl}}\right)
+(1-w)\,\Phi\!\left(\frac{\mu^{\rm cont}-u_{\rm cut}}{\sigma^{\rm cont}}\right)\right].
\end{aligned}
$$

The kernel of a richness bin is the difference at its two edges,
$\mathcal S_i = \mathcal S(\ge\lambda_i^{\min}) -
\mathcal S(\ge\lambda_i^{\max})$. The HOD contraction, the photo-$z$
kernel $\mathcal S_j$ and every published array are unchanged, so
`NumCountsSel` and `Shear1h2hMax` use it without any change.

**The nine numbers.** $(A,\alpha,B,\beta,C,\gamma,w,d,r)$ are one set per
true-redshift bin. The module holds no copy of them: it reads
`sel_gauss_params/<name>_z<k>` from the datablock every sample, so they are
set, or sampled, in the values file.
`paper_baseline/values_paper_baseline.ini` carries the fitted values for the
bins $0.20$–$0.35$, $0.35$–$0.50$ and $0.50$–$0.65$. The redshift bins are
the bins of the wall (`zob_min`, `zob_max`) unless `gauss_z_edges` is given;
below the first and above the last edge the nearest bin is used.

**Evaluation.** The square bracket depends on the halo only through
$u_{\rm cut}\in(0,2]$. It is tabulated per (redshift bin, edge) on 4097
nodes in $u_{\rm cut}$ and read by cubic Hermite interpolation inside one
fused Numba loop; the table is rebuilt only when the numbers in the
datablock change. On the production grid the module takes 42 ms per sample
against 55 ms for the EMG kernel, and the data vectors agree with the direct
two-CDF evaluation to $2\times10^{-13}$.

**Where it is less accurate than the EMG kernel.**

- *Redshift-bin edges.* The numbers jump at $z^{\rm tr}=0.35$ and $0.50$,
  so `S_rich_stack` is no longer smooth in true redshift, which the
  composite true-$z$ rule assumes. A node whose cell straddles an edge
  takes the cell-weighted mean of the two bins. Against a dense reference
  (`n_z_shared = 2048`, 64 nodes per panel) the production setting
  (`n_z_shared = 128`, 8 nodes per panel) differs by up to 0.19% in the
  counts and 0.33% in the shear; the EMG kernel is within 0.013% on the
  same test. `n_z_shared = 1024` brings the counts to 0.013%, and the shear
  stays at 0.20% until `n_z_panel` is raised.
- *Plateau.* Far up the plateau ($\lambda^{\rm tr}$ more than about five
  times the lower edge) the difference of two thresholds is negative by up
  to $3\times10^{-6}$, because the cont component of the lower threshold
  is wider in $u_{\rm cut}$. The module evaluates the difference as
  written.
- *Range of the fit.* Thresholds 6.4 to 47.4 were fitted. The edges 60 and
  200 of the wall use the power laws outside that range.

Only this module knows the option. `bsel.py` and the explicit 3-D reference
pipelines evaluate the EMG kernel themselves and do not follow it.

### Companion table `b_lambda`

With `selection_model = gaussModel` a second module,
`selection_richness/python/b_lambda.py`, can run right after
`sel_function`. It repeats the richness integral with the selection-bias
amplitude inside,

$$
b_{\lambda,i}(M, z) = \int d\lambda\, P(\lambda \mid M, z)
 \big[\mathcal S_i^{\min} A_i^{\min} - \mathcal S_i^{\max} A_i^{\max}\big],
$$

on the same grid, bins and richness nodes, and writes
`b_lambda/{lnM, z, b_lambda_rich_stack, b_lambda_stack}`. It has no
options of its own beyond `file` (and `sel_function_section`, default
`sel_function`): it reads the `[sel_function]` options, the
`sel_gauss_params` numbers and `boost_selection_ubsel/{b0, G, u0}`
from the datablock. `Shear1h2hMax` uses the table with
`bsel_model = uBsel`; see {doc}`bsel_profile`.

## CosmoSIS setup

```ini
[sel_function]
file = ${Y3_CLUSTER_CPP_DIR}/src/pipelines/systematics/selection_richness/python/sel_function.py
lam_min = 20.0  30.0  45.0  60.0   20.0  30.0  45.0  60.0   20.0  30.0  45.0  60.0
lam_max = 30.0  45.0  60.0  200.0  30.0  45.0  60.0  200.0  30.0  45.0  60.0  200.0
zob_min = 0.20  0.20  0.20  0.20   0.35  0.35  0.35  0.35   0.50  0.50  0.50  0.50
zob_max = 0.35  0.35  0.35  0.35   0.50  0.50  0.50  0.50   0.65  0.65  0.65  0.65
sigma_z = 0.03  0.03  0.03  0.03   0.03  0.03  0.03  0.03   0.03  0.03  0.03  0.03
zt_low   = 0.05
zt_high  = 0.80
lnm_low  = 29.9336
lnm_high = 36.8414
n_lnm = 192
n_z   = 20
n_z_shared = 64
L_z    = 6.0
L_lam  = 6.0
N_q    = 32
```

- Requires `Y3_CLUSTER_CPP_DIR`.
- Ordering: after `consistency` (MOR parameters live in the sampled
  sections); before `NumCountsSijGl` and `Shear1hGl`.
- The 12 array entries define the bin wall: 4 richness bins
  $\{[20,30), [30,45), [45,60), [60,200)\}$ × 3 photo-$z$ bins
  $\{[0.20,0.35), [0.35,0.50), [0.50,0.65)\}$, richness index fastest.

## Configuration options

| Option | Meaning | Units | Reference value |
|---|---|---|---|
| `lam_min`, `lam_max` | per-bin observed-richness edges | — | 12-entry wall |
| `zob_min`, `zob_max` | per-bin observed-redshift edges | — | 12-entry wall |
| `sigma_z` | photo-$z$ scatter in the redshift kernel $\mathcal S_j$ | — | 0.03 (all bins) |
| `zt_low`, `zt_high` | shared true-$z$ grid envelope | — | 0.05, 0.80 |
| `lnm_low`, `lnm_high` | shared $\ln M$ grid envelope | $\ln(M_\odot/h)$ | 29.9336, 36.8414 |
| `n_lnm` | $\ln M$ nodes — whole-pipeline optimum 192; **64 is pathological** (GL resonance, 4.5% drift on counts) | — | 192 |
| `n_z_shared` | shared $z$ nodes | — | 64 |
| `N_q` | Gauss–Legendre nodes of the $\lambda^{\rm tr}$ quadrature | — | 32 |
| `L_lam`, `L_z` | quadrature bracket half-widths | units of $\sigma$ | 6.0, 6.0 |
| `selection_model` | observed-richness kernel: `emg` or `gaussModel` | — | `emg` |
| `gauss_z_edges` | true-redshift bin edges of the `gaussModel` numbers | — | unique `zob_min`/`zob_max` edges |

### Numerical precision: choosing `n_lnm`

`n_lnm = 192` is a **whole-pipeline** optimum, not a per-module one:
coarsening the $S_{ij}$ mass grid forces the downstream Cuhre-based
`NumCountsSel` to refine harder, which cancels the time this module
saves. Measured sweep (2026-05-07, wall-clock per sample):

| `n_lnm` | `sel_function` | `NumCountsSel` | Total | Note |
|---:|---:|---:|---:|---|
| 256 | 0.38 s | 0.08 s | 1.36 s | accuracy ceiling |
| **192** | 0.22 s | 0.12 s | **1.15 s** | sweet spot (reference value) |
| 128 | 0.15 s | 0.27 s | 1.22 s | Cuhre refinement eats the savings |
| 64 | — | — | — | **pathological**: GL resonance, 4.5% drift on `NumCountsSel` — avoid |

Accuracy at `n_lnm = 192` vs `256`: $<0.05\%$ on `NumCountsSel` and
`Shear1hMisSel`.

### Refactor regression and timing test

`test/sel_function_regression.test.py` runs the current module and the exact
pre-refactor implementation from Git baseline `80b2fcf` on the same in-memory
datablock. It checks that `sel_function/S_stack` agrees to `2\times10^{-6}`
relative tolerance and that the warmed-up median per-sample runtime is no more
than 50% slower. The test uses a smaller production-shaped grid so it is
appropriate for CI; the test's timing is a guard against an accidental
regression, not a replacement for the production-grid benchmark above.

Run it directly with:

```bash
python test/sel_function_regression.test.py
```

The test requires the normal CosmoSIS Python environment and a checkout that
contains the baseline Git commit.

## DataBlock inputs

| DataBlock input | Meaning | Units / shape | Produced by |
|---|---|---|---|
| `cluster_mor/{log10_Mmin, log10_M1 \| log10_ratio, alpha, epsilon, sigma_lambda}` | shifted-Poisson HOD richness–mass parameters | — | sampler (values file) |
| `plob_ltr_params/*` | EMG projection-kernel coefficient splines (optional; falls back to `PrjParams.default()`); `emg` only | — | `prj_params` module / in-code fallback |
| `sel_gauss_params/{A, alpha, B, beta, C, gamma, w, d, r}_z<k>` | the nine `gaussModel` numbers of true-redshift bin $k$; `gaussModel` only, required | — | sampler (values file) |

## DataBlock outputs

| DataBlock output | Meaning | Units / shape | Consumed by |
|---|---|---|---|
| `sel_function/lnM` | shared mass grid | `(192,)` | `NumCountsSijGl`, `Shear1hGl`, `Shear1h2hMax` |
| `sel_function/z` | shared redshift grid | `(64,)` | same |
| `sel_function/S_stack` | packed selection tensor $S_{ij}(\ln M, z)$, layout `(bin, z, lnM)`, C-contiguous | `(12, 64, 192)` | same |
| `sel_function/S_rich_stack` | richness factor $S_i(\ln M, z)$ alone (no photo-$z$ step, no seam), same layout; smooth in $z$, read by the composite true-$z$ rule | `(12, 64, 192)` | same |
| `sel_function/sigma_z`, `sigma_z_one_plus_z` | per-bin photo-$z$ width; 1 if it scales as $(1+z)$ | `(12,)`, scalar | same |
| `sel_function/zt_excl_low`, `zt_excl_high` | true-$z$ seam (inactive when high $\le$ low) | scalars | same |
| `sel_function/selection_model` | the kernel in use, `emg` or `gaussModel` | string | — |
| `sel_function/lambda_edges` | unique observed-richness bin edges used by the selection wall | `(5,)` | `bsel.py` |
| `sel_function/lambda_centres` | arithmetic centres of those edges | `(4,)` | `bsel.py` and shear consumers |
