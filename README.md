# Optical Coating Designer & Manufacturing Yield Simulator

A Python simulator for a four-layer Ta₂O₅/SiO₂ anti-reflection (AR) coating at **632.8 nm** (HeNe, the standard interferometer wavelength). A transfer-matrix optics solver is paired with a Monte Carlo model of imperfect deposition to predict **first-pass yield (FPY)** and design a coating that survives process noise.

**Key finding:** a four-layer stack has a *family* of designs that all reach exactly zero nominal reflectance, yet across 8 optimizer seeds their simulated yield ranged from **37% to 98%**. A noise-aware objective picked a robust member of that family: **100% simulated yield with ~40% less material** than the best nominal-optimal design.

![A vs B spectral cloud](reports/figures/spectral_cloud_a_vs_b.png)

*Each faint line is one simulated deposition run. Left: nominal-optimal design (median-yield seed). Right: robust design. Same noise, same axes; shaded band = 615–650 nm.*

## Spec

Reflectance (R) is the fraction of light power a surface reflects; bare glass reflects ~3.5–4% per surface. An AR coating cancels reflections by destructive interference, which demands layer thicknesses tuned to a fraction of a wavelength.

- R < 0.25% at 632.8 nm (0° incidence), a common catalog spec for laser-line coatings (not a universal standard; see references)
- R < 0.50% across 615–650 nm
- Target FPY ≥ 95%; every layer 15–300 nm (DFM limit)

## Installation

```
pip install -r requirements.txt
python main.py        # validate -> optimize -> simulate -> analyze -> figures (~30 s)
pytest tests          # physics validation
```

```
configs/   locked spec (spec.yaml) and final designs      src/   solver, noise model, optimizers, analysis
tests/     TMM validation tests                           reports/   summary table and figures
```

## Method

- **Optics:** vectorized 2×2 characteristic-matrix solver (s/p, complex index) that evaluates thousands of stacks at once. Validated against bare fused silica (R = 3.46%), quarter-wave MgF₂ on N-BK7 (≈1.25%), and energy conservation (R + T = 1 to ~1e-12).
- **Process noise** (N = 3000, fixed seed): d = d_nominal × (1 + random) × (1 + tooling) × (1 + planetary) + shutter

| Source | Assumed σ | Structure |
|---|---|---|
| QCM thickness jitter | 1% | independent per layer |
| Shutter timing | 0.5 nm | additive per layer |
| Tooling factor | 1% | correlated within each material |
| Planetary / uniformity | 1.5% | whole stack |
| Index drift | 0.01 (Ta₂O₅), 0.005 (SiO₂) | per-run offset |

- **Design A** minimizes nominal R at 632.8 nm (differential evolution + L-BFGS-B), run from 8 seeds because exact-zero solutions are not unique.
- **Design B** minimizes the 95th-percentile R(632.8 nm) over 400 noisy builds plus a 600–665 nm band term. It is optimized on one noise batch and evaluated on independent draws, so it cannot memorize the random numbers.
- **Metrics:** empirical FPY (632.8 nm, band, and both specs) and P95 reflectance. No normal-theory Ppk, since R is zero-bounded and right-skewed.

## Results

| Design | P95 R632 (%) | FPY 632 (%) | FPY band (%) | FPY both (%) | Thickness (nm) |
|---|---|---|---|---|---|
| V-coat (2 layers) | 0.863 | 68.7 | 3.7 | 3.7 | 346.8 |
| A baseline (median seed) | 1.101 | 65.2 | 1.2 | 1.2 | 673.1 |
| A best seed | 0.195 | 97.7 | 96.4 | 95.4 | 433.9 |
| **B robust (4 layers)** | **0.050** | **100** | **100** | **100** | **254.5** |

Design B (substrate-first): Ta₂O₅ 24.3 nm, SiO₂ 35.7 nm, Ta₂O₅ 86.3 nm, SiO₂ 108.3 nm.

![Yield histograms](reports/figures/design_a_vs_b_yield.png)

*R(632.8 nm) across 3,000 builds; yield is the share left of the green spec line.*

**Width of the low-reflectance window** (2 nm grid):

| Design | Median curve < 0.25% | 95th-percentile curve < 0.25% |
|---|---|---|
| A baseline | ~16 nm | never |
| A best seed | ~78 nm | ~24 nm |
| B robust | ~148 nm | ~102 nm |

### Sensitivity and process window

![Tornado](reports/figures/sensitivity_tornado.png)

For baseline A, the two Ta₂O₅ layers dominate and thickness matters far more than index drift. The symmetric ± bars show the design sits at a reflectance minimum, so Spearman rankings use error *magnitude* (a signed correlation is near zero for a quadratic response).

![Process window](reports/figures/process_window_heatmap.png)

*Design A yield vs. overall thickness tolerance (random = tooling = σ, planetary = 1.5σ) and index drift.* A needs roughly **0.5%** thickness tolerance for 95% yield; B holds 95% out to roughly **2.6%**. Index drift barely moves the contours.

## Why it works

- **R is quadratic near zero.** R = |r|² grows with the square of small errors, so robustness means a *flat* minimum, and R is right-skewed across builds.
- **Zero-R designs form a family.** r = 0 is two real conditions; four thicknesses leave a two-dimensional family of exact solutions. Nominal optimization picks an arbitrary member; robust optimization picks a good one. A 2-layer V-coat has no spare freedom.
- **Thinner is more robust here:** phase error scales with total phase thickness (255 nm vs. 673 nm), though additive shutter error hurts thin layers more.
- **Whole-stack offset acts like a wavelength shift:** a 1.5% σ moves the spectrum ~±9–10 nm, so a narrow notch fails often and a broad valley survives.

## Limitations

- Noise levels and film dispersion are **assumptions** (Cauchy fits anchored to n = 1.46 / 2.12 at 632.8 nm, k = 0), not measured data. Yields rank and stress-test designs; they do not predict shop-floor yield.
- Single-surface coherent model, 0° incidence yield only (plus a ±5° nominal check). Not modeled: optical monitoring, wet-to-dry shift, film stress, scatter.
- B is robust to the *modeled* noise. "Best A seed" is chosen on the same Monte Carlo draws, which is slightly optimistic for A.
- A 6-layer variant varied strongly by optimizer seed and did not beat 4 layers, which reflects optimizer budget and the 15 nm floor, not proof that 4 layers is optimal.

**Next steps:** calibrate noise from QCM and witness-sample data, use measured n(λ), model optical monitoring, add yield-vs-spec-threshold and angle-of-incidence studies.

## References

- Newport, *Laser Line Antireflection V-Coatings* (per-surface Rmax < 0.25% at 632.8 nm, 0–15° incidence): https://www.newport.com/n/laser-line-antireflection-v-coatings
- Edmund Optics, *Anti-Reflection (AR) Coatings* application note: https://www.edmundoptics.com/knowledge-center/application-notes/optics/anti-reflection-coatings/
