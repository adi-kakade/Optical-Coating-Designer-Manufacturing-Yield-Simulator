# Optical Coating Designer & Manufacturing Yield Simulator

A Python simulator for a four-layer Ta₂O₅/SiO₂ anti-reflection (AR) coating at **632.8 nm** (HeNe, the standard interferometer wavelength). It combines a transfer-matrix optics solver with a Monte Carlo model of imperfect deposition to predict **first-pass yield**, then designs a coating that survives process noise.

**Main finding:** a four-layer stack has a *family* of designs that all give exactly zero nominal reflectance, yet across 8 optimizer seeds their simulated yield ranged from **37% to 98%**. Choosing the right member of that family, using a noise-aware objective, gave **100% simulated yield with ~40% less material** than the best nominal-optimal design.

![A vs B spectral cloud](reports/figures/spectral_cloud_a_vs_b.png)

*Each faint line is one simulated deposition run. Left: a nominal-optimal design (median-yield seed). Right: the robust design. Same noise, same axes.*

## Background in 60 seconds

- **Reflectance (R)** is the fraction of light power bounced back by a surface. Bare glass reflects ~3.5–4% per surface; each loss compounds across a multi-element system and reflected light can cause ghost images or destabilize a laser.
- An AR coating makes the reflections from its interfaces cancel by destructive interference, which requires layer thicknesses tuned to a fraction of a wavelength.
- **Spec used here:** R < 0.25% at 632.8 nm (0° incidence) and R < 0.50% across 615–650 nm, with a 95% first-pass-yield target. 0.25% is a common catalog specification for laser-line V-coatings (see references), not a universal standard.

## What's in the repo

```
configs/spec.yaml            locked optical + process-noise specification
src/dispersion.py            n(λ) models (fused silica Sellmeier; Cauchy fits for the films)
src/tmm.py                   vectorized 2x2 characteristic-matrix solver (s/p, complex n)
src/monte_carlo.py           noise model + Monte Carlo engine + yield metrics
src/optimize.py              differential evolution + L-BFGS-B (nominal and robust objectives)
src/analysis.py              one-at-a-time sensitivity, Spearman ranking, process window
tests/test_tmm.py            physics validation tests
main.py                      one command: validate -> optimize -> simulate -> analyze -> figures
reports/                     summary table and figures
```

Run: `pip install -r requirements.txt && python main.py` (about 30 s on a CPU). Tests: `pytest tests`.

## Method

**Optics.** Each layer is a 2x2 characteristic matrix (phase thickness δ = 2πnd·cosθ/λ). The stack matrix gives r, R = |r|² and T. The solver is vectorized over thousands of stacks and hundreds of wavelengths at once, which is what makes Monte Carlo practical. Validation tests: bare fused silica R = 3.46%, quarter-wave MgF₂ on N-BK7 R ≈ 1.25%, R + T = 1 to ~1e-12, and s/p splitting at 45°.

**Process noise (per run, N = 3000, fixed seed).**
d = d_nominal × (1 + random) × (1 + tooling) × (1 + planetary) + shutter

| Source | Assumed σ | Structure |
|---|---|---|
| QCM thickness jitter | 1% | independent per layer |
| Shutter timing | 0.5 nm | additive per layer |
| Tooling factor | 1% | correlated within each material |
| Planetary / uniformity | 1.5% | whole stack |
| Index drift | 0.01 (Ta₂O₅), 0.005 (SiO₂) | per-run offset |

**Optimization.** *Design A* minimizes nominal R at 632.8 nm (run from 8 seeds, since exact-zero solutions are not unique). *Design B* minimizes the 95th-percentile R(632.8 nm) over a fixed batch of 400 noisy builds, plus a 600–665 nm band term. B is optimized on one noise batch and evaluated on independent draws, so it cannot memorize the random numbers. All thicknesses are bounded to 15–300 nm (a DFM limit).

**Metrics.** Empirical first-pass yield (FPY) at 632.8 nm, over the 615–650 nm band, and for both specs together; plus P95 reflectance. No normal-theory Ppk is reported, because R is zero-bounded and right-skewed.

## Results

| Design | Nominal R632 (%) | P95 R632 (%) | FPY 632 (%) | FPY band (%) | FPY both (%) | Thickness (nm) |
|---|---|---|---|---|---|---|
| V-coat (2 layers) | 0.000 | 0.863 | 68.7 | 3.7 | 3.7 | 346.8 |
| A baseline (median seed) | 0.000 | 1.101 | 65.2 | 1.2 | 1.2 | 673.1 |
| A best seed | 0.000 | 0.195 | 97.7 | 96.4 | 95.4 | 433.9 |
| **B robust (4 layers)** | 0.001 | **0.050** | **100.0** | **100.0** | **100.0** | **254.5** |

Design B thicknesses, substrate-first: Ta₂O₅ 24.3 nm, SiO₂ 35.7 nm, Ta₂O₅ 86.3 nm, SiO₂ 108.3 nm.

![Yield histograms](reports/figures/design_a_vs_b_yield.png)

Histograms of R(632.8 nm) across 3,000 simulated builds; yield is the share of builds left of the green spec line.

**Width of the low-reflectance window** (2 nm wavelength grid, first to last point below the threshold):

| Design | Median curve < 0.25% | 95th-percentile curve < 0.25% |
|---|---|---|
| A baseline | ~16 nm | never |
| A best seed | ~78 nm | ~24 nm |
| B robust | ~148 nm | ~102 nm |

### Sensitivity

![Tornado](reports/figures/sensitivity_tornado.png)

For the baseline A, the two Ta₂O₅ layers dominate (largest ΔR per ±2% thickness), thickness matters far more than index drift, and the symmetric ± bars show the design sits at a reflectance minimum. Spearman correlations use the *magnitude* of each error, because a signed correlation is near zero for a quadratic response.

### Process window

![Process window](reports/figures/process_window_heatmap.png)

Colors show Design A yield versus overall thickness tolerance (random = tooling = σ, planetary = 1.5σ) and index drift. A needs roughly **0.5%** thickness tolerance or better for 95% yield; B holds 95% out to roughly **2.6%**. Index drift barely moves the contours.

## Why it works

- **R is quadratic near zero.** The amplitude r is roughly linear in small errors, so R = |r|² grows with the square of the error. A *robust* design is therefore a flat minimum, not just a deep one, and R's distribution across builds is right-skewed.
- **Zero-reflectance designs form a family.** r = 0 is two real conditions (amplitude and phase); four free thicknesses leave a two-dimensional family of exact solutions. The nominal optimizer lands on an arbitrary member; the robust optimizer picks a good one. A two-layer V-coat has no spare freedom, so it cannot be tuned this way.
- **Thinner is more robust here.** A fractional thickness error produces a phase error proportional to the stack's total phase thickness, so a 255 nm stack accumulates less error than a 673 nm one. The trade-off is that additive shutter error is relatively larger on a 24 nm layer.
- **Whole-stack offset acts like a wavelength shift.** Scaling every thickness by (1 + ε) is, ignoring dispersion, evaluating the design at λ/(1 + ε). A 1.5% σ shifts the spectrum by roughly ±9–10 nm, so a narrow notch fails often and a broad flat minimum survives.

## Limitations

- Noise levels and film dispersion are **assumptions**, not measured data. SiO₂/Ta₂O₅ use Cauchy fits anchored to n = 1.46 / 2.12 at 632.8 nm with assumed coefficients, and absorption is zero. Yields are for ranking and stress-testing designs, not for predicting shop-floor yield.
- Single-surface, coherent model; a real coupon adds the backside reflection. Only a ±5° nominal check is included, not an angle-of-incidence yield study.
- Not modeled: optical-monitoring self-compensation, wet-to-dry shift, film stress and wavefront distortion, scatter.
- B is robust to the *modeled* noise; a different real noise structure would change the numbers.
- The "best A seed" is selected using the same Monte Carlo draws, which is slightly optimistic for A.
- A 6-layer variant was also tried, but its results varied strongly by optimizer seed and were worse than the 4-layer result, which reflects the optimizer budget and the 15 nm floor rather than proof that 4 layers is optimal.

## Possible next steps

Calibrate noise from real QCM and witness-sample data; use measured n(λ); model optical monitoring; add a yield-versus-spec-threshold study and an angle-of-incidence yield analysis; run a longer optimization for the 6-layer case.

## References

- Newport, *Laser Line Antireflection V-Coatings* (per-surface Rmax < 0.25% at 632.8 nm, 0–15° incidence): https://www.newport.com/n/laser-line-antireflection-v-coatings
- Edmund Optics, *Anti-Reflection (AR) Coatings* application note: https://www.edmundoptics.com/knowledge-center/application-notes/optics/anti-reflection-coatings/
