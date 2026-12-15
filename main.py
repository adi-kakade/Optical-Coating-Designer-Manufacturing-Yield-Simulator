"""Single-command pipeline: validate -> optimize -> Monte Carlo -> analyze -> figures."""
import json, pathlib, sys, time, importlib.util
import numpy as np, yaml
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT))
from src import monte_carlo as mc, optimize as opt, analysis as an

FIG = ROOT / "reports/figures"; FIG.mkdir(parents=True, exist_ok=True)
cfg = yaml.safe_load(open(ROOT / "configs/spec.yaml"))
SPEC = cfg["specs"]["R_laser_max_pct"]; W632 = np.array([632.8])
N_A_SEEDS = 8
t0 = time.time()

# ---- 1) physics validation ---------------------------------------------------------
spec = importlib.util.spec_from_file_location("t", ROOT / "tests/test_tmm.py")
tm = importlib.util.module_from_spec(spec); spec.loader.exec_module(tm)
for k in sorted(dir(tm)):
    if k.startswith("test_"): getattr(tm, k)(); print("PASS", k)

# ---- 2) Design A: many optimizer seeds (R=0 is a FAMILY of solutions) --------------
MAT_A = mc.MATERIALS
A_runs = []
for sd in range(N_A_SEEDS):
    d, r = opt.design_a(cfg, MAT_A, seed=sd)
    res = mc.run(d, cfg, MAT_A)
    A_runs.append(dict(seed=sd, d=d, nominal=r, res=res))
A_runs.sort(key=lambda x: x["res"]["stats"]["fpy_both"])
fp = [a["res"]["stats"]["fpy"] for a in A_runs]
print("Design A FPY(632.8) across seeds:", np.round(fp, 1))
A_med, A_best = A_runs[len(A_runs) // 2], A_runs[-1]
dA, resA = A_med["d"], A_med["res"]            # baseline = median-yield A
json.dump({"materials_substrate_first": MAT_A, "baseline_seed": A_med["seed"],
           "thickness_nm": dA.tolist(), "nominal_R632_pct": A_med["nominal"],
           "all_seeds": [dict(seed=a["seed"], thickness_nm=a["d"].tolist(),
                              fpy_632=a["res"]["stats"]["fpy"], fpy_both=a["res"]["stats"]["fpy_both"])
                         for a in A_runs]},
          open(ROOT / "configs/nominal_design_a.json", "w"), indent=2)

# ---- 3) Design B (4L vs 6L), optimized on a different noise batch than evaluated --
MAT_6 = ["H", "L", "H", "L", "H", "L"]
cands = {}
for name, mats in (("4L", MAT_A), ("6L", MAT_6)):
    d, f = opt.design_b(cfg, mats); cands[name] = (d, mats, f)
    print(f"Design B candidate {name}: robust obj={f:.4f} d={np.round(d,1)}")
best = min(cands, key=lambda k: cands[k][2]); dB, MAT_B, _ = cands[best]
resB = mc.run(dB, cfg, MAT_B)
json.dump({"materials_substrate_first": MAT_B, "thickness_nm": dB.tolist(), "layers": best,
           "nominal_R632_pct": float(mc.nominal_R(dB, W632, MAT_B)[0] * 100)},
          open(ROOT / "configs/robust_design_b.json", "w"), indent=2)

# ---- 4) 2-layer V-coat benchmark -----------------------------------------------------
MAT_V = ["H", "L"]
try:
    dV, rV = opt.design_a(cfg, MAT_V, seed=0); resV = mc.run(dV, cfg, MAT_V)
except Exception as e:
    dV, rV, resV = None, None, None; print("V-coat failed:", e)

# ---- 5) summary table (nominal, AOI check, yields) ---------------------------------
band = np.linspace(615, 650, 36)
def aoi_R(d, mats, ang):
    return 100 * np.mean([mc.nominal_R(d, W632, mats, aoi_deg=ang, pol=p)[0] for p in ("s", "p")])
designs = [("V-coat 2L", dV, MAT_V, resV), ("A baseline (median seed)", dA, MAT_A, resA),
           ("A best seed", A_best["d"], MAT_A, A_best["res"]), (f"B robust ({best})", dB, MAT_B, resB)]
rows = []
for name, d, mats, r in designs:
    if d is None: continue
    st = r["stats"]
    rows.append((name, mc.nominal_R(d, W632, mats)[0] * 100, aoi_R(d, mats, 5.0),
                 100 * mc.nominal_R(d, band, mats).max(), st["p95"], st["fpy"], st["fpy_band"], st["fpy_both"], d.sum()))
hdr = "| Design | Nom R632 (%) | R632 @5° (%) | Nom max R 615-650 (%) | P95 R632 (%) | FPY 632 (%) | FPY band (%) | FPY both (%) | Thickness (nm) |\n|---|---|---|---|---|---|---|---|---|\n"
txt = hdr + "\n".join("| " + r[0] + " | " + " | ".join(f"{v:.3f}" if i < 5 else f"{v:.1f}" for i, v in enumerate(r[1:])) + " |" for r in rows)
txt += f"\n\nDesign A FPY(632.8) across {N_A_SEEDS} optimizer seeds: min {min(fp):.1f}%, median {np.median(fp):.1f}%, max {max(fp):.1f}%."
(ROOT / "reports/summary_table.md").write_text(txt); print(txt)

# ---- 6) figures -----------------------------------------------------------------------
# Fig 1: spectral cloud (baseline A)
wl = resA["wl"]; fig, ax = plt.subplots(figsize=(7, 4.2))
for tr in resA["R"][:150] * 100: ax.plot(wl, tr, color="steelblue", alpha=0.06, lw=0.8)
ax.plot(wl, np.median(resA["R"], 0) * 100, "k", lw=1.6, label="median")
ax.plot(wl, np.percentile(resA["R"], 95, 0) * 100, "r", lw=1.8, label="95th pct envelope")
ax.axhline(SPEC, color="g", ls="--", label=f"spec {SPEC}%"); ax.axvline(632.8, color="gray", ls=":")
ax.set_ylim(0, 1.5); ax.set_xlabel("Wavelength (nm)"); ax.set_ylabel("Reflectance (%)")
ax.set_title(f"Design A (baseline) Monte Carlo spectral cloud, N={cfg['monte_carlo']['n_runs']}"); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "spectral_cloud_design_a.png", dpi=200); plt.close(fig)

# Fig 2: tornado
o = an.oat(dA, MAT_A); sp = an.spearman(resA, dA, MAT_A)
keys = sorted(o, key=lambda k: -max(abs(v) for v in o[k]))[::-1]
fig, ax = plt.subplots(figsize=(7, 3.8))
for i, k in enumerate(keys):
    lo, hi = o[k]; ax.barh(i, lo, color="tab:blue"); ax.barh(i, hi, color="tab:orange")
    ax.text(max(lo, hi, 0) + 0.002, i, f"ρ={sp[k]:+.2f}", va="center", fontsize=8)
ax.set_yticks(range(len(keys))); ax.set_yticklabels(keys); ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("ΔR at 632.8 nm (percentage points)\nblue: −2% / −0.01   orange: +2% / +0.01   (ρ = Spearman of |error| vs R, full MC)")
ax.set_title("Design A (baseline) sensitivity tornado"); fig.tight_layout()
fig.savefig(FIG / "sensitivity_tornado.png", dpi=200); plt.close(fig)
print("OAT:", {k: np.round(v, 4).tolist() for k, v in o.items()})
print("Spearman:", {k: round(float(v), 2) for k, v in sp.items()})

# Fig 3: process window, A (filled + solid contour) vs B (dashed contour)
sr = np.array([0.001, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.03]); sn = np.linspace(0.0, 0.02, 9)
fpyA = an.process_window(dA, cfg, sr, sn, N=1500, materials=MAT_A)
fpyB = an.process_window(dB, cfg, sr, sn, N=1500, materials=MAT_B)
fig, ax = plt.subplots(figsize=(7.5, 4.6))
im = ax.pcolormesh(sr * 100, sn, fpyA, shading="nearest", cmap="RdYlGn", vmin=0, vmax=100)
lvl = [cfg["specs"]["target_fpy_pct"]]
cs = ax.contour(sr * 100, sn, fpyA, levels=lvl, colors="k", linewidths=2.5)
hB = fpyB.min() < lvl[0] < fpyB.max()
if hB: ax.contour(sr * 100, sn, fpyB, levels=lvl, colors="k", linewidths=2, linestyles="--")
if fpyA.min() < lvl[0] < fpyA.max(): ax.plot([], [], "k-", lw=2.5, label="Design A: 95% FPY boundary")
if hB: ax.plot([], [], "k--", lw=2, label="Design B: 95% FPY boundary")
elif fpyB.min() >= lvl[0]: ax.text(0.98, 0.04, "Design B ≥ 95% FPY everywhere on grid", transform=ax.transAxes, ha="right", fontsize=8)
if ax.get_legend_handles_labels()[0]: ax.legend(loc="upper right", fontsize=8); fig.colorbar(im, label="Design A first-pass yield (%)")
ax.set_xlabel("σ thickness (random = tooling = σ, planetary = 1.5σ) (%)"); ax.set_ylabel("σ n (Ta2O5; SiO2 = half)")
ax.set_title("Process window: thickness tolerance vs index drift"); fig.tight_layout()
fig.savefig(FIG / "process_window_heatmap.png", dpi=200); plt.close(fig)
print("min FPY on grid: A", fpyA.min().round(1), " B", fpyB.min().round(1))

# Fig 4: A vs B histograms (A baseline, A best seed, B)
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True); bins = np.linspace(0, 1.0, 60)
for ax, (n, r) in zip(axs, (("A baseline (median seed)", resA), ("A best seed", A_best["res"]), (f"B robust ({best})", resB))):
    ax.hist(np.clip(r["R632"] * 100, 0, 1.0), bins=bins, color="steelblue")
    ax.axvline(SPEC, color="g", ls="--"); ax.set_title(f"{n}\nFPY {r['stats']['fpy']:.1f}%  P95 {r['stats']['p95']:.3f}%", fontsize=9)
    ax.set_xlabel("R(632.8 nm) (%)")
axs[0].set_ylabel("runs"); fig.tight_layout(); fig.savefig(FIG / "design_a_vs_b_yield.png", dpi=200); plt.close(fig)

# Fig 5/6: Design B spectral cloud + A vs B side by side (same axes), and window widths
def cloud(ax, res, title):
    w = res["wl"]
    for tr in res["R"][:150] * 100: ax.plot(w, tr, color="steelblue", alpha=0.06, lw=0.8)
    ax.plot(w, np.median(res["R"], 0) * 100, "k", lw=1.6, label="median")
    ax.plot(w, np.percentile(res["R"], 95, 0) * 100, "r", lw=1.8, label="95th pct envelope")
    ax.axhline(SPEC, color="g", ls="--", label=f"spec {SPEC}%"); ax.axvline(632.8, color="gray", ls=":")
    ax.axvspan(*cfg["specs"]["band_nm"], color="gray", alpha=0.08)
    ax.set_ylim(0, 1.5); ax.set_xlabel("Wavelength (nm)"); ax.set_title(title, fontsize=10)
fig, ax = plt.subplots(figsize=(7, 4.2)); cloud(ax, resB, f"Design B (robust, {best}) Monte Carlo spectral cloud, N={cfg['monte_carlo']['n_runs']}")
ax.set_ylabel("Reflectance (%)"); ax.legend(); fig.tight_layout(); fig.savefig(FIG / "spectral_cloud_design_b.png", dpi=200); plt.close(fig)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
cloud(axs[0], resA, "Design A (baseline)"); cloud(axs[1], resB, f"Design B (robust, {best})")
axs[0].set_ylabel("Reflectance (%)"); axs[0].legend(loc="upper left", fontsize=8)
fig.suptitle("Same noise, same axes: shaded band = 615-650 nm"); fig.tight_layout()
fig.savefig(FIG / "spectral_cloud_a_vs_b.png", dpi=200); plt.close(fig)
def width(w, y, thr):
    m = y < thr; return (w[m].min(), w[m].max(), w[m].max() - w[m].min()) if m.any() else None
for n, r in (("A baseline", resA), ("A best", A_best["res"]), ("B", resB)):
    w = r["wl"]; med = np.median(r["R"], 0) * 100; p95 = np.percentile(r["R"], 95, 0) * 100
    print(f"{n}: median<0.25% window {width(w, med, 0.25)}; p95<0.50% window {width(w, p95, 0.50)}; p95<0.25% window {width(w, p95, 0.25)}")
print(f"done in {time.time()-t0:.0f}s")
