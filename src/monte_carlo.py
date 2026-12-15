"""Physical chamber-noise generators + Monte Carlo yield engine."""
import numpy as np
from . import dispersion as D
from .tmm import R_only

H, L = "H", "L"
MATERIALS = [H, L, H, L]   # substrate-first: Ta2O5, SiO2, Ta2O5, SiO2

def _n_stack(wl, materials, nH_off, nL_off):
    """(N, Lyr, W) complex index with per-run additive index drift."""
    nh, nl = D.ta2o5(wl), D.sio2(wl)
    N = len(nH_off)
    out = np.empty((N, len(materials), wl.size), complex)
    for j, m in enumerate(materials):
        out[:, j, :] = (nh[None, :] + nH_off[:, None]) if m == H else (nl[None, :] + nL_off[:, None])
    return out

def sample_noise(rng, N, n_layers, noise, materials=MATERIALS):
    """Return dict of per-run noise draws (common random numbers friendly)."""
    mat_is_H = np.array([m == H for m in materials])
    rand = rng.normal(0, noise["sigma_rand"], (N, n_layers))             # QCM jitter, independent
    shutter = rng.normal(0, noise["shutter_nm"], (N, n_layers))          # additive nm error
    tool_H = rng.normal(0, noise["sigma_tool"], N)                       # correlated per material
    tool_L = rng.normal(0, noise["sigma_tool"], N)
    tool = np.where(mat_is_H[None, :], tool_H[:, None], tool_L[:, None])
    planet = rng.normal(0, noise["sigma_planetary"], N)                  # whole-stack
    nH = rng.normal(0, noise["sigma_nH"], N)
    nL = rng.normal(0, noise["sigma_nL"], N)
    return dict(rand=rand, shutter=shutter, tool=tool, planet=planet, nH=nH, nL=nL)

def apply_noise(d_nom, z, materials=MATERIALS):
    d_nom = np.asarray(d_nom, float)
    mult = (1 + z["rand"]) * (1 + z["tool"]) * (1 + z["planet"][:, None])
    d = d_nom[None, :] * mult + z["shutter"]
    return np.maximum(d, 0.0), z["nH"], z["nL"]

def evaluate(d_nom, z, wl, materials=MATERIALS):
    """Reflectance (N, W) for the noisy stack. Layers stored substrate-first."""
    d, nH, nL = apply_noise(d_nom, z, materials)
    n = _n_stack(wl, materials, nH, nL)
    # TMM runs incident -> substrate, so flip
    return R_only(wl, n[:, ::-1, :], d[:, ::-1], D.fused_silica(wl))

def nominal_R(d_nom, wl, materials=MATERIALS, aoi_deg=0.0, pol="s"):
    n = _n_stack(wl, materials, np.zeros(1), np.zeros(1))
    return R_only(wl, n[:, ::-1, :], np.asarray(d_nom, float)[None, ::-1], D.fused_silica(wl),
                  aoi_deg=aoi_deg, pol=pol)[0]

def yield_stats(R632, spec_pct):
    R = np.asarray(R632) * 100
    thr = spec_pct
    return dict(fpy=float(np.mean(R < thr) * 100), median=float(np.median(R)),
                p95=float(np.percentile(R, 95)), p99=float(np.percentile(R, 99)))
    # NOTE: no normal-theory Ppk: R is zero-bounded and right-skewed, so empirical FPY/percentiles are reported.

def run(d_nom, cfg, materials=MATERIALS, wl=None, seed=None, N=None):
    wl = np.linspace(500, 750, 126) if wl is None else wl
    wl = np.unique(np.append(wl, 632.8))
    rng = np.random.default_rng(cfg["monte_carlo"]["seed"] if seed is None else seed)
    N = cfg["monte_carlo"]["n_runs"] if N is None else N
    z = sample_noise(rng, N, len(d_nom), cfg["noise"], materials)
    R = evaluate(d_nom, z, wl, materials)
    i = int(np.argmin(np.abs(wl - 632.8)))
    st = yield_stats(R[:, i], cfg["specs"]["R_laser_max_pct"])
    lo, hi = cfg["specs"]["band_nm"]
    m = (wl >= lo) & (wl <= hi)
    band_max = R[:, m].max(axis=1) * 100
    st["fpy_band"] = float(np.mean(band_max < cfg["specs"]["R_band_max_pct"]) * 100)
    st["fpy_both"] = float(np.mean((R[:, i] * 100 < cfg["specs"]["R_laser_max_pct"]) &
                                   (band_max < cfg["specs"]["R_band_max_pct"])) * 100)
    return dict(wl=wl, R=R, R632=R[:, i], z=z, stats=st)
