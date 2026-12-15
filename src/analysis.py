"""Sensitivity (OAT + Spearman) and 2D process-window analysis."""
import numpy as np
from scipy.stats import spearmanr
from . import monte_carlo as mc
from . import dispersion as D
from .tmm import R_only

WL632 = np.array([632.8])

def _R632(d, dnH=0.0, dnL=0.0, materials=mc.MATERIALS):
    n = mc._n_stack(WL632, materials, np.array([dnH]), np.array([dnL]))
    return R_only(WL632, n[:, ::-1, :], np.asarray(d, float)[None, ::-1], D.fused_silica(WL632))[0, 0] * 100

def oat(d_nom, materials=mc.MATERIALS):
    """Delta-R (pct-pts) at 632.8 nm for +/-2% per layer, +/-0.01 per material index."""
    base = _R632(d_nom, materials=materials)
    rows = {}
    for j in range(len(d_nom)):
        vals = []
        for s in (-0.02, 0.02):
            d = np.array(d_nom, float); d[j] *= 1 + s
            vals.append(_R632(d, materials=materials) - base)
        rows[f"d{j+1} ({materials[j]})"] = vals
    for name, kw in (("n_H (Ta2O5)", "dnH"), ("n_L (SiO2)", "dnL")):
        rows[name] = [_R632(d_nom, materials=materials, **{kw: s}) - base for s in (-0.01, 0.01)]
    return rows

def spearman(mcres, d_nom, materials=mc.MATERIALS):
    z = mcres["z"]
    d, nH, nL = mc.apply_noise(d_nom, z, materials)
    # R sits at a zero-bounded minimum, so its response is ~quadratic in the error:
    # correlate R with the MAGNITUDE of each deviation (signed Spearman would be ~0).
    dev = np.abs(d - np.asarray(d_nom)[None, :])
    out = {}
    for j in range(d.shape[1]):
        out[f"d{j+1} ({materials[j]})"] = spearmanr(dev[:, j], mcres["R632"])[0]
    out["n_H (Ta2O5)"] = spearmanr(np.abs(nH), mcres["R632"])[0]
    out["n_L (SiO2)"] = spearmanr(np.abs(nL), mcres["R632"])[0]
    return out

def process_window(d_nom, cfg, sig_rand, sig_n, N=1500, materials=mc.MATERIALS):
    """FPY grid. x: overall thickness tolerance sigma (random = sigma, per-material tooling = sigma,
    planetary = 1.5*sigma, i.e. all thickness sources scale together; shutter error held fixed).
    y: sigma_n for Ta2O5 drift; SiO2 drift = sigma_n/2 (plan: 0.01 / 0.005)."""
    fpy = np.zeros((len(sig_n), len(sig_rand)))
    for a, sn in enumerate(sig_n):
        for b, sr in enumerate(sig_rand):
            c = dict(cfg); c["noise"] = dict(cfg["noise"], sigma_rand=sr, sigma_tool=sr, sigma_planetary=1.5 * sr,
                              sigma_nH=sn, sigma_nL=sn / 2)
            fpy[a, b] = mc.run(d_nom, c, materials, wl=WL632, seed=7, N=N)["stats"]["fpy"]
    return fpy
