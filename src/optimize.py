"""DFM-bounded design: global (differential evolution) + local (L-BFGS-B) refinement."""
import numpy as np
from scipy.optimize import differential_evolution, minimize
from . import monte_carlo as mc

def optimize(obj, n_layers, dfm, seed=0, maxiter=120, popsize=20):
    bounds = [(dfm["min_thickness_nm"], dfm["max_thickness_nm"])] * n_layers
    g = differential_evolution(obj, bounds, seed=seed, maxiter=maxiter, popsize=popsize,
                               tol=1e-10, polish=False)
    l = minimize(obj, g.x, method="L-BFGS-B", bounds=bounds)
    return (l.x if l.fun <= g.fun else g.x), min(l.fun, g.fun)

def design_a(cfg, materials=mc.MATERIALS, seed=0, bounds_layers=None):
    """Minimize nominal R(632.8 nm)."""
    wl = np.array([632.8])
    obj = lambda d: mc.nominal_R(d, wl, materials)[0] * 100
    return optimize(obj, len(materials), cfg["dfm"], seed)

def design_b(cfg, materials=mc.MATERIALS, seed=1, n_batch=400, band=(600.0, 665.0), w_band=0.5):
    """Robust: minimize P95 of R(632.8) over a fixed noise mini-batch (common random numbers)
    plus a band-RMS term. The mini-batch seed differs from the evaluation seed (no leakage)."""
    wl = np.append(np.linspace(band[0], band[1], 14), 632.8)
    rng = np.random.default_rng(10_000 + seed)
    z = mc.sample_noise(rng, n_batch, len(materials), cfg["noise"], materials)
    def obj(d):
        R = mc.evaluate(d, z, wl, materials) * 100
        return np.percentile(R[:, -1], 95) + w_band * np.sqrt(np.mean(R[:, :-1] ** 2))
    return optimize(obj, len(materials), cfg["dfm"], seed, maxiter=60, popsize=12)
