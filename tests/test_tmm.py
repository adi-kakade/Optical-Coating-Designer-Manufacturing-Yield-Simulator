import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from src import dispersion as D
from src.tmm import reflectance

WL = np.array([632.8])

def test_bare_fused_silica():
    ns = D.fused_silica(WL)
    R, _ = reflectance(WL, np.zeros((0, 1), complex), np.zeros(0), ns)
    assert abs(R[0] * 100 - 3.46) < 0.02          # ~3.46%

def test_quarter_wave_mgf2_on_nbk7():
    n = D.mgf2(WL)[None, :]
    d = np.array([632.8 / (4 * 1.38)])
    R, _ = reflectance(WL, n, d, D.nbk7(WL))
    assert abs(R[0] * 100 - 1.25) < 0.05           # ~1.25%

def test_energy_conservation():
    wl = np.linspace(450, 800, 200)
    n = np.stack([D.ta2o5(wl), D.sio2(wl), D.ta2o5(wl), D.sio2(wl)])
    d = np.array([30., 120., 60., 90.])
    R, T = reflectance(wl, n, d, D.fused_silica(wl))
    assert np.max(np.abs(R + T - 1)) < 1e-12

def test_oblique_polarizations_differ():
    n = D.sio2(WL)[None, :]
    Rs, _ = reflectance(WL, n, np.array([100.]), D.fused_silica(WL), aoi_deg=45, pol="s")
    Rp, _ = reflectance(WL, n, np.array([100.]), D.fused_silica(WL), aoi_deg=45, pol="p")
    assert abs(Rs[0] - Rp[0]) > 1e-3

def test_vectorized_speed():
    import time
    wl = np.linspace(450, 800, 351)
    n = np.stack([D.ta2o5(wl), D.sio2(wl), D.ta2o5(wl), D.sio2(wl)])
    d = np.random.default_rng(0).uniform(20, 150, (2000, 4))
    t = time.time(); R, _ = reflectance(wl, n, d, D.fused_silica(wl)); dt = time.time() - t
    assert R.shape == (2000, 351) and dt < 5
