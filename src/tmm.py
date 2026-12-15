"""Vectorized 2x2 characteristic-matrix TMM (coherent, single surface).

Layer arrays may carry leading batch dimensions (Monte Carlo trials); wavelength
is the last axis of the output. Convention: exp(-i omega t), n = n - ik.
"""
import numpy as np

def _admittance(n, cos_t, pol):
    return n * cos_t if pol == "s" else n / cos_t

def reflectance(wl, n_layers, d_layers, n_sub, n_inc=1.0, aoi_deg=0.0, pol="s"):
    """
    wl        : (W,) wavelengths in nm
    n_layers  : (..., L, W) or (L, W) complex index per layer (incident -> substrate)
    d_layers  : (..., L) thickness in nm
    n_sub     : (W,) substrate index
    returns   : R of shape (..., W)
    """
    wl = np.asarray(wl, float)
    n_layers = np.asarray(n_layers, complex)
    d_layers = np.asarray(d_layers, float)
    L = n_layers.shape[-2]
    sin0 = n_inc * np.sin(np.deg2rad(aoi_deg))
    cos = lambda n: np.sqrt(1 - (sin0 / n) ** 2 + 0j)

    eta0 = _admittance(n_inc, cos(n_inc), pol)
    etas = _admittance(n_sub, cos(n_sub), pol)

    batch = np.broadcast_shapes(n_layers.shape[:-2], d_layers.shape[:-1])
    W = wl.size
    M11 = np.ones(batch + (W,), complex); M12 = np.zeros_like(M11)
    M21 = np.zeros_like(M11);             M22 = np.ones_like(M11)
    for j in range(L):
        n = n_layers[..., j, :]
        ct = cos(n)
        eta = _admittance(n, ct, pol)
        delta = 2 * np.pi * n * ct * d_layers[..., j, None] / wl
        c, s = np.cos(delta), np.sin(delta)
        a11, a12, a21, a22 = c, 1j * s / eta, 1j * eta * s, c
        M11, M12, M21, M22 = (M11*a11 + M12*a21, M11*a12 + M12*a22,
                              M21*a11 + M22*a21, M21*a12 + M22*a22)
    B = M11 + M12 * etas
    C = M21 + M22 * etas
    r = (eta0 * B - C) / (eta0 * B + C)
    t = 2 * eta0 / (eta0 * B + C)
    R = np.abs(r) ** 2
    T = (etas.real / eta0.real) * np.abs(t) ** 2
    return R, T

def R_only(*a, **k):
    return reflectance(*a, **k)[0]
