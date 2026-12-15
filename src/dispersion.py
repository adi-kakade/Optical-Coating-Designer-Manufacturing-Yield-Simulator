"""Dispersion models n(lambda). Wavelength in nm. Complex n = n - ik supported."""
import numpy as np

def _cauchy(lam_nm, A, B, C=0.0):
    lam_um = np.asarray(lam_nm, float) / 1000.0
    return A + B / lam_um**2 + C / lam_um**4

def fused_silica(lam_nm):
    """Malitson Sellmeier fit for fused silica (exact n=1.4570 at 632.8 nm)."""
    l2 = (np.asarray(lam_nm, float) / 1000.0) ** 2
    n2 = 1 + 0.6961663*l2/(l2-0.0684043**2) + 0.4079426*l2/(l2-0.1162414**2) \
           + 0.8974794*l2/(l2-9.896161**2)
    return np.sqrt(n2).astype(complex)

def sio2(lam_nm, k=0.0):
    # Cauchy fit anchored so n(632.8) = 1.46 (IBS SiO2)
    lam_um = 0.6328
    B = 0.0030
    A = 1.46 - B / lam_um**2
    return _cauchy(lam_nm, A, B) - 1j * k

def ta2o5(lam_nm, k=0.0):
    # Cauchy fit anchored so n(632.8) = 2.12 (IBS Ta2O5)
    lam_um = 0.6328
    B = 0.0260
    A = 2.12 - B / lam_um**2
    return _cauchy(lam_nm, A, B) - 1j * k

def mgf2(lam_nm):
    return np.full(np.shape(lam_nm), 1.38, dtype=complex)

def nbk7(lam_nm):
    return np.full(np.shape(lam_nm), 1.5168, dtype=complex)
