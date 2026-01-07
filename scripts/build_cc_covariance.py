#!/usr/bin/env python3
"""
Build the full Cosmic Chronometers covariance matrix following
Moresco et al. (2020), arXiv:2003.07362 and the CCcovariance repository.

C = C_stat + C_IMF + C_SLIB + C_SPS + C_YOUNG

Output:
    data/cc_cov.txt
"""

import numpy as np
from numpy.linalg import det

# ---------------------------------------------------
# File paths (relative to cc_full/)
# ---------------------------------------------------
CC_DATA_FILE = "../data/cc_data.txt"
CC_SYS_FILE  = "../data/cc_systematics.txt"
OUT_FILE     = "../data/cc_cov.txt"

# ---------------------------------------------------
# Load CC data
# ---------------------------------------------------
# Columns: z, H(z), sigma_H
z, H, errH = np.loadtxt(CC_DATA_FILE, unpack=True)
N = len(z)

print(f"Loaded {N} CC data points")

# ---------------------------------------------------
# Statistical covariance (diagonal)
# ---------------------------------------------------
C_stat = np.diag(errH**2)

# ---------------------------------------------------
# Load systematics (percent errors)
# Columns: z, IMF, SLIB, SPS
# ---------------------------------------------------
zmod, imf, slib, sps = np.loadtxt(CC_SYS_FILE, unpack=True)

# Interpolate systematics to CC redshifts
imf_i   = np.interp(z, zmod, imf)  / 100.0
slib_i  = np.interp(z, zmod, slib) / 100.0
sps_i   = np.interp(z, zmod, sps)  / 100.0

# Young stellar contamination
# As in CCcovariance: same curve as SPS
young_i = sps_i.copy()

# ---------------------------------------------------
# Systematic covariance matrices
# C_ij = H_i H_j f_i f_j
# ---------------------------------------------------
C_imf   = np.outer(H * imf_i,   H * imf_i)
C_slib  = np.outer(H * slib_i,  H * slib_i)
C_sps   = np.outer(H * sps_i,   H * sps_i)
C_young = np.outer(H * young_i, H * young_i)

# ---------------------------------------------------
# Total covariance
# ---------------------------------------------------
C = C_stat + C_imf + C_slib + C_sps + C_young

# ---------------------------------------------------
# Diagnostics
# ---------------------------------------------------
print("Covariance matrix built")
print(f"Matrix size: {C.shape[0]} x {C.shape[1]}")
print(f"Determinant: {det(C):.3e}")

# ---------------------------------------------------
# Save
# ---------------------------------------------------
np.savetxt(OUT_FILE, C)
print(f"Saved covariance matrix to: {OUT_FILE}")