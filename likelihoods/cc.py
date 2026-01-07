import numpy as np
from numpy.linalg import inv
from cobaya.likelihood import Likelihood


class CosmicChronometers(Likelihood):
    """
    Cosmic Chronometers likelihood with full covariance:
        chi2 = dH^T C^{-1} dH
    """

    data_file: str = None
    cov_file: str = None

    def initialize(self):
        if self.data_file is None or self.cov_file is None:
            raise ValueError("CC Likelihood: 'data_file' and 'cov_file' must be provided.")

        data = np.loadtxt(self.data_file)
        if data.ndim != 2 or data.shape[1] < 3:
            raise ValueError("CC data file must have >=3 columns: z, H, sigma")

        self.z = data[:, 0]
        self.H_obs = data[:, 1]
        self.N = len(self.z)

        C = np.loadtxt(self.cov_file)
        if C.shape != (self.N, self.N):
            raise ValueError(f"CC covariance shape {C.shape} mismatch with N={self.N}")

        self.Cinv = inv(C)

    def get_requirements(self):
        return {"Hubble": {"z": self.z}}

    def get_can_provide_params(self):
        return ["chi2_cc"]

    def logp(self, _derived=None, **params_values):
        H_th = self.provider.get_Hubble(self.z)
        dH = self.H_obs - H_th
        chi2 = float(dH @ self.Cinv @ dH)

        if _derived is not None:
            _derived["chi2_cc"] = chi2

        return -0.5 * chi2