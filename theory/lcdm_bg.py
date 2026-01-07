import numpy as np
from scipy.integrate import cumulative_trapezoid
from cobaya.theory import Theory

c_light = 299792.458  # km/s


class LCDMBackground(Theory):
    """
    Flat LCDM background (late-time only).
    Provides H(z), E(z), and distances.
    """

    input_params = ["H0", "Omega_m"]

    def initialize(self):
        self._z_req = None

    def get_can_provide(self):
        return ["Hubble", "E", "comoving_distance", "luminosity_distance"]

    def must_provide(self, **requirements):
        """
        Collect redshifts requested by likelihoods.
        """
        z_list = []

        for key in requirements:
            if isinstance(requirements[key], dict) and "z" in requirements[key]:
                z_list.extend(np.atleast_1d(requirements[key]["z"]))

        if not z_list:
            # During initialization, no likelihood has asked yet
            self._z_req = np.array([0.0])
        else:
            self._z_req = np.unique(z_list)

        return {}

    @staticmethod
    def E_z(z, Omega_m):
        return np.sqrt(Omega_m * (1 + z) ** 3 + (1 - Omega_m))

    def calculate(self, state, want_derived=True, **params):
        H0 = params["H0"]
        Omega_m = params["Omega_m"]

        z_req = self._z_req
        zmax = max(float(np.max(z_req)), 0.1)

        z_grid = np.linspace(0.0, zmax, 1200)
        E_grid = self.E_z(z_grid, Omega_m)
        H_grid = H0 * E_grid

        Dc_grid = cumulative_trapezoid(
            c_light / H_grid, z_grid, initial=0.0
        )

        state["Hubble"] = np.interp(z_req, z_grid, H_grid)
        state["E"] = np.interp(z_req, z_grid, E_grid)
        state["comoving_distance"] = np.interp(z_req, z_grid, Dc_grid)
        state["luminosity_distance"] = (1 + z_req) * state["comoving_distance"]

    # Provider accessors
    def get_Hubble(self, z):
        return self.current_state["Hubble"]

    def get_E(self, z):
        return self.current_state["E"]

    def get_comoving_distance(self, z):
        return self.current_state["comoving_distance"]

    def get_luminosity_distance(self, z):
        return self.current_state["luminosity_distance"]