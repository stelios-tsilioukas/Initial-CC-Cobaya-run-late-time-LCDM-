from cobaya import load_samples
from getdist import plots
import matplotlib.pyplot as plt

# Load Cobaya chains (skip first 30% as burn-in)
samples = load_samples(
    "runs/cc_mcmc",
    skip=0.3,
    to_getdist=True
)

# Make triangle plot
g = plots.get_subplot_plotter()
g.triangle_plot(samples, ["H0", "Omega_m"], filled=True)

print(samples.getTable().tableTex())
plt.savefig("cc_LCDM_triangle.pdf")
plt.show()