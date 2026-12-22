"""Size of the time-Fourier transforms of the vertex weights along rho (towards the cones in the conformal frame):
H = Omega*u (phi^3) and G1 = Omega^{-1}*u (derivative coupling), max over s in [0.5, 8]."""
import numpy as np
S = 0.5
g = lambda x: np.exp(-x**2 / (2 * S**2))
t = np.linspace(-30, 30, 6001); dt = t[1] - t[0]; s = np.linspace(0.5, 8, 16)
E = np.exp(1j * np.outer(s, t)) * dt
for r in (2, 4, 8, 12, 16, 20):
    den = np.cosh(t) + np.cosh(r); u = (g(t + r) - g(t - r)) / np.sinh(r)
    H = np.abs(E @ (u / den)).max(); G1 = np.abs(E @ (u * den)).max()
    print(f"rho = {r:3d}:  max|FT(Omega u)| = {H:.3e}   max|FT(Omega^-1 u)| = {G1:.3e}")
