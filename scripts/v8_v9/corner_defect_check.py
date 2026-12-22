"""Checks for the open chart with a corner defect (v8, Theorem thm:openchart).

One generator, d = 2, N = 2 (traceless symmetric 2x2 matrices), eps = 0.1, kappa = 1.  The chart is truncated at
first order, Psi = id + psi_1 with psi_1 = I b_1, b_1 = (kappa^2/24) v^d ad_X^2 X', so its corner value is the
edge charge E(X).  For any map of this form the identities below are exact, which is what is tested:
(a) Phi = Psi - C tau_eta satisfies Phi^* sigma = Psi^* sigma - dC ^ dB, B = beta_eta(Psi);
(b) beta_eta(W) -> c(W)/2 as eta -> 0, so the defect tends to zero;
(c) Phi is inverted on a ball by the fixed-point iteration of the proof.
"""
import numpy as np

eps, d, kappa = 0.1, 2, 1.0
v = np.linspace(eps, 1, 20001); dv = v[1] - v[0]
E1 = np.diag([1.0, -1.0]); E2 = np.array([[0, 1.0], [1.0, 0]])
rng = np.random.default_rng(3)

def mat(x): return x[..., 0, None, None] * E1 + x[..., 1, None, None] * E2
def vec(M): return np.stack([0.5 * np.trace(M @ E1, axis1=-2, axis2=-1), 0.5 * np.trace(M @ E2, axis1=-2, axis2=-1)], -1)
def comm(a, b): return a @ b - b @ a
def cumint(f): return np.concatenate([np.zeros((1,) + f.shape[1:]), np.cumsum((f[1:] + f[:-1]) / 2, 0) * dv])

def psi1(X):
    Xh = mat(X); dXh = np.gradient(Xh, dv, axis=0)
    b = (kappa**2 / 24) * v[:, None]**d * vec(comm(Xh, comm(Xh, dXh)))
    u = cumint(v[:, None]**(-d / 2) * b)
    return v[:, None]**(-d / 2) * u

def corner(A): return (v[-1]**(d / 2) * A[-1])
def sigma(A, B):
    a = v[:, None]**(d / 2) * A; b = v[:, None]**(d / 2) * B
    return np.sum(np.gradient(a, dv, axis=0) * b) * dv - 0.5 * a[-1] @ b[-1]

def tau(eta):
    phi = np.clip((v - (1 - eta)) / eta, 0, 1); phi = phi**2 * (3 - 2 * phi)   # C^1 monotone 0 -> 1
    return v**(-d / 2) * phi

def bump(c, w, m):
    x = np.clip((v - c) / w, -1, 1); return np.where(np.abs((v - c) / w) < 1, np.cos(np.pi * x / 2)**4, 0)[:, None] * m

import sys
if len(sys.argv) > 1 and sys.argv[1] == "near":
    print("data and variations reaching up to v = 0.995 (inside every layer below):")
    X = bump(0.8, 0.195, np.array([0.9, 0.0])) + bump(0.9, 0.095, np.array([0.0, 0.8]))
    Y = bump(0.85, 0.145, np.array([0.3, -0.2])); Z = bump(0.9, 0.095, np.array([-0.1, 0.4]))
else:
    print("data and variations supported in v <= 0.8:")
    X = bump(0.45, 0.25, np.array([0.9, 0.0])) + bump(0.6, 0.2, np.array([0.0, 0.8]))
    Y = bump(0.5, 0.3, np.array([0.3, -0.2])); Z = bump(0.4, 0.2, np.array([-0.1, 0.4]))
Psi = lambda X: X + psi1(X)
C = lambda X: corner(psi1(X))
h = 1e-5
dPsi = lambda X, Y: (Psi(X + h * Y) - Psi(X - h * Y)) / (2 * h)
dC = lambda X, Y: (C(X + h * Y) - C(X - h * Y)) / (2 * h)
print("corner value C(X) =", C(X))
for eta in (0.2, 0.05, 0.0125, 0.003):
    t = tau(eta)[:, None]
    Phi = lambda X: Psi(X) - C(X) * t
    dPhi = lambda X, Y: (Phi(X + h * Y) - Phi(X - h * Y)) / (2 * h)
    lhs = sigma(dPhi(X, Y), dPhi(X, Z))
    beta = lambda W: np.sum(np.gradient(v**(d / 2) * t[:, 0], dv)[:, None] * v[:, None]**(d / 2) * W, 0) * dv - 0.5 * corner(W)
    dB = lambda Y: beta(dPsi(X, Y))
    rhs = sigma(dPsi(X, Y), dPsi(X, Z)) - (dC(X, Y) @ dB(Z) - dC(X, Z) @ dB(Y))
    print(f"eta = {eta:7.4f}: Phi^*sigma = {lhs: .10e}   Psi^*sigma - dC^dB = {rhs: .10e}   "
          f"|dB(Y) - dC(Y)/2| = {np.abs(dB(Y) - dC(X, Y) / 2).max():.2e}   defect = {lhs - sigma(dPsi(X, Y), dPsi(X, Z)): .3e}")
    print(f"               Phi(X) at the ends: {np.abs(Phi(X)[0]).max():.1e}, {np.abs(Phi(X)[-1]).max():.1e}")
# (c) inversion on a ball by the iteration X <- Z - psi(X) + C(X) tau
eta = 0.05; t = tau(eta)[:, None]
Ztarget = 0.8 * X - 0.5 * Y
Phi = lambda X: Psi(X) - C(X) * t
Xk = Ztarget.copy()
for k in range(60):
    Xk = Ztarget - psi1(Xk) + C(Xk) * t
print("inversion: |Phi(X_k) - Z|_sup =", np.abs(Phi(Xk) - Ztarget).max())
