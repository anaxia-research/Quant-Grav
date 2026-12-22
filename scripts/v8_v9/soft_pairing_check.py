"""Checks for the exact soft pairing (v8, Theorem thm:softexact).

Pi_X(f,e) = 1/2 int [d_f g(e, X') - d_e g(f, X')] dv,  g_X(A,B) = <A, G(kappa ad X) B>, G(z) = (sinh(z/2)/(z/2))^2,
<A,B> = tr(AB)/2 on traceless symmetric matrices.
(a) Cartan sector (diagonal X): Pi = 0 for all e, f, at large amplitude.
(b) Stokes: the line integral equals the integral of d beta over the cone s X(v), s in [0,1].
(c) d = 2: Pi_X(E2,E1) = -kappa^2 int w_X(x) n(kappa|x|) dx with n(z) = (z^2 cosh 2z - z sinh 2z + sinh^2 z)/z^4.
"""
import numpy as np

rng = np.random.default_rng(7)


def G(z):
    z = np.asarray(z, float)
    out = np.ones_like(z)
    m = np.abs(z) > 1e-8
    out[m] = (np.sinh(z[m] / 2) / (z[m] / 2)) ** 2
    return out


def gmet(X, A, B, kappa):
    lam, U = np.linalg.eigh(X)
    a = U.T @ A @ U
    b = U.T @ B @ U
    Gm = G(kappa * (lam[:, None] - lam[None, :]))
    return 0.5 * np.sum(a * Gm * b)


def dg(X, D, A, B, kappa, h=1e-5):
    return (gmet(X + h * D, A, B, kappa) - gmet(X - h * D, A, B, kappa)) / (2 * h)


def Pi(Xs, dXs, dv, e, f, kappa):
    tot = 0.0
    for X, dX in zip(Xs, dXs):
        tot += dg(X, f, e, dX, kappa) - dg(X, e, f, dX, kappa)
    return 0.5 * tot * dv


def sym0(n):
    a = rng.normal(size=(n, n)); a = (a + a.T) / 2
    return a - np.trace(a) / n * np.eye(n)


def profile(v, n, diag=False, amp=1.0):
    bump = np.where((v > 0.2) & (v < 0.9), np.exp(-1 / ((v - 0.2) * (0.9 - v)).clip(1e-12)), 0.0)
    bump /= bump.max()
    if diag:
        D = [np.diag(np.r_[c, -c.sum()]) for c in rng.normal(size=(3, n - 1))]
    else:
        D = [sym0(n) for _ in range(3)]
    return np.array([amp * bump[i] * (D[0] * np.sin(4 * v[i]) + D[1] * np.cos(7 * v[i]) + D[2] * v[i]) for i in range(len(v))])


eps, kappa = 0.1, 1.0
v = np.linspace(eps, 1, 2001); dv = v[1] - v[0]
print("(a) Cartan sector, d = 3, amplitude ~ 2.5:")
Xs = profile(v, 3, diag=True, amp=2.5); dXs = np.gradient(Xs, dv, axis=0)
for _ in range(3):
    e, f = sym0(3), sym0(3)
    print(f"    Pi = {Pi(Xs, dXs, dv, e, f, kappa): .3e}   (scale |X|^2 = {np.abs(Xs).max()**2:.2f})")
print("(b) general polarization, d = 3: line integral, cone (Stokes), leading term")
Xs = profile(v, 3, amp=1.0); dXs = np.gradient(Xs, dv, axis=0)
e, f = sym0(3), sym0(3)
line = Pi(Xs, dXs, dv, e, f, kappa)
# cone: Pi = int_0^1 ds int dv  d beta_{sX}(X, s X')  ; d beta(u,w) computed as d/dt of the line integral of a closed
# loop: use beta(Y)(at Z) = 1/2 [d_f g_Z(e,Y) - d_e g_Z(f,Y)], d beta(u,w) = d_u beta(w) - d_w beta(u)
def beta(Z, Y):
    return 0.5 * (dg(Z, f, e, Y, kappa) - dg(Z, e, f, Y, kappa))
def dbeta(Z, u, w, h=1e-4):
    return ((beta(Z + h * u, w) - beta(Z - h * u, w)) - (beta(Z + h * w, u) - beta(Z - h * w, u))) / (2 * h)
ss = (np.arange(40) + 0.5) / 40
idx = np.arange(0, len(v), 10)
cone = 0.0
for s in ss:
    for i in idx:
        cone += dbeta(s * Xs[i], Xs[i], s * dXs[i]) * (dv * 10) / 40
comm = lambda a, b: a @ b - b @ a
lead = (kappa ** 2 / 8) * (-0.5) * np.trace(comm(f, e) @ sum(comm(X, dX) for X, dX in zip(Xs, dXs)) * dv)
print(f"    line {line:.6e}   cone {cone:.6e}   leading kappa^2 term {lead:.6e}")
print("(c) d = 2: exact weighted area for a circle of radius rho centred at c")
def n_(z):
    z = np.asarray(z, float)
    return np.where(z > 1e-3, (z**2 * np.cosh(2 * z) - z * np.sinh(2 * z) + np.sinh(z)**2) / np.maximum(z, 1e-3)**4,
                    1 + 4 * z**2 / 9)
E1 = np.diag([1.0, -1.0]); E2 = np.array([[0, 1.0], [1.0, 0]])
for rho, c in ((0.3, 0.0), (0.8, 0.5), (1.2, 0.9)):
    # loop: from 0 out to the circle, around it once, back (radial segments cancel)
    t = np.linspace(0, 1, 6001); dt = t[1] - t[0]
    th = 2 * np.pi * t
    x1 = c + rho * np.cos(th) - (c + rho) * 0; x2 = rho * np.sin(th)
    # shift so the loop starts and ends at the origin: go 0 -> (c+rho,0), circle, back
    seg = np.linspace(0, 1, 1500)
    P = np.concatenate([np.c_[seg * (c + rho), 0 * seg], np.c_[x1, x2], np.c_[(1 - seg) * (c + rho), 0 * seg]])
    Xs2 = np.array([p[0] * E1 + p[1] * E2 for p in P]); dXs2 = np.gradient(Xs2, axis=0)
    line2 = Pi(Xs2, dXs2, 1.0, E1, E2, kappa)  # = Pi_X(E2, E1)
    g1 = np.linspace(-1, 1, 601) * (rho)
    XX, YY = np.meshgrid(c + g1, g1)
    inside = (XX - c)**2 + YY**2 < rho**2
    area = -kappa**2 * np.sum(n_(kappa * np.hypot(XX, YY))[inside]) * (g1[1] - g1[0])**2
    print(f"    rho = {rho}, c = {c}: line integral {line2:.5f}   -kappa^2 * weighted area {area:.5f}   plain area term {-kappa**2*np.pi*rho**2:.5f}")
