"""Item 1, corrected.  Second-order curvature along the PERTURBED generator of the upper cone of S:
alpha2_true = alpha2_bg + dx . grad(R1)(e,n,e,n) + R1 with dn, de inserted,
where dx, dn, de are the first-order deflection of the generator (geodesic equation of eta + h1), its tangent
(null and orthogonal to S at the corner, dn^t(0) = 0), and the parallel-transported screen frame (orthonormal at the
corner).  Shear equation on the converging cone r = 1 - lambda: sigma' = (2/r) sigma - alpha, so
sigma = -r^{-2} int r^2 alpha;  conformal-metric offset X = 2 int sigma."""
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
from teuk import h_cart, ETA
from memory import riem_lower, n4, e4  # note: memory.py runs its computation on import
from source2 import christoffel_clean
hf = lambda Y: h_cart(Y, 'reg')
TH = np.pi / 2; rhat = np.array([np.sin(TH), 0, np.cos(TH)])
def x0(lam): return jnp.array(np.r_[lam, (1 - lam) * rhat])
G1 = jax.jit(lambda X: jax.jacfwd(lambda e: christoffel_clean(X, e, hf))(0.0))      # first-order Christoffels
R1 = jax.jit(lambda X: jax.jacfwd(lambda e: riem_lower(X, e))(0.0))
n = jnp.array(n4); E = [jnp.array(v) for v in e4]
# initial data at the corner (lambda = 0), slightly inside to avoid r-singular coordinates there: start at lambda = 0
lam = np.linspace(0.0, 0.87, 871); dl = lam[1] - lam[0]
X0 = x0(lam[0]); h0 = hf(X0)
a = 0.5 * float(n @ h0 @ n); b = [-float(n @ h0 @ e) for e in E]
dn = jnp.array(np.r_[0.0, a * rhat + b[0] * e4[0][1:] + b[1] * e4[1][1:]])
de = [-0.5 * sum(float(E[A] @ h0 @ E[B]) * E[B] for B in range(2)) for A in range(2)]
dx = jnp.zeros(4)
traj = {}
samples = set(np.round(np.arange(0.02, 0.87, 0.04), 2))
for k, l in enumerate(lam):
    X = x0(l)
    if round(l, 2) in samples and abs(l - round(l, 2)) < 1e-9:
        traj[round(l, 2)] = (dx, dn, de)
    G = G1(X)
    acc = -jnp.einsum('mab,a,b->m', G, n, n)
    dde = [-jnp.einsum('mab,a,b->m', G, n, E[A]) for A in range(2)]
    dx = dx + dl * dn + 0.5 * dl**2 * acc
    dn = dn + dl * acc
    de = [de[A] + dl * dde[A] for A in range(2)]
rows = np.load('memory_rows.npy')
out = []
for row in rows:
    t = round(row[0], 2); dx_, dn_, de_ = traj[t]
    X = x0(t)
    R = R1(X)
    gradR = jax.jvp(lambda Y: R1(Y), (X,), (dx_,))[1]
    con = lambda Rm, A, B, ea, eb, nn1, nn2: jnp.einsum('kmab,k,m,a,b->', Rm, ea, nn1, eb, nn2)
    def plus(f): return 0.5 * (f(0, 0) - f(1, 1))
    corr = plus(lambda A, B: con(gradR, A, B, E[A], E[B], n, n)
                + con(R, A, B, de_[A], E[B], n, n) + con(R, A, B, E[A], de_[B], n, n)
                + con(R, A, B, E[A], E[B], dn_, n) + con(R, A, B, E[A], E[B], n, dn_))
    out.append((t, row[2], row[5], float(corr), row[5] + float(corr)))
out = np.array(out)
np.save('memory_corr_rows.npy', out)
t = out[:, 0]; r = 1 - t
def cum(y, x): return np.concatenate([[0], np.cumsum((y[1:] + y[:-1]) / 2 * np.diff(x))])
print(" t     alpha1      alpha2_bg     correction    alpha2_true")
for row in out: print(f"{row[0]:.2f} {row[1]: .4e} {row[2]: .4e} {row[3]: .4e} {row[4]: .4e}")
for name, al in (("first order", out[:, 1]), ("second order, background generator", out[:, 2]), ("second order, true generator", out[:, 4])):
    sig = -cum(r**2 * al, t) / r**2; X = 2 * cum(sig, t)
    print(f"{name:36s} sigma end {sig[-1]: .3e} (peak {np.abs(sig).max():.3e})   X end {X[-1]: .3e} (peak {np.abs(X).max():.3e})")
