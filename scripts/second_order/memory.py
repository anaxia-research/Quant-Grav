"""Item 1: memory along a generator of the upper cone.
alpha_AB = R(e_A, n, e_B, n) of the second order metric, alpha2 = R_lin[h2] + R^(2)[h1, h1] (exact, autodiff), along the
generator theta = pi/2, phi = 0, slightly inside the cone (r = 1 - t - 0.03); n = (1, -rhat), e_theta, e_phi.
Shear and conformal-metric offsets: sigma2(t) = -int_0^t alpha2_+,  X2(t) = int_0^t sigma2.  Same for first order."""
import sys, time, numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
from green import Source, h2_at
from teuk import h_cart, ETA
from source2 import christoffel_clean
src = Source(sys.argv[1] if len(sys.argv) > 1 else 'S_grid_0.01.npz')
NQ = dict(ns=120, nth=32, nph=64)
d = 0.03; TH = np.pi / 2
rhat = np.array([np.sin(TH), 0, np.cos(TH)]); eth = np.array([np.cos(TH), 0, -np.sin(TH)]); eph = np.array([0, 1.0, 0])
n4 = np.r_[1.0, -rhat]; e4 = [np.r_[0.0, eth], np.r_[0.0, eph]]
dirs = [n4, e4[0], e4[1]]

def hess3(fun, X):
    f0 = fun(X); H = np.zeros((3, 3) + f0.shape)
    fp = [fun(X + d * v) for v in dirs]; fm = [fun(X - d * v) for v in dirs]
    for a in range(3):
        H[a, a] = (fp[a] - 2 * f0 + fm[a]) / d**2
        for b in range(a + 1, 3):
            va, vb = dirs[a], dirs[b]
            H[a, b] = H[b, a] = (fun(X + d * (va + vb)) - fun(X + d * (va - vb)) - fun(X - d * (va - vb)) + fun(X - d * (va + vb))) / (4 * d**2)
    return H

def alpha_lin(H):
    # H[a,b] = D_a D_b h (a,b in n, e_th, e_ph); alpha_AB = 1/2(D_n D_B h(e_A,n) + D_A D_n h(n,e_B) - D_A D_B h(n,n) - D_n D_n h(e_A,e_B))
    hh = lambda M, u, w: u @ M @ w
    out = np.zeros((2, 2))
    for A in range(2):
        for B in range(2):
            out[A, B] = 0.5 * (hh(H[0, 1 + B], e4[A], n4) + hh(H[1 + A, 0], n4, e4[B]) - hh(H[1 + A, 1 + B], n4, n4) - hh(H[0, 0], e4[A], e4[B]))
    return 0.5 * (out[0, 0] - out[1, 1])

def riem_lower(X, e):
    hf = lambda Y: h_cart(Y, 'reg')
    G = christoffel_clean(X, e, hf)
    dG = jax.jacfwd(lambda Y: christoffel_clean(Y, e, hf))(X)       # dG[l,m,n,a]
    # R^l_{m a b} = d_a G^l_{bm} - d_b G^l_{am} + G^l_{as} G^s_{bm} - G^l_{bs} G^s_{am}
    Rup = (jnp.einsum('lmba->lmab', dG.transpose(0, 2, 1, 3)) * 0 + jnp.einsum('lbma->lmab', dG)
           - jnp.einsum('lamb->lmab', dG) + jnp.einsum('las,sbm->lmab', G, G) - jnp.einsum('lbs,sam->lmab', G, G))
    g = ETA + e * hf(X)
    return jnp.einsum('kl,lmab->kmab', g, Rup)

def alpha_quad(X):
    f = lambda e: riem_lower(jnp.array(X), e)
    R2 = 0.5 * jax.jacfwd(jax.jacfwd(f))(0.0)      # e^2 coefficient
    R1 = jax.jacfwd(f)(0.0)
    con = lambda R, A, B: jnp.einsum('kmab,k,m,a,b->', R, e4[A], n4, e4[B], n4)
    a2 = 0.5 * (con(R2, 0, 0) - con(R2, 1, 1)); a1 = 0.5 * (con(R1, 0, 0) - con(R1, 1, 1))
    return float(a2), float(a1)

f1 = lambda X: np.asarray(h_cart(jnp.array(X), 'reg'))
f2 = lambda X: h2_at(src, X, **NQ)
ts = np.arange(0.02, 0.87, 0.04)
rows = []
t0 = time.time()
for t in ts:
    r = 1 - t - 0.03; X = np.r_[t, r * rhat]
    a2lin = alpha_lin(hess3(f2, X)); a1lin = alpha_lin(hess3(f1, X))
    a2q, a1ad = alpha_quad(X)
    rows.append((t, a1lin, a1ad, a2lin, a2q, a2lin + a2q))
    print(f"t={t:.2f}  alpha1 (FD {a1lin: .4e}, exact {a1ad: .4e})  alpha2: lin[h2] {a2lin: .4e}  quad[h1] {a2q: .4e}  total {a2lin + a2q: .4e}   [{time.time()-t0:.0f}s]", flush=True)
np.save('memory_rows.npy', np.array(rows))
