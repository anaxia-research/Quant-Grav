"""Second-order source of the reduced Einstein equations in harmonic gauge.

g = eta + e h1.  R_red = Ric - (1/2)(d_m G_n + d_n G_m), G_n = g_nl g^ab Gamma^l_ab.  Its linear part is -(1/2) box h,
so a second-order field h2 with g = eta + e h1 + e^2 h2 obeys  box h2 = S := d^2/de^2 R_red[eta + e h1] at e = 0.
All derivatives are exact (automatic differentiation).
"""
import jax, jax.numpy as jnp
from teuk import h_cart, ETA
jax.config.update('jax_enable_x64', True)

def metric(X, e, hfun):
    return ETA + e * hfun(X)

def christoffel(X, e, hfun):
    g = metric(X, e, hfun)
    gi = jnp.linalg.inv(g)
    dg = jax.jacfwd(lambda Y: metric(Y, e, hfun))(X)          # dg[m,n,a] = d_a g_mn
    Gl = 0.5 * (jnp.einsum('mna->amn', dg) + jnp.einsum('man->amn', dg) - dg.transpose(2, 0, 1))  # Gamma_{a m n} lowered first
    # Gl[k,m,n] = 1/2(d_m g_kn + d_n g_km - d_k g_mn)
    Gl = 0.5 * (jnp.einsum('knm->kmn', dg) + jnp.einsum('kmn->kmn', dg.transpose(0, 1, 2)) * 0 + jnp.einsum('kmn->kmn', jnp.einsum('kma->kma', dg)) - jnp.einsum('mnk->kmn', dg))
    return jnp.einsum('lk,kmn->lmn', gi, Gl)

def christoffel_clean(X, e, hfun):
    g = metric(X, e, hfun)
    gi = jnp.linalg.inv(g)
    dg = jax.jacfwd(lambda Y: metric(Y, e, hfun))(X)          # dg[i,j,a] = d_a g_ij
    # Gamma_{k m n} = 1/2 (d_m g_kn + d_n g_km - d_k g_mn)
    low = 0.5 * (dg.transpose(0, 2, 1) + dg - dg.transpose(2, 0, 1))
    # dg.transpose(0,2,1)[k,m,n] = d_m g_kn ; dg[k,m,n] = d_n g_km ; dg.transpose(2,0,1)[k,m,n] = d_k g_mn
    return jnp.einsum('lk,kmn->lmn', gi, low)

def ricci(X, e, hfun):
    G = christoffel_clean(X, e, hfun)
    dG = jax.jacfwd(lambda Y: christoffel_clean(Y, e, hfun))(X)   # dG[l,m,n,a] = d_a Gamma^l_mn
    t1 = jnp.einsum('lmnl->mn', dG)
    t2 = jnp.einsum('llma->ma', dG)       # d_n Gamma^l_ml -> index (m,n)
    t3 = jnp.einsum('lls,smn->mn', G, G)
    t4 = jnp.einsum('lns,sml->mn', G, G)
    return t1 - t2 + t3 - t4

def gauge_vec(X, e, hfun):
    g = metric(X, e, hfun)
    gi = jnp.linalg.inv(g)
    G = christoffel_clean(X, e, hfun)
    return jnp.einsum('nl,ab,lab->n', g, gi, G)

def r_red(X, e, hfun):
    dGv = jax.jacfwd(lambda Y: gauge_vec(Y, e, hfun))(X)    # dGv[n,m] = d_m G_n
    return ricci(X, e, hfun) - 0.5 * (dGv + dGv.T)

def source(X, hfun=lambda Y: h_cart(Y, 'reg')):
    f = lambda e: r_red(X, e, hfun)
    return jax.jacfwd(jax.jacfwd(f))(0.0)

def linear_part(X, hfun=lambda Y: h_cart(Y, 'reg')):
    return jax.jacfwd(lambda e: r_red(X, e, hfun))(0.0)

if __name__ == "__main__":
    import numpy as np, time
    X = jnp.array([0.05, 0.3, 0.0, 0.2])
    print('linear part (should vanish):', float(jnp.abs(linear_part(X)).max()))
    # check the linear part equals -box/2 for an arbitrary symmetric field
    test = lambda Y: jnp.outer(jnp.array([1., 2, 0.5, -1]), jnp.array([1., 2, 0.5, -1])) * jnp.exp(-jnp.sum(Y**2)) \
        + jnp.eye(4) * jnp.sin(Y[1] * Y[0])
    L = linear_part(X, test)
    d2 = jax.jacfwd(jax.jacfwd(test))(X)
    box = jnp.einsum('ab,mnab->mn', ETA, d2)
    print('linear part + box/2 for a test field (should vanish):', float(jnp.abs(L + 0.5 * box).max()))
    S = jax.jit(jax.vmap(source))
    pts = jnp.array(np.random.default_rng(1).uniform(-0.5, 0.5, (2000, 4)))
    S(pts[:10]).block_until_ready()
    t = time.time(); out = S(pts).block_until_ready(); print('2000 sources in', round(time.time() - t, 2), 's; max', float(jnp.abs(out).max()))
    print('symmetric:', float(jnp.abs(out - out.transpose(0, 2, 1)).max()))
