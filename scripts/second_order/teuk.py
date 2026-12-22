import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)

W = 0.25; AMP = 1.0
def Fn(x, n):
    f = lambda y: AMP * jnp.exp(-(y / W) ** 2) * W**5   # scaled so h ~ O(1) inside
    for _ in range(n):
        f = jax.grad(f) if False else (lambda g: (lambda y: jax.grad(g)(y)))(f)
    return f(x)

def ABC(t, r, sgn):
    # sgn=+1: outgoing F(t-r); sgn=-1: the r -> -r image, F(t+r)
    x = t - sgn * r
    rr = sgn * r
    F = [Fn(x, n) for n in range(5)]
    A = 3 * (F[2] / rr**3 + 3 * F[1] / rr**4 + 3 * F[0] / rr**5)
    B = -(F[3] / rr**2 + 3 * F[2] / rr**3 + 6 * F[1] / rr**4 + 6 * F[0] / rr**5)
    C = 0.25 * (F[4] / rr + 2 * F[3] / rr**2 + 9 * F[2] / rr**3 + 21 * F[1] / rr**4 + 21 * F[0] / rr**5)
    return A, B, C

def h_sph(t, r, th, mode):
    if mode == 'out':
        A, B, C = ABC(t, r, 1)
    elif mode == 'in':
        A, B, C = ABC(t, r, -1)
    else:  # regular: outgoing minus ingoing image
        A1, B1, C1 = ABC(t, r, 1); A2, B2, C2 = ABC(t, r, -1)
        A, B, C = A1 + A2, B1 + B2, C1 + C2
    s, c = jnp.sin(th), jnp.cos(th)
    frr = 2 - 3 * s**2; frt = -3 * s * c
    f1tt = 3 * s**2; f2tt = -1.0; f1pp = -f1tt; f2pp = 3 * s**2 - 1
    hrr = A * frr; hrth = B * frt * r
    hthth = (C * f1tt + A * f2tt) * r**2
    hpp = (C * f1pp + A * f2pp) * r**2 * s**2
    return hrr, hrth, hthth, hpp

def h_cart(X, mode='reg'):
    t, x, y, z = X
    rho = jnp.sqrt(x**2 + y**2); r = jnp.sqrt(rho**2 + z**2)
    th = jnp.arctan2(rho, z); ph = jnp.arctan2(y, x)
    hrr, hrth, hthth, hpp = h_sph(t, r, th, mode)
    # gradients of (r, th, ph) wrt (x,y,z)
    dr = jnp.array([x, y, z]) / r
    dth = jnp.array([x * z / (r**2 * rho), y * z / (r**2 * rho), -rho / r**2])
    dph = jnp.array([-y / rho**2, x / rho**2, 0.0])
    hs = (hrr * jnp.outer(dr, dr) + hrth * (jnp.outer(dr, dth) + jnp.outer(dth, dr))
          + hthth * jnp.outer(dth, dth) + hpp * jnp.outer(dph, dph))
    H = jnp.zeros((4, 4)).at[1:, 1:].set(hs)
    return H

ETA = jnp.diag(jnp.array([-1.0, 1.0, 1.0, 1.0]))

def lin_ricci(X, mode='reg'):
    d2 = jax.jacfwd(jax.jacfwd(lambda Y: h_cart(Y, mode)))(X)   # d2[m,n,a,b] = d_a d_b h_mn
    hup = jnp.einsum('la,anab->lnab', ETA, d2)   # raise first index: h^l_n,ab
    t1 = jnp.einsum('lnlm->nm', hup)            # d_l d_m h^l_n
    box = jnp.einsum('ab,mnab->mn', ETA, d2)
    tr = jnp.einsum('ab,abmn->mn', ETA, d2)
    return 0.5 * (t1 + t1.T - box - tr)

def harmonic(X, mode='reg'):
    d1 = jax.jacfwd(lambda Y: h_cart(Y, mode))(X)  # d1[m,n,a]
    div = jnp.einsum('ab,bna->n', ETA, d1)
    trg = jnp.einsum('ab,abn->n', ETA, d1)
    return div - 0.5 * trg

if __name__ == "__main__":
    import numpy as np
    rng = np.random.default_rng(0)
    for mode in ('out', 'reg'):
        worst_r, worst_g, scale = 0, 0, 0
        for _ in range(6):
            X = jnp.array([rng.uniform(-0.5, 0.5), *rng.uniform(0.1, 0.6, 3)])
            worst_r = max(worst_r, float(jnp.abs(lin_ricci(X, mode)).max()))
            worst_g = max(worst_g, float(jnp.abs(harmonic(X, mode)).max()))
            d2 = jax.jacfwd(jax.jacfwd(lambda Y: h_cart(Y, mode)))(X)
            scale = max(scale, float(jnp.abs(d2).max()))
        print(mode, 'max |R1| =', worst_r, ' max |harmonic| =', worst_g, ' scale of d2h =', scale)
    for r in (1e-1, 1e-2, 1e-3):
        print('regular at r =', r, float(jnp.abs(h_cart(jnp.array([0.1, r, 0.0, r]), 'reg')).max()))
