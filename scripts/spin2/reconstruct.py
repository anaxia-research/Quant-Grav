"""Milestone 2, step 1: metric perturbations of the real-frequency (k = 0) spin-2 modes.
R0 = flat linearized Riemann (= Weyl) tensor of the k = 0 part, obtained by projecting the static-frame Weyl tensor
(weight Omega^2) along the modular orbit through each point.  The metric is reconstructed in the radial
(Fock-Schwinger) gauge about the centre x0 = 0:  h_ab(x) = -2 int_0^1 lam (1-lam) R0_{acbd}(lam x) x^c x^d dlam,
which has linearized Riemann R0 whenever R0 satisfies the linearized Bianchi identities.
Checks at test points: (a) linearized Riemann of h (finite differences) = R0; (b) linearized Ricci of h = 0;
(c) Weyl of the k != 0 parts is absent from h, i.e. h is a real-frequency mode."""
import sys, time, numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
from spin2_modes import weyl_tensor, ETA
from spin2_highl import make_psi
from modular import flat_point

w = 1.5; l = int(sys.argv[1]) if len(sys.argv) > 1 else 2
psi = make_psi(w, l); W = weyl_tensor(0)
hf = lambda X: jnp.einsum('manb,ab->mn', W, ETA @ jax.hessian(psi)(X) @ ETA)
d2h = jax.jacfwd(jax.jacfwd(hf))
def riem_from_d2(H):
    return 0.5 * (jnp.einsum('mlnk->mnkl', H) + jnp.einsum('nkml->mnkl', H) - jnp.einsum('nlmk->mnkl', H) - jnp.einsum('mknl->mnkl', H))

def static_coords(X):
    t, x, y, z = X; r = jnp.sqrt(x * x + y * y + z * z)
    tau = 0.5 * (jnp.log((1 + t + r) / (1 - t - r)) + jnp.log((1 + t - r) / (1 - t + r)))
    rho = 0.5 * (jnp.log((1 + t + r) / (1 - t - r)) - jnp.log((1 + t - r) / (1 - t + r)))
    return tau, rho, jnp.arccos(z / r), jnp.arctan2(y, x)

def frame(tau, rho, th, ph):
    X, Om = flat_point(tau, rho, th, ph)
    J = jax.jacfwd(lambda p: flat_point(p[0], p[1], th, ph)[0])(jnp.array([tau, rho]))
    E = jnp.stack([J[:, 0] / Om, J[:, 1] / Om,
                   jnp.array([0., jnp.cos(th) * jnp.cos(ph), jnp.cos(th) * jnp.sin(ph), -jnp.sin(th)]),
                   jnp.array([0., -jnp.sin(ph), jnp.cos(ph), 0.])])
    return X, Om, E

S = jnp.linspace(-1.5, 1.5, 19)
@jax.jit
def R0_at(X):
    tau0, rho, th, ph = static_coords(X)
    def static_weyl(tau):
        Y, Om, E = frame(tau, rho, th, ph)
        return Om**2 * jnp.einsum('mnkl,am,bn,ck,dl->abcd', riem_from_d2(d2h(Y)), E, E, E, E)
    taus = tau0 + S
    C = jax.vmap(static_weyl)(taus).reshape(len(S), -1)
    B = jnp.stack([jnp.exp(k * taus) * g(w * taus) for k in range(-3, 4) for g in (jnp.cos, jnp.sin)], 1)
    c = jnp.linalg.lstsq(B, C)[0]
    resid = jnp.abs(B @ c - C).max() / jnp.abs(C).max()
    C0 = (c[6] * jnp.cos(w * tau0) + c[7] * jnp.sin(w * tau0)).reshape(4, 4, 4, 4)
    _, Om, E = frame(tau0, rho, th, ph)
    th_ = jnp.einsum('ab,bm,mn->an', ETA, E, ETA)            # dual coframe: th_[a] . E[b] = delta
    full = jnp.einsum('mnkl,am,bn,ck,dl->abcd', riem_from_d2(d2h(X)), E, E, E, E) * Om**2
    return jnp.einsum('abcd,am,bn,ck,dl->mnkl', C0, th_, th_, th_, th_) / Om**2, \
           jnp.einsum('abcd,am,bn,ck,dl->mnkl', full - C0, th_, th_, th_, th_) / Om**2, resid

lam, lw = np.polynomial.legendre.leggauss(24); lam = 0.5 * (lam + 1); lw = 0.5 * lw
def h_rec(X):
    X = np.asarray(X); acc = np.zeros((4, 4))
    for a_, b_ in zip(lam, lw):
        R0 = np.array(R0_at(jnp.array(a_ * X))[0])
        acc += b_ * a_ * (1 - a_) * np.einsum('acbd,c,d->ab', R0, X, X)
    return -2 * acc

def fd_riemann(X, e=2e-3):
    I = np.eye(4); H = np.zeros((4, 4, 4, 4)); h0 = h_rec(X)
    for a in range(4):
        for b in range(a, 4):
            if a == b:
                v = (h_rec(X + e * I[a]) - 2 * h0 + h_rec(X - e * I[a])) / e**2
            else:
                v = (h_rec(X + e * (I[a] + I[b])) - h_rec(X + e * (I[a] - I[b])) - h_rec(X - e * (I[a] - I[b])) + h_rec(X - e * (I[a] + I[b]))) / (4 * e * e)
            H[:, :, a, b] = v; H[:, :, b, a] = v
    return np.array(riem_from_d2(jnp.array(H))), h0

if __name__ == "__main__":
    rng = np.random.default_rng(5)
    print(f"l = {l}, w = {w}")
    for _ in range(3):
        t0 = time.time()
        tau, rho = rng.uniform(-0.4, 0.4), rng.uniform(0.6, 1.6); th, ph = rng.uniform(0.4, 2.6), rng.uniform(0, 6.2)
        X = np.array(flat_point(tau, rho, th, ph)[0])
        R0, Rrest, res = [np.array(v) for v in R0_at(jnp.array(X))]
        Rh, h = fd_riemann(X)
        ric = np.einsum('ab,ambn->mn', ETA, Rh)
        print(f" point tau {tau:+.2f} rho {rho:.2f}: orbit fit {res:.1e}; |R0| {np.abs(R0).max():.3e}, |k!=0 part| {np.abs(Rrest).max():.3e}; "
              f"|Riem[h] - R0|/|R0| {np.abs(Rh - R0).max() / np.abs(R0).max():.1e}; |Ric[h]|/|R0| {np.abs(ric).max() / np.abs(R0).max():.1e}; "
              f"|Riem[h] - full|/|R0| {np.abs(Rh - R0 - Rrest).max() / np.abs(R0).max():.1e}; |x.h| {np.abs(h @ ETA @ X).max():.0e}  ({time.time() - t0:.0f}s)", flush=True)
