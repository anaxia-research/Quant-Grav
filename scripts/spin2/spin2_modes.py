"""Milestone 1: exact spin-2 solutions of arbitrary angular momentum in harmonic gauge (gravitational Hertz potential).
For a scalar wave psi (box psi = 0) and a constant tensor W with the symmetries of a Weyl tensor,
    h_{mu nu} = W_{mu a nu b} d^a d^b psi
is symmetric, transverse (d^mu h_{mu nu} = 0), traceless, and box h = 0, hence a linearized vacuum solution in
harmonic gauge.  Scalar waves: the conformal images psi = Omega^{-1} e^{-i w tau} chi_{w l}(rho)/sinh(rho) Y_l0 of the
exact modular modes on R x H^3 (diamond of radius 1), with chi_{w l} = sinh^{l+1} rho ((1/sinh rho) d/drho)^l (sin w rho/sinh rho)."""
import numpy as np, jax, jax.numpy as jnp
from scipy.special import eval_legendre
jax.config.update('jax_enable_x64', True)
ETA = jnp.diag(jnp.array([-1.0, 1, 1, 1]))

def weyl_tensor(seed=0):
    """A generic constant tensor with Weyl symmetries: Weyl projection of a random tensor with Riemann symmetries."""
    rng = np.random.default_rng(seed)
    F = [rng.normal(size=(4, 4)) for _ in range(3)]; F = [f - f.T for f in F]
    R = sum(np.einsum('ab,cd->abcd', f, f) for f in F)
    R = R + R.transpose(2, 3, 0, 1)
    # enforce the first Bianchi identity: R_abcd + R_acdb + R_adbc = 0 by removing the totally antisymmetric part
    from itertools import permutations
    def sign(p):
        s = 1; p = list(p)
        for i in range(4):
            for j in range(i + 1, 4):
                if p[i] > p[j]: s = -s
        return s
    A = sum(sign(p) * R.transpose(p) for p in permutations(range(4))) / 24
    R = R - A
    eta = np.diag([-1.0, 1, 1, 1]); ei = eta
    Rl = R  # all indices down, metric eta
    Ric = np.einsum('ac,abcd->bd', ei, Rl); Rs = np.einsum('bd,bd->', ei, Ric)
    g = eta
    W = (Rl - 0.5 * (np.einsum('ac,bd->abcd', g, Ric) - np.einsum('ad,bc->abcd', g, Ric) - np.einsum('bc,ad->abcd', g, Ric) + np.einsum('bd,ac->abcd', g, Ric))
         + Rs / 6 * (np.einsum('ac,bd->abcd', g, g) - np.einsum('ad,bc->abcd', g, g)))
    return jnp.array(W)

def chi(rho, w, l):
    f = lambda r: jnp.sin(w * r) / jnp.sinh(r)
    for _ in range(l):
        f = (lambda g: (lambda r: jax.grad(g)(r) / jnp.sinh(r)))(f)
    return jnp.sinh(rho)**(l + 1) * f(rho)

def conformal_coords(X):
    t, x, y, z = X; r = jnp.sqrt(x**2 + y**2 + z**2)
    # inverse of t = sinh tau/(cosh tau + cosh rho), r = sinh rho/(cosh tau + cosh rho)
    a = 1 + t + r; b = 1 - t - r; c = 1 + t - r; d = 1 - t + r       # (1+u)/(1-u), u = t + r etc.
    tau = 0.5 * (jnp.log((1 + t + r) / (1 - t - r)) + jnp.log((1 + t - r) / (1 - t + r)))
    rho = 0.5 * (jnp.log((1 + t + r) / (1 - t - r)) - jnp.log((1 + t - r) / (1 - t + r)))
    return tau, rho, z / r

def psi(X, w, l, part='re'):
    tau, rho, ct = conformal_coords(X)
    Om = 1 / (jnp.cosh(tau) + jnp.cosh(rho))
    # Legendre P_l(cos theta) via recursion (jax-differentiable)
    p0, p1 = 1.0, ct
    P = p0 if l == 0 else p1
    for k in range(1, l):
        p0, p1 = p1, ((2 * k + 1) * ct * p1 - k * p0) / (k + 1); P = p1
    val = chi(rho, w, l) / jnp.sinh(rho) * P / Om
    return val * (jnp.cos(w * tau) if part == 're' else -jnp.sin(w * tau))

def h_spin2(X, W, w, l, part='re'):
    H = jax.hessian(lambda Y: psi(Y, w, l, part))(X)        # d_a d_b psi (lower)
    Hup = ETA @ H @ ETA
    return jnp.einsum('manb,ab->mn', W, Hup)

def checks(X, W, w, l):
    hf = lambda Y: h_spin2(Y, W, w, l)
    h = hf(X)
    d1 = jax.jacfwd(hf)(X)                     # d1[m,n,a] = d_a h_mn
    d2 = jax.jacfwd(jax.jacfwd(hf))(X)
    div = jnp.einsum('am,mna->n', ETA, d1)
    tr = jnp.einsum('mn,mn->', ETA, h)
    box = jnp.einsum('ab,mnab->mn', ETA, d2)
    psibox = jnp.einsum('ab,ab->', ETA, jax.hessian(lambda Y: psi(Y, w, l))(X))
    hup = jnp.einsum('la,anbc->lnbc', ETA, d2)
    t1 = jnp.einsum('lnlm->nm', hup); trd = jnp.einsum('ab,abmn->mn', ETA, d2)
    R1 = 0.5 * (t1 + t1.T - box - trd)
    scale = float(jnp.abs(d2).max())
    return dict(scale=scale, R1=float(jnp.abs(R1).max()), div=float(jnp.abs(div).max()), trace=float(abs(tr)),
                sym=float(jnp.abs(h - h.T).max()), box_psi=float(abs(psibox)))

if __name__ == "__main__":
    W = weyl_tensor()
    print("Weyl symmetries of W: trace", float(jnp.abs(jnp.einsum('ac,abcd->bd', ETA, W)).max()),
          " pair", float(jnp.abs(W - W.transpose(2, 3, 0, 1)).max()),
          " Bianchi", float(jnp.abs(W + W.transpose(0, 2, 3, 1) + W.transpose(0, 3, 1, 2)).max()))
    rng = np.random.default_rng(1)
    for l in (2, 5, 10, 16):
        worst = {}
        for _ in range(3):
            v = rng.normal(size=3); v /= np.linalg.norm(v)
            X = jnp.array(np.r_[rng.uniform(-0.3, 0.3), rng.uniform(0.2, 0.5) * v])
            c = checks(X, W, 1.5, l)
            for k, val in c.items(): worst[k] = max(worst.get(k, 0), val)
        print(f"l = {l:2d}: |d2 h| ~ {worst['scale']:.2e};  |box psi| {worst['box_psi']:.1e}  |R1[h]| {worst['R1']:.1e}  "
              f"|div h| {worst['div']:.1e}  |tr h| {worst['trace']:.1e}  |h - h^T| {worst['sym']:.1e}", flush=True)
