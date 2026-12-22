"""Milestone 1, high angular momentum.  chi_{w l} from the radial equation chi'' = (l(l+1)/sinh^2 rho - w^2) chi,
tabulated with chi' on a fine grid and made differentiable to all orders by custom JVPs that use the equation itself:
d chi = chi' drho,  d chi' = (V - w^2) chi drho, with cubic Hermite interpolation of the table.  Then
psi = Omega^{-1} e^{-i w tau} chi(rho)/sinh(rho) P_l(cos theta) and h = W d d psi as in spin2_modes.py."""
import sys, numpy as np, jax, jax.numpy as jnp
from scipy.integrate import solve_ivp
jax.config.update('jax_enable_x64', True)
from spin2_modes import weyl_tensor, conformal_coords, ETA

def make_chi(w, l, rmax=14.0, n=140001):
    V = lambda r: l * (l + 1) / np.sinh(r)**2
    # Regular start.  Near 0, chi = rho^(l+1)(1 + a rho^2 + b rho^4 + ...); 1/sinh^2 = 1/rho^2 - 1/3 + rho^2/15 - ...
    # (A WKB start chi'/chi = sqrt(V - w^2) admixes the singular solution rho^-l; that was the error of the first version.)
    r0 = max(5e-3, min(0.1, 5e-4 * l)); L2 = l * (l + 1); q0 = -L2 / 3 - w * w; q2 = L2 / 15
    ca = q0 / (4 * l + 6); cb = (q0 * ca + q2) / (8 * l + 20)
    F0 = 1 + ca * r0**2 + cb * r0**4; F1 = 2 * ca * r0 + 4 * cb * r0**3
    dlog0 = (l + 1) / r0 + F1 / F0
    grid = np.linspace(r0, rmax, n)
    c = np.zeros(n); cp = np.zeros(n); y = np.array([1.0, dlog0]); logs = np.zeros(n)
    f = lambda r, y: [y[1], (V(r) - w * w) * y[0]]
    step = 2000; L = 0.0
    for k in range(0, n - 1, step):
        seg = grid[k:min(k + step, n - 1) + 1]
        sol = solve_ivp(f, (seg[0], seg[-1]), y, t_eval=seg, rtol=1e-12, atol=1e-14, method='DOP853')
        c[k:k + len(seg)] = sol.y[0]; cp[k:k + len(seg)] = sol.y[1]; logs[k:k + len(seg)] = L
        sc = np.abs(sol.y[:, -1]).max(); y = sol.y[:, -1] / sc; L += np.log(sc)
    # bring all segments to the common scale of the last one
    fac = np.exp(np.clip(logs - L, -700, 0)); c *= fac; cp *= fac
    A = np.sqrt(c[-2000:]**2 + (cp[-2000:] / w)**2).mean(); c, cp = c / A, cp / A
    G = jnp.array(grid); C = jnp.array(c); CP = jnp.array(cp); h = grid[1] - grid[0]
    def herm(r, f, fp):
        i = jnp.clip(((r - grid[0]) / h).astype(int), 0, n - 2); s = (r - G[i]) / h
        h00 = 2 * s**3 - 3 * s**2 + 1; h10 = s**3 - 2 * s**2 + s; h01 = -2 * s**3 + 3 * s**2; h11 = s**3 - s**2
        return h00 * f[i] + h10 * h * fp[i] + h01 * f[i + 1] + h11 * h * fp[i + 1]
    CPP = jnp.array((V(grid) - w * w) * c)
    @jax.custom_jvp
    def chi(r): return herm(r, C, CP)
    @jax.custom_jvp
    def chip(r): return herm(r, CP, CPP)
    @chi.defjvp
    def _(p, t): (r,), (dr,) = p, t; return chi(r), chip(r) * dr
    @chip.defjvp
    def _(p, t): (r,), (dr,) = p, t; return chip(r), (l * (l + 1) / jnp.sinh(r)**2 - w * w) * chi(r) * dr
    return chi

def make_psi(w, l):
    chi = make_chi(w, l)
    def psi(X):
        tau, rho, ct = conformal_coords(X)
        Om = 1 / (jnp.cosh(tau) + jnp.cosh(rho))
        p0, p1 = jnp.ones_like(ct), ct; P = p1 if l >= 1 else p0
        for k in range(1, l):
            p0, p1 = p1, ((2 * k + 1) * ct * p1 - k * p0) / (k + 1); P = p1
        return chi(rho) / jnp.sinh(rho) * P / Om * jnp.cos(w * tau)
    return psi

def checks(psi, W, X):
    hf = lambda Y: jnp.einsum('manb,ab->mn', W, ETA @ jax.hessian(psi)(Y) @ ETA)
    h = hf(X); d1 = jax.jacfwd(hf)(X); d2 = jax.jacfwd(jax.jacfwd(hf))(X)
    div = jnp.einsum('am,mna->n', ETA, d1); tr = jnp.einsum('mn,mn->', ETA, h)
    box = jnp.einsum('ab,mnab->mn', ETA, d2)
    hup = jnp.einsum('la,anbc->lnbc', ETA, d2); t1 = jnp.einsum('lnlm->nm', hup); trd = jnp.einsum('ab,abmn->mn', ETA, d2)
    R1 = 0.5 * (t1 + t1.T - box - trd)
    s2 = float(jnp.abs(d2).max()); s1 = float(jnp.abs(d1).max()); s0 = float(jnp.abs(h).max())
    bp = float(abs(jnp.einsum('ab,ab->', ETA, jax.hessian(psi)(X)))) / float(jnp.abs(jax.hessian(psi)(X)).max())
    return float(jnp.abs(R1).max()) / s2, float(jnp.abs(div).max()) / s1, float(abs(tr)) / s0, bp

if __name__ == "__main__":
    W = weyl_tensor(); w = 1.5
    rng = np.random.default_rng(2)
    print(" l   rho of the points   rel |box psi|   rel |R1[h]|   rel |div h|   rel |tr h|")
    for l in [int(x) for x in sys.argv[1:]] or [10, 50, 200]:
        psi = make_psi(w, l)
        rho_c = float(np.arcsinh(l / w)) + 0.7          # where the mode lives
        worst = np.zeros(4)
        for _ in range(3):
            tau = rng.uniform(-0.3, 0.3); rho = rho_c + rng.uniform(-0.3, 0.3)
            den = np.cosh(tau) + np.cosh(rho); t = np.sinh(tau) / den; r = np.sinh(rho) / den
            th = rng.uniform(0.3, 1.2); ph = rng.uniform(0, 2 * np.pi)
            X = jnp.array([t, r * np.sin(th) * np.cos(ph), r * np.sin(th) * np.sin(ph), r * np.cos(th)])
            worst = np.maximum(worst, checks(psi, W, X))
        print(f"{l:4d}   {rho_c:6.2f}              {worst[3]:.1e}         {worst[0]:.1e}       {worst[1]:.1e}       {worst[2]:.1e}", flush=True)
