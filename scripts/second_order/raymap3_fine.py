"""Geometric-optics part of B(u,.): on one generator, the map v -> v' from the lower to the upper cone along the
ingoing null rays orthogonal to the cuts, in eta + e*u, by exact null geodesics; delta = dv'/de at e = 0.
The diamond (radius 1, caps at |t| = 0.9) is centred at c = (0, 0, YC, 0), off the axis of the wave, so that no ray
meets the axis or the centre of the Teukolsky solution.  A chiral vacuum on the generator is preserved exactly by
Mobius maps, so the pair-creating part of this generator-local operator vanishes iff delta''' = 0."""
import sys, numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
from teuk import h_cart
from source2 import christoffel_clean
from raymap2 import make_integrator
hf = lambda Y: h_cart(Y, 'reg')
ETA = jnp.diag(jnp.array([-1., 1, 1, 1]))
YC = 0.3; C = np.array([0.0, 0.0, YC, 0.0])
H = 0.00125
TH = float(sys.argv[1]) if len(sys.argv) > 1 else np.pi / 2
PH = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
def unit(th, ph): return np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
def null_dir(X, s, e):
    g = np.asarray(ETA + e * jax.vmap(hf)(jnp.array(X)))
    S = np.concatenate([np.zeros((len(s), 1)), s], 1)
    A = np.einsum('ni,nij,nj->n', S, g, S); B = 2 * np.einsum('nj,nj->n', g[:, 0], S); Cc = g[:, 0, 0]
    a = (-B + np.sqrt(B * B - 4 * A * Cc)) / (2 * A)
    return np.concatenate([np.ones((len(s), 1)), a[:, None] * s], 1)
lowI = make_integrator(int(0.8 / H), H); upI = make_integrator(int(0.95 / H), H); rayI = make_integrator(int(1.2 / H), H)
vs = np.arange(0.15, 0.851, 0.02); idx = np.rint((vs - 0.1) / H).astype(int); nv = len(vs)
d = 2e-4
def upper(thp, php, e):
    s = unit(thp, php); X0 = C + np.concatenate([np.zeros((len(s), 1)), s], 1)
    return np.asarray(upI(jnp.array(np.concatenate([X0, null_dir(X0, -s, e)], 1)), e))[..., :4]
def interp(path, lam):
    j = lam / H; j0 = np.clip(j.astype(int), 0, path.shape[1] - 2); w = (j - j0)[:, None]
    ar = np.arange(len(lam))
    return (1 - w) * path[ar, j0] + w * path[ar, j0 + 1]
out = {}
for e in (5e-5, -5e-5, 0.0):
    ths = np.array([TH, TH + d, TH]); phs = np.array([PH, PH, PH + d]); s = unit(ths, phs)
    X0 = C + np.concatenate([-0.9 * np.ones((3, 1)), 0.1 * s], 1)
    L = np.asarray(lowI(jnp.array(np.concatenate([X0, null_dir(X0, s, e)], 1)), e))
    P = L[0, idx, :4]; T1 = (L[1, idx, :4] - P) / d; T2 = (L[2, idx, :4] - P) / d
    g = np.asarray(ETA + e * jax.vmap(hf)(jnp.array(P)))
    k = -(P[:, 1:] - C[1:]) / np.linalg.norm(P[:, 1:] - C[1:], axis=1, keepdims=True)
    for _ in range(30):
        K = np.concatenate([np.ones((nv, 1)), k], 1)
        F = np.stack([np.einsum('ni,nij,nj->n', K, g, K), np.einsum('ni,nij,nj->n', K, g, T1), np.einsum('ni,nij,nj->n', K, g, T2)], 1)
        J = np.stack([2 * np.einsum('nij,nj->ni', g, K)[:, 1:], np.einsum('nij,nj->ni', g, T1)[:, 1:], np.einsum('nij,nj->ni', g, T2)[:, 1:]], 1)
        k = k - np.linalg.solve(J, F[..., None])[..., 0]
    K = np.concatenate([np.ones((nv, 1)), k], 1)
    R = np.asarray(rayI(jnp.array(np.concatenate([P, K], 1)), e))[..., :4]
    # Newton for (s, th', ph', lam'): ray(s) = upper(th', ph')(lam')
    q = np.stack([np.ones(nv), np.full(nv, np.pi - TH), np.full(nv, PH + np.pi), vs], 1)
    for it in range(12):
        U0 = upper(q[:, 1], q[:, 2], e); Ut = upper(q[:, 1] + d, q[:, 2], e); Up = upper(q[:, 1], q[:, 2] + d, e)
        Fv = interp(R, q[:, 0]) - interp(U0, q[:, 3])
        dR = (interp(R, q[:, 0] + 1e-3) - interp(R, q[:, 0] - 1e-3)) / 2e-3
        dU = (interp(U0, q[:, 3] + 1e-3) - interp(U0, q[:, 3] - 1e-3)) / 2e-3
        Jm = np.stack([dR, -(interp(Ut, q[:, 3]) - interp(U0, q[:, 3])) / d, -(interp(Up, q[:, 3]) - interp(U0, q[:, 3])) / d, -dU], 2)
        step = np.linalg.solve(Jm, Fv[..., None])[..., 0]; q = q - step
        if np.abs(step).max() < 1e-13: break
    out[e] = 1 - q[:, 3]
    print('e =', e, 'Newton residual', np.abs(Fv).max(), flush=True)
delta = (out[5e-5] - out[-5e-5]) / 1e-4
print("zeroth order check, max|v' + v - 1| =", np.abs(out[0.0] + vs - 1).max())
fit = np.polyfit(vs, delta, 2); resid = delta - np.polyval(fit, vs)
print(f"generator (theta, phi) = ({TH:.4f}, {PH:.4f}): max|delta| = {np.abs(delta).max():.4e};  "
      f"max|delta - best quadratic| = {np.abs(resid).max():.4e}")
np.save(f'raymap3fine_{TH:.3f}_{PH:.3f}.npy', np.c_[vs, out[0.0], delta])
for v, dd, rr in zip(vs[::3], delta[::3], resid[::3]): print(f"   v = {v:.3f}   delta = {dd: .5e}   non-Mobius part {rr: .3e}")
