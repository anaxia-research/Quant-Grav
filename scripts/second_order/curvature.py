"""Is the persistent second-order tail physical?  Where h1 has died out, gauge transformations change the second-order
curvature only by terms proportional to first-order quantities, so R^(1)[h2] there is gauge invariant.
Linearized Riemann R_{mnrs} = 1/2(d_n d_r h_ms + d_m d_s h_nr - d_m d_r h_ns - d_n d_s h_mr), Hessian of h2 by central
differences of the retarded integral (step 0.04, 33 evaluations)."""
import sys, itertools, numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
from green import Source, h2_at
from teuk import h_cart
src = Source('S_grid_0.01.npz')
d = 0.04

def hessian(fun, X):
    X = np.asarray(X, float); H = np.zeros((4, 4) + fun(X).shape); f0 = fun(X)
    E = np.eye(4) * d
    fp = [fun(X + E[a]) for a in range(4)]; fm = [fun(X - E[a]) for a in range(4)]
    for a in range(4):
        H[a, a] = (fp[a] - 2 * f0 + fm[a]) / d**2
    for a, b in itertools.combinations(range(4), 2):
        v = (fun(X + E[a] + E[b]) - fun(X + E[a] - E[b]) - fun(X - E[a] + E[b]) + fun(X - E[a] - E[b])) / (4 * d**2)
        H[a, b] = H[b, a] = v
    return H, f0

def riemann(H):            # H[a,b,m,n] = d_a d_b h_mn
    R = 0.5 * (np.einsum('nrms->mnrs', H) + np.einsum('msnr->mnrs', H) - np.einsum('mrns->mnrs', H) - np.einsum('nsmr->mnrs', H))
    return np.sqrt(np.sum(R**2))

f1 = lambda X: np.asarray(h_cart(jnp.array(X), 'reg'))
f2 = lambda X: h2_at(src, X)
for label, X in (("during the pulse", [0.45, 0.40, 0.0, 0.0]), ("after the pulse", [0.80, 0.12, 0.0, 0.0]),
                 ("after the pulse", [0.84, 0.0, 0.0, 0.08])):
    H2, h2 = hessian(f2, X); H1, h1 = hessian(f1, X)
    print(f"{label:17s} X = {X}:  |Riem[h2]| = {riemann(H2):9.3e}   |h2| = {np.abs(h2).max():8.3e}   "
          f"|Riem[h1]| = {riemann(H1):9.3e}   |h1| = {np.abs(h1).max():8.3e}", flush=True)
