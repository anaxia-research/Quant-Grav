"""Is the rho^-7 growth at the centre physical or from the radial start value?
Compares the full curvature and its k=0 part near the centre for (a) the old table (WKB start chi'/chi = sqrt(V-w^2)),
(b) the corrected table (regular start chi'/chi from the series), (c) the closed form of spin2_modes.chi (l=2)."""
import sys, importlib, numpy as np, jax, jax.numpy as jnp
import spin2_highl, spin2_highl_old, spin2_modes
from spin2_modes import weyl_tensor, ETA
import reconstruct as R
W = weyl_tensor(0); w = 1.5; l = 2
psis = {'old table': spin2_highl_old.make_psi(w, l), 'new table': spin2_highl.make_psi(w, l),
        'closed form': lambda X: spin2_modes.psi(X, w, l)}
for name, psi in psis.items():
    jax.clear_caches()
    hf = lambda X: jnp.einsum('manb,ab->mn', W, ETA @ jax.hessian(psi)(X) @ ETA)
    R.d2h = jax.jacfwd(jax.jacfwd(hf)); f = jax.jit(R.R0_at.__wrapped__)
    print(name)
    for a in [1.0, 0.3, 0.1, 0.06, 0.04, 0.03]:
        X = jnp.array(R.flat_point(0.2, 1.2, 1.0, 0.5)[0]) * a
        R0, Rr, res = [np.array(v) for v in f(X)]
        print(f"  rho {float(R.static_coords(X)[1]):.4f} |full| {np.abs(R0+Rr).max():.4e} |k=0| {np.abs(R0).max():.4e} |k!=0| {np.abs(Rr).max():.4e} fit {res:.0e}", flush=True)
