import numpy as np, jax.numpy as jnp
from modular import make_np
from spin2_modes import weyl_tensor
from spin2_highl import make_psi
w = 1.5; W = weyl_tensor(); f = make_np(make_psi(w, 2), W)
taus = np.linspace(-2.5, 2.5, 81); test = np.linspace(-2.4, 2.4, 17) + 0.031
for rho in [1.0, 2.0]:
    P0 = np.array(f(jnp.array([[t, rho, 0.9, 0.4] for t in taus]))[0]); T0 = np.array(f(jnp.array([[t, rho, 0.9, 0.4] for t in test]))[0])
    for K in [2, 3, 4, 5, 6]:
        B = lambda ts: np.stack([np.exp(k * ts) * g(w * ts) for k in range(-K, K + 1) for g in (np.cos, np.sin)], 1)
        c, *_ = np.linalg.lstsq(B(taus), P0, rcond=None)
        err = np.abs(B(test) @ c - T0).max() / np.abs(T0).max()
        print(f"rho {rho} K {K}  held-out rel err {err:.1e}  |coef| by k:", " ".join(f"{np.abs(c[2*i:2*i+2]).max():.1e}" for i in range(2 * K + 1)))
