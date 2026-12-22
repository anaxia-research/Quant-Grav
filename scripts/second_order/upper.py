import sys, numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
from green import Source, h2_at
from teuk import h_cart
EPSC = 0.1
def frame(th):
    n = np.array([np.sin(th), 0, np.cos(th)]); et = np.array([np.cos(th), 0, -np.sin(th)]); ep = np.array([0, 1.0, 0])
    return n, et, ep
def proj(H, th):
    n, et, ep = frame(th); h = H[1:, 1:]
    return 0.5 * (et @ h @ et - ep @ h @ ep), et @ h @ ep, n @ h @ n, H[0, 0]
srcs = {D: Source(f'S_grid_{D}.npz') for D in sys.argv[1:]}
print('upper cone t + r = 1; columns: t, theta, [h2_+ for each grid], h2_x, h2_nn, h2_tt (finest grid), h1_+')
for th in (np.pi / 6, np.pi / 3, np.pi / 2):
    for t in (0.2, 0.35, 0.5, 0.65, 0.8, 0.9):
        r = 1 - t; X = np.array([t, r * np.sin(th), 0.0, r * np.cos(th)])
        vals = []
        for D, src in srcs.items():
            H = h2_at(src, X); vals.append(proj(H, th))
        h1 = np.asarray(h_cart(jnp.array(X), 'reg'))
        p1 = proj(h1, th)[0]
        print(f"{t:4.2f} {th:5.3f} " + " ".join(f"{v[0]: .5e}" for v in vals) +
              f"  {vals[-1][1]: .1e} {vals[-1][2]: .3e} {vals[-1][3]: .3e}   h1_+ {p1: .4e}", flush=True)
