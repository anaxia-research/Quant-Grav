import sys, time, numpy as np, jax, jax.numpy as jnp
from source2 import source
jax.config.update('jax_enable_x64', True)
D = float(sys.argv[1]) if len(sys.argv) > 1 else 0.02
EPSC = 0.1
ts = np.arange(-(1 - EPSC), (1 - EPSC) + 1e-12, D)
rhos = np.arange(D / 2, 1.0, D)
zs = np.arange(-1 + D / 2, 1.0, D)
T, P, Z = np.meshgrid(ts, rhos, zs, indexing='ij')
inside = np.sqrt(P**2 + Z**2) <= 1 - np.abs(T) + 2 * D
idx = np.argwhere(inside)
pts = np.stack([T[inside], P[inside], 0 * P[inside], Z[inside]], 1)
print(len(pts), 'points', flush=True)
S = jax.jit(jax.vmap(source))
out = np.zeros((len(pts), 4, 4))
t0 = time.time(); B = 4000
for k in range(0, len(pts), B):
    out[k:k + B] = np.asarray(S(jnp.array(pts[k:k + B])))
    if k % 40000 == 0:
        print(k, round(time.time() - t0), 's', flush=True)
grid = np.zeros(T.shape + (4, 4)); grid[inside] = out
np.savez_compressed(f'S_grid_{D}.npz', ts=ts, rhos=rhos, zs=zs, S=grid, inside=inside)
print('done', round(time.time() - t0), 's', flush=True)
