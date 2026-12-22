"""Test: for f compactly supported in the open diamond, the solution of box h = box f with zero data is f."""
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
from teuk import ETA
EPSC = 0.1
def f(X):
    t, x, y, z = X
    b = jnp.exp(-((t - 0.1)**2 + x**2 + (y - 0.1)**2 + (z + 0.1)**2) / 0.05)
    return jnp.array([[1., 0.2, 0, 0.1], [0.2, -0.5, 0.3, 0], [0, 0.3, 0.7, 0.4], [0.1, 0, 0.4, 0.2]]) * b * (1 + x)
def boxf(X):
    d2 = jax.jacfwd(jax.jacfwd(f))(X); return jnp.einsum('ab,mnab->mn', ETA, d2)
D = 0.02
ts = np.arange(-(1 - EPSC), (1 - EPSC) + 1e-12, D); rhos = np.arange(D / 2, 1.0, D); zs = np.arange(-1 + D / 2, 1.0, D)
T, P, Z = np.meshgrid(ts, rhos, zs, indexing='ij')
pts = np.stack([T.ravel(), P.ravel(), 0 * P.ravel(), Z.ravel()], 1)
# the test field is not axisymmetric, so tabulate on y = 0 and rely on the rotation only for checking the axisymmetric
# machinery with an axisymmetric test instead:
def fa(X):
    t, x, y, z = X
    rho2 = x**2 + y**2
    b = jnp.exp(-((t - 0.1)**2 + rho2 + (z + 0.1)**2) / 0.05)
    M = jnp.zeros((4, 4)).at[0, 0].set(1.0).at[0, 3].set(0.3).at[3, 0].set(0.3).at[3, 3].set(0.5)
    M = M.at[1:3, 1:3].set(jnp.array([[x * x, x * y], [x * y, y * y]]) * 4.0 + 0.2 * jnp.eye(2))
    return M * b
def boxfa(X):
    d2 = jax.jacfwd(jax.jacfwd(fa))(X); return jnp.einsum('ab,mnab->mn', ETA, d2)
out = np.asarray(jax.jit(jax.vmap(boxfa))(jnp.array(pts))).reshape(T.shape + (4, 4))
np.savez_compressed('test_grid.npz', ts=ts, rhos=rhos, zs=zs, S=out)
from green import Source, h2_at
src = Source('test_grid.npz')
for X in ([0.3, 0.1, 0.05, 0.0], [0.5, 0.2, -0.1, 0.1], [0.6, 0.3, 0.0, 0.1]):
    num = h2_at(src, X); ex = np.asarray(fa(jnp.array(X)))
    print(X, 'max |numeric - exact| =', np.abs(num - ex).max(), ' max |exact| =', np.abs(ex).max())
