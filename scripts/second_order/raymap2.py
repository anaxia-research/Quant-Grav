"""Batched version of raymap.py (same quantities; see that docstring)."""
import sys, numpy as np, jax, jax.numpy as jnp
from scipy.interpolate import griddata
from scipy.optimize import brentq
jax.config.update('jax_enable_x64', True)
from teuk import h_cart
from source2 import christoffel_clean
hf = lambda Y: h_cart(Y, 'reg')
ETA = jnp.diag(jnp.array([-1., 1, 1, 1]))

def make_integrator(nsteps, h):
    def rhs(y, e):
        X, K = y[:4], y[4:]
        G = christoffel_clean(X, e, hf)
        return jnp.concatenate([K, -jnp.einsum('mab,a,b->m', G, K, K)])
    def rk4(y, e):
        k1 = rhs(y, e); k2 = rhs(y + h / 2 * k1, e); k3 = rhs(y + h / 2 * k2, e); k4 = rhs(y + h * k3, e)
        return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    def run(y0, e):
        def body(y, _):
            y2 = rk4(y, e); return y2, y2
        _, ys = jax.lax.scan(body, y0, None, length=nsteps)
        return jnp.concatenate([y0[None], ys])
    return jax.jit(jax.vmap(run, in_axes=(0, None)))

if __name__ == '__main__':
    raise SystemExit('use raymap3.py')
