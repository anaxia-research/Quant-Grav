"""Milestone 1, items (ii)-(iii): the spin-2 modes in the static (modular) frame.
Linearized Weyl tensor C of h = W dd psi, taken in the flat orthonormal frame aligned with (tau, rho, theta, phi)
and multiplied by Omega^2 = conformal weight of the Weyl tensor: this is the Weyl tensor of the perturbation in the
static frame R x H^3, where the modular flow is tau-translation.  NP scalars Psi0 = C(l,m,l,m), Psi4 = C(n,mb,n,mb)
with l,n = (e_tau +- e_rho)/sqrt2, m = (e_theta + i e_phi)/sqrt2."""
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
from spin2_modes import weyl_tensor, ETA
from spin2_highl import make_psi

def flat_point(tau, rho, th, ph):
    D = jnp.cosh(tau) + jnp.cosh(rho); t = jnp.sinh(tau) / D; r = jnp.sinh(rho) / D
    return jnp.array([t, r * jnp.sin(th) * jnp.cos(ph), r * jnp.sin(th) * jnp.sin(ph), r * jnp.cos(th)]), 1 / D

def make_np(psi, W):
    hf = lambda X: jnp.einsum('manb,ab->mn', W, ETA @ jax.hessian(psi)(X) @ ETA)
    d2h = jax.jacfwd(jax.jacfwd(hf))
    def np_scalars(q):
        tau, rho, th, ph = q
        X, Om = flat_point(tau, rho, th, ph)
        H = d2h(X)                                    # H[m,n,a,b] = d_a d_b h_mn (lower indices, Cartesian)
        R = 0.5 * (jnp.einsum('mlnk->mnkl', H) + jnp.einsum('nkml->mnkl', H)
                   - jnp.einsum('nlmk->mnkl', H) - jnp.einsum('mknl->mnkl', H))   # R_{mn kl}
        J = jax.jacfwd(lambda p: flat_point(p[0], p[1], th, ph)[0])(jnp.array([tau, rho]))
        et, er = J[:, 0] / Om, J[:, 1] / Om          # unit vectors (flat) along d_tau, d_rho
        eth = jnp.array([0., jnp.cos(th) * jnp.cos(ph), jnp.cos(th) * jnp.sin(ph), -jnp.sin(th)])
        eph = jnp.array([0., -jnp.sin(ph), jnp.cos(ph), 0.])
        l = (et + er) / jnp.sqrt(2.); n = (et - er) / jnp.sqrt(2.); m = (eth + 1j * eph) / jnp.sqrt(2.)
        C = lambda a, b, c, d: jnp.einsum('mnkl,m,n,k,l->', R, a, b, c, d)
        return Om**2 * C(l, m, l, m), Om**2 * C(n, jnp.conj(m), n, jnp.conj(m)), Om**2 * C(l, n, l, n)
    return jax.jit(jax.vmap(np_scalars))
