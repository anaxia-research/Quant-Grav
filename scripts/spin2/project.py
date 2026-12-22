"""Modular-frequency projection and angular separation of the spin-2 modes (milestone 1, items ii-iii).
Along the modular flow the static-frame Weyl scalar Psi0 of h = W dd psi is an exact finite sum
sum_{k=-3}^{3} e^{k tau} (a_k cos w tau + b_k sin w tau)   (checked in fitk.py),
so its real-frequency part is the k = 0 term; its e^{-i w tau} coefficient is (a_0 + i b_0)/2.  Each term solves the
static-frame field equations separately (tau-invariant equations, linearly independent exponentials).
The k = 0 part is expanded in spin-weighted harmonics sY_jm; checks: completeness (Parseval), j confined to l-2..l+2,
and one radial function per j: c_jm(rho) = R_j(rho) A_jm for both W seeds and all m."""
import sys, time, numpy as np, jax.numpy as jnp
from math import factorial
from modular import make_np
from spin2_modes import weyl_tensor
from spin2_highl import make_psi

def wigner_d(j, m, mp, th):
    s = 0
    for k in range(max(0, m - mp), min(j + m, j - mp) + 1):
        s = s + (-1)**(mp - m + k) * np.cos(th / 2)**(2 * j + m - mp - 2 * k) * np.sin(th / 2)**(mp - m + 2 * k) / (
            factorial(j + m - k) * factorial(k) * factorial(mp - m + k) * factorial(j - mp - k))
    return np.sqrt(float(factorial(j + m) * factorial(j - m) * factorial(j + mp) * factorial(j - mp))) * s

def sY(s, j, m, th, ph): return (-1)**m * np.sqrt((2 * j + 1) / (4 * np.pi)) * wigner_d(j, m, -s, th) * np.exp(1j * m * ph)

w = 1.5; l = int(sys.argv[1]) if len(sys.argv) > 1 else 5; S = 2
nth, nph = l + 8, 2 * (l + 8)
x, gw = np.polynomial.legendre.leggauss(nth); TH = np.arccos(x); PH = 2 * np.pi * np.arange(nph) / nph
th, ph = np.meshgrid(TH, PH, indexing='ij'); wts = np.outer(gw, np.full(nph, 2 * np.pi / nph))
taus = np.linspace(-1.5, 1.5, 19)
B = np.stack([np.exp(k * taus) * g(w * taus) for k in range(-3, 4) for g in (np.cos, np.sin)], 1)
jmax = l + 5
Ys = {(j, m): sY(S, j, m, th, ph) for j in range(S, jmax + 1) for m in range(-j, j + 1)}
print("spin-weighted harmonics orthonormality error:", max(abs(np.sum(wts * Ys[a] * np.conj(Ys[b])) - (a == b)) for a in Ys for b in Ys if a[1] == b[1] or a == b))
rhos = [0.8, 1.4, 2.0, 2.6]
res = {}
psi = make_psi(w, l)
for seed in [0, 1]:
    f = make_np(psi, weyl_tensor(seed))
    for rho in rhos:
        t0 = time.time()
        q = jnp.array([[t, rho, a, b] for t in taus for a, b in zip(th.ravel(), ph.ravel())])
        P0 = np.array(f(q)[0]).reshape(len(taus), -1)
        c, *_ = np.linalg.lstsq(B, P0, rcond=None)
        fitres = np.abs(B @ c - P0).max() / np.abs(P0).max()
        F = ((c[6] + 1j * c[7]) / 2).reshape(th.shape)          # k = 0, e^{-i w tau} part on the sphere
        coef = {jm: np.sum(wts * F * np.conj(Y)) for jm, Y in Ys.items()}
        norm2 = np.sum(wts * abs(F)**2); captured = sum(abs(v)**2 for v in coef.values())
        byj = {j: np.sqrt(sum(abs(coef[(j, m)])**2 for m in range(-j, j + 1))) for j in range(S, jmax + 1)}
        res[(seed, rho)] = coef
        print(f"W seed {seed} rho {rho}: fit residual {fitres:.1e}; Parseval defect {abs(1 - captured / norm2):.1e}; "
              f"|c_j| " + " ".join(f"{j}:{byj[j]:.2e}" for j in byj) + f"  ({time.time() - t0:.0f}s)", flush=True)
print("\nradial uniqueness: c_jm(rho)/c_jm(rho0) for both seeds and every m should coincide (one R_j per j)")
for j in range(max(S, l - 2), l + 3):
    ratios = []
    for seed in [0, 1]:
        for m in range(-j, j + 1):
            a0 = res[(seed, rhos[0])][(j, m)]
            if abs(a0) > 1e-6 * max(abs(v) for v in res[(seed, rhos[0])].values()):
                ratios.append([res[(seed, r)][(j, m)] / a0 for r in rhos[1:]])
    ratios = np.array(ratios); spread = np.abs(ratios - ratios[0]).max() / np.abs(ratios[0]).max()
    print(f"  j {j}: {len(ratios)} (seed, m) pairs; R_j(rho)/R_j(0.8) = " + ", ".join(f"{z.real:+.4e}{z.imag:+.4e}i" for z in ratios[0]) + f"; max spread {spread:.1e}")
