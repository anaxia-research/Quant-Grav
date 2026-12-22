"""Second-order field generated inside the diamond:
h2_D(x) = -(1/4 pi) int_{D cap J^-(x)} S(t - |x - y|, y) / |x - y| d^3y,   the solution of box h2 = S with zero data on the
lower boundary (box = -d_t^2 + Laplacian).  S is tabulated on (t, rho, z) at phi = 0 and rotated to other azimuths.
"""
import numpy as np
from scipy.interpolate import RegularGridInterpolator
EPSC = 0.1

class Source:
    def __init__(self, fname):
        d = np.load(fname)
        self.ts, self.rhos, self.zs = d['ts'], d['rhos'], d['zs']
        S = d['S']
        self.comps = [(i, j) for i in range(4) for j in range(i, 4)]
        self.ip = [RegularGridInterpolator((self.ts, self.rhos, self.zs), S[..., i, j], bounds_error=False, fill_value=None)
                   for i, j in self.comps]

    def __call__(self, t, x, y, z):
        rho = np.hypot(x, y); ph = np.arctan2(y, x)
        q = np.stack([t, np.clip(rho, self.rhos[0], self.rhos[-1]), z], -1)
        M = np.zeros(t.shape + (4, 4))
        for (i, j), f in zip(self.comps, self.ip):
            v = f(q); M[..., i, j] = v; M[..., j, i] = v
        c, s = np.cos(ph), np.sin(ph)
        R = np.zeros(t.shape + (4, 4)); R[..., 0, 0] = 1; R[..., 3, 3] = 1
        R[..., 1, 1] = c; R[..., 1, 2] = -s; R[..., 2, 1] = s; R[..., 2, 2] = c
        M = np.einsum('...ia,...ab,...jb->...ij', R, M, R)
        inD = (np.abs(t) <= 1 - EPSC) & (np.sqrt(rho**2 + z**2) <= 1 - np.abs(t))
        return M * inD[..., None, None]

def h2_at(src, X, ns=240, nth=48, nph=96):
    t0, x0, y0, z0 = X
    smax = t0 + (1 - EPSC)            # the past cone leaves D before t = -(1 - eps)
    sg, sw = np.polynomial.legendre.leggauss(ns); s = 0.5 * smax * (sg + 1); ws = 0.5 * smax * sw
    cg, cw = np.polynomial.legendre.leggauss(nth)
    ph = (np.arange(nph) + 0.5) * 2 * np.pi / nph; wph = 2 * np.pi / nph
    S_, C_, P_ = np.meshgrid(s, cg, ph, indexing='ij')
    W = (ws[:, None, None] * cw[None, :, None] * wph) * np.ones_like(S_)
    sn = np.sqrt(1 - C_**2)
    yx = x0 + S_ * sn * np.cos(P_); yy = y0 + S_ * sn * np.sin(P_); yz = z0 + S_ * C_
    Sv = src(t0 - S_, yx, yy, yz)
    return -np.einsum('abc,abcij->ij', W * S_, Sv) / (4 * np.pi)
