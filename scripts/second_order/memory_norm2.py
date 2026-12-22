"""Item 2 with the corrected profile: X2 = 2 int sigma2, sigma2 = -r^{-2} int r^2 alpha2_true along the generator up to
the cap; chiral one-particle norm^2 = (1/2pi) int int (f(s)-f(s'))^2/(s-s')^2 in s = log v', v' = r.
(a) profile up to the cap only, vanishing beyond the corner;  (b) continued at its cap value towards the tip over L."""
import numpy as np
o = np.load('memory_corr_rows.npy'); t = o[:, 0]; r = 1 - t
def cum(y, x): return np.concatenate([[0], np.cumsum((y[1:] + y[:-1]) / 2 * np.diff(x))])
def douglas(sv, fv):
    S1, S2 = np.meshgrid(sv, sv, indexing='ij'); F1, F2 = np.meshgrid(fv, fv, indexing='ij'); w = np.gradient(sv)
    return np.sum((F1 - F2)**2 / np.where(S1 == S2, np.inf, (S1 - S2)**2) * w[:, None] * w[None, :]) / (2 * np.pi)
for name, al in (("first order", o[:, 1]), ("second order", o[:, 4])):
    sig = -cum(r**2 * al, t) / r**2; X = 2 * cum(sig, t)
    s = np.log(r); order = np.argsort(s); s_, f_ = s[order], X[order]
    fine = np.linspace(s_[0], s_[-1], 500); ff = np.interp(fine, s_, f_)
    print(f"{name}: X at the cap end {X[-1]: .4e}, peak {np.abs(X).max():.4e}")
    for L in (0, 2, 8, 32, 128):
        ext = np.linspace(s_[0] - L, s_[0], 400)[:-1] if L else np.array([])
        tail = np.linspace(s_[-1], s_[-1] + 32, 400)[1:]
        sv = np.r_[ext, fine, tail]; fv = np.r_[np.full(len(ext), f_[0]), ff, np.zeros(len(tail))]
        print(f"   continued at the cap value over L = {L:3d}:  norm^2 = {douglas(sv, fv):.4e}")
    print(f"   predicted growth per factor 4 in L: f_end^2 log 4 / pi = {f_[0]**2*np.log(4)/np.pi:.4e}")
