"""Sum of the pair-creating weights, HS^2 = sum_L (2L+1) I_L, as a function of the cutoff rho_c, for both couplings;
I_L interpolated in log L between the computed values (geometric interpolation), summed over every integer L <= 1024."""
import numpy as np, re
txt = open('reg_sum.txt').read().split('== RC=')[1:]
print(" rho_c    HS^2 (phi^3)      HS^2 (phi (d phi)^2)    ratio to e^{2 rho_c}")
res = []
for block in txt:
    rc = float(block.split()[0])
    rows = np.array([[float(x) for x in l.split()] for l in block.splitlines()[1:] if re.match(r'\s*\d', l)])
    L, a, b = rows[:, 0], rows[:, 1], rows[:, 2]
    Ls = np.arange(1, 1025)
    ia = np.exp(np.interp(np.log(Ls), np.log(L), np.log(a))); ib = np.exp(np.interp(np.log(Ls), np.log(L), np.log(b)))
    A = np.sum((2 * Ls + 1) * ia); B = np.sum((2 * Ls + 1) * ib)
    res.append((rc, A, B)); print(f"{rc:5.1f}   {A:.4e}        {B:.4e}             {B/np.exp(2*rc):.4f}")
rc, A, B = np.array(res).T
print("fit of log HS^2 (derivative coupling) against rho_c: slope =", round(np.polyfit(rc, np.log(B), 1)[0], 3))
