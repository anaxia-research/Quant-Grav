"""Uniform count and symplectic gap of the linearized clock (Section 8 of the paper, Theorem B).

Part 1 (exact integers). c(N, B) = #{n in N^N : sum_k (2 n_k + 1) <= B}. We check
sum_{N <= B} c(N, B) = F_{B+2} (compositions into odd parts), c(N, B) <= F_{B+2} - 1 for N >= 1,
max_N c(N, B) >= F_{B+2} / (B + 1), and compare log max_N c(N, B) with B log(phi).

Part 2 (symplectic gap). On functions X of tau = -log(1 - v) on (tau_eps, tau_0), vanishing at both
ends, the clock form is q(X) = int v X_tau^2 dtau and the radiative form is
sigma(X1, X2) = (1/2) int v^2 (X1_tau X2 - X1 X2_tau) dtau, v = 1 - exp(-tau).
In the span F_M of sin(j pi (tau - tau_eps) / T), j = 1..M (M = 30, 60, 90), the smallest symplectic eigenvalue
nu_1(F_M) decreases to the gap nu_* as M grows. We print T nu_1(F_M) together with the bounds
pi eps / v0^2 <= T nu_* <= 2 pi v0 / eps^2 of Lemma 8.3, T = log((1 - eps)/(1 - v0)).
Part 3 (Theorem 9.7). T nu_* tends to 2 pi as v0 -> 1, slowly: for eps = 0.1 we print T nu_1(F_M)
for T = 6, ..., 30 with M = 25 T (and M = 35 T for T <= 15 as a convergence check), computed with
T as input (v0 = 1 - (1 - eps) exp(-T)).
Usage: python3 -I arealaw.py [--fig OUTDIR]
"""
import sys
import math
import numpy as np

PHI = (1 + 5 ** 0.5) / 2


def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def counts(Bmax):
    """c[N][B] for 0 <= N, B <= Bmax by the recursion c(N+1, B) = sum_m c(N, B - 2m - 1)."""
    c = [[0] * (Bmax + 1) for _ in range(Bmax + 2)]
    for B in range(Bmax + 1):
        c[0][B] = 1
    for N in range(Bmax + 1):
        for B in range(Bmax + 1):
            c[N + 1][B] = sum(c[N][B - 2 * m - 1] for m in range((B + 1) // 2))
    return c


def gap(eps, v0, M, nq=1500):
    t0, t1 = -math.log(1 - eps), -math.log(1 - v0)
    T = t1 - t0
    x, w = np.polynomial.legendre.leggauss(nq)
    tau = t0 + (x + 1) * T / 2
    w = w * T / 2
    v = 1 - np.exp(-tau)
    j = np.arange(1, M + 1)[:, None]
    arg = j * math.pi * (tau[None, :] - t0) / T
    f = np.sin(arg)
    df = (j * math.pi / T) * np.cos(arg)
    Q = (df * (v * w)) @ df.T
    A = (df * (v ** 2 * w)) @ f.T
    S = 0.5 * (A - A.T)
    L = np.linalg.cholesky(Q)
    Li = np.linalg.inv(L)
    K = Li @ S @ Li.T
    mu = np.abs(np.linalg.eigvals(K).imag)
    return T, 1.0 / mu.max()


def gap_T(eps, T, M, nq):
    """Smallest symplectic eigenvalue in F_M, with T = log((1 - eps)/(1 - v0)) as input."""
    t0 = -math.log(1 - eps)
    x, w = np.polynomial.legendre.leggauss(nq)
    tau = t0 + (x + 1) * T / 2
    w = w * T / 2
    v = -np.expm1(-tau)
    j = np.arange(1, M + 1)[:, None]
    arg = j * math.pi * (tau[None, :] - t0) / T
    f = np.sin(arg)
    df = (j * math.pi / T) * np.cos(arg)
    Q = (df * (v * w)) @ df.T
    A = (df * (v ** 2 * w)) @ f.T
    S = 0.5 * (A - A.T)
    L = np.linalg.cholesky(Q)
    Li = np.linalg.inv(L)
    K = Li @ S @ Li.T
    mu = np.abs(np.linalg.eigvals(K).imag)
    return 1.0 / mu.max()


def main():
    out = sys.argv[sys.argv.index('--fig') + 1] if '--fig' in sys.argv else None
    Bmax = 40
    c = counts(Bmax)
    print('Part 1: odd compositions')
    print(' B   sum_N c(N,B)   F_{B+2}   max_N c   argmax N   (B+1) max/F   log(max)/B')
    ok = True
    maxc = []
    for B in range(Bmax + 1):
        tot = sum(c[N][B] for N in range(B + 1))
        mx = max(c[N][B] for N in range(1, B + 1)) if B >= 1 else 0
        am = max(range(1, B + 1), key=lambda N: c[N][B]) if B >= 1 else 0
        ok &= tot == fib(B + 2)
        ok &= all(c[N][B] <= fib(B + 2) - 1 for N in range(1, Bmax + 1))
        ok &= all(c[N][B] == 0 for N in range(B + 1, Bmax + 1))
        if B >= 1:
            ok &= (B + 1) * max(c[N][B] for N in range(B + 1)) >= fib(B + 2)
        maxc.append(mx)
        if B % 5 == 0 or B <= 4:
            r = (B + 1) * max(c[N][B] for N in range(B + 1)) / fib(B + 2)
            lr = math.log(mx) / B if B >= 1 and mx > 0 else float('nan')
            print(f'{B:2d} {tot:14d} {fib(B + 2):9d} {mx:9d} {am:9d} {r:13.4f} {lr:12.5f}')
    print(f'all identities and bounds hold for B <= {Bmax}: {ok}')
    print(f'log(phi) = {math.log(PHI):.5f}')

    print('\nPart 2: symplectic gap nu_* of the clock form, T nu_1(F_M)')
    print(' eps     v0          T        M=30       M=60       M=90    lower   upper')
    rows = []
    for eps in (0.05, 0.1, 0.2):
        for k in range(1, 13):
            v0 = 1 - (1 - eps) * math.exp(-0.5 * k)
            if v0 <= eps + 1e-9:
                continue
            vals = []
            for M in (30, 60, 90):
                T, nu = gap(eps, v0, M)
                vals.append(T * nu)
            lo = math.pi * eps / v0 ** 2
            hi = 2 * math.pi * v0 / eps ** 2
            rows.append((eps, v0, T, vals[-1], lo, hi))
            print(f'{eps:4.2f} {v0:.8f} {T:7.3f} {vals[0]:10.5f} {vals[1]:10.5f} {vals[2]:10.5f}'
                  f' {lo:7.4f} {hi:7.1f}')
            assert vals[2] <= vals[1] + 1e-9 <= vals[0] + 2e-9
            assert lo <= vals[2] <= hi
    print(f'2 pi = {2 * math.pi:.5f}')

    print('\nPart 3: approach of T nu_* to 2 pi (Theorem 9.7), eps = 0.1')
    print('    T     M=25T        M=35T')
    for T in (6, 8, 10, 12, 15, 20, 30):
        M1 = 25 * T
        a1 = T * gap_T(0.1, T, M1, 12 * M1)
        if T <= 15:
            M2 = 35 * T
            a2 = T * gap_T(0.1, T, M2, 12 * M2)
            print(f'{T:5d} {a1:10.5f} {a2:12.5f}')
            assert abs(a1 - a2) < 1e-3
        else:
            print(f'{T:5d} {a1:10.5f}')
    print(f'2 pi = {2 * math.pi:.5f}')

    if out:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.edgecolor': 'k', 'axes.labelcolor': 'k',
                             'xtick.color': 'k', 'ytick.color': 'k'})
        blue, orange, aqua = 'k', '0.35', '0.55'
        fig, ax = plt.subplots(1, 2, figsize=(5.4, 2.0))
        Bs = np.arange(1, Bmax + 1)
        ax[0].semilogy(Bs, [fib(B + 2) - 1 for B in Bs], color=blue, lw=1.2,
                       label=r'upper bound $F_{B+2}-1$')
        ax[0].semilogy(Bs, maxc[1:], 'o', color=orange, ms=4, label=r'$\max_N c(N,B)$')
        ax[0].semilogy(Bs, [fib(B + 2) / (B + 1) for B in Bs], '--', color=aqua, lw=1.2,
                       label=r'lower bound $F_{B+2}/(B+1)$')
        ax[0].set_xlabel(r'$B=\Lambda/(\hbar\nu_*)$')
        ax[0].set_ylabel('number of states')
        ax[0].legend(frameon=False, fontsize=6, loc='upper left')
        ax[0].grid(alpha=0.25, lw=0.5)
        styles = {0.05: (blue, 'o', '-'), 0.1: (orange, 's', '--'), 0.2: (aqua, '^', ':')}
        for eps in (0.05, 0.1, 0.2):
            r = [x for x in rows if x[0] == eps]
            col, mk, ls = styles[eps]
            ax[1].plot([x[2] for x in r], [x[3] for x in r], ls, marker=mk, color=col, lw=1.0, ms=3,
                       label=rf'$\epsilon={eps}$')
        ax[1].axhline(2 * math.pi, color='k', lw=0.8, ls='-.')
        ax[1].text(0.45, 2 * math.pi - 1.6, r'$2\pi$', color='k', fontsize=7)
        ax[1].set_xlabel(r'$T=\log\frac{1-\epsilon}{1-v_0}$')
        ax[1].set_ylabel(r'$T\,\nu_1(F_{90})$')
        ax[1].set_ylim(0, 23)
        ax[1].legend(frameon=False, fontsize=6.5, loc='upper right')
        ax[1].grid(alpha=0.25, lw=0.5)
        fig.tight_layout()
        fig.savefig(f'{out}/fig_arealaw.pdf')
        print(f'figure written to {out}/fig_arealaw.pdf', file=sys.stderr)


if __name__ == '__main__':
    main()
