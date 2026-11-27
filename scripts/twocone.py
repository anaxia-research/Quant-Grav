"""Checks for Section 9.9 (evolution between the cones of the flat diamond, p=(-1,0), q=(1,0)).

Part 1. Massless scalar, l-th multipole: psi = r Phi = psi_in[f] + (-1)^(l+1) psi_out[f]; regularity at r=0
        and the radial equation (l=0..4); for polynomial potentials f=(x+1)^(l+1) x^(j+l), combined so that
        Y_p(1)=0: sigma_q = -sigma_p and mu_q = mu_p EXACTLY in rational arithmetic (l=0..8), where
        mu(Y) = D(Y) (Douglas integral of the zero extension) and sigma(Y1,Y2) = int Y1' Y2 on (0,1).
Part 2. Compactly supported data on the cone of p (they produce tails near S on the cone of q, l>=1):
        mu_q/mu_p on grids of M points (error O(1/M)).
Part 3. s-wave: mu_M(Phi) (Fourier, vacuum covariance) versus (1/pi) * 4 pi * D(Y_p) (Theorem 9.31(3)).
Part 4. Linearized gravity, Teukolsky l=2 m=0 even parity waves: linearized Ricci = 0; cone data x from
        (r^2 x')' = -r^2 (C_{l th l th} - C_{l ph l ph}), vertex regular; S-glued x_q = x_q^reg - x_q^reg(1).
        Exact rational comparison of sigma and mu (Remark 9.32).
Run: python3 twocone.py  (about one minute, single thread)
"""
import sys
from fractions import Fraction as Fr
from math import factorial
import numpy as np
import sympy as sp
import mpmath as mp
from scipy.integrate import quad, solve_ivp

x, r, t, th, ph, u = sp.symbols('x r t theta phi u', real=True)

def C(l, k):
    return sp.factorial(l + k) / (sp.factorial(k) * sp.factorial(l - k))

def psi(l, f, tt, rr, c):
    s = 0
    for k in range(l + 1):
        dk = sp.diff(f, x, l - k)
        s += (-1)**k * C(l, k) * (2 * rr)**(-k) * dk.subs(x, tt + rr) + c * C(l, k) * (2 * rr)**(-k) * dk.subs(x, tt - rr)
    return s

def tofr(expr):
    P = sp.Poly(sp.expand(sp.cancel(expr)), r)
    return [Fr(int(sp.fraction(c)[0]), int(sp.fraction(c)[1])) for c in P.all_coeffs()[::-1]]

def ev(c, v):
    return sum(ci * v**i for i, ci in enumerate(c))

def dv(c, v):
    return sum(i * ci * v**(i - 1) for i, ci in enumerate(c) if i > 0)

def Dform(c1, c2):
    """Douglas form of the zero extensions of two polynomials vanishing at 0 and 1 (exact)."""
    def quot(c):
        d = {}
        for n, cn in enumerate(c):
            for j in range(n):
                d[(j, n - 1 - j)] = d.get((j, n - 1 - j), 0) + cn
        return d
    d1, d2 = quot(c1), quot(c2)
    s = Fr(0)
    for (i1, j1), a in d1.items():
        for (i2, j2), b in d2.items():
            s += a * b * Fr(1, (i1 + i2 + 1) * (j1 + j2 + 1))
    prod = [Fr(0)] * (len(c1) + len(c2))
    for i, a in enumerate(c1):
        for j, b in enumerate(c2):
            prod[i + j] += a * b
    q = sp.Poly([sp.Rational(c.numerator, c.denominator) for c in prod[::-1]], r)
    qq, rem = sp.div(q, sp.Poly(r * (1 - r), r))
    assert rem.is_zero
    qc = [Fr(int(sp.fraction(c)[0]), int(sp.fraction(c)[1])) for c in qq.all_coeffs()[::-1]]
    return s + 2 * sum(cq * Fr(1, i + 1) for i, cq in enumerate(qc))

def sigma(c1, c2):
    d1 = [i * c for i, c in enumerate(c1)][1:]
    return sum(a * b * Fr(1, i + j + 1) for i, a in enumerate(d1) for j, b in enumerate(c2))

def lin(Ys, w):
    L = max(len(Y) for Y in Ys)
    out = [Fr(0)] * L
    for Y, a in zip(Ys, w):
        for i, c in enumerate(Y):
            out[i] += a * c
    return out

def nullspace_fr(rows):
    M = sp.Matrix([[sp.Rational(v.numerator, v.denominator) for v in row] for row in rows])
    return [[Fr(int(sp.fraction(c)[0]), int(sp.fraction(c)[1])) for c in vec] for vec in M.nullspace()]

def part1():
    print('Part 1. Scalar multipoles: regularity, radial equation, exact identities')
    for l in range(5):
        c = (-1)**(l + 1)
        p = sp.simplify(psi(l, sp.exp(x), t, r, c))
        reg = sp.simplify(sp.series(p, r, 0, l + 1).removeO()) == 0
        eq = sp.simplify(sp.diff(p, t, 2) - sp.diff(p, r, 2) + l * (l + 1) * p / r**2)
        print('  l=%d  c=%+d  psi=O(r^(l+1)): %s  radial equation residual: %s' % (l, c, reg, eq))
    for l in range(9):
        c = (-1)**(l + 1)
        Yp = [tofr(psi(l, (x + 1)**(l + 1) * x**(j + l), r - 1, r, c)) for j in range(7)]
        Yq = [tofr(psi(l, (x + 1)**(l + 1) * x**(j + l), 1 - r, r, c)) for j in range(7)]
        W = nullspace_fr([[ev(Y, 1) for Y in Yp]])
        Bp = [lin(Yp, w) for w in W]; Bq = [lin(Yq, w) for w in W]
        n = len(W)
        okmu = all(Dform(Bp[i], Bp[j]) == Dform(Bq[i], Bq[j]) for i in range(n) for j in range(n))
        oks = all(sigma(Bp[i], Bp[j]) == -sigma(Bq[i], Bq[j]) for i in range(n) for j in range(n))
        print('  l=%d  dim %d  sigma_q = -sigma_p exactly: %s   mu_q = mu_p exactly: %s' % (l, n, oks, okmu))
        sys.stdout.flush()

def part2():
    print('Part 2. Compactly supported data on the cone of p (bump in (0.3,0.7)); mu_q/mu_p versus grid size M')
    def bump(rr):
        if rr <= 0.3 or rr >= 0.7:
            return 0.0
        s = (rr - 0.3) / 0.4
        return np.exp(-1 / (s * (1 - s))) * np.sin(5 * s)
    def run(l, M):
        Cl = [factorial(l + k) // (factorial(k) * factorial(l - k)) for k in range(l + 1)]
        def rhs(rr, w):  # F(r) = f(2r-1); sum_k (-1)^k C (2r)^-k 2^-(l-k) F^(l-k) = Y_p
            s = bump(rr) - sum((-1)**k * Cl[k] * (2 * rr)**(-k) * 2.0**(-(l - k)) * w[l - k] for k in range(1, l + 1))
            return list(w[1:]) + [2.0**l * s]
        sol = solve_ivp(rhs, (0.3, 1.0), [0.0] * l, method='DOP853', rtol=1e-13, atol=1e-16, dense_output=True) if l > 0 else None
        def fder(rr):  # f^(j)(2rr-1), j=0..l
            if l == 0:
                return [bump(rr)]
            w = list(sol.sol(rr)) if rr > 0.3 else [0.0] * l
            s = bump(rr) - sum((-1)**k * Cl[k] * (2 * rr)**(-k) * 2.0**(-(l - k)) * w[l - k] for k in range(1, l + 1))
            Fd = w + [2.0**l * s]
            return [Fd[j] / 2.0**j for j in range(l + 1)]
        c = (-1)**(l + 1)
        j1 = fder(1.0)
        rs = np.linspace(0, 1, M + 1)[1:-1]
        Yq = np.array([sum((-1)**k * Cl[k] * (2 * q)**(-k) * j1[l - k] + c * Cl[k] * (2 * q)**(-k) * fder(1 - q)[l - k] for k in range(l + 1)) for q in rs])
        Yp = np.array([bump(v) for v in rs])
        return rs, Yp, Yq
    def D(rs, Y):
        h = rs[1] - rs[0]
        X, Z = np.meshgrid(rs, rs, indexing='ij')
        with np.errstate(divide='ignore', invalid='ignore'):
            Q = (Y[:, None] - Y[None, :])**2 / (X - Z)**2
        Q[np.arange(len(rs)), np.arange(len(rs))] = np.gradient(Y, h)**2
        return Q.sum() * h * h + 2 * np.sum(Y**2 * (1 / rs + 1 / (1 - rs))) * h
    for l in (1, 2, 3):
        out = []
        for M in (200, 400, 800, 1600):
            rs, Yp, Yq = run(l, M)
            out.append('M=%d: %.7f' % (M, D(rs, Yq) / D(rs, Yp)))
        print('  l=%d  ' % l + '  '.join(out)); sys.stdout.flush()

def part3():
    print('Part 3. s-wave: vacuum covariance versus the affine form on the cone of p')
    def f(z):
        if abs(z - 0.1) >= 0.5:
            return 0.0
        s = (z - 0.1) / 0.5
        return np.exp(-1 / (1 - s * s)) * (1 + 0.7 * z)
    fp = lambda z, h=1e-5: (f(z + h) - f(z - h)) / (2 * h)
    g0 = lambda q: (f(q) - f(-q)) / q
    g1 = lambda q: (fp(q) - fp(-q)) / q
    ph_ = lambda g, k: 4 * np.pi / k * quad(lambda q: g(q) * q * np.sin(k * q), 1e-12, 1, limit=400)[0]
    muM = quad(lambda k: (k * ph_(g0, k)**2 + ph_(g1, k)**2 / k) * 4 * np.pi * k * k, 1e-6, 120, limit=600)[0] / (2 * np.pi)**3
    rs = np.linspace(0, 1, 2001); h = rs[1] - rs[0]
    Y = np.array([f(2 * q - 1) for q in rs])
    X, Z = np.meshgrid(rs, rs, indexing='ij')
    with np.errstate(divide='ignore', invalid='ignore'):
        Q = (Y[:, None] - Y[None, :])**2 / (X - Z)**2
    Q[np.arange(len(rs)), np.arange(len(rs))] = np.gradient(Y, h)**2
    inner = 1 / np.where(rs > 0, rs, np.inf) + 1 / np.where(rs < 1, 1 - rs, np.inf)
    Dv = Q.sum() * h * h + 2 * np.sum(Y**2 * inner) * h
    print('  mu_M = %.6e   (1/pi) 4 pi D(Y_p) = %.6e   ratio %.5f' % (muM, 4 * Dv, muM / (4 * Dv)))

# ---- Part 4: Teukolsky quadrupole waves ----
X4 = [t, r, th, ph]
eta = sp.diag(-1, 1, r**2, r**2 * sp.sin(th)**2)
etainv = eta.inv()
Gam = [[[sp.simplify(sum(etainv[a, d] * (sp.diff(eta[d, b], X4[c]) + sp.diff(eta[d, c], X4[b]) - sp.diff(eta[b, c], X4[d])) for d in range(4)) / 2) for c in range(4)] for b in range(4)] for a in range(4)]

def teuk(G, sgn):
    rr = sgn * r
    F = lambda n: sp.diff(G, u, n).subs(u, t - rr)
    A = 3 * (F(2) / rr**3 + 3 * F(1) / rr**4 + 3 * F(0) / rr**5)
    B = -(F(3) / rr**2 + 3 * F(2) / rr**3 + 6 * F(1) / rr**4 + 6 * F(0) / rr**5)
    Cc = sp.Rational(1, 4) * (F(4) / rr + 2 * F(3) / rr**2 + 9 * F(2) / rr**3 + 21 * F(1) / rr**4 + 21 * F(0) / rr**5)
    return A, B, Cc

def hpert(A, B, Cc):
    s, c = sp.sin(th), sp.cos(th)
    h = sp.zeros(4, 4)
    h[1, 1] = A * (2 - 3 * s**2)
    h[1, 2] = h[2, 1] = -3 * B * s * c * r
    h[2, 2] = (3 * Cc * s**2 - A) * r**2
    h[3, 3] = (-3 * Cc * s**2 + A * (3 * s**2 - 1)) * r**2 * s**2
    return h

def riemann(h):
    T = [[h[a, b] for b in range(4)] for a in range(4)]
    D1 = [[[sp.diff(T[a][b], X4[c]) - sum(Gam[d][c][a] * T[d][b] + Gam[d][c][b] * T[a][d] for d in range(4)) for b in range(4)] for a in range(4)] for c in range(4)]
    E = [[[[sp.diff(D1[c][a][b], X4[d]) - sum(Gam[e][d][c] * D1[e][a][b] + Gam[e][d][a] * D1[c][e][b] + Gam[e][d][b] * D1[c][a][e] for e in range(4)) for b in range(4)] for a in range(4)] for c in range(4)] for d in range(4)]
    return lambda a, b, c, d: sp.Rational(1, 2) * (E[c][b][a][d] + E[d][a][b][c] - E[c][a][b][d] - E[d][b][a][c])

def part4():
    print('Part 4. Teukolsky l=2 even parity waves (linearized gravity)')
    G = sp.sin(2 * u) + u**7 / 50
    for sgn in (1, -1):
        R = riemann(hpert(*teuk(G, sgn)))
        vals = {t: 0.37, r: 0.81, th: 0.93, ph: 0.2}
        mx = max(abs(float(sum(etainv[a, a] * R(a, b, a, d) for a in range(4)).subs(vals))) for b in range(4) for d in range(4))
        print('  linearized Ricci of the %s wave at a test point: max %.1e' % ('outgoing' if sgn == 1 else 'ingoing', mx))
    N, dmax = 6, 7
    acoef = sp.symbols('a0:%d' % (N + dmax + 1))
    Gpoly = sum(acoef[j] * u**j for j in range(N + dmax + 1))
    Ao, Bo, Co = teuk(Gpoly, 1); Ai, Bi, Ci = teuk(Gpoly, -1)
    R = riemann(hpert(Ao + Ai, Bo + Bi, Co + Ci))
    def W(which):
        L = [1, 1, 0, 0] if which == 'p' else [1, -1, 0, 0]
        e1 = [0, 0, 1 / r, 0]; e2 = [0, 0, 0, 1 / (r * sp.sin(th))]
        def RR(a, b):
            return sum(R(i, j, k, m) * a[i] * b[j] * a[k] * b[m] for i in range(4) for j in range(4) for k in range(4) for m in range(4) if a[i] != 0 and b[j] != 0 and a[k] != 0 and b[m] != 0)
        w = (RR(L, e1) - RR(L, e2)).subs(t, r - 1 if which == 'p' else 1 - r)
        return sp.expand(sp.cancel(sp.simplify((w / sp.sin(th)**2).subs(th, sp.pi / 3) * sp.Rational(4, 3))))
    Wp, Wq = W('p'), W('q')
    s_ = sp.Symbol('s')
    def xdata(Wexpr):
        xp = -sp.integrate(s_**2 * Wexpr.subs(r, s_), (s_, 0, r)) / r**2
        return sp.expand(sp.integrate(sp.cancel(xp).subs(r, s_), (s_, 0, r)))
    Yp, Yq = [], []
    for j in range(dmax + 1):
        sub = {acoef[i]: 0 for i in range(N + dmax + 1)}
        Pj = sp.Poly(sp.expand((u + 1)**N * u**j), u).all_coeffs()[::-1]
        for i, cc in enumerate(Pj):
            sub[acoef[i]] = cc
        xp = xdata(Wp.subs(sub)); xq = xdata(Wq.subs(sub))
        Yp.append(tofr(r * xp)); Yq.append(tofr(r * xq))
    keep = [j for j in range(len(Yp)) if any(cc != 0 for cc in Yp[j])]
    Yp = [Yp[j] for j in keep]; Yq = [Yq[j] for j in keep]
    shift = lambda Y: [Y[0]] + [Y[1] - ev(Y, 1)] + Y[2:] if len(Y) > 1 else Y  # r x_q -> r (x_q - x_q(1))
    YqS = [shift(Y) for Y in Yq]
    cases = [('x_p(1)=x_p\'(1)=0, S-glued x_q', [lambda a, b: ev(a, 1), lambda a, b: dv(a, 1)], YqS),
             ('x_p(1)=x_p\'(1)=0 and x_q^reg(1)=0', [lambda a, b: ev(a, 1), lambda a, b: dv(a, 1), lambda a, b: ev(b, 1)], Yq),
             ('x_p(1)=0 and x_q^reg(1)=0 (shear at S allowed)', [lambda a, b: ev(a, 1), lambda a, b: ev(b, 1)], Yq)]
    for name, cons, YQ in cases:
        Wb = nullspace_fr([[fn(a, b) for a, b in zip(Yp, YQ)] for fn in cons])
        Bp = [lin(Yp, w) for w in Wb]; Bq = [lin(YQ, w) for w in Wb]
        n = len(Wb)
        sym = all(sigma(Bp[i], Bp[j]) == -sigma(Bq[i], Bq[j]) for i in range(n) for j in range(n))
        ratios = [float(Dform(Bq[i], Bq[i]) / Dform(Bp[i], Bp[i])) for i in range(min(n, 3))]
        eqall = all(Dform(Bp[i], Bp[j]) == Dform(Bq[i], Bq[j]) for i in range(n) for j in range(n))
        print('  %s: dim %d, sigma_q = -sigma_p exactly: %s, mu_q = mu_p exactly: %s, mu_q/mu_p: %s' % (name, n, sym, eqall, ' '.join('%.4f' % q for q in ratios)))
        sys.stdout.flush()

if __name__ == '__main__':
    part1(); part2(); part3(); part4()
