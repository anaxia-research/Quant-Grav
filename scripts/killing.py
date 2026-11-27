"""The clock as a Killing energy (Section 9.6 of the paper, Lemma 9.17, Theorem 9.18, Remark 9.19).

On one generator the clock coordinate rho satisfies d v / d rho = f(v) = 2 (1 - v)/v, v(0) = eps.
Part 1. Checks on the grid: Q = v''/v = -4 (1 - v)/v^4, theta' + theta^2 = Q for theta = v'/v,
int_0^inf theta d rho = log(1/eps), and int theta^2 / 2 d rho = (1 - eps)^2 / (2 eps^2) = ||zeta||^2.
Part 2. Theorem 9.18(2): a solution Y of Y_ss = Y_rr - Q Y with Y(s, 0) = 0 is computed by a leapfrog
scheme; its null data y_t(rho) = Y(2 t + rho, rho) are compared with the forward limit clock semigroup
applied to the null data at t = 0, in the variable chi = y' - theta y (chi = sqrt(2) U I X), where the
semigroup is d_t chi = chi' - theta int_0^rho theta chi + chi(0) theta. We print both norms and their
relative difference.
Part 3. Remark 9.19: the norm of S_t^* chi for bumps chi centred at rho = 0.3, 1, 3, t = 0, ..., 10.
Part 4. Theorem 9.21 (Section 9.7): for the positive bump F(v) = exp(-1/(s(1-s))), s = (v - 0.6)/0.2, the
clock vacuum variance mu_1^{v0}(F, F) = c_1(F, |R_1| F) before the cut (Galerkin method with M sine modes
in tau = -log(1 - v)) is compared with the value (1/pi) int |g^(k)|^2/|k| dk of the half line chiral vacuum,
where g(t) = (chi_t(0) - <theta, chi_t>)/sqrt(2) is the horizon profile O I F of Theorem 9.21(2), computed
with the semigroup of Part 2; also int g^2 dt (equal to c_1(F) by Theorem 9.21(2)) and int g dt.
Part 5. Theorem 9.24 (Section 9.8): for Cauchy data (Y_0, p_0) supported in [0, 3], the profile
l(t) = (d_s - d_rho) Y at rho = 12 and Killing time s = 2t + 12 (the potential is below 1e-10 there) is
recorded for -6 < t < 8; we compare int l^2 dt with ||xi||^2 = 2 E_K, the part t > 0 with
||N xi||^2 = 2 c_1(X_0) computed from the null data on the ray s = rho, and check that l = 0 for 2t < -3.
Usage: python3 -I killing.py   (eps = 0.5; a few minutes on one core)
"""
import numpy as np

EPS = 0.5


def grid(h, R):
    n = int(round(R / h)) + 1
    rho = np.arange(n) * h
    v = np.empty(n)
    v[0] = EPS
    f = lambda x: 2 * (1 - x) / x
    for i in range(n - 1):
        x = v[i]
        k1 = f(x); k2 = f(x + h * k1 / 2); k3 = f(x + h * k2 / 2); k4 = f(x + h * k3)
        v[i + 1] = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return rho, v


def trap(y, h):
    return h * (y.sum() - (y[0] + y[-1]) / 2)


def cumtrap(g, h):
    return np.concatenate(([0.0], np.cumsum((g[1:] + g[:-1]) * h / 2)))


def part1():
    h, R = 1e-3, 20.0
    rho, v = grid(h, R)
    th = 2 * (1 - v) / v ** 2
    Q = -4 * (1 - v) / v ** 4
    vpp = np.gradient(np.gradient(v, h), h)
    i = slice(5, -5)
    print("Part 1 (eps = %.2f)" % EPS)
    print("  max |v''/v - Q| (interior)            = %.2e" % np.max(np.abs(vpp[i] / v[i] - Q[i])))
    print("  max |theta' + theta^2 - Q| (interior) = %.2e" % np.max(np.abs(np.gradient(th, h)[i] + th[i] ** 2 - Q[i])))
    print("  int theta d rho = %.6f   log(1/eps) = %.6f" % (trap(th, h), np.log(1 / EPS)))
    print("  int theta^2/2 d rho = %.6f   (1-eps)^2/(2 eps^2) = %.6f" % (trap(th ** 2, h) / 2, (1 - EPS) ** 2 / (2 * EPS ** 2)))


def step_star(c, th, h):
    def src(x):
        return -th * cumtrap(th * x, h) + x[0] * th
    s1 = src(c)
    p = np.empty_like(c); p[:-1] = c[1:] + h * s1[1:]; p[-1] = 0.0
    s2 = src(p)
    q = np.empty_like(c); q[:-1] = c[1:] + h * 0.5 * (s1[1:] + s2[:-1]); q[-1] = 0.0
    return q


def part2():
    h, R = 0.004, 30.0
    rho, v = grid(h, R)
    n = rho.size
    th = 2 * (1 - v) / v ** 2
    Q = -4 * (1 - v) / v ** 4
    dt = h / 2
    ts = [0.0, 0.5, 1.0, 1.5, 2.0]
    smax = 2 * ts[-1] + 6.0
    nd = {t: np.zeros(n) for t in ts}
    filled = {t: np.zeros(n, bool) for t in ts}
    Y0 = np.exp(-((rho - 3.0) / 0.5) ** 2) * np.sin(2 * rho); Y0[0] = 0.0
    lap = lambda Y: np.concatenate(([0.0], (Y[2:] - 2 * Y[1:-1] + Y[:-2]) / h ** 2, [0.0]))
    Yold = Y0.copy()
    Ynew = Y0 + 0.5 * dt ** 2 * (lap(Y0) - Q * Y0); Ynew[0] = 0.0; Ynew[-1] = 0.0
    def record(k, Y):
        if k % 2:
            return
        for t in ts:
            j = k // 2 - int(round(2 * t / h))
            if 0 <= j < n:
                nd[t][j] = Y[j]; filled[t][j] = True
    record(0, Y0); record(1, Ynew)
    for k in range(2, int(round(smax / dt)) + 1):
        Yn = 2 * Ynew - Yold + dt ** 2 * (lap(Ynew) - Q * Ynew); Yn[0] = 0.0; Yn[-1] = 0.0
        Yold, Ynew = Ynew, Yn
        record(k, Ynew)
    D = lambda y: np.gradient(y, h) - th * y
    m0 = int(np.argmin(filled[0.0])) - 10
    chi = D(nd[0.0]); chi[m0:] = 0.0
    print("Part 2 (null data of the effective wave versus the forward clock semigroup)")
    c = chi.copy(); tcur = 0.0
    for t in ts[1:]:
        while tcur < t - 1e-12:
            c = step_star(c, th, h); tcur += h
        m = int(np.argmin(filled[t])) - 10
        q = D(nd[t])
        nq = np.sqrt(trap(q[:m] ** 2, h)); nc = np.sqrt(trap(c[:m] ** 2, h))
        err = np.sqrt(trap((c[:m] - q[:m]) ** 2, h)) / nq
        print("  t = %.1f: ||S_t^* chi|| = %.5f  ||D y_t|| = %.5f  relative difference %.1e" % (t, nc, nq, err))


def part3():
    h, R = 0.002, 14.0
    rho, v = grid(h, R)
    th = 2 * (1 - v) / v ** 2
    print("Part 3 (norm of S_t^* chi, t = 0, 1, ..., 10)")
    for c0 in [0.3, 1.0, 3.0]:
        chi = np.exp(-((rho - c0) / 0.3) ** 2)
        out = []
        for k in range(int(round(10.0 / h)) + 1):
            if k % int(round(1.0 / h)) == 0:
                out.append(np.sqrt(trap(chi ** 2, h)))
            chi = step_star(chi, th, h)
        print("  centre %.1f: " % c0 + " ".join("%.2e" % x for x in out))


def bump(x, lo, hi):
    y = np.zeros_like(x); m = (x > lo) & (x < hi); s = (x[m] - lo) / (hi - lo)
    y[m] = np.exp(-1 / (s * (1 - s))); return y


def dbump(x, lo, hi):
    y = np.zeros_like(x); m = (x > lo) & (x < hi); s = (x[m] - lo) / (hi - lo)
    y[m] = np.exp(-1 / (s * (1 - s))) * (1 - 2 * s) / (s * (1 - s)) ** 2 / (hi - lo); return y


def cut_variance(v0, M, lo, hi, nq=4000):
    t0, t1 = -np.log(1 - EPS), -np.log(1 - v0); T = t1 - t0
    x, w = np.polynomial.legendre.leggauss(nq)
    tau = t0 + (x + 1) * T / 2; w = w * T / 2; v = 1 - np.exp(-tau)
    j = np.arange(1, M + 1)[:, None]; arg = j * np.pi * (tau[None, :] - t0) / T
    f = np.sin(arg); df = (j * np.pi / T) * np.cos(arg)
    Q = (df * (v * w)) @ df.T                      # c_1 on the sine modes
    A = (df * (v ** 2 * w)) @ f.T; S = 0.5 * (A - A.T)   # sigma_1 on the sine modes
    dF = dbump(v, lo, hi) * (1 - v)                # dF/dtau
    xF = np.linalg.solve(Q, (df * (v * w)) @ dF)
    L = np.linalg.cholesky(Q); Li = np.linalg.inv(L)
    K = Li @ S @ Li.T
    ev, U = np.linalg.eigh(K.T @ K)
    absK = (U * np.sqrt(np.clip(ev, 0, None))) @ U.T
    y = L.T @ xF
    return T, y @ absK @ y, y @ y


def part4():
    lo, hi = 0.6, 0.8
    print("Part 4 (limit of the clock vacua versus the half line chiral vacuum, F = bump on (%.1f, %.1f))" % (lo, hi))
    for v0 in (0.99, 0.999, 0.9999, 0.99999):
        T, mu, c = cut_variance(v0, 200, lo, hi)
        print("  v0 = %.5f  T = %6.3f  mu_1^{v0}(F,F) = %.6e  c_1(F) = %.6e" % (v0, T, mu, c))
    h, R = 0.002, 16.0
    rho, v = grid(h, R)
    th = 2 * (1 - v) / v ** 2
    chi = 2 * (1 - v) * dbump(v, lo, hi)          # chi = D y = sqrt(2) U I F, y = v F
    tmax = 14.0; steps = int(round(tmax / h))
    g = np.empty(steps + 1); c = chi.copy()
    for k in range(steps + 1):
        g[k] = (c[0] - trap(th * c, h)) / np.sqrt(2)
        if k < steps:
            c = step_star(c, th, h)
    N = 1 << 20
    gg = np.zeros(N); gg[:g.size] = g
    G = np.fft.rfft(gg) * h; kk = 2 * np.pi * np.fft.rfftfreq(N, d=h)
    mu_ch = (2 / np.pi) * np.sum(np.abs(G[1:]) ** 2 / kk[1:]) * (kk[1] - kk[0])
    print("  profile: c_1(F) = %.6e  int g^2 dt = %.6e  int g dt = %.1e" % (trap(chi ** 2, h) / 2, trap(g ** 2, h), trap(g, h)))
    print("  half line chiral vacuum: (1/pi) int |g^(k)|^2/|k| dk = %.6e" % mu_ch)


def part5():
    # Theorem 9.24: the horizon profile at all clock times for compactly supported Cauchy data.
    h, rfar, R1, umax = 0.004, 12.0, 3.0, 16.0
    smax = rfar + umax
    R = smax + R1 + 1.0
    rho, v = grid(h, R)
    n = rho.size
    Q = -4 * (1 - v) / v ** 4
    th = 2 * (1 - v) / v ** 2
    dt = h / 2
    Y0 = 50 * bump(rho, 0.5, R1) * np.sin(3 * rho)
    P0 = 50 * bump(rho, 1.0, 2.5)
    dY0 = np.gradient(Y0, h)
    EK = 0.5 * trap(P0 ** 2 + dY0 ** 2 + Q * Y0 ** 2, h)
    lap = lambda Y: np.concatenate(([0.0], (Y[2:] - 2 * Y[1:-1] + Y[:-2]) / h ** 2, [0.0]))
    Yold = Y0.copy()
    Ynew = Y0 + dt * P0 + 0.5 * dt ** 2 * (lap(Y0) - Q * Y0); Ynew[0] = 0.0; Ynew[-1] = 0.0
    jf = int(round(rfar / h))
    ray = np.zeros(n); ray[0] = Y0[0]
    us, rm = [], []
    Yprev = Yold.copy()
    nsteps = int(round(smax / dt))
    for k in range(1, nsteps + 1):
        if k % 2 == 0 and k // 2 < n:
            ray[k // 2] = Ynew[k // 2]
        Yn = 2 * Ynew - Yold + dt ** 2 * (lap(Ynew) - Q * Ynew); Yn[0] = 0.0; Yn[-1] = 0.0
        # r_- = (d_s - d_rho) Y at rho_far, time k dt
        ds = (Yn[jf] - Yold[jf]) / (2 * dt)
        dr = (Ynew[jf + 1] - Ynew[jf - 1]) / (2 * h)
        us.append(k * dt - rfar); rm.append(ds - dr)
        Yold, Ynew = Ynew, Yn
    us = np.array(us); rm = np.array(rm)
    t = us / 2
    ell2 = rm ** 2
    tot = np.sum((ell2[1:] + ell2[:-1]) * np.diff(t)) / 2
    neg = t < 0
    tneg = np.sum(((ell2[1:] + ell2[:-1]) * np.diff(t))[neg[1:]]) / 2
    early = np.max(np.abs(rm[t < -R1 / 2 - 0.1]))
    m = int(round(rfar / h))
    chi0 = np.gradient(ray[:m], h) - th[:m] * ray[:m]
    c1 = 0.5 * trap(chi0 ** 2, h)
    print("Part 5 (horizon profile at all clock times versus the Killing energy, Theorem 9.24)")
    print("  ||xi||^2 = 2 E_K = %.6f   int_R l^2 dt = %.6f   relative difference %.1e" % (2 * EK, tot, abs(tot - 2 * EK) / (2 * EK)))
    print("  int_{t<0} l^2 dt = %.6f   2 (E_K - c_1(X_0)) = %.6f" % (tneg, 2 * (EK - c1)))
    print("  int_{t>0} l^2 dt = %.6f   2 c_1(X_0) = ||N xi||^2 = %.6f" % (tot - tneg, 2 * c1))
    print("  max |l(t)| for 2t < -R_1 - 0.2: %.1e" % early)


if __name__ == "__main__":
    part1()
    part2()
    part3()
    part4()
    part5()
