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
Usage: python3 -I killing.py   (eps = 0.5; about one minute on one core)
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


if __name__ == "__main__":
    part1()
    part2()
    part3()
