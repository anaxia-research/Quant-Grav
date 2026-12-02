"""Numerical checks for Section 10 (the exact clock on all radiation) and Figure 5.
Part 1: the Jensen minorant u_* >= rho_S exp(H(p) + (1/4) int s P x'^2) on random polarized profiles.
Part 2: the clock time rho_p(v) = (1/2) int_eps^v s/P(s) ds for P = ((1-s)/(1-eps))^lambda, its limit
        rho_p^infty, and the clock time (1/2) int v dtau of the quadratic clock form (infinite).
Part 3: the smallest symplectic eigenvalue of the clock form c and of q_lambda on functions supported in
        (eps, v0), T = log((1-eps)/(1-v0)), in a sine basis in tau = -log(1-v); the lower bound of Lemma 10.2.
Usage: python3 -I exactclock.py [--fig OUTDIR]   (writes logs/exactclock.log)
"""
import sys
import numpy as np
from numpy.polynomial.legendre import leggauss

EPS = 0.1
LAMS = (0.25, 0.5, 0.75)


def cum(f, dv):
    c = np.zeros_like(f)
    c[1:] = np.cumsum((f[1:] + f[:-1]) / 2) * dv
    return c


def part1(lines):
    rng = np.random.default_rng(1)
    v = np.linspace(EPS, 1, 200001)
    dv = v[1] - v[0]
    worst = np.inf
    for _ in range(200):
        c0 = rng.uniform(EPS + 0.05, 0.999)
        w0 = rng.uniform(0.002, 0.2) * (1 - c0 + 0.01)
        x = rng.uniform(0, 3) * np.exp(-((v - c0) / w0) ** 2) * np.sin(rng.uniform(1, 40) * v)
        xp = np.gradient(x, dv)
        u = cum(np.exp(cum(0.25 * v * xp ** 2, dv)), dv)[-1]
        for lam in LAMS + (1.0,):
            P = ((1 - v) / (1 - EPS)) ** lam
            H = np.log(1 - EPS) + 1 - 1 / lam - np.log(lam)
            worst = min(worst, u / np.exp(H + cum(v * P * xp ** 2, dv)[-1] / 4))
    lines.append("Part 1: min over 200 random profiles and lambda in {1/4,1/2,3/4,1} of u_*/(Jensen bound) = %.10f" % worst)


def rho_inf(lam):
    return 0.5 * ((1 - EPS) / (1 - lam) - (1 - EPS) ** 2 / (2 - lam))


def part2(lines):
    lines.append("Part 2: clock time to the corner, eps = %.2f" % EPS)
    a = -np.log(1 - EPS)
    tau = np.linspace(a, 40, 400001)
    v = 1 - np.exp(-tau)
    dt = tau[1] - tau[0]
    for lam in LAMS:
        om = v * (1 - EPS) ** (-lam) * np.exp((1 - lam) * tau)
        r = cum(v ** 2 / (2 * om), dt)[-1]
        lines.append("  lambda = %.2f: rho_infty numerical %.6f, closed form %.6f, gap bound pi eps/(2 rho) = %.5f"
                     % (lam, r, rho_inf(lam), np.pi * EPS / (2 * rho_inf(lam))))
    lines.append("  quadratic clock form: (1/2) int_a^tau v = %.3f at tau = 40 (grows linearly)" % cum(v / 2, dt)[-1])


def gap(b, weight, M=110, NQ=3000):
    a = -np.log(1 - EPS)
    x, w = leggauss(NQ)
    t = a + (b - a) * (x + 1) / 2
    w = w * (b - a) / 2
    v = 1 - np.exp(-t)
    L = b - a
    n = np.arange(1, M + 1)[:, None]
    phi = np.sin(n * np.pi * (t - a) / L)
    dphi = (n * np.pi / L) * np.cos(n * np.pi * (t - a) / L)
    Q = (dphi * weight(t, v) * w) @ dphi.T
    S = 0.5 * ((dphi * v ** 2 * w) @ phi.T - (phi * v ** 2 * w) @ dphi.T)
    ev = np.linalg.eigvals(np.linalg.solve(Q, S))
    return 1 / np.max(np.abs(ev.imag))


def part3(lines):
    a = -np.log(1 - EPS)
    Ts = [2, 4, 6, 8, 12, 16, 20, 24]
    lines.append("Part 3: smallest symplectic eigenvalue on functions supported in (eps, v0), eps = %.2f" % EPS)
    lines.append("  T, nu(c), T nu(c), nu(q_1/4), nu(q_1/2), nu(q_3/4)")
    res = []
    for T in Ts:
        row = [T, gap(a + T, lambda t, v: v)]
        for lam in LAMS:
            row.append(gap(a + T, lambda t, v, lam=lam: v * (1 - EPS) ** (-lam) * np.exp((1 - lam) * t)))
        res.append(row)
        lines.append("  %4.0f %9.5f %8.4f %9.5f %9.5f %9.5f" % (row[0], row[1], row[0] * row[1], row[2], row[3], row[4]))
    lines.append("  lower bounds pi eps (1-lambda)/(1-eps): " + ", ".join("%.5f" % (np.pi * EPS * (1 - l) / (1 - EPS)) for l in LAMS))
    return res


def main():
    lines = ["Exact clock on all radiation (Section 10)"]
    part1(lines)
    part2(lines)
    res = part3(lines)
    text = "\n".join(lines)
    print(text)
    with open("logs/exactclock.log", "w") as f:
        f.write(text + "\n")
    if "--fig" in sys.argv:
        out = sys.argv[sys.argv.index("--fig") + 1]
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "font.family": "serif"})
        fig, ax = plt.subplots(1, 2, figsize=(5.4, 2.0))
        a = -np.log(1 - EPS)
        tau = np.linspace(a, 10, 4001)
        v = 1 - np.exp(-tau)
        dt = tau[1] - tau[0]
        ax[0].plot(tau, cum(v / 2, dt), "k-", lw=1.2, label=r"$\mathfrak{c}$")
        for lam, ls in zip(LAMS, ("--", "-.", ":")):
            om = v * (1 - EPS) ** (-lam) * np.exp((1 - lam) * tau)
            ax[0].plot(tau, cum(v ** 2 / (2 * om), dt), ls, color="0.35", lw=1.1, label=r"$\mathfrak{q}_{p_\lambda}$, $\lambda=%g$" % lam)
        ax[0].set_xlabel(r"$\tau=-\log(1-v)$")
        ax[0].set_ylabel("clock time")
        ax[0].legend(frameon=False, fontsize=6.5, loc="upper left")
        T = np.array([r[0] for r in res])
        ax[1].plot(T, [r[1] for r in res], "ko-", lw=1.0, ms=3, label=r"$\mathfrak{c}$")
        for k, (lam, mk) in enumerate(zip(LAMS, ("s", "^", "v"))):
            ax[1].plot(T, [r[2 + k] for r in res], marker=mk, color="0.35", lw=1.0, ms=3, ls="--",
                       label=r"$\lambda=%g$" % lam)
        ax[1].set_yscale("log")
        ax[1].set_xlabel(r"$T=\log\frac{1-\epsilon}{1-v_0}$")
        ax[1].set_ylabel("symplectic gap")
        ax[1].set_ylim(0.15, 60)
        ax[1].legend(frameon=False, fontsize=6, loc="upper right", ncol=2)
        for x in ax:
            x.spines["top"].set_visible(False)
            x.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(out + "/fig_exact.pdf")
        print("wrote", out + "/fig_exact.pdf", file=sys.stderr)


if __name__ == "__main__":
    main()
