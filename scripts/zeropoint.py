"""Zero-point growth for the shear integral (Section 6 of the paper).

Radial construction of Proposition 6.6 at fixed angular profile (hbar * c_a = 1):
on n disjoint subintervals of (-L, 0) (t = log v, L = log(1/eps)) we place pairs
G_{j,i}(t) = phit_i((t - tau_j)/delta), delta = L/n, with phi_1 = b', phi_2 = b'' corrected by a
multiple of b so that int e^t G dt = 0, and h_i(t) = int_{tau_j}^t e^s G_i'(s) ds.
Per pair: mu_j = int G_1' G_2 dt, Gamma_j = Gram matrix of (h_1, h_2) in L^2(dt), and the
oscillator bound b_j = |mu_j| / sqrt(det Gamma_j). We check that sum_j b_j / n^2 tends to
sqrt(int b''^2 / int b'^2) * (eps^-2 - 1) / (2 L^2).
Usage: python3 -I zeropoint.py [--fig OUTDIR]
"""
import sys
import numpy as np

M = 4001
u = np.linspace(0.0, 1.0, M)
du = u[1] - u[0]


def bump(x):
    out = np.zeros_like(x)
    m = (x > 0) & (x < 1)
    out[m] = np.exp(-1.0 / (x[m] * (1.0 - x[m])))
    return out


b = bump(u)
b1 = np.gradient(b, du, edge_order=2)
b2 = np.gradient(b1, du, edge_order=2)
b3 = np.gradient(b2, du, edge_order=2)


def trap(f):
    return float(np.sum((f[1:] + f[:-1]) * 0.5) * du)


def cumtrap(f):
    c = np.zeros_like(f)
    c[1:] = np.cumsum((f[1:] + f[:-1]) * 0.5) * du
    return c


def pair_bound(delta, tau):
    w = np.exp(tau + delta * u)  # e^t on the subinterval
    # corrected profiles with int e^t phit = 0
    a1 = trap(w * b1) / trap(w * b)
    a2 = trap(w * b2) / trap(w * b)
    p1, p1d = b1 - a1 * b, b2 - a1 * b1
    p2, p2d = b2 - a2 * b, b3 - a2 * b1
    mu = trap(p1d * p2)  # int G1' G2 dt (delta cancels)
    # h_i(t) = int e^s G_i'(s) ds = int_0^u e^{tau + delta r} phit_i'(r) dr
    H1 = cumtrap(w * p1d)
    H2 = cumtrap(w * p2d)
    g11, g22, g12 = delta * trap(H1 * H1), delta * trap(H2 * H2), delta * trap(H1 * H2)
    det = g11 * g22 - g12 * g12
    return abs(mu) / np.sqrt(det), H1[-1], H2[-1]


def total(n, L):
    delta = L / n
    s = 0.0
    worst_end = 0.0
    for j in range(n):
        tau = -L + j * delta
        bj, e1, e2 = pair_bound(delta, tau)
        s += bj
        worst_end = max(worst_end, abs(e1), abs(e2))
    return s, worst_end


def main():
    eps = 0.1
    L = np.log(1 / eps)
    pred = np.sqrt(trap(b2 * b2) / trap(b1 * b1)) * (eps**-2 - 1) / (2 * L**2)
    lines = ["Zero-point growth, radial construction, eps = %.2f, L = %.6f" % (eps, L),
             "predicted limit of S_n / n^2: %.6f" % pred,
             "n, S_n = sum_j b_j, S_n/n^2, max |h(end)| (compact support check)"]
    ns = [1, 2, 4, 8, 16, 32, 64, 128]
    data = []
    for n in ns:
        S, e = total(n, L)
        data.append((n, S))
        lines.append("%4d  %14.4f  %10.6f  %.2e" % (n, S, S / n**2, e))
    # angular construction: n patches, one fixed radial pair each -> linear growth
    b0, _, _ = pair_bound(L / 2, -L / 2)
    lines.append("angular construction with the radial pair on (-L/2, 0): per patch bound %.6f (times n w_0)" % b0)
    text = "\n".join(lines)
    print(text)
    with open("logs/zeropoint.log", "w") as f:
        f.write(text + "\n")
    if "--fig" in sys.argv:
        outdir = sys.argv[sys.argv.index("--fig") + 1]
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "font.family": "serif"})
        fig, ax = plt.subplots(1, 2, figsize=(5.4, 2.0))
        nn = np.array([d[0] for d in data], float)
        SS = np.array([d[1] for d in data])
        ax[0].loglog(nn, SS, "o", color="k", ms=3, label=r"radial pairs")
        ax[0].loglog(nn, pred * nn**2, "--", color="0.45", lw=1.0, label=r"$C_b\,n^2$")
        ax[0].set_xlabel("number of radial pairs $n$")
        ax[0].set_ylabel(r"lower bound ($\hbar c_a$)")
        ax[0].legend(frameon=False, fontsize=7)
        ax[1].plot(nn[:6], b0 * nn[:6], "s-", color="k", lw=1.0, ms=3, label=r"angular patches")
        ax[1].set_xlabel("number of angular patches $n$")
        ax[1].set_ylabel(r"lower bound ($\hbar w_0$)")
        ax[1].legend(frameon=False, fontsize=7)
        for a in ax:
            a.spines["top"].set_visible(False)
            a.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(outdir + "/fig_zeropoint.pdf")
        fig.savefig(outdir + "/fig_zeropoint.png", dpi=200)


if __name__ == "__main__":
    main()
