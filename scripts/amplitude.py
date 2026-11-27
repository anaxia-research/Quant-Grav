"""Graviton pair amplitude on a null cone (Section 7 of the paper).

A(s) = 2 * sum_{k>=1} sigma_k^4 exp(-2 i k / s),  sigma_k^2 = 1/(2 s k),
     = Li_2(exp(-2 i / s)) / (2 s^2).

Checks, for several s:
  (1) partial sums converge to Li_2(exp(-2i/s))/(2 s^2) (mpmath polylog);
  (2) Re A equals pi^2/(12 s^2) - pi/(2 s^3) + 1/(2 s^4) exactly for s >= 1/pi;
  (3) Im A equals -Cl_2(2/s)/(2 s^2), and Im A + (1 + log(s/2))/s^3 = O(s^-5);
  (4) the naive t^3 coefficient sum_{k<=N} 1/k grows like log N.
Writes logs/amplitude.log and, with --fig, figures/fig_amplitude.{pdf,png}.
Usage: python3 -I amplitude.py [--fig OUTDIR]
"""
import sys
import mpmath as mp

mp.mp.dps = 40


def amp_exact(s):
    s = mp.mpf(s)
    return mp.polylog(2, mp.exp(-2j / s)) / (2 * s**2)


def amp_partial(s, N):
    s = mp.mpf(s)
    return mp.fsum(mp.exp(-2j * k / s) / (4 * s**2 * k**2) for k in range(1, N + 1)) * 2


def re_closed(s):
    s = mp.mpf(s)
    return mp.pi**2 / (12 * s**2) - mp.pi / (2 * s**3) + 1 / (2 * s**4)


def clausen2(theta):
    return mp.clsin(2, theta)


def main():
    out = []
    w = out.append
    w("Graviton pair amplitude: checks of Theorem 7.2")
    w("s, |A_N - A| (N=20000), |Re A - closed form|, |Im A + Cl2(2/s)/(2s^2)|, s^5*|Im A + (1+log(s/2))/s^3|")
    worst_re = mp.mpf(0)
    worst_im = mp.mpf(0)
    for s in [0.5, 1 / float(mp.pi), 1, 2, 5, 10, 50, 100, 1000]:
        A = amp_exact(s)
        AN = amp_partial(s, 20000)
        e1 = abs(AN - A)
        e2 = abs(A.real - re_closed(s)) if s >= 1 / float(mp.pi) - 1e-15 else mp.nan
        e3 = abs(A.imag + clausen2(2 / mp.mpf(s)) / (2 * mp.mpf(s) ** 2))
        e4 = mp.mpf(s) ** 5 * abs(A.imag + (1 + mp.log(mp.mpf(s) / 2)) / mp.mpf(s) ** 3)
        if s >= 1 / float(mp.pi) - 1e-15:
            worst_re = max(worst_re, e2)
        worst_im = max(worst_im, e3)
        w("%8.4f  %.3e  %s  %.3e  %.6f" % (s, float(e1), ("%.3e" % float(e2)) if e2 == e2 else "   n/a   ", float(e3), float(e4)))
    w("max |Re A - closed form| over s >= 1/pi: %.3e" % float(worst_re))
    w("max |Im A + Cl2/(2s^2)|: %.3e" % float(worst_im))
    w("limit of s^5*|Im A + (1+log(s/2))/s^3| should be 1/18 = %.6f (Clausen series term theta^3/72)" % (1 / 18))
    w("")
    w("Naive t^3 coefficient: H_N = sum_{k<=N} 1/k versus log N")
    for N in [10, 100, 1000, 10**4, 10**5, 10**6]:
        H = mp.harmonic(N)
        w("N=%8d  H_N=%.6f  H_N - log N = %.6f  (Euler gamma %.6f)" % (N, float(H), float(H - mp.log(N)), float(mp.euler)))
    text = "\n".join(out)
    print(text)
    with open("logs/amplitude.log", "w") as f:
        f.write(text + "\n")
    if "--fig" in sys.argv:
        outdir = sys.argv[sys.argv.index("--fig") + 1]
        make_fig(outdir)


def make_fig(outdir):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "font.family": "serif"})
    ss = np.logspace(np.log10(0.35), 2.0, 300)
    re = [float(amp_exact(s).real * s**2) for s in ss]
    im = [float(amp_exact(s).imag * s**2) for s in ss]
    re_cf = [float(re_closed(s) * s**2) for s in ss]
    im_as = [float(-(1 + mp.log(s / 2)) / s) for s in ss]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax[0].semilogx(ss, re, color="#1f4e79", lw=2.0, label=r"$s^2\,\mathrm{Re}\,\mathcal{A}(s)$")
    ax[0].semilogx(ss, re_cf, color="#e07b00", lw=1.0, ls="--", label=r"$\pi^2/12-\pi/(2s)+1/(2s^2)$")
    ax[0].axhline(np.pi**2 / 12, color="0.6", lw=0.6)
    ax[0].set_xlabel(r"$s=\mathcal{A}_{\rm corner}/(4G_N\hbar)$")
    ax[0].legend(frameon=False, fontsize=8, loc="lower right")
    ax[0].set_title("real part (exact for $s\\geq 1/\\pi$)", fontsize=9)
    ax[1].semilogx(ss, im, color="#1f4e79", lw=2.0, label=r"$s^2\,\mathrm{Im}\,\mathcal{A}(s)$")
    ax[1].semilogx(ss, im_as, color="#e07b00", lw=1.0, ls="--", label=r"$-(1+\log(s/2))/s$")
    ax[1].set_xlabel(r"$s$")
    ax[1].legend(frameon=False, fontsize=8, loc="lower right")
    ax[1].set_title("imaginary part and its $s^{-3}\\log s$ term", fontsize=9)
    for a in ax:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(outdir + "/fig_amplitude.pdf")
    fig.savefig(outdir + "/fig_amplitude.png", dpi=200)


if __name__ == "__main__":
    main()
