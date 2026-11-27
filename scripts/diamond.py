"""Schematic of the capped causal diamond and of the polarized null data (Figure 1).
Usage: python3 -I diamond.py OUTDIR
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "font.family": "serif"})
out = sys.argv[1]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.1, 1]})
a = ax[0]
eps = 0.18
# diamond with vertices (0,-1), (1,0), (0,1), (-1,0); caps at |t| = 1 - eps
for sgn in (1, -1):
    a.plot([-eps, -1], [sgn * (1 - eps), 0], color="#1f4e79", lw=1.8)
    a.plot([eps, 1], [sgn * (1 - eps), 0], color="#1f4e79", lw=1.8)
    a.plot([-eps, eps], [sgn * (1 - eps), sgn * (1 - eps)], color="#2e7d32", lw=2.4)
    a.plot([-eps, 0, eps], [sgn * (1 - eps), sgn * 1, sgn * (1 - eps)], color="0.7", lw=0.8, ls=":")
a.plot([-1, 1], [0, 0], color="0.5", lw=0.8, ls="--")
a.plot([-1, 1], [0, 0], "o", color="#c62828", ms=5)
a.text(0, -1 - 0.02, r"$\Sigma_0$", ha="center", va="top")
a.text(0, 1 + 0.02, r"$\Sigma_1$", ha="center", va="bottom")
a.text(1.04, 0.04, r"$S$", ha="left", va="bottom")
a.text(-1.04, 0.04, r"$S$", ha="right", va="bottom")
a.text(0.62, -0.46, r"$\mathcal{H}_p$", ha="left")
a.text(0.62, 0.40, r"$\mathcal{H}_q$", ha="left")
a.text(0.0, -0.13, r"$v=\varrho/\varrho_S\in[\epsilon,1]$", ha="center", fontsize=8)
a.annotate("", xy=(0.82, -0.18), xytext=(0.32, -0.68), arrowprops=dict(arrowstyle="->", color="#e07b00", lw=1.2))
a.text(0.27, -0.55, r"$v$", color="#e07b00")
a.set_xlim(-1.35, 1.35)
a.set_ylim(-1.25, 1.25)
a.set_aspect("equal")
a.axis("off")
a.set_title("capped causal diamond $D$", fontsize=9)
b = ax[1]
v = np.linspace(0.18, 1.0, 400)
x = np.exp(-((v - 0.55) / 0.12) ** 2) * np.sin(18 * v) * 0.8
b.plot(v, x, color="#1f4e79", lw=1.6, label=r"$x(v,y)$ (polarized shear profile)")
Xi = np.cumsum(np.r_[0, 0.25 * v[1:] * np.diff(x) ** 2 / np.diff(v)])
b.plot(v, Xi, color="#e07b00", lw=1.4, label=r"$\Xi_y(v)=\frac{1}{4}\int_\epsilon^v s\,x'(s)^2\,ds$")
b.axhline(0, color="0.6", lw=0.6)
b.set_xlabel("area coordinate $v$")
b.legend(frameon=False, fontsize=8, loc="upper left")
b.spines["top"].set_visible(False)
b.spines["right"].set_visible(False)
b.set_title("shear delays the clock: $u_*(y)=\\varrho_S\\int_\\epsilon^1 e^{\\Xi_y}dv$", fontsize=9)
fig.tight_layout()
fig.savefig(out + "/fig_diamond.pdf")
fig.savefig(out + "/fig_diamond.png", dpi=200)
print("wrote", out + "/fig_diamond.pdf")
