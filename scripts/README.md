# Numerical scripts

Scripts behind the figures and numerical checks of the paper
"Quantization of the Polarized Null Sector of Four-Dimensional Gravity".
Requirements: Python 3 with mpmath, numpy and matplotlib, and sympy and scipy for `twocone.py` (tested with Python 3.13,
mpmath 1.3.0, numpy 2.5.3, matplotlib 3.11.2, sympy 1.14.0, scipy 1.18.1). Each script runs in about a minute or less on one core, except `arealaw.py` (about three minutes, mostly Part 3) and `exactclock.py` (about three minutes, mostly Part 3). The figures are drawn in black and white, two panels in a row.

| Script | Paper | What it does | Log |
|---|---|---|---|
| `amplitude.py` | Theorem 7.2, Figure 3 | evaluates the pair amplitude A(s) = Li2(exp(-2i/s))/(2 s^2) to 40 digits; checks the partial sums, the exact real part pi^2/(12 s^2) - pi/(2 s^3) + 1/(2 s^4) for s >= 1/pi, the Clausen form of the imaginary part and its s^-3 log s term (the remainder times s^5 tends to 1/18); prints H_N - log N | `logs/amplitude.log` |
| `zeropoint.py` | Proposition 6.10, Figure 2 | computes, by quadrature, the oscillator lower bound for n radial canonical pairs of the shear field and compares S_n / n^2 with the predicted constant | `logs/zeropoint.log` |
| `arealaw.py` | Lemma 8.3, Theorem 8.6, Figure 4, Theorem 9.7 | checks the odd composition counts c(N, B) against F_{B+2} and the bounds of Lemma 8.5 for B <= 40; computes the smallest symplectic eigenvalue of the clock form in nested sine bases (30, 60, 90 modes) and compares T nu with the bounds of Lemma 8.3; Part 3 prints T nu for T = 6, ..., 30 (eps = 0.1), whose limit is 2 pi by Theorem 9.7 | `logs/arealaw.log` |
| `killing.py` | Lemma 9.17, Theorem 9.18, Remark 9.19, Theorems 9.21, 9.24 | checks the clock-time identities (Q = v''/v, theta' + theta^2 = Q, int theta = log(1/eps), int theta^2/2 = (1-eps)^2/(2 eps^2)); compares the null data of a solution of the effective wave equation Y_ss = Y_rr - Q Y with the forward limit clock semigroup; prints the norm of S_t^* chi for three bumps, t = 0, ..., 10; compares the clock vacuum variance of a positive bump before the cut (v0 = 0.99, ..., 0.99999) with the half line chiral vacuum value computed from the horizon profile of Theorem 9.21; integrates the square of the horizon profile at all clock times for compactly supported Cauchy data and compares it with twice the Killing energy and, for t > 0, with twice the clock form of the null data (Theorem 9.24) (eps = 0.5) | `logs/killing.log` |
| `twocone.py` | Theorem 9.31, Remark 9.32 | massless scalar multipoles in the flat diamond: regularity of the potential representation and the radial equation (l = 0, ..., 4); for polynomial potentials, exact rational checks that the evolution from the cone of p to the cone of q reverses the sign of the symplectic form and preserves the affine covariance (Douglas form of the zero extension), l = 0, ..., 8; the same ratio for compactly supported data on grids of 200, ..., 1600 points; the s-wave vacuum covariance against the affine form of the cone data; for linearized gravity (Teukolsky quadrupole waves), the linearized Ricci tensor at a test point and the exact comparison of the symplectic form and the affine covariance of the cone data, with and without the shift of the generator labels at the corner | `logs/twocone.log` |
| `exactclock.py` | Lemmas 10.1, 10.2, Figure 5 | checks the minorant of Lemma 10.1 on 200 random polarized profiles (the ratio of the exact clock to the bound is at least 1); computes the clock time to the corner for the densities p_lambda against its closed form; computes the smallest symplectic eigenvalue of the clock form and of the minorants q_lambda on radiation supported before the cut, as the cut approaches the corner (eps = 0.1) | `logs/exactclock.log` |
| `diamond.py` | Figure 1 | draws the capped causal diamond and a polarized shear profile with its focusing integral | none |

Usage (from this directory):

```
python3 -I amplitude.py --fig OUTDIR
python3 -I zeropoint.py --fig OUTDIR
python3 -I arealaw.py --fig OUTDIR
python3 -I diamond.py OUTDIR
python3 -I exactclock.py --fig OUTDIR
python3 -I killing.py
python3 -I twocone.py
```

The logs in `logs/` were produced by these commands.

## Versions 8 and 9 of the paper (`scripts/v8_v9/`)

| Script | Paper (v9 numbering) | What it does | Log |
|---|---|---|---|
| `soft_pairing_check.py`, `soft2d.py` | Theorem 10.13 | soft pairing from the exact metric: vanishes on the Cartan sector (< 1e-11), line integral equals the cone integral (Stokes), and in d = 2 equals -kappa^2 times the area weighted by n(kappa r) (symbolic and numeric) | `logs/soft_pairing_check.log`, `logs/soft2d.log` |
| `corner_defect_check.py` | Theorem 10.37 | open chart with a corner defect: the defect identity to 11 digits, its decay as the corner layer thins, inversion by the contraction of the proof | `logs/corner_defect_check.log` |
| `schwarzschild_diamonds.py` | Proposition 10.62 | inward null fronts of spheres in the Schwarzschild exterior: caustic times, embedding and nesting of the fronts, tidal size of the diamonds (up to 0.86) | `logs/schwarzschild_diamonds.log` |

```
python3 -I v8_v9/soft_pairing_check.py
python3 -I v8_v9/soft2d.py
python3 -I v8_v9/corner_defect_check.py
python3 -I v8_v9/corner_defect_check.py near
python3 -I v8_v9/schwarzschild_diamonds.py
```
