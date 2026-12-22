# Second-order scattering inside the diamond: step 2

Polarized axisymmetric four-dimensional gravity, flat diamond of radius 1 with caps at |t| = 0.9.

* `teuk.py`: first-order field, Teukolsky's even-parity l = 2, m = 0 wave (polarized, axisymmetric), the sum of the
  outgoing solution built from F(t - r) and its r -> -r image, F(x) = W^5 exp(-x^2/W^2), W = 0.25.
  Checks (`teuk_out.txt`): linearized Ricci < 1e-13, harmonic gauge < 1e-15, regular at r = 0.
* `source2.py`: exact second-order source S = d^2/de^2 R_red[eta + e h1] of the reduced Einstein equations in harmonic
  gauge (automatic differentiation), so that box h2 = S. Checks (`source2_out.txt`): the linear part of R_red is
  -(1/2) box to 1e-15; S is symmetric.
* `tabulate.py`: S on a (t, rho, z) grid covering the diamond, spacing 0.02 and 0.01.
* `green.py`: h2_D(x) = -(1/4 pi) int over D cap J^-(x) of S(t - |x - y|, y)/|x - y|, the solution with zero data on
  the lower boundary. `test_green.py` reproduces an axisymmetric field f with compact support from box f to about
  0.6 per cent of its maximum (`test_green_out.txt`).
* `upper.py`: h2_D on the upper cone t + r = 1 in the transverse frame of the cone; `upper_out.txt`.

Results (`upper_out.txt`): the two grids agree to about 0.5 per cent or better; the cross polarization h2_x vanishes
to rounding, so the second order stays polarized; and after the pulse has passed (t = 0.8, 0.9, where h1 has fallen
by two orders of magnitude) h2_+ and h2_tt do not decay: the second-order field carries a persistent tail, with an
almost isotropic h2_tt, the field of the energy of the wave, and a shear offset of the kind of nonlinear memory.
These are harmonic-gauge components; reading them as radiative data of the upper chart is step 3, not done here.
| `curvature.py` | second-order curvature during and after the pulse (paper v11, Section 10) |
| `memory.py`, `memory_corr.py`, `memory_norm2.py` | memory along a generator and its one-particle norm (paper v12) |
| `raymap3.py`, `raymap3_fine.py`, `raymap2.py` | narrow-beam ray map and Mobius test (paper v13) |
| `ldelay.py` | angular-momentum delay of the linear evolution; basis of the v14 correction |
