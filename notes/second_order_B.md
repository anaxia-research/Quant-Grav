# The second-order scattering B: status

The finiteness test of the paper at second order (Proposition "Second order under refinement" and its
corollary on classical scattering) needs one object: the second-order classical scattering

    B(u, w) = (1/2) d^2 Phi_0 (u, w),

the quadratic part of the map from the radiation on the lower boundary of the diamond to the data on
the upper boundary. Condition (b) for n = 1 asks that B(u, w) have finite one-particle norm; for n = 2
that the pair-creating part of Z -> B(u, Z) be Hilbert-Schmidt (Shale's condition at first order).
B has not been computed. This note records how far the reduction goes.

## Polarized axisymmetric reduction (D = 4)

With a hypersurface-orthogonal axial Killing field,

    g = e^{2U} dphi^2 + e^{-2U} h_ab dx^a dx^b,    R_ab(h) = 2 d_a U d_b U,    box_h U = 0.

Flat space is U_0 = log rho, h_0 = rho^2 (-dt^2 + drho^2 + dz^2). Writing U = log rho + u, h = h_0 + k,
the linearized equation for k is

    dR_ab[k] = (2/rho) (delta_a^rho d_b u + d_a u delta_b^rho),

which is not zero. So the quotient metric responds already at first order in u, and the second-order
field u_2 is sourced by terms k d u. The expectation that the polarized sector is linear at second
order (true for cylindrical Einstein-Rosen waves, where the orbit area is a harmonic function) is
false for axisymmetric data in a diamond: the singular background term log rho couples u to k.

## What computing B requires

1. Solve the first-order system (u, k) in the flat diamond from lower-cone data, with regularity on the
   axis rho = 0 (u and k must combine into a smooth 4-metric there).
2. Solve the second-order equation for u_2 with source quadratic in (u, k), with zero data on the lower
   boundary, up to the upper cone and the upper cap.
3. Read u_2 on the upper boundary in the area gauge and the upper chart; by the paper's Proposition on
   the upper data this chart exists for radiation vanishing near the upper tip, not on a ball.
4. Evaluate the conditions: the one-particle norm of B(u, w) and the Hilbert-Schmidt norm of the
   pair-creating part of B(u, .), as sums over modular frequencies and angular momenta.

Step 4 has a structural risk: any part of B(u, .) that acts by multiplication along each generator
(local in the generator label, as the focusing along null generators is) is not Hilbert-Schmidt,
because each of the infinitely many angular modes contributes the same amount. Whether such parts
cancel between the lower and upper boundaries is the decisive question; it is not settled here.

## Step 2 done (scripts/second_order)

For Teukolsky's even-parity l = 2, m = 0 wave (polarized, axisymmetric) the exact second-order source of the reduced
Einstein equations in harmonic gauge was computed by automatic differentiation, and the second-order field generated
inside the flat diamond (zero data on the lower boundary) was evaluated on the upper cone by the retarded integral.
Grids of spacing 0.02 and 0.01 agree to about 0.5 per cent. The cross polarization vanishes to rounding. After the
pulse has passed, h2_+ and h2_tt do not decay (a shear offset of nonlinear-memory type and the nearly isotropic field
of the energy of the wave). Logs: `scripts/logs/second_order_*.log`.

Next: step 3, reading these harmonic-gauge components as radiative data of the upper chart (area gauge, quadratic
chart corrections), and step 4, the one-particle and Hilbert-Schmidt norms.

## Curvature of the tail (scripts/second_order/curvature.py)

Where h1 has died out, the second-order curvature is gauge invariant up to first-order terms. After the pulse
the curvature of h2 falls by a factor of about 330 while h2 only halves, to the level of the first-order
remainder: the persistent tail is, within accuracy, curvature free (a change of coordinates, plus possibly a
memory offset). The open point is whether a memory offset survives into the radiative data; if it persists to
the upper tip its one-particle norm diverges logarithmically in the infrared. Log:
`scripts/logs/second_order_curvature_out.log`.

## Memory along a generator and the Hilbert-Schmidt criterion (paper version 12)

`memory.py`, `memory_corr.py`, `memory_norm2.py`: the second-order radiative curvature along one generator of the
upper cone (deflected generator, transported frame, exact first-order corrections), integrated through the shear
equation of the converging cone to the offset X of the conformal metric of the cuts. First order: the offset
returns to zero within accuracy (-0.11 against a peak of 4.06). Second order: -736 at the cap, driven by the
curvature of the wave's energy and amplified by the cone. If it persists to the upper tip, the chiral
one-particle norm diverges logarithmically in the infrared.
Paper Lemma 10.57: an operator acting on each generator separately is never Hilbert-Schmidt; so second-order
finiteness requires the generator-local parts of the pair-creating operator to cancel between the boundaries.

## Narrow beams (paper version 13)

`raymap3.py`: the first-order change delta(v) of the map from the lower to the upper area coordinate along the
ingoing null rays, by exact null geodesics in eta + e u (Teukolsky wave), diamond centred off the wave's axis.
Zeroth order to 3e-8; stable to 5e-7 under halving step and e. On two generators delta is far from Mobius
(non-Mobius part 0.088 of 0.192, and 0.078 of 0.099). With the proved Lemma 10.59 (only Mobius reparametrizations
commute with the vacuum complex structure) and Lemma 10.57 (generator-local operators are never Hilbert-Schmidt),
this indicates, under the assumptions stated in the paper's Remark 10.60, that the loop with two exchanged modes
diverges at second order, through the sum over generators.

## Correction (paper version 14)

The version-13 conclusion that the pair-creating part fails the Hilbert-Schmidt test is WITHDRAWN. The test of
Lemma 10.57 uses variations concentrated in angle with a fixed profile along the generators; in the linear
evolution the angular momentum L is delayed in modular time by 2 log L + c(w) (`ldelay.py`), so such variations are
not carried by the ingoing rays of `raymap3.py`, which describe high frequency along the generators.
Proved in v14: a multiplication cannot cancel a non-Mobius reparametrization (Lemma 10.60), and a corner
counterterm (e.g. proportional to the area) can absorb only divergences proportional to <phi, psi> (Prop. 10.62).
Second-order finiteness is open.

## The vertex near the cones (paper version 15)

* Conformal weights (Prop. 10.63, proved): in the frame R x H^3, a dimensionless cubic coupling carries Omega,
  a coupling of dimension of length and the cubic vertex of gravity carry Omega^{-1}, which does not vanish at
  the cones.
* Model A (`scripts/model/`): for lambda phi^3 the pair-creating weights I_L decay as L^-4 on two grids and the
  second-order Hilbert-Schmidt test passes; for kappa phi (d phi)^2 the vertex weight stays O(1) out to the cones
  and the amplitudes need a regulator there.
* Focusing (Prop. 10.64, proved): with the Minkowski vacuum, the area gauge gives on each cone a generator-local
  operator with nonzero pair-creating part.
* Not done: the gravitational computation with master functions; whether the generator-local parts cancel.

## Regulator cost (paper version 16)

With a smooth regulator at hyperbolic distance rho_c from the centre (`scripts/model/scalar_model_reg.py`), the
model amplitudes are well defined (grid independent). HS^2 = sum_L (2L+1) I_L (`reg_hs.py`):

| rho_c | phi^3 | phi (d phi)^2 | / e^{2 rho_c} |
|---|---|---|---|
| 3 | 0.0200 | 8.37 | 0.0207 |
| 4 | 0.0211 | 63.8 | 0.0214 |
| 5 | 0.0212 | 474 | 0.0215 |
| 6 | 0.0211 | 3491 | 0.0214 |

The dimensionless coupling converges; the coupling with gravity's conformal weight grows as e^{2 rho_c}, i.e. as
A/delta^2 with delta ~ 2R e^{-rho_c} the distance of the regulator from the corner: an area-law quadratic
divergence that a corner counterterm cannot absorb (Prop. 10.62). The gravitational spin-2 computation is not done.

## Toward the gravitational test: spin-2 modes (milestone 1)

`scripts/spin2/`: exact linearized-gravity solutions of arbitrary angular momentum in harmonic gauge,
h = W d d psi (gravitational Hertz potential; W a constant Weyl-type tensor, psi the conformal image of an exact
modular scalar mode). Verified to rounding (relative 1e-14 to 1e-17) at l = 2, 5, 10, 50, 200.
Remaining for milestone 1: modular-frequency projection on the cone data; separation of l-2, l, l+2.
Then milestone 2: the cubic Einstein vertex between the background wave and these modes (the source code of
`scripts/second_order/source2.py` applies), and milestone 3: the regulated pair-creation sum for gravity.

### Paper version 17
The spin-2 milestone is now in the paper as Lemma 10.67 (Hertz potentials in harmonic gauge, with proof and the
check table up to l = 200) and Remark 10.68 (status of the gravitational computation: modular projection,
angular separation, cubic Einstein vertex and regulated sum still to do). PDF and hostile-referee report in `paper/`.

### Paper version 18: modular projection (milestone 1 complete for the Weyl field)
The static-frame Weyl scalar of each constant-W mode is exactly a sum of seven modular exponentials
e^{k tau} e^{+-i w tau}, k = -3..3; the real-frequency part is k = 0 and solves the equations by itself
(Lemma 10.69). Its spin-weighted harmonic content is j = max(2, l-2)..l+2 with one radial function per (w, j)
(l = 2, 5, 10, 20). Next: metric reconstruction of the projected modes, then the cubic vertex.

### Paper version 19: correction of the radial start, regularity at the centre
The v17-v18 radial solver started with a WKB slope that admixed the singular solution rho^-l. Fixed (regular series);
all spin-2 tables rerun, no conclusion changed. With the fix the k = 0 parts are regular at rho = 0 (l = 2).
Corrected from v18: components outside l-2..l+2 are below 3e-7 (not 1e-8), and completeness of the family is not proved.
Metric reconstruction (`scripts/spin2/reconstruct.py`) does NOT pass its test yet (relative errors 0.2 to 12); it is the
open first step of milestone 2.
