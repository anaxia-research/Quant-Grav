# Milestone 1: spin-2 modes of arbitrary angular momentum (harmonic gauge)

h_{mu nu} = W_{mu a nu b} d^a d^b psi, W a constant Weyl-type tensor, psi a scalar wave: symmetric, transverse,
traceless, box h = 0, so an exact linearized vacuum solution in harmonic gauge (gravitational Hertz potential).
psi = conformal image of the exact modular modes on R x H^3, so h has angular momentum l - 2 .. l + 2.
Verified (spin2_out.txt) at l = 2 and 5: linearized Ricci ~ 1e-13 of the scale, transverse, traceless.
Open for milestone 2: (i) high l needs chi_{w l} from the radial ODE instead of nested derivatives;
(ii) h is not a modular eigenmode (constant W is not invariant under the modular flow), so the modular-frequency
projection must be done on the cone data; (iii) separating the l +- 2 components.

## High angular momentum (spin2_highl.py)

chi_{w l} is taken from the radial equation (segment-rescaled DOP853 integration, then normalized), and made
differentiable to all orders by custom JVPs that use the radial equation itself. Checks at points where the
modes live (rho near arcsinh(l/w) + 0.7), relative to the scale of each quantity (spin2_highl_out.txt):

| l | box psi | linearized Ricci of h | div h | tr h |
|---|---|---|---|---|
| 10 | 3.2e-16 | 3.3e-16 | 3.0e-16 | 1.6e-16 |
| 50 | 5.4e-16 | 4.1e-16 | 4.5e-16 | 1.4e-16 |
| 200 | 9.5e-15 | 7.6e-16 | 5.2e-16 | 1.3e-16 |

Item (i) of milestone 1 is done. Items (ii) modular-frequency projection and (iii) separation of l-2, l, l+2 remain.

## Modular frequency and angular separation (modular.py, fitk.py, project.py)

Static frame: the linearized Weyl tensor of h in the flat orthonormal frame along (tau, rho, theta, phi), times
Omega^2 (its conformal weight); there the modular flow is tau-translation. Psi0 = C(l,m,l,m).

1. Exact modular structure (fitk_out.txt): along the flow, Psi0 of a constant-W mode built on a frequency-w scalar is
   exactly sum_{k=-3}^{3} e^{k tau}(a_k cos w tau + b_k sin w tau): held-out error 1e-15 with |k| <= 3, coefficients
   for |k| = 4, 5 at 1e-10 of the others; |k| <= 2 fails (1e-3). So these modes have modular frequencies
   +-w - i k, k = -3..3; only k = 0 is a real frequency, and the k != 0 parts grow like e^{|k| tau} toward the tips
   (not normalizable). The real-frequency projection is the k = 0 term; it solves the field equations by itself
   (the static equations are tau-invariant and the exponentials are linearly independent).
2. Angular separation of the k = 0, e^{-i w tau} part in spin-weighted harmonics 2Y_jm (project_l*_out.txt), w = 1.5,
   two W seeds, rho = 0.8, 1.4, 2.0, 2.6:
   - fit residual <= 5e-14, Parseval defect <= 7e-12 (harmonic orthonormality <= 6e-10 at l = 20);
   - only j = max(2, l-2) ... l+2 present; all other j below 3e-7 relative (attributed to interpolation of chi);
   - one radial function per (w, j): c_jm(rho)/c_jm(0.8) agrees over all m and both seeds to 1e-7 to 2e-6.
   Done for l = 2, 5, 10, 20.
Milestone 1 is complete for the Weyl scalar. Open for milestone 2: the metric perturbation of the projected mode in
a gauge suited to the vertex (the projection above is of the gauge-invariant Weyl field).

## Correction (paper v19): radial start value

The first version of spin2_highl.py started the radial equation with the WKB slope sqrt(V - w^2), which admixes the
singular solution rho^-l; near the centre the curvature then grew like rho^-7 for l = 2. It now starts on the regular
series rho^(l+1)(1 + a rho^2 + b rho^4). centre_test.py compares the old table (spin2_highl_old.py), the new one and
the closed form: with the regular start the k = 0 and k != 0 parts both have finite limits at rho = 0
(centre_test_out.txt). All tables above were rerun; no conclusion changed. Completeness of the mode family is not proved.

## Unfinished: metric reconstruction (reconstruct.py)

Radial-gauge reconstruction h = -2 int lam(1-lam) R0(lam x) x x. NOT yet passing: the linearized Riemann tensor of h
misses R0 by relative errors 0.2 to 12 at the test points (reconstruct_l2_out.txt). Do not use its output.
