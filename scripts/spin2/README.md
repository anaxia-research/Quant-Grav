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
| 10 | 6.4e-16 | 3.1e-16 | 3.4e-16 | 8.0e-17 |
| 50 | 7.6e-16 | 4.3e-16 | 2.2e-16 | 1.2e-16 |
| 200 | 9.9e-15 | 8.7e-16 | 6.2e-16 | 3.9e-17 |

Item (i) of milestone 1 is done. Items (ii) modular-frequency projection and (iii) separation of l-2, l, l+2 remain.
