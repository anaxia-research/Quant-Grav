"""Model A: pair creation at second order for a conformally coupled scalar in the diamond, in the conformal frame
R x H^3 (g_flat = Omega^2 g_hat, Omega = 1/(cosh t + cosh rho), phi = Omega^{-1} phi_hat).
Background: spherically symmetric wave u_hat = [g(t+rho) - g(t-rho)]/sinh rho (exact).  Modes:
phi_hat = e^{-i w t} chi_{w l}(rho)/sinh(rho) Y_lm / sqrt(2w), chi'' = (l(l+1)/sinh^2 - w^2) chi, delta-normalized.
Pair-creation amplitude for the operator T_u = (second variation of the cubic vertex at u):
  (a) lambda phi^3            -> vertex density Omega * phi_hat^3        (dimensionless coupling)
  (b) kappa phi (d phi)^2      -> Omega^{-1} phi_hat (D phi_hat)^2, D = d - (d log Omega)   (coupling of dimension length)
beta_l(w, w') = int dt drho sinh^2 rho * 3V(u_hat, A, B),  A, B positive-frequency modes conjugated (e^{+iwt}).
I_l = int int |beta_l|^2 dw dw' ;  Hilbert-Schmidt norm^2 = sum_l (2l+1) I_l."""
import sys, os, numpy as np
RC = float(os.environ.get('RC', '1e9')); WR = 0.3
from scipy.integrate import solve_ivp
S = 0.5
def g(x): return np.exp(-x**2 / (2 * S**2))
def gp(x): return -x / S**2 * g(x)
rho = np.linspace(1e-3, 18.0, 7201); drho = rho[1] - rho[0]
t = np.linspace(-26, 26, 5201); dt = t[1] - t[0]
W = np.arange(0.25, 4.01, 0.25)                      # modular frequencies
svals = np.round(np.add.outer(W, W), 6); sgrid = np.unique(svals)
E = np.exp(1j * np.outer(sgrid, t)) * dt                 # [ns, nt]
FT = {k: np.zeros((len(sgrid), len(rho)), complex) for k in ('G1','G2','G3','G4','G5','G6','G7','G8','G9','H')}
for c0 in range(0, len(rho), 400):
    rr = rho[c0:c0 + 400]
    T, R = np.meshgrid(t, rr, indexing='ij')
    den = np.cosh(T) + np.cosh(R)
    Om = 1 / den; Lt = -np.sinh(T) / den; Lr = -np.sinh(R) / den
    sh = np.sinh(R)
    u = (g(T + R) - g(T - R)) / sh
    u_t = (gp(T + R) - gp(T - R)) / sh
    u_r = (gp(T + R) + gp(T - R)) / sh - u * np.cosh(R) / sh
    Ut = u_t - u * Lt; Ur = u_r - u * Lr
    Ominv = den
    reg = 1 / (1 + np.exp(np.clip((R - RC) / WR, -50, 50)))
    funcs = {'G1': Ominv * u, 'G2': Ominv * u * Lt, 'G3': Ominv * u * Lt**2, 'G4': Ominv * u * Lr, 'G5': Ominv * u * Lr**2,
             'G6': Ominv * Ut, 'G7': Ominv * Ut * Lt, 'G8': Ominv * Ur * Lr, 'G9': Ominv * Ur, 'H': Om * u}
    funcs = {k: v * reg for k, v in funcs.items()}
    for k, v in funcs.items():
        FT[k][:, c0:c0 + 400] = E @ v
sidx = {s: i for i, s in enumerate(sgrid)}

def modes(l):
    """chi_{w l}(rho) and chi' on the grid, delta-normalized (asymptotic amplitude sqrt(2/pi))."""
    out, outp = [], []
    for w in W:
        # start where the centrifugal barrier dominates, on the decaying-inward (regular) solution
        r0 = max(1e-3, np.arcsinh(np.sqrt(l * (l + 1)) / (w * 40.0)))
        V0 = l * (l + 1) / np.sinh(r0)**2 - w**2
        y0 = [1e-30, 1e-30 * np.sqrt(V0)]
        f = lambda r, y: [y[1], (l * (l + 1) / np.sinh(r)**2 - w**2) * y[0]]
        sol = solve_ivp(f, (r0, rho[-1]), y0, t_eval=rho[rho >= r0], rtol=1e-10, atol=1e-300, method='DOP853')
        c = np.zeros_like(rho); cp = np.zeros_like(rho)
        c[rho >= r0] = sol.y[0]; cp[rho >= r0] = sol.y[1]
        k = -200
        A = np.sqrt(c[k:]**2 + (cp[k:] / w)**2).mean()
        out.append(c / A * np.sqrt(2 / np.pi)); outp.append(cp / A * np.sqrt(2 / np.pi))
    return np.array(out), np.array(outp)

def betas(l):
    chi, chip = modes(l)
    sh = np.sinh(rho)
    a = chi / sh / np.sqrt(2 * W)[:, None]                          # radial part of A (without e^{iwt})
    ap = (chip / sh - chi * np.cosh(rho) / sh**2) / np.sqrt(2 * W)[:, None]
    nW = len(W)
    B3 = np.zeros((nW, nW), complex); Bd = np.zeros((nW, nW), complex)
    for i in range(nW):
        for j in range(nW):
            s = W[i] + W[j]; q = sidx[round(s, 6)]
            G = {k: v[q] for k, v in FT.items()}
            ab = a[i] * a[j]; apbp = ap[i] * ap[j]; mix = ap[i] * a[j] + a[i] * ap[j]
            integ = (ab * ((W[i] * W[j] + l * (l + 1) / sh**2) * G['G1'] + 1j * s * G['G2'] - G['G3'] + G['G5'])
                     + apbp * G['G1'] - mix * G['G4']
                     + ab * (-1j * s * G['G6'] + 2 * G['G7'] - 2 * G['G8']) + mix * G['G9'])
            Bd[i, j] = np.sum(sh**2 * integ) * drho
            B3[i, j] = 3 * np.sum(sh**2 * ab * G['H']) * drho
    dw = W[1] - W[0]
    return np.sum(np.abs(B3)**2) * dw**2, np.sum(np.abs(Bd)**2) * dw**2

if __name__ == "__main__":
    print(" l      I_l (phi^3, dimensionless)    I_l (phi (d phi)^2, length-dimension coupling)")
    for l in [int(x) for x in os.environ.get('LS', '1 2 4 8 16 32 64 128').split()]:
        i3, idr = betas(l)
        print(f"{l:4d}   {i3: .4e}                     {idr: .4e}", flush=True)
