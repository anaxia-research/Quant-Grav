"""Static large data: causal diamonds in the Schwarzschild exterior (v8, Proposition prop:static, computer check).

Isotropic coordinates, M = 1:  g = -N^2 dt^2 + psi^4 |dx|^2,  N = (1 - 1/(2 rho))/(1 + 1/(2 rho)),  psi = 1 + 1/(2 rho).
Null geodesics project to rays of the optical metric h = n^2 |dx|^2, n = psi^2 / N, and t equals optical length.
The corner S is the coordinate sphere |x - c| = a in the slice t = 0, with c on the x-axis; the problem is
axisymmetric, so rays from S stay in meridian planes.  We trace the inward normal rays of S in a meridian half
plane, find the first optical length tau_* at which the wavefront develops a caustic (Jacobian or axis distance
vanishing) or stops being embedded, and take the caps at t = +-T with T = 0.9 tau_*.  For t up to T the inward
fronts are embedded and nested, which is what the regularity conditions ask (Proposition prop:static).
Size of the datum: max over the diamond of (tidal eigenvalue 2M/r^3) x (proper radius of the ball)^2, and the
ratio of the lapse across the ball.
"""
import numpy as np
from scipy.integrate import solve_ivp

def n_of(rho):
    psi = 1 + 0.5 / rho
    N = (1 - 0.5 / rho) / psi
    return psi**2 / N

def grad_log_n(x, y):
    rho = np.hypot(x, y)
    h = 1e-6 * rho
    dl = (np.log(n_of(rho + h)) - np.log(n_of(rho - h))) / (2 * h)
    return dl * x / rho, dl * y / rho

def rhs(tau, z):
    # optical-length parametrization: x' = u (unit Euclidean direction)/n, u' = (grad log n - (u.grad log n) u)/n
    x, y, ux, uy = z
    n = n_of(np.hypot(x, y))
    gx, gy = grad_log_n(x, y)
    dot = ux * gx + uy * gy
    return [ux / n, uy / n, (gx - dot * ux) / n, (gy - dot * uy) / n]

def areal(rho):
    return rho * (1 + 0.5 / rho)**2

def front(c, a, taus, m=721):
    th = np.linspace(0, np.pi, m)
    X = np.zeros((len(taus), m)); Y = np.zeros((len(taus), m))
    for j, t in enumerate(th):
        x0, y0 = c + a * np.cos(t), a * np.sin(t)
        sol = solve_ivp(rhs, (0, taus[-1]), [x0, y0, -np.cos(t), -np.sin(t)], t_eval=taus, rtol=1e-10, atol=1e-12)
        if sol.status != 0 or sol.y.shape[1] < len(taus):
            k = sol.y.shape[1]
            X[:k, j], Y[:k, j] = sol.y[0], sol.y[1]; X[k:, j] = np.nan; Y[k:, j] = np.nan
        else:
            X[:, j], Y[:, j] = sol.y[0], sol.y[1]
    return th, X, Y

def first_caustic(c, a, taumax, nt=400):
    taus = np.linspace(0, taumax, nt + 1)
    th, X, Y = front(c, a, taus)
    sgn = None
    for i in range(1, nt + 1):
        x, y = X[i], Y[i]
        if np.any(~np.isfinite(x)):
            return taus[i - 1], (th, X[:i], Y[:i], taus[:i])
        dx, dy = np.gradient(x, th), np.gradient(y, th)
        tx, ty = X[i] - X[i - 1], Y[i] - Y[i - 1]
        J = dx * ty - dy * tx            # Jacobian of (theta, tau) -> (x, y)
        inner = slice(5, len(th) - 5)
        if sgn is None:
            sgn = np.sign(np.median(J[inner]))
        if np.any(sgn * J[inner] <= 0) or np.any(y[inner] <= 1e-9) or np.any(np.hypot(x, y) < 0.5 + 1e-3):
            return taus[i - 1], (th, X[:i], Y[:i], taus[:i])
        # embeddedness of the front: no self-intersection in the half plane (check monotone arc-angle about centroid)
    return taumax, (th, X, Y, taus)

def report(c, a):
    rho_in = c - a
    tau_star, (th, X, Y, taus) = first_caustic(c, a, taumax=8 * a * n_of(c))
    T = 0.9 * tau_star
    # proper radius of the ball along the axis (average of the two sides) and tidal field over the diamond
    s = np.linspace(-a, a, 2001)
    prop = np.trapezoid((1 + 0.5 / np.abs(c + s))**2, s) / 2
    keep = taus <= T
    rho_pts = np.hypot(X[keep], Y[keep]).ravel()
    rho_pts = rho_pts[np.isfinite(rho_pts)]
    rmin = areal(rho_pts.min())
    tidal = 2 / rmin**3
    N = lambda r: (1 - 0.5 / r) / (1 + 0.5 / r)
    return dict(c=c, a=a, rho_range=(round(rho_in, 3), round(c + a, 3)), areal_r_min_in_ball=round(areal(rho_in), 3),
                tau_star=round(tau_star, 4), T_cap=round(T, 4), proper_radius=round(prop, 4),
                size=round(tidal * prop**2, 4), lapse_ratio=round(N(c + a) / N(rho_in), 3))

if __name__ == "__main__":
    for c, a in ((20.0, 2.0), (6.0, 2.0), (3.0, 1.5), (2.0, 1.2), (1.5, 0.85)):
        print(report(c, a), flush=True)


def simple_and_nested(c, a, T, k=12):
    """Fronts at k optical lengths in (0, T]: each closed front (meridian curve + mirror) is a simple curve, and each
    lies strictly inside the previous one."""
    from matplotlib.path import Path
    taus = np.linspace(0, T, k + 1)
    th, X, Y = front(c, a, taus, m=361)
    def closed(i):
        x = np.r_[X[i], X[i][::-1][1:-1]]; y = np.r_[Y[i], -Y[i][::-1][1:-1]]
        return np.c_[x, y]
    def simple(P):
        A = P; B = np.roll(P, -1, axis=0)
        n = len(P)
        def cross(o, p, q):
            return (p[..., 0] - o[..., 0]) * (q[..., 1] - o[..., 1]) - (p[..., 1] - o[..., 1]) * (q[..., 0] - o[..., 0])
        for i in range(n):
            j = np.arange(i + 2, n if i > 0 else n - 1)
            if len(j) == 0:
                continue
            d1 = cross(A[i], B[i], A[j]); d2 = cross(A[i], B[i], B[j])
            d3 = cross(A[j], B[j], A[i][None]); d4 = cross(A[j], B[j], B[i][None])
            if np.any((d1 * d2 < 0) & (d3 * d4 < 0)):
                return False
        return True
    ok_simple = all(simple(closed(i)) for i in range(k + 1))
    ok_nested = all(Path(closed(i - 1)).contains_points(closed(i)).all() for i in range(1, k + 1))
    return ok_simple, ok_nested


if __name__ == "__main__":
    print("embedded and nested fronts up to the caps:")
    for c, a in ((20.0, 2.0), (6.0, 2.0), (3.0, 1.5), (2.0, 1.2), (1.5, 0.85)):
        r = report(c, a)
        print(c, a, simple_and_nested(c, a, r["T_cap"]), flush=True)
