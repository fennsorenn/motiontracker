"""Small box-constrained damped Gauss-Newton solver with numeric Jacobians, batched over the perturbations."""

import numpy as np


def solve(res, x0, lo, hi, iters=8, lam=1e-3, eps=1e-4, rtol=0.0):
    """Minimise |res(x)|^2 over lo <= x <= hi. res: (B, n) -> (B, m). Returns (x, final residual).
    rtol: stop once an iteration lowers the cost by less than this fraction."""
    x = np.clip(np.asarray(x0, float), lo, hi)
    n = len(x)
    E = np.eye(n) * eps
    r = res(x[None])[0]
    cost = r @ r
    for _ in range(iters):
        R = res(np.concatenate([x[None], x[None] + E]))
        r = R[0]
        Jm = (R[1:] - r).T / eps  # (m, n)
        A = Jm.T @ Jm
        g = Jm.T @ r
        improved = False
        for _ in range(4):
            dx = -np.linalg.solve(A + lam * (np.diag(np.diag(A)) + 1e-9 * np.eye(n)), g)
            xn = np.clip(x + dx, lo, hi)
            rn = res(xn[None])[0]
            cn = rn @ rn
            if cn < cost:
                gain = (cost - cn) / max(cost, 1e-12)
                x, r, cost = xn, rn, cn
                lam = max(lam * 0.3, 1e-7)
                improved = True
                break
            lam *= 10
        if not improved or np.abs(dx).max() < 1e-5 or gain < rtol:
            break
    return x, r
