"""Shared setup + EdISS measurements for the final report (ESE 6180, Koopman Controllers).

Builds on safedmd/safedmd_pipeline.py from the team repo.
"""
import sys, time
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, sqrtm

import pathlib
REPO = str(pathlib.Path(__file__).resolve().parents[1])
sys.path.insert(0, REPO); sys.path.insert(0, REPO + "/safedmd")
import safedmd.safedmd_pipeline as sp
from safedmd.safedmd_pipeline import (System, fit_bilinear, predict, safedmd_design, safedmd_policy,
                                      certified_region, delta_phi_from_paper, DeltaPhi)

SOLVER = "barrier"


def paper_system():
    s = System("pendulum", "paper")
    s.b, s.umax = 0.01, 10.0
    s.X = np.array([[-2.0, 10.0], [-2.0, 10.0]])
    return s


def on_level_set(reg, level, n=12):
    pts = []
    for phi in np.linspace(0, 2 * np.pi, n, endpoint=False):
        d = np.array([np.cos(phi), np.sin(phi)]); lo, hi = 0.0, 5.0
        for _ in range(50):
            r = 0.5 * (lo + hi); lo, hi = (r, hi) if reg["V"](r * d) < level else (lo, r)
        pts.append(lo * d)
    return np.array(pts)


def make_kappa(sys_, des, umax=None):
    """SafEDMD law (19). umax=None -> sys_.umax (physical clip); for the EdISS analysis we use a loose
    guard of 100 so the controller is the one the SDP certifies (|u| reaches ~37 on the certified set)."""
    mu = safedmd_policy(sys_, des); um = sys_.umax if umax is None else umax
    return lambda x: float(np.clip(mu(x), -um, um))


def F_true(sys_, kappa, x):
    return sys_.step(x, kappa(x))


def F_hat(sys_, model, kappa, x):
    z = sys_.lift(x); u = kappa(x)
    zp = predict(model, z[None, :], np.array([u]))[0]
    return zp[:2]                                       # P_x: first two observables are (theta, omega)


def rollout_pair(sys_, model, kappa, x0, T):
    """True closed loop x_t, learned closed loop xh_t (same x0), and mismatch w_t = F(x_t) - Fhat(x_t)."""
    x, xh = x0.copy(), x0.copy()
    X, XH, W, U = [x], [xh], [], []
    for _ in range(T):
        u = kappa(x)
        xn = sys_.step(x, u)
        W.append(xn - F_hat(sys_, model, kappa, x)); U.append(u)
        xh = F_hat(sys_, model, kappa, xh)
        x = xn
        X.append(x); XH.append(xh)
    return np.array(X), np.array(XH), np.array(W), np.array(U)


def jac(fun, x, e=1e-6):
    J = np.zeros((2, 2))
    for i in range(2):
        d = np.zeros(2); d[i] = e
        J[:, i] = (fun(x + d) - fun(x - d)) / (2 * e)
    return J


def ediss_constants(sys_, model, kappa, pts, n=41):
    """(C, rho) for the learned loop Fhat_kappa on sampled states `pts` via a constant contraction metric M:
    rho = max_x ||M^1/2 J(x) M^-1/2||_2,  C = sqrt(cond M).  Grid search over M = [[1, b sqrt(c)], [., c]]
    for the M with the smallest deviation gain C/(1-rho)."""
    fh = lambda x: F_hat(sys_, model, kappa, x)
    Js = np.array([jac(fh, x) for x in pts])
    J0 = jac(fh, np.zeros(2))
    best = None
    for lc in np.linspace(-3, 3, n):
        for b in np.linspace(-0.99, 0.99, n):
            c = 10 ** lc; M = np.array([[1, b * np.sqrt(c)], [b * np.sqrt(c), c]])
            Mh = np.real(sqrtm(M)); Mhi = np.linalg.inv(Mh)
            rho = np.max(np.linalg.norm(np.einsum('ij,njk,kl->nil', Mh, Js, Mhi), ord=2, axis=(1, 2)))
            ev = np.linalg.eigvalsh(M); C = np.sqrt(ev[-1] / ev[0])
            if rho < 1 and (best is None or C / (1 - rho) < best[2]):
                best = (C, rho, C / (1 - rho), M)
    sr_hat = max(abs(np.linalg.eigvals(J0)))
    sr_true = max(abs(np.linalg.eigvals(jac(lambda x: F_true(sys_, kappa, x), np.zeros(2)))))
    if best is None:
        return dict(C=np.nan, rho=np.nan, gain=np.inf, sr_hat=sr_hat, sr_true=sr_true)
    return dict(C=best[0], rho=best[1], gain=best[2], M=best[3], sr_hat=sr_hat, sr_true=sr_true)


def sample_set(sys_, reg, n=3000, seed=1, box=None):
    rng = np.random.default_rng(seed)
    (a0, a1), (b0, b1) = box if box is not None else sys_.X
    out = []
    while sum(len(o) for o in out) < n:
        P = np.c_[rng.uniform(a0, a1, 200000), rng.uniform(b0, b1, 200000)]
        out.append(P[reg["V"](P) <= reg["c_star"]])
    return np.concatenate(out)[:n]


def error_on_set(sys_, model, pts, seed=2):
    """c_x, c_u measured on given states (report Sec. 5.4 definition)."""
    Z = sys_.lift(pts); nz = np.linalg.norm(Z, axis=1)
    e0 = sys_.lift(sys_.step(pts, 0.0)) - predict(model, Z, np.zeros(len(pts)))
    cx = np.max(np.linalg.norm(e0, axis=1) / nz)
    Ut = np.random.default_rng(seed).uniform(-sys_.umax, sys_.umax, len(pts))
    eu = sys_.lift(sys_.step(pts, Ut)) - predict(model, Z, Ut)
    cu = np.max(np.linalg.norm(eu, axis=1) / np.abs(Ut))     # plain ratio ||eps||/||u|| (report def.)
    cu_sub = np.max(np.maximum(np.linalg.norm(eu, axis=1) - cx * nz, 0) / np.abs(Ut))
    return cx, cu, cu_sub


def evaluate(sys_, model, kappa, reg, starts, T=1500, set_pts=None):
    """All Section 5.4 metrics for one (model, controller)."""
    runs = [rollout_pair(sys_, model, kappa, x0, T) for x0 in starts]
    conv = np.mean([np.linalg.norm(X[-1]) < 1e-2 for X, *_ in runs])
    mono = np.mean([np.all(np.diff(reg["V"](X)) <= 1e-12) for X, *_ in runs])
    if set_pts is None:
        set_pts = sample_set(sys_, reg, 1500)
    ed = ediss_constants(sys_, model, kappa, set_pts)
    C, rho = ed["C"], ed["rho"]
    gam, dev, bnd_sup, bnd_sum, wsup = [], [], [], [], []
    for X, XH, W, U in runs:
        nx = np.linalg.norm(X[:-1], axis=1); nw = np.linalg.norm(W, axis=1)
        m = nx > 1e-4
        gam.append(np.max(nw[m] / nx[m]))
        dv = np.linalg.norm(X - XH, axis=1)
        bs = np.zeros(len(X))
        for t in range(1, len(X)):
            bs[t] = rho * bs[t - 1] + C * nw[t - 1]
        dev.append(dv.max()); bnd_sum.append(bs.max()); wsup.append(nw.max())
        bnd_sup.append(C / (1 - rho) * nw.max())
    gamma = max(gam)
    # on-policy vs training error (relative lifted one-step error)
    Xv = np.concatenate([X[:-1] for X, *_ in runs]); Uv = np.concatenate([U for *_, U in runs])
    keep = np.linalg.norm(Xv, axis=1) > 1e-3
    Xv, Uv = Xv[keep], Uv[keep]
    rel_on = rel_err(sys_, model, Xv, Uv)
    return dict(conv=conv, mono=mono, C=C, rho=rho, gain=ed["gain"], sr_hat=ed["sr_hat"], sr_true=ed["sr_true"],
                gamma=gamma, small_gain=rho + C * gamma, wsup=max(wsup), dev=max(dev),
                bound_sup=max(bnd_sup), bound_sum=max(bnd_sum),
                ratio_sup=max(bnd_sup) / max(dev), ratio_sum=max(bnd_sum) / max(dev),
                rel_on=rel_on, runs=runs, Xv=Xv, Uv=Uv)


def rel_err(sys_, model, X, U):
    Z = sys_.lift(X)
    e = sys_.lift(sys_.step(X, U)) - predict(model, Z, U)
    return np.linalg.norm(e, axis=1) / np.linalg.norm(Z, axis=1)
