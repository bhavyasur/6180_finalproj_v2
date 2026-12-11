"""
DAgger refitting of the SafEDMD surrogate

overview:
    learner  = bilinear EDMD surrogate (and the SafEDMD controller built on it)
    expert   = true pendulum: it labels any (x, u) the closed loop visits with the measured successor x+
    loop     : fit -> design -> roll out true system -> label the visited (x, u) -> aggregate -> refit

helpful notes:
  * u is NOT clipped to [-10, 10] in rollouts: controller's input distribution is part of deployment 
    distribution. A large guard |u| <= u_guard only stops a rollout that runs into pole of the rational controller.
  * Exploration noise u = mu(x) + sigma * eps (DART-style) keeps the closed-loop regressors having PERSISTENCE OF EXCITATION,
  otherwise they are nearly collinear
  * The initial dataset D0 (uniform on X, u in {0, ubar}) is kept in the aggregate.
"""

import numpy as np

import safedmd.safedmd_pipeline as sp
from safedmd.safedmd_pipeline import (safedmd_design, delta_phi_from_paper, certified_region)


# Data: a dataset is a dict of arrays  X (n,2) states, U (n,) inputs, Y (n,2) MEASURED successors
def initial_dataset(sys, d, noise=0.0):
    """The SafEDMD dataset D0, drawn exactly as fit_bilinear draws it (same random-number order),
    so that fit_from_data(initial_dataset(...)) reproduces fit_bilinear(...) after the same seed."""
    X0, X1 = sys.sample_X(d), sys.sample_X(d)
    Y0, Y1 = sys.step(X0, 0.0), sys.step(X1, sys.ubar)
    if noise > 0:
        Y0 = Y0 + sp.rng.uniform(-noise, noise, Y0.shape)
        Y1 = Y1 + sp.rng.uniform(-noise, noise, Y1.shape)
    return dict(X=np.vstack([X0, X1]), U=np.r_[np.zeros(d), np.full(d, sys.ubar)], Y=np.vstack([Y0, Y1]),
                source=np.zeros(2 * d, int))


def aggregate(D, Dnew, it):
    return dict(X=np.vstack([D["X"], Dnew["X"]]), U=np.r_[D["U"], Dnew["U"]], Y=np.vstack([D["Y"], Dnew["Y"]]),
                source=np.r_[D["source"], np.full(len(Dnew["U"]), it)])


def restrict(D, box):
    """Keep only the samples whose state lies in box = [[lo1, hi1], [lo2, hi2]]."""
    box = np.asarray(box, float)
    m = np.all((D["X"] >= box[:, 0]) & (D["X"] <= box[:, 1]), axis=1)
    return {k: v[m] for k, v in D.items()}


def fit_from_data(sys, D, box=None):
    """Bilinear EDMD with arbitrary inputs: one least-squares problem
           z+ = A z + B0 u + Bt (u z)      regressors [z, u, u z]
    For D0 (u in {0, ubar} only) this is exactly fit_bilinear: on u = 0 rows the model is A z, on u = ubar
    rows it is (A + ubar Bt) z + ubar B0, and those two parameter blocks decouple.
    box: if given, fit only on samples with x in box ("local DAgger")."""
    if box is not None:
        D = restrict(D, box)
    Z, Zp, U = sys.lift(D["X"]), sys.lift(D["Y"]), D["U"]
    N = Z.shape[1]
    R = np.hstack([Z, U[:, None], U[:, None] * Z])
    Th = np.linalg.lstsq(R, Zp, rcond=None)[0].T
    return Th[:, :N], Th[:, N], Th[:, N + 1:]


# Controller, batched:  u = (L P^-1 z) / (1 - L_w z / lam)
def batch_policy(sys, des):
    LPinv, Lw, lam = des["K"].ravel(), des["Lw"].ravel(), des["lam"]

    def mu(X):
        Z = sys.lift(X)
        return (Z @ LPinv) / (1.0 - (Z @ Lw) / lam)
    return mu


def rollouts(sys, des, X0, T, sigma=0.0, noise=0.0, u_guard=100.0, x_guard=10.0):
    """Run the TRUE system from every row of X0 under u = mu(x) + sigma*eps (no clipping to U).
    A trajectory stops when |u| > u_guard, ||x|| > x_guard, or u is not finite (pole of (19)).
    Returns the visited data (measured successors, for the DAgger dataset) and the trajectories."""
    mu = batch_policy(sys, des)
    n = len(X0)
    x = X0.copy()
    alive = np.ones(n, bool)
    traj = np.full((T + 1, n, 2), np.nan); traj[0] = x
    Xs, Us, Ys, Yt = [], [], [], []
    for t in range(T):
        u = mu(x) + sigma * sp.rng.standard_normal(n)
        alive &= np.isfinite(u) & (np.abs(u) <= u_guard)
        if not alive.any():
            break
        xa, ua = x[alive], u[alive]
        xn = sys.step(xa, ua)
        y = xn + (sp.rng.uniform(-noise, noise, xn.shape) if noise > 0 else 0.0)
        Xs.append(xa); Us.append(ua); Ys.append(y); Yt.append(xn)
        x = x.copy(); x[alive] = xn
        alive &= np.linalg.norm(x, axis=1) <= x_guard
        traj[t + 1, alive] = x[alive]
    cat = lambda L, s: np.concatenate(L) if L else np.zeros(s)
    return dict(X=cat(Xs, (0, 2)), U=cat(Us, (0,)), Y=cat(Ys, (0, 2)), Ytrue=cat(Yt, (0, 2)), traj=traj)


# Error constants at GIVEN states (the "expert" is queried at the states the closed loop visits)
def error_constants_at(sys, model, X, U):
    """c_x from u = 0 at the visited states, then c_u from the inputs actually applied there
    (same two-stage definition as sp.error_constants, noise-free successors)."""
    Z = sys.lift(X); nz = np.linalg.norm(Z, axis=1)
    keep = nz > 1e-8
    Z, nz, X, U = Z[keep], nz[keep], X[keep], U[keep]
    e0 = sys.lift(sys.step(X, 0.0)) - sp.predict(model, Z, np.zeros(len(X)))
    c_x = np.max(np.linalg.norm(e0, axis=1) / nz)
    eu = sys.lift(sys.step(X, U)) - sp.predict(model, Z, U)
    m = np.abs(U) > 1e-8
    c_u = np.max(np.maximum(np.linalg.norm(eu[m], axis=1) - c_x * nz[m], 0) / np.abs(U[m])) if m.any() else 0.0
    return c_x, c_u


def design(model, c, rt_pre=100.0, rz=2.5, solver="barrier", c_u=None):
    """Paper's two-step Delta_Phi + Theorem 4.1 with c_x = c and c_u = c (or c_u if given)."""
    c_u = c if c_u is None else c_u
    dphi = delta_phi_from_paper(model, c, c_u, rz=rz, rt_pre=rt_pre, solver=solver)
    if dphi is None:
        return dict(feasible=False)
    return safedmd_design(model, c, c_u, dphi, solver=solver)


RZ_GRID = (0.1, 0.5, 2.5)
RT_GRID = (10.0, 100.0, 1e4)


def design_tuned(sys, model, c, rz_grid=RZ_GRID, rt_grid=RT_GRID, solver="barrier", c_u=None):
    """The paper fixes r_z = 2.5 and calls the pre-step r~_z arbitrary. Both were tuned for one model, so
    after refitting we re-tune them: try every (r_z, r~_z) on the grid and keep the feasible design whose
    certified set {V <= c*} covers the largest part of X."""
    best, best_area = dict(feasible=False), -1.0
    for rz in rz_grid:
        for rt in rt_grid:
            des = design(model, c, rt_pre=rt, rz=rz, solver=solver, c_u=c_u)
            if des["feasible"]:
                area = certified_region(sys, des, n=101)["area_frac"]
                if area > best_area:
                    best, best_area = dict(des, rz=rz, rt_pre=rt), area
    return best


def c_tolerable(model, lo=1e-9, hi=1.0, iters=16, solver="barrier"):
    """Largest c = c_x = c_u for which LMI (17) alone is feasible (as in Section 8c). (17) is homogeneous in
    the decision variables, so this robustness margin does not depend on how Delta_Phi is scaled."""
    from safedmd.safedmd_pipeline import DeltaPhi
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        ok = safedmd_design(model, mid, mid, DeltaPhi.ball(model[0].shape[0], 1e-2), use18=False,
                            solver=solver)["feasible"]
        lo, hi = (mid, hi) if ok else (lo, mid)
    return lo


def true_input_gain(sys, e=1e-5):
    """Exact d z+/du at the origin (what B0 should be), by central differences on the true flow map."""
    x0 = np.zeros(2)
    return (sys.lift(sys.step(x0, e)) - sys.lift(sys.step(x0, -e))) / (2 * e)


def level_set_points(reg, level, n=12):
    """n points on the curve V(x) = level (bisection along rays from the origin), as in Section 8a."""
    pts = []
    for phi in np.linspace(0, 2 * np.pi, n, endpoint=False):
        d = np.array([np.cos(phi), np.sin(phi)]); lo, hi = 0.0, 5.0
        for _ in range(50):
            r = 0.5 * (lo + hi); lo, hi = (r, hi) if reg["V"](r * d) < level else (lo, r)
        pts.append(lo * d)
    return np.array(pts)


def verify_with_data(sys, model, c_x, c_u, margin=1.2, c_floor=1e-6, n_rounds=4, **kw):
    """Data-verified certificate: design with the MEASURED constants (inflated by `margin`), re-measure the
    error on the NEW certified set, and repeat until the constants used cover the constants measured.
    Returns (design, c_used, c_measured, verified)."""
    cx, cu = margin * c_x, max(margin * c_u, c_floor)
    for _ in range(n_rounds):
        des = design_tuned(sys, model, cx, c_u=cu, **kw)
        if not des["feasible"]:
            return des, (cx, cu), None, False
        reg = certified_region(sys, des)
        Xs = sys.sample_X(400000); Xs = Xs[reg["V"](Xs) <= reg["c_star"]][:5000]
        mx, mu = error_constants_at(sys, model, Xs, batch_policy(sys, des)(Xs))
        if mx <= cx and mu <= cu:
            return dict(des, reg=reg), (cx, cu), (mx, mu), True
        cx, cu = max(cx, margin * mx), max(cu, margin * mu)
    return dict(des, reg=reg), (cx, cu), (mx, mu), False


# One full DAgger run
def dagger(sys, D0, n_iter, X_init_sampler, X_eval, c_design=3e-4, n_roll=40, T=400, sigma=1.0,
           noise=0.01, u_guard=100.0, solver="barrier", c_tol=True, tune=False, fit_box=None, des_init=None,
           T_eval=1500, verbose=True):
    """Returns (records, final dataset). 
    
        Iteration i: fit on D_i, design, evaluate, roll out, aggregate.
        X_init_sampler(n) -> (n,2) start states for the DATA-COLLECTION rollouts (the deployment start distribution).
        X_eval: fixed start states used to evaluate every iteration's controller (no exploration noise).
        tune=False: paper's Delta_Phi recipe with fixed r_z = 2.5, r~_z = 100;  tune=True: design_tuned.
        fit_box: None = plain aggregation (all of D);  a box = local DAgger (fit only on samples inside it).
        des_init: controller used for data collection while no refit model is certifiable yet (e.g. the paper's).
        Two evaluations per iteration, both on the TRUE system without exploration noise:
        'fixed' : from X_eval (the same starts every iteration -> comparable across iterations)
        'self'  : from 12 points on 0.95 c* of THIS iteration's certified set -> tests this certificate's claim."""
    D, hist, des_prev = D0, [], des_init
    for it in range(n_iter + 1):
        model = fit_from_data(sys, D, box=fit_box)
        des = design_tuned(sys, model, c_design, solver=solver) if tune else design(model, c_design, solver=solver)
        rec = dict(it=it, n_data=len(D["U"]) if fit_box is None else len(restrict(D, fit_box)["U"]),
                   model=model, feasible=des["feasible"])
        if not des["feasible"]:
            if des_prev is None:
                raise RuntimeError("iteration 0 design infeasible and no des_init given")
            des = des_prev                          # keep collecting data with the last certified controller
            rec["reused_controller"] = True
        else:
            des_prev = des
        rec["des"] = des
        reg = certified_region(sys, des)
        rec.update(c_star=reg["c_star"], area_frac=reg["area_frac"], u_max_on_set=reg["u_max_on_set"], reg=reg)

        # (a) error on the certified set (uniform states inside {V <= c*}), as in Section 8c
        Xs = sys.sample_X(400000); Xs = Xs[reg["V"](Xs) <= reg["c_star"]][:5000]
        Us = batch_policy(sys, des)(Xs)
        rec["c_set"] = error_constants_at(sys, model, Xs, Us)
        # (b) error on the training distribution (uniform on X, inputs uniform on U) -- what EDMD optimizes
        rec["c_train"] = sp.error_constants(sys, model, n_test=5000)

        # (c) evaluation rollouts on the TRUE system, no exploration noise
        def evaluate(X0):
            ev = rollouts(sys, des, X0, T_eval, sigma=0.0, u_guard=u_guard)
            tr = ev["traj"]
            last = np.array([tr[np.where(np.isfinite(tr[:, k, 0]))[0][-1], k] for k in range(tr.shape[1])])
            conv = np.mean(np.linalg.norm(last, axis=1) < 1e-2)
            Vt = reg["V"](tr)
            mono = np.mean([np.all(np.diff(v[np.isfinite(v)]) <= 1e-12) for v in Vt.T])
            return ev, conv, mono
        ev, rec["conv"], rec["mono"] = evaluate(X_eval)
        rec["eval_traj"] = ev["traj"]
        _, rec["conv_self"], rec["mono_self"] = evaluate(level_set_points(reg, 0.95 * reg["c_star"]))
        # on-policy error: along the fixed evaluation trajectories (the deployment distribution)
        rec["c_onpolicy"] = error_constants_at(sys, model, ev["X"], ev["U"])
        z, zp = sys.lift(ev["X"]), sys.lift(ev["Ytrue"])
        rec["J_traj"] = np.mean(np.linalg.norm(zp - sp.predict(model, z, ev["U"]), axis=1))
        rec["u_max_rollout"] = np.max(np.abs(ev["U"])) if len(ev["U"]) else np.nan
        rec["B0_sin"] = model[1][-1]

        if c_tol:
            rec["c_tol"] = c_tolerable(model, solver=solver)
        if verbose:
            print(f"it {it}: n={rec['n_data']:6d} feas={rec['feasible']!s:5} c*={rec['c_star']:.3f} "
                  f"area={rec['area_frac']:.2%} |u|max set={rec['u_max_on_set']:5.1f} "
                  f"c_set=({rec['c_set'][0]:.1e},{rec['c_set'][1]:.1e}) "
                  f"c_onpol=({rec['c_onpolicy'][0]:.1e},{rec['c_onpolicy'][1]:.1e}) "
                  f"c_tol={rec.get('c_tol', np.nan):.1e} J={rec['J_traj']:.1e} fixed conv/mono={rec['conv']:.0%}/{rec['mono']:.0%} "
                  f"self conv/mono={rec['conv_self']:.0%}/{rec['mono_self']:.0%}")
        hist.append(rec)
        if it == n_iter:
            break
        # (d) DAgger step: roll out the TRUE system under the current controller (+ exploration), label, aggregate
        new = rollouts(sys, des, X_init_sampler(n_roll), T, sigma=sigma, noise=noise, u_guard=u_guard)
        rec["n_new"] = len(new["U"])
        D = aggregate(D, new, it + 1)
    return hist, D
