"""
closed_loop_diagnostics.py

Empirical EδISS / distribution-shift diagnostics for a Koopman (SafEDMD) closed loop.

Objects (state coordinates, single-input systems):
    true loop     F_kappa(x)    = f(x, kappa(x))
    learned loop  Fhat_kappa(x) = P_x Fhat(Phi(x), kappa(x))     (P_x = first n lifted coords)
    mismatch      w(x)          = F_kappa(x) - Fhat_kappa(x)     (evaluated on TRUE states)

What it estimates
    1. (C, rho): EISS/EδISS constants of the LEARNED loop, from pairs of simulated trajectories
    2. gamma   : proportional mismatch gain, ||w(x)|| <= gamma ||x||, on a region
    3. small-gain test: rho + C*gamma < 1  =>  ||x_t|| <= C (rho + C gamma)^t ||x_0||  (true loop)
    4. distribution shift between the training distribution and the closed-loop state distribution
    5. the deviation bound ||x_t - xhat_t|| <= sum_k C rho^(t-1-k) ||w_k||  vs the measured deviation
       and vs the naive Lipschitz bound
    6. sweeps: region size (shift beyond training box) and plant perturbation (intentional mismatch)

Everything is estimated from samples, so (C, rho, gamma) are lower estimates of the true sup.
"""
from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass
from typing import Callable

import numpy as np


def _norm(a):
    return np.linalg.norm(a, axis=-1)


# --------------------------------------------------------------------------- regions
@dataclass
class Region:
    name: str
    dim: int
    contains: Callable      # (m, n) -> bool (m,)
    sample: Callable        # (m, rng) -> (m, n)
    radius: float           # characteristic radius (max norm of a point in the region)


def box_region(sys, scale: float = 1.0) -> Region:
    """Training box sys.X scaled about the origin. scale > 1 means deployment beyond the data."""
    X = np.asarray(sys.X, float)
    lo, hi = scale * X[:, 0], scale * X[:, 1]
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    corners = np.array(np.meshgrid(*[[l, h] for l, h in zip(lo, hi)])).reshape(len(lo), -1).T
    return Region(
        name=f"box x{scale:g}",
        dim=len(lo),
        contains=lambda P: np.all((P >= lo) & (P <= hi), axis=1),
        sample=lambda m, rng: rng.uniform(lo, hi, size=(m, len(lo))),
        radius=float(_norm(corners).max()),
    )


def level_region(sys, V: Callable, level: float, box_scale: float = 1.0, n_probe: int = 50000) -> Region:
    """Sublevel set {V(x) <= level} intersected with the (scaled) training box; sampled by rejection."""
    outer = box_region(sys, box_scale)
    inside = lambda P: np.asarray(V(P), float) <= level
    rng = np.random.default_rng(123)
    probe = outer.sample(n_probe, rng)
    probe = probe[inside(probe)]
    if len(probe) < 50:
        raise ValueError("level set is (almost) empty inside the box; check V / level / box_scale")

    def sample(m, rng):
        out = []
        while sum(len(o) for o in out) < m:
            P = outer.sample(max(4 * m, 1000), rng)
            out.append(P[inside(P)])
        return np.vstack(out)[:m]

    return Region(name=f"V<={level:.3g}", dim=outer.dim,
                  contains=lambda P: inside(P) & outer.contains(P),
                  sample=sample, radius=float(_norm(probe).max()))


# --------------------------------------------------------------------------- closed loop
class ClosedLoop:
    """Wraps (true plant, fitted bilinear model, policy) into batched maps on states.

    sys    : needs .lift(X), .step(X, u), .sample_X(m), .X, optional .umax
    model  : (A, B0, Bt) as returned by fit_bilinear
    policy : callable on a single state x -> scalar input (e.g. safedmd_policy(...)).
             A batched policy is detected and used automatically.
    The state must be the first n coordinates of sys.lift (so P_x = [I 0]).
    """

    def __init__(self, sys, model, policy, name="", clip=True, predict_fn=None):
        self.sys, self.model, self.policy, self.name = sys, model, policy, name
        self.n = int(np.asarray(sys.X).shape[0])
        self.umax = getattr(sys, "umax", None) if clip else None
        if predict_fn is None:
            try:
                from safedmd.safedmd_pipeline import predict as predict_fn
            except ImportError:
                from safedmd_pipeline import predict as predict_fn
        self.predict = predict_fn
        self._batch_ok = None
        Xt = np.asarray(sys.sample_X(5), float)
        Z = np.atleast_2d(sys.lift(Xt))
        if not np.allclose(Z[:, : self.n], Xt):
            raise ValueError("state must be the first n lifted coordinates for P_x = [I 0]")

    def with_plant(self, sys2):
        cl = copy.copy(self)
        cl.sys = sys2
        return cl

    # --- policy
    def _loop(self, X):
        return np.array([float(np.asarray(self.policy(x)).reshape(-1)[0]) for x in X])

    def kappa(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        if self._batch_ok is None:
            Xt = X[:5]
            ref = self._loop(Xt)
            try:
                out = np.asarray(self.policy(Xt), float).reshape(-1)
                self._batch_ok = out.shape == ref.shape and np.allclose(out, ref, rtol=1e-6, atol=1e-9)
            except Exception:
                self._batch_ok = False
        u = np.asarray(self.policy(X), float).reshape(-1) if self._batch_ok else self._loop(X)
        return np.clip(u, -self.umax, self.umax) if self.umax is not None else u

    # --- maps
    def F_true(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        return np.asarray(self.sys.step(X, self.kappa(X)), float).reshape(-1, self.n)

    def F_hat(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        Z = np.atleast_2d(self.sys.lift(X))
        Zn = np.atleast_2d(self.predict(self.model, Z, self.kappa(X)))
        return Zn[:, : self.n]

    def w(self, X):
        return self.F_true(X) - self.F_hat(X)

    def eps_lifted(self, X, U):
        """Lifted one-step model error ||Phi(f(x,u)) - Fhat(Phi(x),u)|| / ||Phi(x)||."""
        X = np.atleast_2d(np.asarray(X, float))
        Z = np.atleast_2d(self.sys.lift(X))
        Zt = np.atleast_2d(self.sys.lift(np.asarray(self.sys.step(X, U), float).reshape(-1, self.n)))
        Zh = np.atleast_2d(self.predict(self.model, Z, U))
        return _norm(Zt - Zh) / np.maximum(_norm(Z), 1e-12)


def rollout(F, X0, T, blow=1e6):
    """Batched rollout; trajectories that blow up are set to NaN. Returns (T+1, m, n)."""
    X = np.full((T + 1,) + X0.shape, np.nan)
    X[0] = X0
    alive = np.ones(len(X0), bool)
    with np.errstate(all="ignore"):
        for t in range(T):
            if not alive.any():
                break
            Xn = F(X[t][alive])
            bad = ~np.isfinite(Xn).all(1) | (_norm(np.nan_to_num(Xn)) > blow)
            Xn[bad] = np.nan
            X[t + 1][alive] = Xn
            idx = np.where(alive)[0]
            alive[idx[bad]] = False
    return X


def jacobian_fd(F, n, x0=None, h=1e-6):
    x0 = np.zeros(n) if x0 is None else np.asarray(x0, float)
    E = np.eye(n) * h
    return ((F(x0 + E) - F(x0 - E)) / (2 * h)).T


def spectral_radius(J):
    return float(np.max(np.abs(np.linalg.eigvals(J))))


# --------------------------------------------------------------------------- (C, rho)
def estimate_eiss(F, region, n_pairs=600, T=150, delta_frac=(0.01, 0.1, 0.5),
                  include_origin=True, seed=0):
    """Pairs of trajectories of the LEARNED loop F (no disturbance).
    Records the envelope r_env[t] = max over pairs of ||dx_t|| / ||dx_0||.
    Pairs are kept only if both trajectories stay inside `region` (EδISS is a statement on a set)."""
    rng = np.random.default_rng(seed)
    groups = list(delta_frac) + (["origin"] if include_origin else [])
    per = max(n_pairs // len(groups), 1)
    X1s, X2s = [], []
    for g in groups:
        x1 = region.sample(per, rng)
        if g == "origin":
            x2 = np.zeros_like(x1)
        else:
            d = rng.normal(size=x1.shape)
            d /= _norm(d)[:, None]
            x2 = x1 + g * region.radius * d
        ok = region.contains(x2)
        X1s.append(x1[ok])
        X2s.append(x2[ok])
    X1, X2 = np.vstack(X1s), np.vstack(X2s)
    d0 = _norm(X1 - X2)
    k0 = d0 > 1e-12
    X1, X2, d0 = X1[k0], X2[k0], d0[k0]
    A, B = rollout(F, X1, T), rollout(F, X2, T)
    inside = np.ones(len(X1), bool)
    for t in range(T + 1):
        inside &= region.contains(A[t]) & region.contains(B[t])
    if inside.sum() < 10:
        warnings.warn(f"only {inside.sum()} of {len(X1)} pairs stay inside {region.name}; "
                      "estimates unreliable (shrink region or lower delta_frac)")
    r = _norm(A[:, inside] - B[:, inside]) / d0[inside]
    r_env = r.max(1) if r.shape[1] else np.full(T + 1, np.nan)
    return dict(r=r, r_env=r_env, n_total=len(X1), n_kept=int(inside.sum()),
                L1=float(r_env[1]) if len(r_env) > 1 else np.nan, T=T, region=region.name)


def pick_constants(est, gamma=None, rho_grid=None):
    """Smallest C(rho) = max_t r_env[t] / rho^t for each rho on a grid; then choose rho by
       - C/(1-rho)       (the horizon-free deviation-bound gain), and
       - rho + C*gamma   (the small-gain test), if gamma is given."""
    rg = 1 - np.logspace(-5, -0.02, 400) if rho_grid is None else np.asarray(rho_grid, float)
    t = np.arange(len(est["r_env"]))
    logr = np.log(np.maximum(est["r_env"], 1e-300))
    with np.errstate(all="ignore"):
        C = np.exp(np.max(logr[None, :] - t[None, :] * np.log(rg)[:, None], axis=1))
        gain = C / (1 - rg)
    i = int(np.nanargmin(np.where(np.isfinite(gain), gain, np.inf)))
    out = dict(rho_grid=rg, C_grid=C, C=float(C[i]), rho=float(rg[i]), bound_gain=float(gain[i]))
    if gamma is not None:
        with np.errstate(all="ignore"):
            sg = rg + C * gamma
        j = int(np.nanargmin(np.where(np.isfinite(sg), sg, np.inf)))
        out.update(C_sg=float(C[j]), rho_sg_pick=float(rg[j]), rho_small_gain=float(sg[j]), gamma=float(gamma))
    return out


# --------------------------------------------------------------------------- mismatch
def mismatch_gain(cl, X, floor=1e-8):
    """gamma = sup ||w(x)|| / ||x|| (and quantiles) over sample points X."""
    w = _norm(cl.w(X))
    nx = _norm(X)
    m = nx > floor
    ratio = w[m] / nx[m]
    return dict(gamma_max=float(ratio.max()), gamma_p95=float(np.percentile(ratio, 95)),
                gamma_med=float(np.median(ratio)), w_mean=float(w.mean()), w_max=float(w.max()))


def visited_states(cl, region, n_ic=300, T=150, seed=0):
    rng = np.random.default_rng(seed)
    traj = rollout(cl.F_true, region.sample(n_ic, rng), T)
    S = traj.reshape(-1, cl.n)
    return S[np.isfinite(S).all(1)], traj


def distribution_shift(cl, train_region, deploy_region, n_ic=300, T=150, bins=40, seed=0):
    """Training distribution (uniform on the data box) vs state distribution of the TRUE closed loop."""
    rng = np.random.default_rng(seed)
    Xtr = train_region.sample(100000, rng)
    Scl, traj = visited_states(cl, deploy_region, n_ic, T, seed)
    Scl_sub = Scl[rng.choice(len(Scl), size=min(len(Scl), 50000), replace=False)]
    out = dict(frac_outside_support=float(np.mean(~train_region.contains(Scl))), n_closed_loop_states=len(Scl))

    # mismatch on the two distributions (the quantity the deviation bound needs)
    for tag, S in [("train", Xtr[:20000]), ("closed_loop", Scl_sub)]:
        g = mismatch_gain(cl, S)
        out[f"w_mean_{tag}"], out[f"gamma_p95_{tag}"], out[f"gamma_max_{tag}"] = g["w_mean"], g["gamma_p95"], g["gamma_max"]

    # lifted one-step error: held-out protocol (uniform states, random inputs) vs closed loop (kappa)
    umax = cl.umax if cl.umax is not None else 1.0
    Ur = rng.uniform(-umax, umax, 20000)
    e_tr = cl.eps_lifted(Xtr[:20000], Ur)
    e_cl = cl.eps_lifted(Scl_sub, cl.kappa(Scl_sub))
    out.update(eps_rel_train_med=float(np.median(e_tr)), eps_rel_train_p95=float(np.percentile(e_tr, 95)),
               eps_rel_closed_med=float(np.median(e_cl)), eps_rel_closed_p95=float(np.percentile(e_cl, 95)))

    # histogram-based TV distance and density ratio (2D only)
    if cl.n == 2:
        lo = np.minimum(Xtr.min(0), Scl.min(0))
        hi = np.maximum(Xtr.max(0), Scl.max(0))
        edges = [np.linspace(lo[i], hi[i], bins + 1) for i in range(2)]
        h_tr, _, _ = np.histogram2d(Xtr[:, 0], Xtr[:, 1], bins=edges)
        h_cl, _, _ = np.histogram2d(Scl[:, 0], Scl[:, 1], bins=edges)
        p, q = h_tr / h_tr.sum(), h_cl / h_cl.sum()
        out["TV"] = float(0.5 * np.abs(p - q).sum())
        ok = (h_cl >= 20) & (p > 0)
        if ok.any():
            ratio = q[ok] / p[ok]
            out["density_ratio_max"], out["density_ratio_p95"] = float(ratio.max()), float(np.percentile(ratio, 95))
            # midterm Eq. (5): E_closed ||w|| <= ||d mu_cl / d mu_train||_inf * E_train ||w||
            out["eq5_lhs"] = out["w_mean_closed_loop"]
            out["eq5_rhs"] = out["density_ratio_max"] * out["w_mean_train"]
    out["_Scl"], out["_traj"] = Scl, traj
    return out


# --------------------------------------------------------------------------- bound check
def deviation_bound_check(cl, region, const, L1, n_ic=200, T=150, seed=0):
    """Measured ||x_t - xhat_t|| vs the EδISS bound (sum and max forms) vs the naive Lipschitz bound.
    All trajectories start at the same x_0 in `region`; w_k is evaluated along the TRUE trajectory."""
    C, rho = const["C"], const["rho"]
    rng = np.random.default_rng(seed)
    X0 = region.sample(n_ic, rng)
    Xt, Xh = rollout(cl.F_true, X0, T), rollout(cl.F_hat, X0, T)
    dev = _norm(Xt - Xh)                                   # (T+1, m)
    W = np.full((T, n_ic), np.nan)
    for t in range(T):
        ok = np.isfinite(Xt[t]).all(1)
        if ok.any():
            W[t, ok] = _norm(cl.w(Xt[t][ok]))
    B = np.zeros((T + 1, n_ic))
    for t in range(T):                                     # B[t+1] = rho B[t] + C ||w_t||
        B[t + 1] = rho * B[t] + C * W[t]
    cm = np.fmax.accumulate(np.nan_to_num(W, nan=0.0), axis=0)
    cm = np.vstack([np.zeros((1, n_ic)), cm])              # max_{k<t} ||w_k||
    Bmax = C / (1 - rho) * cm
    tt = np.arange(T + 1)[:, None]
    with np.errstate(all="ignore"):
        naive = cm * ((L1 ** tt - 1) / (L1 - 1)) if abs(L1 - 1) > 1e-9 else cm * tt
    left = ~np.array([np.all(region.contains(Xt[:, i][np.isfinite(Xt[:, i]).all(1)])) for i in range(n_ic)])
    viol = np.nanmax(dev - B * (1 + 1e-9) - 1e-12, axis=0) > 0
    return dict(dev=dev, B=B, Bmax=Bmax, naive=naive, W=W, frac_true_leaves_region=float(left.mean()),
                frac_violating=float(viol.mean()), C=C, rho=rho, L1=L1,
                tightness_final=float(np.nanmedian(B[-1] / np.maximum(dev[-1], 1e-12))))


# --------------------------------------------------------------------------- sweeps
def _converged(F, X0, T, tol):
    tr = rollout(F, X0, T)
    last = tr[-1]
    return float(np.mean(np.isfinite(last).all(1) & (_norm(np.nan_to_num(last, nan=1e9)) < tol)))


def scale_sweep(cl, scales=(0.25, 0.5, 0.75, 1.0, 1.5, 2.0), n_pairs=400, T=100, n_ic=200, T_conv=600,
                tol=1e-2, seed=0):
    """Distribution shift as region size: scale > 1 deploys beyond the training box."""
    rows = []
    for s in scales:
        reg = box_region(cl.sys, s)
        rng = np.random.default_rng(seed)
        g = mismatch_gain(cl, reg.sample(20000, rng))
        est = estimate_eiss(cl.F_hat, reg, n_pairs=n_pairs, T=T, seed=seed)
        c = pick_constants(est, gamma=g["gamma_max"])
        X0 = reg.sample(n_ic, rng)
        rows.append(dict(scale=s, C=c.get("C_sg"), rho=c.get("rho_sg_pick"), gamma=g["gamma_max"],
                         rho_small_gain=c.get("rho_small_gain"), kept=est["n_kept"] / max(est["n_total"], 1),
                         conv_true=_converged(cl.F_true, X0, T_conv, tol),
                         conv_nominal=_converged(cl.F_hat, X0, T_conv, tol)))
    return rows


def perturbed(sys, param, alpha):
    s2 = copy.deepcopy(sys)
    setattr(s2, param, getattr(sys, param) * (1 + alpha))
    x = np.asarray(sys.sample_X(3), float)
    if alpha != 0 and np.allclose(s2.step(x, 0.0), sys.step(x, 0.0)):
        warnings.warn(f"perturbing '{param}' did not change sys.step; check the attribute name / caching")
    return s2


def mismatch_sweep(cl, region, param="L", alphas=(-0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2),
                   n_pairs=600, T=150, n_ic=200, T_conv=600, tol=1e-2, seed=0):
    """Intentional model mismatch: fit/design on the nominal plant, then perturb a plant parameter.
    (C, rho) belong to the learned loop only, so they are estimated once."""
    rng = np.random.default_rng(seed)
    est = estimate_eiss(cl.F_hat, region, n_pairs=n_pairs, T=T, seed=seed)
    Xr, X0 = region.sample(20000, rng), region.sample(n_ic, rng)
    rows = []
    for a in alphas:
        cla = cl.with_plant(perturbed(cl.sys, param, a))
        g = mismatch_gain(cla, Xr)
        c = pick_constants(est, gamma=g["gamma_max"])
        rows.append(dict(param=param, alpha=a, gamma=g["gamma_max"], gamma_p95=g["gamma_p95"],
                         C=c["C_sg"], rho=c["rho_sg_pick"], rho_small_gain=c["rho_small_gain"],
                         certified=c["rho_small_gain"] < 1, conv_true=_converged(cla.F_true, X0, T_conv, tol)))
    return rows


# --------------------------------------------------------------------------- driver + printing
def run_diagnostics(cl, train_region, region, n_pairs=600, T=150, n_ic=300, seed=0, verbose=True):
    rng = np.random.default_rng(seed)
    rep = dict(name=cl.name, region=region.name)
    rep["rho_lin_hat"] = spectral_radius(jacobian_fd(cl.F_hat, cl.n))
    rep["rho_lin_true"] = spectral_radius(jacobian_fd(cl.F_true, cl.n))
    g = mismatch_gain(cl, region.sample(20000, rng))
    est = estimate_eiss(cl.F_hat, region, n_pairs=n_pairs, T=T, seed=seed)
    const = pick_constants(est, gamma=g["gamma_max"])
    rep.update(gain=g, est=est, const=const)
    rep["shift"] = distribution_shift(cl, train_region, region, n_ic=n_ic, T=T, seed=seed)
    rep["dev"] = deviation_bound_check(cl, region, const, est["L1"], n_ic=n_ic, T=T, seed=seed)
    if verbose:
        s, d = rep["shift"], rep["dev"]
        print(f"=== {cl.name} | region {region.name} ===")
        print(f"local spectral radius at 0   : learned {rep['rho_lin_hat']:.5f}   true {rep['rho_lin_true']:.5f}")
        print(f"pairs kept inside region     : {est['n_kept']}/{est['n_total']}")
        print(f"EISS constants (bound-optimal): C = {const['C']:.3g}, rho = {const['rho']:.5f}, "
              f"C/(1-rho) = {const['bound_gain']:.3g}")
        print(f"mismatch gain gamma (max)    : {g['gamma_max']:.3e}   (p95 {g['gamma_p95']:.3e})")
        if "rho_small_gain" in const:
            ok = const["rho_small_gain"] < 1
            print(f"small-gain  rho + C*gamma    : {const['rho_small_gain']:.5f}  -> "
                  f"{'closed loop certified on this region' if ok else 'NOT certified'} "
                  f"(C = {const['C_sg']:.3g}, rho = {const['rho_sg_pick']:.5f})")
        print("--- distribution shift (training = uniform on data box)")
        print(f"closed-loop states outside data box : {s['frac_outside_support']:.1%}")
        if "TV" in s:
            print(f"TV distance (2D hist)               : {s['TV']:.3f}")
        if "density_ratio_max" in s:
            print(f"density ratio max / p95             : {s['density_ratio_max']:.2f} / {s['density_ratio_p95']:.2f}")
            print(f"Eq.(5) check: E_cl||w|| = {s['eq5_lhs']:.3e}  <=  ratio * E_train||w|| = {s['eq5_rhs']:.3e}")
        print(f"gamma p95 on train / closed-loop    : {s['gamma_p95_train']:.3e} / {s['gamma_p95_closed_loop']:.3e}")
        print(f"lifted eps/|Phi| (median) train-protocol vs closed-loop: "
              f"{s['eps_rel_train_med']:.3e} vs {s['eps_rel_closed_med']:.3e}")
        print("--- deviation bound")
        print(f"ICs violating EδISS bound           : {d['frac_violating']:.1%}  (nonzero => C, rho too optimistic)")
        print(f"true traj. leaving region           : {d['frac_true_leaves_region']:.1%}")
        print(f"median bound/measured at t = T      : {d['tightness_final']:.3g}")
    return rep


def print_table(rows, cols):
    print("  ".join(f"{c:>14s}" for c in cols))
    for r in rows:
        print("  ".join(f"{r[c]:>14.4g}" if isinstance(r[c], (float, np.floating, int)) and not isinstance(r[c], bool)
                        else f"{str(r[c]):>14s}" for c in cols))


# --------------------------------------------------------------------------- plots
def plot_report(rep, cl, train_region):
    import matplotlib.pyplot as plt
    s, d, est, c = rep["shift"], rep["dev"], rep["est"], rep["const"]
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))

    # (a) visited states vs training box
    Scl = s["_Scl"]
    sub = Scl[:: max(len(Scl) // 5000, 1)]
    ax[0, 0].scatter(sub[:, 0], sub[:, 1], s=2, alpha=0.4, label="true closed-loop states")
    X = np.asarray(cl.sys.X, float)
    ax[0, 0].add_patch(plt.Rectangle((X[0, 0], X[1, 0]), np.ptp(X[0]), np.ptp(X[1]), fill=False, ls="--", color="k",
                                     label="training box"))
    ax[0, 0].set_title(f"state distribution ({s['frac_outside_support']:.1%} outside data box)")
    ax[0, 0].legend(fontsize=8)

    # (b) EISS envelope and fitted C rho^t
    t = np.arange(len(est["r_env"]))
    ax[0, 1].semilogy(t, est["r_env"], label=r"measured $\max \|\delta x_t\|/\|\delta x_0\|$")
    ax[0, 1].semilogy(t, c["C"] * c["rho"] ** t, "--", label=rf"$C\rho^t$, C={c['C']:.2g}, ρ={c['rho']:.4f}")
    ax[0, 1].set_ylim(1e-8, None)
    ax[0, 1].set_title("EISS envelope of the learned loop")
    ax[0, 1].set_xlabel("step t")
    ax[0, 1].legend(fontsize=8)

    # (c) deviation vs bounds
    T = d["dev"].shape[0]
    tt = np.arange(T)
    for arr, lab, ls in [(d["dev"], "measured deviation", "-"), (d["B"], "EδISS bound (sum)", "--"),
                         (d["Bmax"], "EδISS bound (C/(1-ρ) max‖w‖)", ":"), (d["naive"], "naive Lipschitz bound", "-.")]:
        with np.errstate(all="ignore"):
            ax[1, 0].semilogy(tt, np.nanmedian(arr, axis=1), ls, label=lab + " (median IC)")
    ax[1, 0].semilogy(tt, np.nanmax(d["dev"], axis=1), "k-", alpha=0.4, label="measured (worst IC)")
    ax[1, 0].set_title("trajectory deviation vs bounds")
    ax[1, 0].set_xlabel("step t")
    ax[1, 0].legend(fontsize=7)

    # (d) EISS gain curve
    ax[1, 1].loglog(1 - c["rho_grid"], c["C_grid"] / (1 - c["rho_grid"]), label=r"$C(\rho)/(1-\rho)$")
    ax[1, 1].set_xlabel(r"$1-\rho$")
    ax[1, 1].set_title("deviation-bound gain vs rho (minimum = chosen pair)")
    ax[1, 1].legend(fontsize=8)
    plt.tight_layout()
    return fig


def plot_sweep(rows, xkey, title):
    import matplotlib.pyplot as plt
    x = [r[xkey] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(x, [r["rho_small_gain"] for r in rows], "o-")
    ax[0].axhline(1, color="r", ls=":")
    ax[0].set_ylabel(r"$\rho + C\gamma$ (certified if < 1)")
    ax[0].set_xlabel(xkey)
    ax[1].plot(x, [r["conv_true"] for r in rows], "o-", label="true loop")
    if "conv_nominal" in rows[0]:
        ax[1].plot(x, [r["conv_nominal"] for r in rows], "s--", label="learned loop")
    ax[1].set_ylabel("fraction of ICs converged")
    ax[1].set_xlabel(xkey)
    ax[1].legend()
    fig.suptitle(title)
    plt.tight_layout()
    return fig