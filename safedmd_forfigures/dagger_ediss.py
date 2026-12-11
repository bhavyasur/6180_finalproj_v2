"""DAgger refitting (plain + local) on top of the SafEDMD pendulum design.

each iteration,roll out the current controller on the TRUE plant (40 rollouts x 400 steps, starts uniform in the
iteration-0 certified set, exploration u = kappa(x) + sigma*N(0,1), label noise 0.01), aggregate with D0,
refit [A B0 Bt] jointly by least squares, redesign the SafEDMD controller (small grid over r_z, pre-step r~),
keep the previous controller if no design is feasible.

plain : fit on all aggregated data, design at the c = 3e-4 (this is what paper gives).
local : fit only on samples in X_dep = [-1,1]x[-2,2], design at the constants MEASURED on its own certified
        set (x1.05 margin), so a feasible design is a data-verified certificate.
"""
import pickle, sys, time
import sys as _s, pathlib as _p
_s.path.insert(0, str(_p.Path(__file__).resolve().parent))
from ediss_analysis import *

MODE = sys.argv[1]           # "plain" or "local"
N_IT = int(sys.argv[2]) if len(sys.argv) > 2 else 6
BOX = np.array([[-1.0, 1.0], [-2.0, 2.0]])
S = paper_system()
d0 = pickle.load(open("out/safedmd.pkl", "rb"))
model0, des0 = d0["model"], d0["des"]

# D0: regenerate exactly the paper data (seed 0) as (x, u, y) triples
sp.set_seed(0)
X0, X1 = S.sample_X(6000), S.sample_X(6000)
Y0, Y1 = S.step(X0, 0.0), S.step(X1, S.ubar)
Y0 = Y0 + sp.rng.uniform(-0.01, 0.01, Y0.shape); Y1 = Y1 + sp.rng.uniform(-0.01, 0.01, Y1.shape)
DX = np.r_[X0, X1]; DU = np.r_[np.zeros(6000), np.full(6000, S.ubar)]; DY = np.r_[Y0, Y1]
rng = np.random.default_rng(1)


def fit(DX, DU, DY, box=None):
    if box is not None:
        m = np.all((DX >= box[:, 0]) & (DX <= box[:, 1]), axis=1); DX, DU, DY = DX[m], DU[m], DY[m]
    Z, Zp = S.lift(DX), S.lift(DY)
    R = np.c_[Z, DU, DU[:, None] * Z]
    Th = np.linalg.lstsq(R, Zp, rcond=None)[0].T
    N = Z.shape[1]
    return (Th[:, :N], Th[:, N], Th[:, N + 1:]), len(DX)


def design_tuned(model, cx, cu):
    best = None
    for rz in [0.1, 0.5, 2.5]:
        for rt in [10.0, 100.0, 1e4]:
            dp = delta_phi_from_paper(model, cx, cu, rz=rz, rt_pre=rt, solver=SOLVER)
            if dp is None: continue
            de = safedmd_design(model, cx, cu, dp, solver=SOLVER)
            if not de["feasible"]: continue
            rg = certified_region(S, de)
            if best is None or rg["area_frac"] > best[2]["area_frac"]:
                best = (dp, de, rg, rz, rt)
    return best


def set_constants(model, reg, box=None):
    pts = sample_set(S, reg, 5000, box=box)
    cx, cu, cus = error_on_set(S, model, pts)
    return cx, cus, pts


reg0 = certified_region(S, des0)
starts_pool = sample_set(S, reg0, 20000, seed=7)
model, des, reg = model0, des0, reg0
hist = []
t0 = time.time()
for it in range(N_IT + 1):
    kap = make_kappa(S, des, umax=100.0)
    # ---- evaluate current (model, controller) ----
    cx, cu, pts = set_constants(model, reg)
    starts = on_level_set(reg, 0.95 * reg["c_star"], 12)
    ev = evaluate(S, model, kap, reg, starts, T=1500, set_pts=pts[:1200])
    # one-step on-policy error J (mean ||eps|| along the controller's own visits)
    J = np.mean(np.linalg.norm(S.lift(S.step(ev["Xv"], ev["Uv"])) - predict(model, S.lift(ev["Xv"]), ev["Uv"]), axis=1))
    row = dict(it=it, cx=cx, cu=cu, J=J, area=reg["area_frac"], c_star=reg["c_star"], umax_set=reg["u_max_on_set"],
               n_data=len(DX), **{k: ev[k] for k in ["conv", "mono", "C", "rho", "gain", "gamma", "small_gain", "wsup",
                                                     "dev", "bound_sup", "bound_sum", "ratio_sup", "ratio_sum"]},
               rel_on_mean=ev["rel_on"].mean(), model=model, des=des, feasible_new=(it == 0) or hist[-1].get("redesigned", False))
    # verified certificate: SDP feasible at the measured constants?
    ver = safedmd_design(model, 1.05 * cx, 1.05 * cu, row.get("dphi", None) or delta_phi_from_paper(model, 1.05*cx, 1.05*cu, rz=2.5, rt_pre=100.0, solver=SOLVER) or DeltaPhi.ball(3, 1.0), solver=SOLVER)
    row["verified_at_measured"] = ver["feasible"]
    print(f"[{MODE} it {it}] n={len(DX)} cx={cx:.2e} cu={cu:.2e} J={J:.2e} area={reg['area_frac']:.4f} conv={ev['conv']:.2f} "
          f"C={ev['C']:.2f} rho={ev['rho']:.4f} gamma={ev['gamma']:.2e} rho+Cg={ev['small_gain']:.3f} wsup={ev['wsup']:.2e} "
          f"dev={ev['dev']:.3e} ratio_sup={ev['ratio_sup']:.1f} ratio_sum={ev['ratio_sum']:.2f} verified={ver['feasible']} t={time.time()-t0:.0f}s", flush=True)
    row["runs"] = [(X, XH, W) for X, XH, W, U in ev["runs"]]
    hist.append(row)
    if it == N_IT: break
    # ---- DAgger data collection on the true plant ----
    newX, newU, newY = [], [], []
    for x0 in starts_pool[rng.choice(len(starts_pool), 40, replace=False)]:
        x = x0.copy()
        for _ in range(400):
            u = float(np.clip(kap(x) + 1.0 * rng.normal(), -100, 100))
            y = S.step(x, u)
            newX.append(x); newU.append(u); newY.append(y + rng.uniform(-0.01, 0.01, 2))
            x = y
            if np.linalg.norm(x) > 20: break
    DX = np.r_[DX, newX]; DU = np.r_[DU, newU]; DY = np.r_[DY, newY]
    model, n_fit = fit(DX, DU, DY, box=BOX if MODE == "local" else None)
    # ---- redesign ----
    if MODE == "plain":
        cxd, cud = 3e-4, 3e-4
    else:
        cxd, cud, _ = set_constants(model, reg, box=BOX)
        cxd, cud = 1.05 * cxd, 1.05 * cud
    best = design_tuned(model, cxd, cud)
    if best is not None:
        _, des, reg, rz, rt = best
        hist[-1]["redesigned"] = True
        print(f"    redesign feasible at c=({cxd:.1e},{cud:.1e}) rz={rz} rt={rt} area={reg['area_frac']:.4f}", flush=True)
    else:
        hist[-1]["redesigned"] = False
        reg = certified_region(S, des)          # keep controller; region w.r.t. its P
        print(f"    redesign INFEASIBLE at c=({cxd:.1e},{cud:.1e}); keeping previous controller", flush=True)

pickle.dump(dict(hist=hist, DX=DX, DU=DU), open(f"out/dagger_{MODE}.pkl", "wb"))
