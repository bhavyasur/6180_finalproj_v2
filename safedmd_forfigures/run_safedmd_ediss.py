"""Final-report experiments, step 1: SafEDMD pendulum design (paper settings) + EdISS metrics.
Run from safedmd/:  python run_safedmd_ediss.py && python dagger_ediss.py plain && python dagger_ediss.py local && python make_report_figures.py
"""
import os as _os
_os.makedirs("out", exist_ok=True)
import pickle, time
import sys as _s, pathlib as _p
_s.path.insert(0, str(_p.Path(__file__).resolve().parent))
from ediss_analysis import *

t0=time.time()
sp.set_seed(0)
S = paper_system()

model = fit_bilinear(S, 6000, noise=0.01)
dphi = delta_phi_from_paper(model, 3e-4, 3e-4, rz=2.5, rt_pre=100.0, solver=SOLVER)
des = safedmd_design(model, 3e-4, 3e-4, dphi, solver=SOLVER)
print("feasible", des["feasible"], des["K"], des["lam"], time.time()-t0)

reg = certified_region(S, des)
kap = make_kappa(S, des, umax=100.0)
starts = on_level_set(reg, 0.95*reg["c_star"], 12)
print("c*", reg["c_star"], "area", reg["area_frac"], "umax", reg["u_max_on_set"])

pts = sample_set(S, reg, 5000)
cx, cu, cus = error_on_set(S, model, pts)
print("measured on set cx cu cu_sub", cx, cu, cus)

ev = evaluate(S, model, kap, reg, starts, T=1500, set_pts=pts[:1500])

for k,v in ev.items():
    if not isinstance(v,(list,np.ndarray)): print(k, v)

# training-distribution error
rng=np.random.default_rng(5)
Xtr = S.sample_X(20000); Utr = np.where(rng.random(20000)<0.5, 0.0, S.ubar)
rel_tr = rel_err(S, model, Xtr, Utr)
print("rel err train mean/median", rel_tr.mean(), np.median(rel_tr), " on-policy mean/median", ev["rel_on"].mean(), np.median(ev["rel_on"]))

pickle.dump(dict(model=model, des=des, dphi=dphi, reg_c=reg["c_star"], starts=starts, ev={k:v for k,v in ev.items()}, cx=cx, cu=cu, rel_tr=rel_tr, Xtr=Xtr), open("out/safedmd.pkl","wb"))
print("time", time.time()-t0)
