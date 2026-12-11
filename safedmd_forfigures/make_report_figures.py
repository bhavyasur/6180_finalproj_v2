"""Figures for the final report (Section 6). Writes PDFs to out/figs/."""
import pickle, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import sys as _s, pathlib as _p
_s.path.insert(0, str(_p.Path(__file__).resolve().parent))
from ediss_analysis import *

def simulate(S_, mu_, x0, T):
    kap_ = lambda x: float(np.clip(mu_(x), -100, 100))
    xs=[x0]; x=x0.copy()
    for _ in range(T):
        x=S_.step(x, kap_(x)); xs.append(x)
    return np.array(xs)


os.makedirs("out/figs", exist_ok=True)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
RED = "#dc3c3d"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "cm",
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
W = 6.5   # \textwidth of the L4DC (jmlr) template in inches

S = paper_system()
d0 = pickle.load(open("out/safedmd.pkl", "rb"))
model0, des0 = d0["model"], d0["des"]
reg0 = certified_region(S, des0)
mu0 = safedmd_policy(S, des0)
HP = pickle.load(open("out/dagger_plain.pkl", "rb"))["hist"]
HL = pickle.load(open("out/dagger_local.pkl", "rb"))["hist"]
best_local = min(range(1, len(HL)), key=lambda i: HL[i]["small_gain"])
print("best local iteration (smallest rho+C*gamma):", best_local)

# ---------------------------------------------------------------- Fig 2: SafEDMD closed loop
ga, gb, VG = reg0["grid"]
starts = d0["starts"]
fig, ax = plt.subplots(1, 3, figsize=(W, 2.15), gridspec_kw=dict(width_ratios=[1, 1.15, 1.25]))
a = ax[0]
a.scatter(*d0["Xtr"][:3000].T, s=0.6, c="#9c9c9c", lw=0, rasterized=True, label=r"training states ($\mu_{\rm train}$)")
a.contourf(ga, gb, VG, levels=[0, reg0["c_star"]], colors=[BLUE], alpha=0.85)
a.add_patch(plt.Rectangle((-2, -2), 12, 12, fill=False, ls="--", color=INK2, lw=0.8))
a.set_xlim(-2.5, 10.5); a.set_ylim(-2.5, 10.5); a.set_aspect("equal")
a.set_xlabel(r"$\theta$ [rad]"); a.set_ylabel(r"$\omega$ [rad/s]")
a.set_title(r"(a) data set $\mathbb{X}$ vs. certified set")
a.legend(handles=[Line2D([], [], marker="o", ls="", color="#9c9c9c", ms=3, label=r"samples from $\mathbb{X}$"),
                  Line2D([], [], marker="s", ls="", color=BLUE, ms=5, label=r"$\{V\leq c^*\}$ (2.7%)")],
         loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=1, handletextpad=0.2)
a = ax[1]
a.contourf(ga, gb, VG, levels=[0, reg0["c_star"]], colors=[BLUE], alpha=0.15)
a.contour(ga, gb, VG, levels=[reg0["c_star"]], colors=BLUE, linewidths=1.0)
# saturation region |mu| > 10 inside the set
U = np.vectorize(lambda x, y: abs(mu0(np.array([x, y]))))(*np.meshgrid(ga[::2], gb[::2]))
VGs = VG[::2, ::2]
sat = np.where((VGs <= reg0["c_star"]) & (U > 10), 1.0, np.nan)
a.contourf(ga[::2], gb[::2], sat, levels=[0.5, 1.5], colors="none", hatches=["////"])
kap_true = make_kappa(S, des0, umax=100.0)
for x0 in starts:
    tr = simulate(S, mu0, x0, 1500)
    a.plot(tr[:, 0], tr[:, 1], color=INK, lw=0.8)
    a.plot(*x0, "o", color=INK, ms=2.5)
a.plot(0, 0, "+", color=RED, ms=7, mew=1.4)
a.set_xlim(-1.1, 1.1); a.set_ylim(-2.6, 2.6)
a.set_xlabel(r"$\theta$ [rad]"); a.set_title("(b) true pendulum from $V=0.95c^*$")
a.legend(handles=[Line2D([], [], color=INK, lw=0.8, label="true closed loop"),
                  plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK2, hatch="////", label=r"$|\kappa(x)|>10$")],
         loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, handletextpad=0.3, columnspacing=0.8)
a = ax[2]
t = np.arange(1501) * S.dt
for x0 in starts:
    tr = simulate(S, mu0, x0, 1500)
    a.semilogy(t[:len(tr)], reg0["V"](tr) / reg0["c_star"], color=BLUE, lw=0.8)
a.set_xlabel("time [s]"); a.set_ylabel(r"$V(x_t)/c^*$"); a.set_title(r"(c) Lyapunov function, 12 rollouts")
a.set_xlim(0, 6); a.set_ylim(1e-8, 2)
fig.tight_layout(w_pad=0.6)
fig.savefig("out/figs/fig_safedmd_closed_loop.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig 3: H1 pointwise contraction
pts = sample_set(S, reg0, 2500, seed=3)
def pointwise_rho(kap, M):
    fh = lambda x: F_hat(S, model0, kap, x)
    Mh = np.real(sqrtm(M)); Mhi = np.linalg.inv(Mh)
    return np.array([np.linalg.norm(Mh @ jac(fh, x) @ Mhi, 2) for x in pts])
M = d0["ev"].get("M", None)
ed = ediss_constants(S, model0, make_kappa(S, des0, umax=100.0), pts[:1200])
M = ed["M"]
r_unc = pointwise_rho(make_kappa(S, des0, umax=100.0), M)
r_clp = pointwise_rho(make_kappa(S, des0), M)
fig, ax = plt.subplots(1, 2, figsize=(W * 0.72, 2.1), sharey=True)
vmin, vmax = 0.95, 1.05
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("div", ["#1757ac", "#efefef", "#c0392b"])
for a, r, ttl in [(ax[0], r_unc, r"(a) law (19), unsaturated"), (ax[1], r_clp, r"(b) saturated to $|u|\leq 10$")]:
    sc = a.scatter(*pts.T, c=r, s=2.5, lw=0, cmap=cmap, vmin=vmin, vmax=vmax, rasterized=True)
    a.contour(ga, gb, VG, levels=[reg0["c_star"]], colors=INK2, linewidths=0.8)
    a.set_xlim(-1.05, 1.05); a.set_ylim(-2.6, 2.6); a.set_xlabel(r"$\theta$ [rad]")
    a.set_title(ttl + f"\nmax = {r.max():.3f}, {100*(r>=1).mean():.0f}% of set $\\geq 1$", fontsize=7.5)
ax[0].set_ylabel(r"$\omega$ [rad/s]")
cb = fig.colorbar(sc, ax=ax, shrink=0.9, pad=0.02)
cb.set_label(r"$\|M^{1/2}\,\partial\hat F_\kappa(x)\,M^{-1/2}\|_2$"); cb.outline.set_visible(False)
fig.savefig("out/figs/fig_h1_contraction.pdf"); plt.close(fig)
print("H1: unclipped max", r_unc.max(), " clipped max", r_clp.max(), (r_clp >= 1).mean())

# ---------------------------------------------------------------- Fig 4: H2 mismatch / small gain
fig, ax = plt.subplots(1, 2, figsize=(W, 2.9))
a = ax[0]
bins = np.logspace(-5, -0.5, 50)
rel_tr = d0["rel_tr"]; rel_on0 = d0["ev"]["rel_on"]
hl = HL[best_local]
Xv = np.concatenate([X[:-1] for X, XH, W_ in hl["runs"]])
Xv = Xv[np.linalg.norm(Xv, axis=1) > 1e-3]
kapL = make_kappa(S, hl["des"], umax=100.0)
Uv = np.array([kapL(x) for x in Xv])
rel_onL = rel_err(S, hl["model"], Xv, Uv)
for data, col, ls, lab in [(rel_tr, "#9c9c9c", "-", r"SafEDMD model, $\mu_{\rm train}$"),
                           (rel_on0, BLUE, "-", r"SafEDMD model, $\mu_\kappa$"),
                           (rel_onL, AQUA, "--", r"local DAgger model, $\mu_\kappa$")]:
    xs_ = np.sort(data); a.semilogx(xs_, np.arange(1, len(xs_) + 1) / len(xs_), color=col, ls=ls, lw=1.4,
                                     label=lab + f" (mean {data.mean():.1e})")
a.set_xlim(1e-5, 1); a.set_ylim(0, 1.02)
a.set_xlabel(r"relative one-step error $\|\varepsilon(x,u)\|/\|\Phi(x)\|$")
a.set_ylabel("cumulative fraction"); a.set_title(r"(a) model error: training vs. closed-loop states")
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=6.3, ncol=1)
a = ax[1]
for H, col, mk, lab in [(HP[0], BLUE, "o", "SafEDMD"), (HP[-1], ORANGE, "s", "plain DAgger"),
                        (HL[best_local], AQUA, "^", "local DAgger")]:
    xs = np.concatenate([np.linalg.norm(X[:-1], axis=1) for X, XH, W_ in H["runs"]])
    ws = np.concatenate([np.linalg.norm(W_, axis=1) for X, XH, W_ in H["runs"]])
    m = xs > 1e-4
    idx = np.random.default_rng(0).choice(np.where(m)[0], min(2500, m.sum()), replace=False)
    a.loglog(xs[idx], ws[idx], mk, color=col, ms=1.6, alpha=0.5, mew=0, rasterized=True)
    a.plot([1e-4, 3], [H["gamma"] * 1e-4, H["gamma"] * 3], color=col, lw=1.1, ls="-",
           label=fr"{lab}: $\gamma={H['gamma']:.1e}$, $\rho+C\gamma={H['small_gain']:.3f}$")
gstar = (1 - HL[best_local]["rho"]) / HL[best_local]["C"]
a.plot([1e-4, 3], [gstar * 1e-4, gstar * 3], color=INK, ls=":", lw=1.1,
       label=fr"small-gain limit $(1-\rho)/C$ (local DAgger)")
a.set_xlim(1e-3, 2); a.set_ylim(1e-7, 1e-1)
a.set_xlabel(r"$\|x_t\|$ along the true closed loop"); a.set_ylabel(r"mismatch $\|w_t\|$")
a.set_title(r"(b) mismatch along the controller's own trajectories")
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=6.3, handlelength=1.6)
fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.45, wspace=0.28)
fig.savefig("out/figs/fig_h2_mismatch.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig 5: deviation bound
fig, ax = plt.subplots(1, 3, figsize=(W, 2.1), sharey=True)
for a, H, col, ttl in [(ax[0], HP[0], BLUE, "(a) SafEDMD"), (ax[1], HP[-1], ORANGE, "(b) plain DAgger"),
                       (ax[2], HL[best_local], AQUA, "(c) local DAgger")]:
    C, rho = H["C"], H["rho"]
    # worst rollout (largest observed deviation)
    k = int(np.argmax([np.linalg.norm(X - XH, axis=1).max() for X, XH, W_ in H["runs"]]))
    X, XH, W_ = H["runs"][k]
    dv = np.linalg.norm(X - XH, axis=1); nw = np.linalg.norm(W_, axis=1)
    bs = np.zeros(len(X))
    for t_ in range(1, len(X)):
        bs[t_] = rho * bs[t_ - 1] + C * nw[t_ - 1]
    tt = np.arange(len(X)) * S.dt
    a.semilogy(tt, np.maximum(dv, 1e-9), color=col, lw=1.4, label=r"observed $\|x_t-\hat x_t\|$")
    a.semilogy(tt, np.maximum(bs, 1e-9), color=INK, lw=1.0, ls="--", label=r"$\sum_k C\rho^{t-1-k}\|w_k\|$")
    a.axhline(C / (1 - rho) * max(np.linalg.norm(w, axis=1).max() for _, _, w in [(0, 0, r[2]) for r in H["runs"]]),
              color=INK2, lw=1.0, ls=":", label=r"$\frac{C}{1-\rho}\sup_k\|w_k\|$")
    a.set_title(ttl + f"\nbound/obs.: {H['ratio_sum']:.1f}$\\times$ sum, {H['ratio_sup']:.0f}$\\times$ sup", fontsize=7)
    a.set_xlabel("time [s]"); a.set_xlim(0, 8); a.set_ylim(1e-5, 30)
ax[0].set_ylabel("trajectory deviation")
h_, l_ = ax[0].get_legend_handles_labels()
h_[0] = Line2D([], [], color=INK2, lw=1.4)
fig.legend(h_, [r"observed $\|x_t-\hat x_t\|$ (worst rollout)", r"Prop. 2, sum form $\sum_k C\rho^{t-1-k}\|w_k\|$",
                r"Prop. 2, sup form $\frac{C}{1-\rho}\sup_k\|w_k\|$"], loc="lower center", ncol=3,
           bbox_to_anchor=(0.5, -0.12), fontsize=6.8)
fig.tight_layout(w_pad=0.5)
fig.savefig("out/figs/fig_deviation_bound.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig 6: DAgger iterations
fig, ax = plt.subplots(1, 3, figsize=(W, 2.1))
it = np.arange(len(HP))
for H, col, mk, ls, lab in [(HP, ORANGE, "s", "-", "plain DAgger"), (HL, AQUA, "^", "--", "local DAgger")]:
    ax[0].semilogy(it, [h["J"] for h in H], color=col, marker=mk, ms=4, ls=ls, label=lab)
    ax[1].semilogy(it, [h["cx"] for h in H], color=col, marker=mk, ms=4, ls=ls)
    ax[1].semilogy(it, [h["cu"] for h in H], color=col, marker=mk, ms=4, ls=ls, mfc="white")
    ax[2].plot(it, [h["small_gain"] for h in H], color=col, marker=mk, ms=4, ls=ls, label=lab)
    ver = [i for i, h in enumerate(H) if h["verified_at_measured"]]
    if ver:
        ax[2].plot(ver, [H[i]["small_gain"] for i in ver], "o", ms=9, mfc="none", mec=INK, mew=0.9)
ax[0].set_title(r"(a) on-policy error $\mathbb{E}_{\mu_\kappa}\|\varepsilon\|$"); ax[0].legend(fontsize=6.5)
ax[1].set_title(r"(b) $c_x$ (filled), $c_u$ (open)")
ax[1].axhline(3e-4, color=INK2, ls=":", lw=1); ax[1].text(len(it) - 1, 3.6e-4, "assumed $3\\cdot10^{-4}$", ha="right", fontsize=6.3, color=INK2)
ax[2].axhline(1, color=INK, lw=0.9, ls=":")
ax[2].set_title(r"(c) small-gain test $\rho+C\gamma$")
ax[2].set_ylim(0.98, 1.05)
ax[2].text(0.15, 1.046, f"it 0 (SafEDMD) = {HP[0]['small_gain']:.2f}, off scale", fontsize=6, color=INK2, va="top")
ax[2].text(5.9, 0.9835, "$<1$: true loop certified", fontsize=6, color=INK2, ha="right")
hv, = ax[2].plot([], [], "o", ms=7, mfc="none", mec=INK, mew=0.9)
ax[2].legend([hv], ["SDP feasible at measured $c_x,c_u$"], loc="upper right", fontsize=6, bbox_to_anchor=(1.0, 0.8))
for a in ax:
    a.set_xlabel("DAgger iteration"); a.set_xticks(it)
fig.tight_layout(w_pad=0.6)
fig.savefig("out/figs/fig_dagger_iterations.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig 7: certified regions
fig, a = plt.subplots(figsize=(W * 0.42, 2.3))
for H, col, ls, lab in [(HP[0], BLUE, "-", "SafEDMD (assumed $c$)"), (HP[-1], ORANGE, "-.", "plain DAgger (assumed $c$)"),
                        (HL[best_local], AQUA, "--", "local DAgger (measured $c$)")]:
    rg = certified_region(S, H["des"])
    g1, g2, V_ = rg["grid"]
    a.contour(g1, g2, V_, levels=[rg["c_star"]], colors=col, linestyles=ls, linewidths=1.4)
    a.plot([], [], color=col, ls=ls, label=lab + f", {100*rg['area_frac']:.1f}%")
a.add_patch(plt.Rectangle((-1, -2), 2, 4, fill=False, ls=":", color=INK2, lw=0.8))
a.text(0.98, 1.85, r"$\mathbb{X}_{\rm dep}$", ha="right", va="top", fontsize=6.5, color=INK2)
a.set_xlim(-1.1, 1.1); a.set_ylim(-2.7, 2.7)
a.set_xlabel(r"$\theta$ [rad]"); a.set_ylabel(r"$\omega$ [rad/s]")
a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6.2, ncol=1)
fig.savefig("out/figs/fig_certified_regions.pdf"); plt.close(fig)

# ---------------------------------------------------------------- summary numbers for the table
rows = [("SafEDMD", HP[0]), ("plain DAgger", HP[-1]), (f"local DAgger (it {best_local})", HL[best_local])]
for n, h in rows:
    print(f"{n:24s} conv={h['conv']:.2f} mono={h['mono']:.2f} cx={h['cx']:.2e} cu={h['cu']:.2e} J={h['J']:.2e} "
          f"C={h['C']:.2f} rho={h['rho']:.4f} gain={h['gain']:.0f} gamma={h['gamma']:.2e} sg={h['small_gain']:.3f} "
          f"wsup={h['wsup']:.2e} dev={h['dev']:.2e} ratio_sum={h['ratio_sum']:.2f} ratio_sup={h['ratio_sup']:.0f} "
          f"area={h['area']:.4f} umax_set={h['umax_set']:.1f} verified={h['verified_at_measured']}")
print("TV proxy: share of train mass inside cert set", (reg0["V"](d0["Xtr"]) <= reg0["c_star"]).mean())
print("rel err ratio onpolicy/train (SafEDMD):", rel_on0.mean() / rel_tr.mean(), " local:", rel_onL.mean() / rel_tr.mean())
