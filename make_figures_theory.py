"""Figures for "Slow sensitization could spare a healthy periodontal site but harm a healing one" (Galli, Colangelo,
Rossetti, Meleti, Calciolari; submitted to J Theor Biol). Main-text Figs. 1-6 and Supporting Information Figs. S2-S20
(Fig. S1 is the figure of Experiment 10, inside its export).

Every panel reads an archived experiment export, except Fig. 1B-C, which are recomputed here from the model equations
(the same right-hand side and RK4 step as Experiment 32, x32.py).

Usage: python make_figures_theory.py DATA_DIR OUT_DIR [F1 F2 ... S20]
DATA_DIR holds the unzipped exports, one folder each, matched by name: e06b, e07, e12, e16, e18, e18s, e20, e21, e23, e24,
e25, e32 (Experiment 32, parts A-G), e32K (part K) and e33 (Experiment 33, review checks). OUT_DIR receives one PDF and one PNG per figure and, in
OUT_DIR/source_data, one CSV per panel group.

Old -> new figure map: see FIGURE_MAP at the end of this file.
"""
import os
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import NullFormatter, FixedLocator
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style_theory import (setup, panel, save, BLUE, ORANGE, GREY, INK, INK2, MUTED, VIOLET, RED, SHADE_RED, SHADE_BLUE,
                   EPS_ORDER, EPS_COL, EPS_MK, ALPHA0, W2, DAYS, MONTH)

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures_theory"
STATIC_FOLD = 0.4682392215            # constant-plaque threshold u_up, reference set
REF = dict(n=4.0, q=4.0, K=0.9, th0=0.8, al=1.0)
GAM, HD, DT, KREG = 0.8, 0.8, 0.1, 0.05
SLOW_L, INST_L = "slow adaptation (ε = 0.01)", "instant adaptation"


def f(exp, name):
    hits = sorted(glob.glob(os.path.join(DATA, exp, "**", name), recursive=True))
    if not hits:
        raise FileNotFoundError(os.path.join(DATA, exp, "...", name))
    return hits[0]


def rd(exp, name, sub=None):
    if sub:
        hits = sorted(glob.glob(os.path.join(DATA, exp, "**", sub, name), recursive=True))
        if not hits:
            raise FileNotFoundError(os.path.join(DATA, exp, sub, name))
        return pd.read_csv(hits[0])
    return pd.read_csv(f(exp, name))


def eps_of(host):
    return float(host.replace("eps=", "").replace("eps", "")) if str(host).startswith("eps") else np.nan


def log_ticks(ax, ticks, axis="x", labels=None):
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(FixedLocator(ticks))
    a.set_ticklabels(labels or [f"{t:g}" for t in ticks])
    a.set_minor_formatter(NullFormatter())


def months_axis(ax, ticks=(0.5, 1, 3, 6, 12, 24), label="memory time, months (illustrative)"):
    sec = ax.secondary_xaxis("top", functions=(lambda u: np.asarray(u) / MONTH, lambda m: np.asarray(m) * MONTH))
    sec.set_xticks(list(ticks))
    sec.set_xticklabels([f"{t:g}" for t in ticks])
    sec.xaxis.set_minor_formatter(NullFormatter())
    sec.set_xlabel(label)
    return sec


# ============================================================================ model (as in Experiment 32, x32.py)
def rhs(y, u, p):
    H, M, A, D = y
    Aeff = p["al"] * H if p["inst"] else A
    S = M + u
    F = 0.0 if S <= 1e-300 else 1.0 / (1.0 + np.exp(np.clip(p["n"] * (np.log(p["th0"]) - Aeff - np.log(S)), -60, 60)))
    G = 0.0 if H <= 1e-300 else 1.0 / (1.0 + np.exp(np.clip(p["q"] * (np.log(p["K"]) - np.log(H)), -60, 60)))
    dA = 0.0 if p["inst"] else p["eps"] * (p["al"] * H - A)
    return np.array([-H + F, p.get("r", 1.0) * (-M + G + GAM * D), dA, 0.0])


def trace_cycles(p, peak, T=60.0, ncyc=6, every=5):
    """RK4 (dt = 0.1) under plaque u = umax (1 - exp(-k t)), removed at each recall; returns a frame of t, plaque, H, A."""
    umax = peak / (1 - np.exp(-KREG * T)); y = np.zeros(4); rows = []
    nst = int(round(T / DT))
    for c in range(ncyc):
        for s in range(nst):
            t0 = s * DT
            u0, uh, u1 = (umax * (1 - np.exp(-KREG * t)) for t in (t0, t0 + DT / 2, t0 + DT))
            k1 = rhs(y, u0, p); k2 = rhs(y + DT / 2 * k1, uh, p); k3 = rhs(y + DT / 2 * k2, uh, p); k4 = rhs(y + DT * k3, u1, p)
            y = y + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            if s % every == 0:
                rows.append((c * T + t0 + DT, u1, y[0], p["al"] * y[0] if p["inst"] else y[2]))
    return pd.DataFrame(rows, columns=["t", "plaque", "H", "A"])


def equilibrium_curve(n, q, K, th0, al):
    """Equilibria under constant plaque u (D = 0): H on a grid, u(H) = theta (H / (1 - H))^(1/n) - G(H), theta = th0 e^(-al H)."""
    H = np.linspace(1e-4, 0.9995, 20000)
    th = th0 * np.exp(-al * H)
    u = th * (H / (1 - H)) ** (1 / n) - H ** q / (H ** q + K ** q)
    du = np.gradient(u, H)
    stable = du > 0
    i = np.where(np.diff(np.sign(du)) != 0)[0]
    folds = [(u[j], H[j]) for j in i]
    return H, u, stable, folds


# ============================================================================ Fig. 1  model and recall cycles
def p_schematic(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    box = dict(u=(0.15, 0.86, "plaque u", 0.26), M=(0.15, 0.42, "microbial\nactivity M", 0.27),
               H=(0.56, 0.64, "inflammation\nH", 0.28), A=(0.88, 0.64, "response\nstate A", 0.23),
               D=(0.56, 0.13, "attachment\nloss D", 0.27))
    for k, (x, y, s_, w) in box.items():
        ec = BLUE if k == "A" else (RED if k == "D" else INK2)
        h = 0.11 if k == "u" else 0.18
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.005,rounding_size=0.02",
                                    fc="white", ec=ec, lw=0.9))
        ax.text(x, y, s_, ha="center", va="center", fontsize=7, color=INK)

    def arrow(p0, p1, rad=0.0, color=INK2):
        ax.add_patch(FancyArrowPatch(p0, p1, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=7, color=color, lw=0.9))
    arrow((0.285, 0.84), (0.42, 0.70)); arrow((0.29, 0.47), (0.42, 0.59))
    arrow((0.46, 0.55), (0.25, 0.32), rad=-0.35)
    ax.text(0.40, 0.33, "G(H)", fontsize=7, color=INK2, ha="center")
    ax.text(0.56, 0.78, "F(M + u; θ)", fontsize=7, color=INK2, ha="center")
    arrow((0.70, 0.68), (0.765, 0.68)); ax.text(0.733, 0.71, "ε", fontsize=7, color=INK2, ha="center")
    arrow((0.86, 0.55), (0.64, 0.55), rad=-0.45, color=BLUE)
    ax.text(0.86, 0.26, "θ = θ₀e^(−A)", fontsize=7, color=BLUE, ha="center")
    arrow((0.56, 0.55), (0.56, 0.22), color=RED); ax.text(0.575, 0.38, "H > h_D", fontsize=7, color=RED, ha="left")
    arrow((0.42, 0.12), (0.17, 0.32), rad=-0.3, color=RED); ax.text(0.17, 0.13, "γD", fontsize=7, color=RED)
    ax.text(0.15, 0.66, "regrows;\nremoved at recall", fontsize=7, color=INK2, ha="center", va="center")


def p_cycles(ax):
    rows = []
    for host, inst, col in (("instant", True, ORANGE), ("eps=0.01", False, BLUE)):
        p = dict(REF, eps=0.01, inst=inst)
        tb = trace_cycles(p, 0.56).assign(host=host); rows.append(tb)
    TB = pd.concat(rows)
    g = TB[TB.host == "instant"]
    ax.fill_between(g.t / 60, 0, g.plaque, color=GREY, alpha=0.25, lw=0)
    gi, gs = TB[TB.host == "instant"], TB[TB.host == "eps=0.01"]
    ax.plot(gi.t / 60, gi.H, "-", color=ORANGE, lw=1.1)
    ax.plot(gs.t / 60, gs.H, "-", color=BLUE, lw=1.2)
    ax.plot(gs.t / 60, gs.A, "--", color=BLUE, lw=1.0)
    ax.set_xlim(0, 6); ax.set_ylim(0, 1.02)
    ax.set_xlabel("recall intervals (T = 60)"); ax.set_ylabel("H, A, plaque u")
    ax.legend(handles=[Line2D([], [], color=ORANGE, label="H, instant"), Line2D([], [], color=BLUE, label="H, slow (ε = 0.01)"),
                       Line2D([], [], color=BLUE, ls="--", label="A, slow"), Patch(color=GREY, alpha=0.35, label="plaque")],
              loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=2, columnspacing=0.8)
    ax.set_ylim(0, 1.5); ax.set_yticks([0, 0.5, 1])
    sec = ax.secondary_xaxis("top", functions=(lambda x: np.asarray(x) * 100 / 30.44, lambda m: np.asarray(m) * 30.44 / 100))
    sec.set_xticks([0, 6, 12, 18]); sec.set_xlabel("months (illustrative)")
    return TB


def p_equilibria(ax):
    C = rd("e18s", "C1_sample_thresholds_completed.csv")
    r122 = C[C.set_id == 122].iloc[0]; out = []; fr = {}
    for name, pp, col, ls_ in (("reference set", (4, 4, 0.9, 0.8, 1.0), BLUE, "-"),
                               ("set 122", (r122.n, r122.q, r122.K, r122.th0, r122.a), VIOLET, "-")):
        H, u, st, folds = equilibrium_curve(*pp)
        k = slice(None, None, 20)
        ax.plot(np.where(st[k], u[k], np.nan), H[k], ls_, color=col, lw=1.3)
        ax.plot(np.where(~st[k], u[k], np.nan), H[k], ":", color=col, lw=1.1)
        fu = sorted(x for x, _ in folds); fr[name] = min(fu) / max(fu)
        for x, h in folds:
            ax.plot(x, h, "o", ms=3.5, color=col)
        out.append(pd.DataFrame(dict(set=name, H=H[k], u=u[k], stable=st[k])))
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_xlim(-0.05, 0.85); ax.set_ylim(0, 1.02)
    ax.set_xlabel("constant plaque u"); ax.set_ylabel("equilibrium inflammation H*")
    ax.text(0.03, 0.40, f"reference\nu↓/u↑ = {fr['reference set']:.2f}", color=BLUE, fontsize=7, va="center")
    ax.text(0.585, 0.33, f"set 122\nu↓/u↑ = {fr['set 122']:.2f}", color=VIOLET, fontsize=7, va="center")
    return pd.concat(out)


def fig_F1():
    fig = plt.figure(figsize=(W2 - 0.3, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1, 1], wspace=0.45, left=0.03, right=0.97, top=0.80, bottom=0.17)
    ax = fig.add_subplot(gs[0]); p_schematic(ax); panel(ax, "A", "Model of one periodontal site", dx=-0.02)
    ax = fig.add_subplot(gs[1]); TB = p_cycles(ax); panel(ax, "B", "Same plaque: instant host tips, slow does not")
    ax = fig.add_subplot(gs[2]); EQ = p_equilibria(ax); panel(ax, "C", "Constant plaque: two stable states")
    return fig, "Fig1_model", dict(B=TB, C=EQ)


# ============================================================================ Fig. 2  tolerance is a fold of the recall map
def p_branch(ax):
    A2 = rd("e18", "A2_branch_T60.csv"); A1 = rd("e18", "A1_thresholds.csv"); src = []
    for e in (0.001, 0.01, 0.1, 0.3):
        g = A2[A2.label == f"eps={e}"].sort_values("s"); st = g.multiplier < 1
        ax.plot(g.peak.where(st), g.A_reset.where(st), "-", color=EPS_COL[e], lw=1.3, label=f"ε = {e:g}")
        ax.plot(g.peak.where(~st), g.A_reset.where(~st), ":", color=EPS_COL[e], lw=1.1)
        j = g.peak.idxmax(); ax.plot(g.peak[j], g.A_reset[j], "o", ms=4, mfc="white", mec=EPS_COL[e], mew=1.0)
        src.append(g)
    inst = float(A1[(A1["T"] == 60) & (A1.host == "instant")].threshold.iloc[0])
    ax.axvline(STATIC_FOLD, color=GREY, lw=0.8, ls="--"); ax.axvline(inst, color=ORANGE, lw=1.1)
    ax.text(STATIC_FOLD + 0.002, 0.87, "u↑", color=GREY, fontsize=7, va="top")
    ax.text(inst + 0.002, 0.87, "instant", color=ORANGE, fontsize=7, va="top")
    ax.set_xlim(0.455, 0.585); ax.set_ylim(0, 0.9)
    ax.set_xlabel("plaque peak (T = 60)"); ax.set_ylabel("A at recall on the periodic orbit")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.66))
    return pd.concat(src)


def p_tolerated_kT(ax):
    A1 = rd("e18", "A1_thresholds.csv"); src = []
    for host, col, ls, lab in (("eps=0.01", BLUE, "-o", "slow (ε = 0.01)"), ("instant", ORANGE, "-s", "instant"),
                               ("reduced map (eps -> 0)", INK, "--", "slow-memory limit (ε → 0)")):
        g = A1[A1.host == host].sort_values("kT")
        ax.plot(g.kT, g.over_static, ls, color=col, lw=1.2, ms=3.5, label=lab); src.append(g)
    ax.axhline(1, color=MUTED, lw=0.6, ls=":")
    ax.set_xscale("log"); log_ticks(ax, [0.5, 1, 2, 4, 8])
    ax.set_xlabel("recall interval kT (plaque regrowth times)"); ax.set_ylabel("tolerated peak / u↑ (no persistent inflammation)")
    ax.legend(loc="upper right")
    return pd.concat(src)[["T", "kT", "host", "threshold", "over_static", "method"]]


def _thr_by_T(df, col="damage_asym"):
    d = df.assign(y=df[col] / df.u_up)
    return d.groupby(["host", "T"]).y.quantile([0.25, 0.5, 0.75]).unstack().reset_index()


def p_thr_interval(ax, which):
    if which == "fixed":
        P = rd("e32", "B_panel_memory_interval.csv"); P = P[P.host.isin(["eps0.01", "instant"])]
    else:
        P = rd("e32", "A_recall_spacing.csv"); P = P[(P.kT == 3.0) & P.host.isin(["eps0.01", "instant"])]
    S = _thr_by_T(P)
    for host, col, mk in (("eps0.01", BLUE, "o"), ("instant", ORANGE, "s")):
        g = S[S.host == host].sort_values("T")
        ax.fill_between(g["T"], g[0.25], g[0.75], color=col, alpha=0.15, lw=0)
        ax.plot(g["T"], g[0.5], "-" + mk, color=col, ms=3.5)
    ax.axhline(1, color=MUTED, lw=0.6, ls=":")
    ax.set_xscale("log"); log_ticks(ax, [10, 20, 30, 60, 120])
    ax.set_xlabel("recall interval T")
    return S.assign(profile=which)


def fig_F2():
    fig = plt.figure(figsize=(W2 - 0.15, 5.0))
    gs = fig.add_gridspec(2, 1, hspace=0.55, left=0.08, right=0.99, top=0.95, bottom=0.08)
    top = gs[0].subgridspec(1, 2, wspace=0.32); bot = gs[1].subgridspec(1, 2, wspace=0.06)
    ax = fig.add_subplot(top[0]); A = p_branch(ax); panel(ax, "A", "Tolerance ends at a fold, beyond the instant host's")
    ax = fig.add_subplot(top[1]); B = p_tolerated_kT(ax); panel(ax, "B", "Shorter recall raises the tolerated plaque peak")
    axc = fig.add_subplot(bot[0]); C = p_thr_interval(axc, "fixed")
    axd = fig.add_subplot(bot[1], sharey=axc); Dd = p_thr_interval(axd, "matched")
    axc.set_ylabel("tolerated peak, no attachment\nloss / u↑ (median, IQR)")
    plt.setp(axd.get_yticklabels(), visible=False)
    panel(axc, "C", "Fixed regrowth rate: longer T lowers both thresholds", dx=-0.2)
    panel(axd, "D", "Matched plaque (kT = 3): longer T costs mainly instant", dx=-0.04)
    axc.legend(handles=[Line2D([], [], color=BLUE, marker="o", label="slow (ε = 0.01)"),
                        Line2D([], [], color=ORANGE, marker="s", label="instant")], loc="upper right")
    axc.set_ylim(0.95, 1.75)
    return fig, "Fig2_recall_map", dict(A=A, B=B, C=C, D=Dd)


# ============================================================================ Fig. 3  latency and warning
def fig_F3():
    B1 = rd("e18", "B1_latency.csv"); R = rd("e07", "fig07_01_example_ratchets_data.csv")
    fig, axs = plt.subplots(2, 2, figsize=(W2, 4.9)); axs = axs.ravel()
    ax = axs[0]
    for e, g in B1.groupby("eps"):
        g = g.sort_values("distance")
        ax.loglog(g.distance, g.conversion_cycle, EPS_MK[e], ms=3.5, color=EPS_COL[e], mfc="white", mew=0.9)
        ax.loglog(g.distance, g.ghost_passage, "-", lw=1.0, color=EPS_COL[e])
    ax.set_xlabel("distance above the saddle-node, x"); ax.set_ylabel("recalls to persistent inflammation, N")
    panel(ax, "A", "Saddle-node theory predicts the latency, no fitting")
    ax = axs[1]
    for e, g in B1.groupby("eps"):
        g = g.sort_values("distance")
        ax.loglog(g.distance, g.conversion_cycle * e * 60, EPS_MK[e] + "-", ms=3.5, lw=0.8, color=EPS_COL[e], mfc="white", mew=0.9)
    xx = np.logspace(np.log10(B1.distance.min()), np.log10(B1.distance.max()), 30); g1 = B1[np.isclose(B1.eps, 0.001)].iloc[0]
    ax.loglog(xx, 60 * np.pi / np.sqrt(g1.normal_form_ab / 0.001 ** 2 * xx * g1.p_star), color=INK, lw=1.0, ls="--")
    ax.legend(handles=[Line2D([], [], color=EPS_COL[e], marker=EPS_MK[e], mfc="white", label=f"ε = {e:g}") for e in sorted(B1.eps.unique())]
              + [Line2D([], [], color=INK, ls="--", label="slow-memory limit")], loc="upper right")
    ax.set_xlabel("distance above the saddle-node, x"); ax.set_ylabel("latency in memory times, εT·N")
    panel(ax, "B", "In memory times, latencies collapse onto one curve")
    ax = axs[2]
    g = R[R.host.str.startswith("slow") & np.isclose(R.peak, 0.575)].sort_values("cycle")
    rec = g.cycle + 1
    ax.plot(rec, g.H_peak, "-", color=BLUE, lw=1.2, label="highest H")
    ax.plot(rec, g.H_min, "--", color=BLUE, lw=1.2, label="lowest H")
    ax.axhline(0.5, color=MUTED, lw=0.6, ls=":")
    for c, lab, y, side in ((12, "inflamed", 0.36, 1), (21, "damaging", 0.12, -1), (33, "persistent", 0.08, 1)):
        ax.axvline(c, color=INK2, lw=0.6, ls=":")
        ax.text(c + 0.8 * side, y, f"{c}: {lab}", fontsize=7, color=INK2, va="center", ha="left" if side > 0 else "right")
    ax.set_xlim(0, 60); ax.set_ylim(0, 1.05)
    ax.set_xlabel("recall (reference set, peak 0.575, ε = 0.01)"); ax.set_ylabel("H")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.4), title="per interval", title_fontsize=7)
    panel(ax, "C", "Bleeding, then attachment loss, then persistence")
    ax = axs[3]
    for e, gg in B1.groupby("eps"):
        gg = gg.sort_values("distance")
        ax.semilogx(gg.distance, gg.first_inflamed_recall / gg.conversion_cycle, EPS_MK[e] + "-", ms=3.5, lw=0.8,
                    color=EPS_COL[e], mfc="white", mew=0.9, label=f"ε = {e:g}")
    ax.set_ylim(0, 0.6)
    ax.set_xlabel("distance above the saddle-node, x"); ax.set_ylabel("first inflamed recall / N")
    panel(ax, "D", "Bleeding at recall always precedes persistence")
    fig.tight_layout(h_pad=1.6, w_pad=1.6)
    return fig, "Fig3_latency", dict(ABD=B1, C=g)


# ============================================================================ Fig. 4  when slow adaptation protects (never inflamed)
def p_two_endpoints(ax):
    B = rd("e20", "B1_damage_tolerance.csv"); M = rd("e32", "B_margins_sample.csv")
    B["key"] = B.key.astype(str); M["key"] = M.key.astype(str)
    J = B.merge(M[["source", "key", "damage_asym"]], on=["source", "key"], how="inner").rename(columns={"damage_asym": "damage_margin_asym"})
    sty = {"entrapped": ("o", BLUE, "persistent past the fold"), "recurrent": ("x", VIOLET, "recurrent past the fold"),
           "undetermined": ("s", GREY, "undetermined"), "no fold (low branch entrapped)": ("D", INK2, "no fold (grid)")}
    for s_, (mk, col, lab) in sty.items():
        g = J[J.state == s_]
        if len(g):
            ax.plot(g.entrapment_margin, g.damage_margin_asym, mk, ms=3, color=col, mew=0.8, alpha=0.85,
                    mfc="none" if mk in "osD" else col, label=f"{lab} ({len(g)})")
    ax.axhline(1, color=INK2, lw=0.6); ax.axvline(1, color=INK2, lw=0.6)
    ax.axvspan(0.45, 1, color=SHADE_RED, lw=0, zorder=0)
    ax.set_xlim(0.45, 1.27); ax.set_ylim(0.97, 1.25)
    ax.set_xlabel("margin by persistent inflammation"); ax.set_ylabel("margin by attachment loss (asymptotic)")
    ax.legend(loc="lower left", handletextpad=0.3)
    return J


def p_margin_memory(ax):
    C = rd("e32", "C_memory_duration.csv"); C = C[C.start == "never"].copy()
    C["thr"] = C.damage_asym / C.u_up
    inst = C[C.host == "instant"].set_index(["r", "set_id"]).thr
    C["margin"] = C.thr.values / inst.loc[list(zip(C.r, C.set_id))].values
    rows = []
    for r_, ls, mk in ((1.0, "-", "o"), (0.03, "--", "s")):
        g = C[(C.r == r_) & C.host.str.startswith("eps")].copy(); g["eps"] = g.host.map(eps_of); g["mem"] = 1 / g.eps
        s = g.groupby("mem").margin.quantile([0.25, 0.5, 0.75]).unstack().sort_index()
        if r_ == 1.0:
            ax.fill_between(s.index, s[0.25], s[0.75], color=BLUE, alpha=0.15, lw=0)
        ax.plot(s.index, s[0.5], ls + mk, color=BLUE, ms=3.5, mfc="white" if r_ == 0.03 else BLUE)
        a0 = C[(C.r == r_) & (C.host == "alpha0")].margin.median()
        rows.append(s.reset_index().assign(r=r_, alpha0_median=a0))
    ax.axhline(1, color=ORANGE, lw=1.1)
    ax.text(3.2, 1.008, "instant adaptation", color=ORANGE, fontsize=7, va="bottom")
    ax.axvline(60, color=INK2, lw=0.6, ls=":"); ax.text(64, 1.045, "one recall\ninterval", color=INK2, fontsize=7, va="bottom")
    ax.set_xscale("log"); log_ticks(ax, [3.3, 10, 33, 100, 333, 1000], labels=["3.3", "10", "33", "100", "333", "1000"])
    ax.set_xlabel("memory time 1/ε (model units)"); ax.set_ylabel("margin by attachment loss\n(slow / instant; median, IQR)")
    ax.set_ylim(0.98, 1.22)
    ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", label="fast microbial return (r = 1)"),
                       Line2D([], [], color=BLUE, ls="--", marker="s", mfc="white", label="slow return (r = 0.03)")],
              loc="lower right")
    months_axis(ax, ticks=(0.25, 1, 3, 12, 36), label="memory time, months (illustrative)")
    return pd.concat(rows)


def p_memory_interval_map(ax, fig):
    P = rd("e32", "B_panel_memory_interval.csv")
    inst = P[P.host == "instant"].set_index(["T", "set_id"]).damage_asym
    S = P[P.host.str.startswith("eps")].copy()
    S["margin"] = S.damage_asym.values / inst.loc[list(zip(S["T"], S.set_id))].values
    S["eps"] = S.host.map(eps_of)
    med = S.groupby(["eps", "T"]).margin.median().unstack().reindex(EPS_ORDER)
    unc = S.groupby(["eps", "T"]).asym_unconverged.sum().unstack().reindex(EPS_ORDER)
    im = ax.imshow(med.values, origin="lower", cmap="Blues", vmin=1.0, vmax=1.22, aspect="auto")
    Ts = list(med.columns)
    for i in range(med.shape[0]):
        for j in range(med.shape[1]):
            v = med.values[i, j]; star = "*" if unc.values[i, j] > 0 else ""
            ax.text(j, i, f"{v:.2f}{star}", ha="center", va="center", fontsize=7, color="white" if v > 1.14 else INK)
    ax.set_xticks(range(len(Ts))); ax.set_xticklabels([f"{t:g}" for t in Ts])
    ax.set_yticks(range(len(EPS_ORDER))); ax.set_yticklabels(["1000", "333", "100", "33", "10", "3.3"])
    ax.set_xlabel("recall interval T"); ax.set_ylabel("memory time 1/ε")
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, ticks=[1.0, 1.1, 1.2]); cb.set_label("median margin (12 sets)")
    cb.outline.set_visible(False)
    out = med.stack().rename("median_margin").reset_index().merge(unc.stack().rename("n_unconverged").reset_index())
    return out


def p_damage_law(ax):
    K = rd("e32K", "K_power_law_damage.csv")
    w = K.pivot_table(index=["law", "set_id"], columns="host", values="damage_100").reset_index()
    w["margin"] = w["eps0.01"] / w["instant"]
    laws = [l for l in sorted(w.law.unique()) if l > 0]
    s = w.groupby("law").margin.agg(["min", "median", "max"])
    x = np.array(laws)
    ax.fill_between(x, s.loc[laws, "min"], s.loc[laws, "max"], color=BLUE, alpha=0.15, lw=0)
    ax.plot(x, s.loc[laws, "median"], "-o", color=BLUE, ms=3.5)
    thr = s.loc[0.0]
    ax.errorbar([6.5], [thr["median"]], yerr=[[thr["median"] - thr["min"]], [thr["max"] - thr["median"]]], fmt="D",
                color=INK, ms=4, capsize=2, lw=0.9)
    ax.text(6.5, thr["max"] + 0.008, "threshold\nlaw", ha="center", va="bottom", fontsize=7, color=INK)
    ax.axhline(1, color=ORANGE, lw=1.1)
    ax.set_xscale("log"); log_ticks(ax, [0.5, 0.75, 1, 1.5, 2, 4, 6.5], labels=["0.5", "0.75", "1", "1.5", "2", "4", ""])
    ax.set_xlim(0.42, 9)
    ax.set_xlabel("damage-law exponent p   (dD/dt ∝ H^p)"); ax.set_ylabel("margin by attachment loss\n(median, range, 240 sets)")
    ax.set_ylim(0.98, 1.26)
    return w


def fig_F4():
    fig, axs = plt.subplots(2, 2, figsize=(W2 - 0.1, 5.6), gridspec_kw=dict(hspace=0.62, wspace=0.42))
    axs = axs.ravel()
    A = p_two_endpoints(axs[0]); panel(axs[0], "A", "Never inflamed: attachment margin > 1 in every set", dx=-0.2)
    B = p_margin_memory(axs[1]); panel(axs[1], "B", "Protection grows with memory time, then plateaus", dy=1.17)
    C = p_memory_interval_map(axs[2], fig); panel(axs[2], "C", "Margin > 1 at every memory time and interval")
    D = p_damage_law(axs[3]); panel(axs[3], "D", "Damage law sets the size of protection, not its sign")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.90, bottom=0.08)
    return fig, "Fig4_when_slow_adaptation_protects", dict(A=A, B=B, C=C, D=D)


# ============================================================================ Fig. 5  inflammatory history
def p_theta_map(ax, set_id=0):
    MP = rd("e32", "D_frozen_cycle_maps.csv"); CR = rd("e32", "D_averaged_map_criteria.csv")
    C = rd("e18s", "C1_sample_thresholds_completed.csv")
    a = float(C[C.set_id == set_id].a.iloc[0])
    g = MP[MP.set_id == set_id].sort_values("A"); c = CR[CR.set_id == set_id].iloc[0]
    ax.axvspan(c.A_d, g.A.max(), color=SHADE_RED, lw=0, zorder=0)
    ax.plot(g.A, a * g.Theta, "-", color=BLUE, lw=1.4)
    ax.plot([0, g.A.max()], [0, g.A.max()], color=INK2, lw=0.7, ls="--")
    for x, filled in ((c.A_low, True), (c.A_s, False), (c.A_dis, True)):
        y = np.interp(x, g.A, a * g.Theta)
        ax.plot(x, y, "o", ms=5, color=BLUE, mfc=BLUE if filled else "white", mew=1.1, zorder=5)
    ax.axvline(c.A_d, color=RED, lw=0.9); ax.axvline(c.A_s, color=INK2, lw=0.8, ls=":")
    W = rd("e33", "A_full_model_windows.csv"); w = W[(W.eps == 0.001) & (W.set_id == set_id)].iloc[0]
    A_esc = w.phi_esc * w.A_dis
    ax.axvline(A_esc, color=VIOLET, lw=0.9, ls="--")
    ax.text(c.A_d - 0.015, 0.55, "A_d: cycle\ndamages", color=RED, fontsize=7, va="center", ha="right")
    ax.text(c.A_s + 0.015, 0.35, "A_s: basin\nboundary\n(D fixed)", color=INK2, fontsize=7, va="center", ha="left")
    ax.text(A_esc + 0.012, 0.13, "full model\ntips (ε = 0.001)", color=VIOLET, fontsize=7, va="center", ha="left")
    ax.text(c.A_low + 0.03, 0.012, "low cycle", fontsize=7, color=BLUE, va="bottom")
    ax.text(c.A_dis, np.interp(c.A_dis, g.A, a * g.Theta) - 0.1, "disease", fontsize=7, color=BLUE, ha="center", va="top")
    ax.set_xlim(0, 1.1); ax.set_ylim(0, 1.08)
    ax.set_xlabel("response state at recall, A_k"); ax.set_ylabel("αΘ(A): sensitization the cycle drives")
    ax.text(0.02, 0.98, "A_{k+1} = λA_k + (1 − λ)αΘ(A_k)", transform=ax.transAxes, ha="left", va="top", fontsize=7, color=INK2)
    return g.assign(alpha=a, A_d=c.A_d, A_s=c.A_s, A_esc_full_eps0001=A_esc)


def p_phi_pred(ax):
    CR = rd("e32", "D_averaged_map_criteria.csv"); rows = []
    for e in (0.001, 0.003, 0.01):
        x, y = CR[f"phi_sim_eps{e:g}"], CR[f"phi_map_eps{e:g}"]
        ax.plot(x, y, EPS_MK[e], ms=3, color=EPS_COL[e], mfc="none", mew=0.8, alpha=0.9, label=f"ε = {e:g} (εT = {e * 60:.2g})")
        rows.append(pd.DataFrame(dict(set_id=CR.set_id, eps=e, phi_sim=x, phi_map=y)))
    lo, hi = 0.2, 0.95
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.7, ls="--")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("crossover φ*, full simulation"); ax.set_ylabel("crossover φ*, averaged map (no fit)")
    ax.legend(loc="upper left", handletextpad=0.2)
    return pd.concat(rows)


def _therapy_margins():
    C = rd("e32", "C_memory_duration.csv"); C["thr"] = C.damage_asym / C.u_up
    ref = C[(C.start == "never") & (C.host == "instant")].set_index(["r", "set_id"]).thr
    T = C[C.start == "therapy"].copy()
    T["margin"] = T.thr.values / ref.loc[list(zip(T.r, T.set_id))].values
    return C, T


def p_history_months(ax):
    C, T = _therapy_margins(); rows = []
    for e in (0.003, 0.01, 0.03, 0.1, 0.3):
        g = T[(T.r == 1.0) & (T.host == f"eps{e:g}") & T.ok]
        s = g.groupby("months").margin.quantile([0.25, 0.5, 0.75]).unstack()
        if e == 0.01:
            ax.fill_between(s.index, s[0.25], s[0.75], color=EPS_COL[e], alpha=0.15, lw=0)
        ax.plot(s.index, s[0.5], "-" + EPS_MK[e], color=EPS_COL[e], ms=3.5, label=f"{1 / e / MONTH:.2g} mo (ε = {e:g})")
        rows.append(s.reset_index().assign(eps=e))
    ax.axhline(1, color=ORANGE, lw=1.1)
    ax.set_xticks([0, 1, 3, 6, 12]); ax.set_xlim(-0.4, 12.4)
    ax.set_xlabel("months of plaque control after therapy (illustrative)")
    ax.set_ylabel("margin by attachment loss\n(vs instant, never inflamed)")
    ax.legend(loc="lower right", title="memory time", ncol=1)
    ax.set_ylim(0.5, 1.22)
    return pd.concat(rows)


def p_relapse(ax):
    C, T = _therapy_margins(); rows = []
    for r_, ls, mk in ((1.0, "-", "o"), (0.03, "--", "s")):
        g = T[(T.r == r_) & (T.months == 12) & T.host.str.startswith("eps")].copy(); g["mem"] = 1 / g.host.map(eps_of)
        s = (1 - g.groupby("mem").ok.mean()) * 100
        ax.plot(s.index, s.values, ls + mk, color=BLUE, ms=3.5, mfc="white" if r_ == 0.03 else BLUE,
                label="fast microbial return (r = 1)" if r_ == 1 else "slow return (r = 0.03)")
        rows.append(s.rename("pct_relapsed").reset_index().assign(r=r_))
    ax.set_xscale("log"); log_ticks(ax, [3.3, 10, 33, 100, 333], labels=["3.3", "10", "33", "100", "333"])
    ax.set_xlabel("memory time 1/ε (model units)"); ax.set_ylabel("sites relapsing during plaque control (%)")
    ax.set_ylim(-1, 32); ax.legend(loc="upper left")
    months_axis(ax, ticks=(0.25, 1, 3, 12), label="memory time, months (illustrative)")
    return pd.concat(rows)


def fig_F5():
    fig, axs = plt.subplots(2, 2, figsize=(W2, 5.8), gridspec_kw=dict(hspace=0.62, wspace=0.42))
    axs = axs.ravel()
    A = p_theta_map(axs[0]); panel(axs[0], "A", "Damage begins inside the basin of recovery (D fixed)")
    B = p_phi_pred(axs[1]); panel(axs[1], "B", "Map matches the crossover at slow adaptation", dx=-0.25)
    Cc = p_history_months(axs[2]); panel(axs[2], "C", "After therapy, long memory harms for months")
    Dd = p_relapse(axs[3]); panel(axs[3], "D", "Longer memory, more sites fail to resolve or relapse", dy=1.17)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.92, bottom=0.08)
    return fig, "Fig5_inflammatory_history", dict(A=A, B=B, C=Cc, D=Dd)


# ============================================================================ Fig. 6  recurrent bleeding and re-instrumentation
def p_orbit(ax, cid, TR, CS, title):
    for host, col in (("instant", ORANGE), ("eps=0.01", BLUE)):
        g = TR[(TR.case == cid) & (TR.host == host)]; t = (g.t - g.t.min()) / 60
        if host == "instant":
            ax.fill_between(t, 0, g.plaque, color=GREY, alpha=0.25, lw=0)
        ax.plot(t, g.H, "-", color=col, lw=1.2); ax.plot(t, g.A, "--", color=col, lw=1.0)
    ax.axhline(0.5, color=MUTED, lw=0.5, ls=":")
    c = CS[CS.case == cid].iloc[0]
    ax.set_ylim(0, 1.12); ax.set_xlim(0, 3); ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel(f"last three intervals; set {int(c.set_id)}, peak {c.peak:.3f}")
    ax.set_title(title)


def p_recurrent_condition(ax):
    G = rd("e32", "G_recurrent_condition.csv"); G["rec5"] = G.recurrent_window > 0.05; rows = []
    for host, col in (("eps0.01", BLUE), ("instant", ORANGE)):
        for an, ls, mk in ((True, "-", "o"), (False, "--", "s")):
            g = G[(G.host == host) & (G.analysed == an)].groupby("r").rec5.mean() * 100
            ax.plot(g.index, g.values, ls + mk, color=col, ms=3.5, mfc=col if an else "white")
            rows.append(g.rename("pct_recurrent").reset_index().assign(host=host, analysed=an))
    ax.set_xscale("log"); log_ticks(ax, [0.03, 0.1, 0.3, 1])
    ax.set_xlabel("rate of microbial return r"); ax.set_ylabel("sets with a recurrent window > 5% (%)")
    ax.set_ylim(-3, 103)
    ax.legend(handles=[Line2D([], [], color=BLUE, label="slow"), Line2D([], [], color=ORANGE, label="instant"),
                       Line2D([], [], color=INK2, marker="o", label="u↓/u↑ < 0.43 (240)"),
                       Line2D([], [], color=INK2, ls="--", marker="s", mfc="white", label="u↓/u↑ ≥ 0.43 (61)")],
              loc="lower right", bbox_to_anchor=(1.0, 0.2))
    return pd.concat(rows)


def p_retreated(ax, r_):
    src = []
    for host, col, z in (("instant", ORANGE, 1), ("eps=0.01", BLUE, 2)):
        g = rd("e23", f"A_r{r_:g}{'.0' if r_ == 1 else ''}_{host}_on_detection_per_cycle.csv.gz", sub="23A_recurrent_sites_treated")
        g = g[g.position == "mid"].sort_values(["set_id", "cycle"])
        for sid, gs in g.groupby("set_id"):
            ax.plot(gs.cycle, gs.D, "-", color=col, lw=0.5, alpha=0.5, zorder=z)
        med = g.groupby("cycle").D.median()
        ax.plot(med.index, med.values, "-", color=col, lw=1.8, zorder=z + 2)
        src.append(g[["set_id", "cycle", "D", "inflamed_at_recall", "entrapped", "debrided"]].assign(r=r_, host=host))
    ax.set_xlim(0, 120); ax.set_ylim(-0.02, 1.0)
    ax.set_xlabel("recall (35 recurrent sets)"); ax.set_ylabel("attachment loss D")
    return pd.concat(src)


def p_matched_schedule(ax):
    E = rd("e32", "E_summary.csv"); E = E[E.rule == "inflamed"]
    x = np.arange(3); w = 0.36
    for k, (r_, col, lab) in enumerate(((1.0, BLUE, "fast return (r = 1)"), (0.03, INK2, "slow return (r = 0.03)"))):
        g = E[np.isclose(E.r, r_)].iloc[0]
        v = [g.slow_gt_40, g.slow_gt_100, g.slow_gt_150]
        ax.bar(x + (k - 0.5) * w, v, w * 0.92, color=col, alpha=0.9 if k == 0 else 0.55, label=lab,
               hatch="" if k == 0 else "///", edgecolor="white", lw=0)
        for xi, vi in zip(x + (k - 0.5) * w, v):
            ax.text(xi, vi + 4, f"{int(vi)}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(["40", "100", "150"]); ax.set_ylim(0, 345)
    ax.axhline(240, color=MUTED, lw=0.6, ls=":")
    ax.set_xlabel("by recall"); ax.set_ylabel("sets where slow loses more (of 240)")
    ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.02))
    return E


def fig_F6():
    TR = rd("e18s", "S3_traces_last3.csv"); CS = rd("e18s", "S3_cases.csv")
    fig = plt.figure(figsize=(W2 - 0.2, 7.4))
    top = fig.add_gridspec(1, 3, wspace=0.12, left=0.08, right=0.99, top=0.95, bottom=0.73)
    mid = fig.add_gridspec(1, 2, wspace=0.32, left=0.08, right=0.99, top=0.62, bottom=0.39)
    bot = fig.add_gridspec(1, 2, wspace=0.06, left=0.08, right=0.99, top=0.29, bottom=0.06)
    cases = [("reference_instant_entrapped", "slow: low cycle; instant: persistent"), ("set122_recurrent", "both recurrent"),
             ("set122_memory_entrapped", "slow: persistent; instant: recurrent")]
    for k, (cid, ttl) in enumerate(cases):
        ax = fig.add_subplot(top[0, k]); p_orbit(ax, cid, TR, CS, ttl)
        if k == 0:
            ax.set_ylabel("H (solid), A (dashed)"); panel(ax, "A", None, dx=-0.2)
            ax.legend(handles=[Line2D([], [], color=BLUE, label="slow"), Line2D([], [], color=ORANGE, label="instant"),
                               Patch(color=GREY, alpha=0.35, label="plaque")], loc="center right", bbox_to_anchor=(1.0, 0.68))
        else:
            ax.set_yticklabels([])
    ax = fig.add_subplot(mid[0, 0]); B = p_recurrent_condition(ax); panel(ax, "B", "Slow host recurs only when microbial return is fast", dx=-0.17)
    ax = fig.add_subplot(mid[0, 1]); E = p_matched_schedule(ax); panel(ax, "C", "Same debridement: slow loses more if return is fast", dx=-0.17)
    axc = fig.add_subplot(bot[0, 0]); C1 = p_retreated(axc, 1.0); panel(axc, "D", "Re-instrumented, r = 1: slow overtakes instant", dx=-0.12)
    axc.legend(handles=[Line2D([], [], color=BLUE, lw=1.8, label="slow, median"), Line2D([], [], color=ORANGE, lw=1.8, label="instant, median")],
               loc="upper left")
    axd = fig.add_subplot(bot[0, 1], sharey=axc); C3 = p_retreated(axd, 0.03); panel(axd, "E", "Re-instrumented, r = 0.03: slow mostly spared", dx=-0.04)
    axd.set_ylabel(""); plt.setp(axd.get_yticklabels(), visible=False)
    return fig, "Fig6_recurrent_bleeding", dict(A_traces=TR, A_cases=CS, B=B, C=E, DE=pd.concat([C1, C3]))


# ============================================================================ Supporting Information
GREEN, TEAL = "#2f7d32", EPS_COL[0.03]


def fig_S2():
    """Verification: integrator, saddle-nodes, reduced map (old S2, unchanged content)."""
    V = rd("e07", "validation_vs_LSODA.csv"); A1 = rd("e18", "A1_thresholds.csv"); S1 = rd("e18s", "S1_reduced_map.csv")
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.6))
    ax = axs[0]; x = np.arange(len(V))
    ax.bar(x - 0.18, V.max_abs_theta_diff, 0.36, color=BLUE, label="threshold θ")
    ax.bar(x + 0.18, V.max_abs_Hmin_diff, 0.36, color=TEAL, hatch="///", edgecolor="white", lw=0, label="minimum H")
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([f"{r.peak:g}\n{r.T:g}\n{r.eps:g}" for r in V.itertuples()])
    ax.set_xlabel("run: plaque peak, T, ε"); ax.set_ylim(top=1e-3)
    ax.set_ylabel("max |RK4 − LSODA|"); ax.legend(loc="upper left", ncol=2); panel(ax, "A", "RK4 matches LSODA within 10⁻⁴", dx=-0.27)
    ax = axs[1]; m = A1[A1.method == "fold"].copy(); m["eT"] = m.eps * m["T"]
    ax.loglog(m.eT, (m.multiplier_at_fold - 1).abs().clip(lower=1e-6), "o", ms=3.5, color=BLUE)
    ax.axhline(0.01, color=RED, lw=0.6, ls=":"); ax.set_xlabel("εT"); ax.set_ylabel("|multiplier − 1| at the fold")
    panel(ax, "B", "Folds are saddle-nodes", dx=-0.25)
    ax = axs[2]; ax.hist(S1.rm_fold_error_eps0001 * 100, bins=30, color=BLUE, alpha=0.85)
    ax.set_xlabel("reduced map / exact fold − 1 (%)"); ax.set_ylabel("parameter sets"); panel(ax, "C", "Reduced map: error < 0.025%")
    fig.tight_layout(w_pad=1.5)
    return fig, "FigS2_verification", dict(A=V, B=m, C=S1)


def fig_S3():
    """Entrapment margin (old S3)."""
    C = rd("e18s", "C1_sample_thresholds_completed.csv"); D = rd("e18s", "D1_margin_grid_completed.csv")
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.8), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    sty = {"entrapped": ("o", BLUE, "persistent"), "recurrent": ("x", VIOLET, "recurrent"), "undetermined": ("s", GREY, "undetermined")}
    for s_, (mk, col, lab) in sty.items():
        g = C[C.post_fold_eps0001 == s_]
        axs[0].plot(g.fold_ratio, g.margin_eps0001, mk, ms=3, color=col, mfc="none" if mk != "x" else col, mew=0.8, label=f"{lab} ({len(g)})")
        axs[1].plot(g.instant_over_static, g.margin_eps0001, mk, ms=3, color=col, mfc="none" if mk != "x" else col, mew=0.8)
    for ax in axs[:2]:
        ax.axhline(1, color=INK2, lw=0.6); ax.set_ylabel("tolerated peak, ε = 0.001 / instant")
    axs[0].set_xlabel("u↓ / u↑"); axs[0].legend(loc="lower left", title="past the fold", title_fontsize=7); panel(axs[0], "A", "Below 1 only in recurrent sets")
    axs[1].set_xscale("log"); log_ticks(axs[1], [1, 1.5, 2, 2.5])
    axs[1].set_xlabel("instant: tolerated peak / u↑"); panel(axs[1], "B", "Lowest where instant does best")
    ax = axs[2]; off = np.where(np.isclose(D.th0, 0.7), 0.035, 0.0)
    sc = ax.scatter(D.fold_ratio, D.a + off, c=D.margin, cmap="RdBu", vmin=0.6, vmax=1.4, s=12, marker="s", lw=0)
    for s_, mk in (("recurrent", "o"), ("no fold (low branch entrapped)", "D")):
        g = D[D.state == s_]; o = np.where(np.isclose(g.th0, 0.7), 0.035, 0)
        ax.scatter(g.fold_ratio, g.a + o, s=26, facecolors="none", edgecolors=INK, lw=0.6, marker=mk, label="recurrent" if s_ == "recurrent" else "no fold")
    ax.axvline(0.326, color=INK, lw=0.7, ls=":")
    cb = fig.colorbar(sc, ax=ax, fraction=0.06, pad=0.03, ticks=[0.6, 1.0, 1.4]); cb.set_label("ε = 0.01 / instant"); cb.outline.set_visible(False)
    ax.set_xlabel("u↓ / u↑"); ax.set_ylabel("α (θ₀ = 0.7 offset +0.035)"); ax.legend(loc="lower left"); panel(ax, "C", "Grid: < 1 above u↓/u↑ = 0.33")
    fig.tight_layout(w_pad=1.2)
    return fig, "FigS3_entrapment_margin", dict(AB=C, C=D)


def fig_S4():
    """Scope (old S4): excluded sets, eps x T map, damage onset vs fold, h_D and delta, slow recolonization."""
    A = rd("e21", "A1_unfiltered.csv"); A = A[~A.anchor.astype(bool)]
    B20 = rd("e20", "B1_damage_tolerance.csv"); M = rd("e21", "B1_eps_T_map.csv")
    C = rd("e21", "C1_hD_delta.csv"); D = rd("e21", "D1_r003_damage.csv")
    fig, axs = plt.subplots(2, 3, figsize=(W2, 5.3)); axs = axs.ravel()
    ax = axs[0]
    ax.plot(B20.entrapment_margin, B20.damage_margin, "o", ms=2.5, color=GREY, alpha=0.6, label=f"analysed ({len(B20)})")
    ax.plot(A.entrapment_margin, A.damage_margin, "^", ms=3, color=VIOLET, label=f"u↓/u↑ ≥ 0.43 ({len(A)})")
    ax.axhline(1, color=INK2, lw=0.6); ax.axvline(1, color=INK2, lw=0.6)
    ax.set_xlabel("margin by persistent inflammation"); ax.set_ylabel("margin by attachment loss"); ax.legend(loc="lower right")
    panel(ax, "A", "Excluded sets are protected too")
    ax = axs[1]
    M = M.assign(margin_capped=np.minimum(M.damage_mem, M.p_fold.where(M.kind == "fold", np.inf)) / M.damage_instant)
    mt = M.pivot_table(index="eps", columns="T", values="margin_capped", aggfunc="min")
    ax.imshow(mt.values, origin="lower", cmap="Blues", vmin=1.0, vmax=1.22, aspect="auto")
    ax.set_xticks(range(len(mt.columns))); ax.set_xticklabels([f"{c:g}" for c in mt.columns])
    ax.set_yticks(range(len(mt.index))); ax.set_yticklabels([f"{c:g}" for c in mt.index])
    for i_ in range(mt.shape[0]):
        for j_ in range(mt.shape[1]):
            ax.text(j_, i_, f"{mt.values[i_, j_]:.2f}", ha="center", va="center", fontsize=7, color="white" if mt.values[i_, j_] > 1.14 else INK)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.tick_params(length=0); ax.set_xlabel("recall interval T"); ax.set_ylabel("memory rate ε"); panel(ax, "B", "Smallest margin stays above 1")
    ax = axs[2]; Ts = sorted(M["T"].unique()); Tcol = dict(zip(Ts, ["#9ab7dd", "#6f97cf", "#3f75bd", "#2a5ea3", "#173f79", "#0a2650"][:len(Ts)]))
    for Tn, g in M[M.kind == "fold"].groupby("T"):
        gg = g.groupby("eps").damage_over_fold.median()
        ax.semilogx(gg.index, gg.values, "o-", ms=3, lw=1.0, color=Tcol[Tn], label=f"T = {Tn:g}")
    ax.axhline(1, color=INK2, lw=0.6); ax.set_xlabel("memory rate ε"); ax.set_ylabel("damage threshold / fold (median)")
    ax.set_ylim(0.95, None); ax.legend(ncol=2, loc="lower left"); panel(ax, "C", "Damage onset within 7% of fold")
    ax = axs[3]
    conds = [(0.5, 0.001), (0.6, 0.001), (0.7, 0.001), (0.8, 0.001), (0.9, 0.001), (0.8, 0.0001), (0.8, 0.0003), (0.8, 0.003)]
    bp = ax.boxplot([C[np.isclose(C.hD, h) & np.isclose(C.delta, d)].damage_margin.values for h, d in conds], widths=0.55,
                    patch_artist=True, medianprops=dict(color=INK), flierprops=dict(ms=2))
    for b in bp["boxes"]:
        b.set(facecolor="#dbe8f8", edgecolor=BLUE)
    ax.set_xticks(range(1, len(conds) + 1))
    ax.set_xticklabels([f"h_D {h:g}" for h, d in conds[:5]] + [f"δ {d:g}" for h, d in conds[5:]], rotation=45, ha="right")
    ax.axhline(1, color=INK2, lw=0.6); ax.set_ylabel("margin by attachment loss"); panel(ax, "D", "Margin > 1 for every h_D and δ")
    ax = axs[4]; g = D[D.source == "18D"]
    sc = ax.scatter(g.margin_eps001, g.entrapment_margin_r003, c=g.fold_ratio.clip(lower=0), cmap="viridis", vmin=0, vmax=0.9, s=10)
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02); cb.set_label("u↓/u↑"); cb.outline.set_visible(False)
    ax.plot([0.45, 1.25], [0.45, 1.25], color=MUTED, lw=0.6, ls=":"); ax.axhline(1, color=INK2, lw=0.6); ax.axvline(1, color=INK2, lw=0.6)
    ax.set_xlabel("margin, persistent infl., r = 1"); ax.set_ylabel("same, r = 0.03"); panel(ax, "E", "Slow return: < 1 only at high u↓/u↑")
    ax = axs[5]
    for src, mk, col, lab in (("18C", "o", BLUE, "sample"), ("18D", "s", VIOLET, "grid")):
        g = D[D.source == src]
        ax.plot(g.entrapment_margin_r003, g.damage_margin_r003, mk, ms=3, color=col, mfc="none", mew=0.8, label=f"{lab} ({len(g)})")
    ax.axhline(1, color=INK2, lw=0.6); ax.axvline(1, color=INK2, lw=0.6)
    ax.set_xlabel("margin, persistent infl., r = 0.03"); ax.set_ylabel("margin, attachment loss, r = 0.03"); ax.legend(loc="lower right")
    panel(ax, "F", "Slow return: margin > 1")
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    return fig, "FigS4_scope", dict(A=A, BC=M, D=C, EF=D)


def fig_S5():
    """Recolonization and gingivitis (old S5)."""
    C1 = rd("e23", "C1_state_by_r.csv", sub="23C_recurrent_vs_r"); LOE = rd("e23", "D1_experimental_gingivitis.csv", sub="23D_experimental_gingivitis")
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.8))
    ax = axs[0]; rs = np.sort(C1.r.unique())
    cnt = C1.groupby("r").post_fold.value_counts().unstack(fill_value=0).reindex(rs, fill_value=0)
    for st_, col, mk in (("recurrent", VIOLET, "o"), ("entrapped", BLUE, "s"), ("undetermined", GREY, "^")):
        if st_ in cnt:
            ax.semilogx(cnt.index, cnt[st_], "-" + mk, ms=3.5, lw=1.0, color=col, label="persistent" if st_ == "entrapped" else st_)
    log_ticks(ax, list(rs)); ax.set_xlabel("rate of microbial return r"); ax.set_ylabel("sets (recurrent at r = 1)")
    ax.set_ylim(-1, 37); ax.legend(loc="center left"); panel(ax, "A", "Recurrence needs fast return")
    ax = axs[1]
    g0 = LOE[(LOE.residual_over_u_up == 0) & np.isclose(LOE.r, 1.0)]
    for a0, col, mk in zip(sorted(g0[g0.host == "eps=0.01"].A0.unique()), ["#6f97cf", "#2a5ea3", "#0a2650"], ["o", "s", "D"]):
        g = g0[(g0.host == "eps=0.01") & np.isclose(g0.A0, a0) & (g0.H_day21 > 0.5)].sort_values("target_over_u_up")
        ax.plot(g.target_over_u_up, g.days_to_H_below_05, "-" + mk, ms=3.5, lw=1.1, color=col, label=f"slow, start A = {a0:g}")
    g = g0[(g0.host == "instant") & (g0.H_day21 > 0.5)].sort_values("target_over_u_up")
    ax.plot(g.target_over_u_up, g.days_to_H_below_05, "-^", ms=3.5, lw=1.1, color=ORANGE, label="instant")
    ax.axhline(7, color=MUTED, lw=0.6, ls=":")
    ax.set_xlabel("plaque at day 21 (× u↑)"); ax.set_ylabel("days to stop bleeding after hygiene")
    ax.legend(loc="upper left"); ax.set_ylim(-0.5, 19); panel(ax, "B", "Experimental gingivitis resolves")
    ax = axs[2]
    g1 = LOE[(LOE.residual_over_u_up == 0) & np.isclose(LOE.A0, 0) & np.isclose(LOE.target_over_u_up, LOE.target_over_u_up.max())]
    for host, col, mk in (("instant", ORANGE, "^"), ("eps=0.01", BLUE, "o"), ("eps=0.003", EPS_COL[0.003], "s")):
        g = g1[g1.host == host].sort_values("r")
        ax.semilogx(g.r, g.days_to_H_below_05, "-" + mk, ms=3.5, lw=1.1, color=col, label="instant" if host == "instant" else "ε = " + host.split("=")[1])
    ax.axhline(7, color=MUTED, lw=0.6, ls=":")
    rr = np.sort(g1.r.unique()); log_ticks(ax, list(rr))
    ax.set_xlabel("rate of microbial return r"); ax.set_ylabel("days to stop bleeding after hygiene"); ax.set_ylim(-0.5, 19)
    ax.legend(loc="upper left"); panel(ax, "C", "Slow host stops bleeding sooner")
    fig.tight_layout(w_pad=1.2)
    return fig, "FigS5_recolonization_and_gingivitis", dict(A=C1, BC=LOE)


def fig_S6():
    """Slow plaque ramps (old S6)."""
    RW = rd("e06b", "fig01_corrected_width_vs_speed_data.csv"); W6 = rd("e06b", "experiment06B_summary.csv")
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    for reg, col, mk, lab in (("bistable_equilibrium_hysteresis", BLUE, "o", "bistable (reference set)"), ("monostable_dynamic_lag", GREY, "s", "single-state set")):
        g = RW[(RW.regime == reg) & RW.complete_cycle].sort_values("ramp_speed")
        ax.loglog(g.ramp_speed, g.H05_hysteresis_width, "-" + mk, ms=3.5, color=col, label=lab)
    weq = float(W6[W6.metric == "equilibrium_bistable_width"].value.iloc[0])
    ax.axhline(weq, color=BLUE, lw=0.7, ls=":"); ax.text(ax.get_xlim()[1] / 1.3, weq * 0.88, f"equilibrium width {weq:.3f}", fontsize=7, color=BLUE, ha="right", va="top")
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("ramp speed |du/dt|"); ax.set_ylabel("width of the H = 0.5 loop in u"); ax.legend(loc="lower right")
    fig.tight_layout()
    return fig, "FigS6_slow_ramps", dict(A=RW)


def fig_S7():
    """Recall map details: tolerated peak for all memory rates, reduced map, best memory time (old S7 A, C, D)."""
    A1 = rd("e18", "A1_thresholds.csv"); S1 = rd("e18s", "S1_reduced_map.csv")
    S4 = rd("e18s", "S4_eps_scan.csv"); S4o = rd("e18s", "S4_optimum.csv")
    fig, axs = plt.subplots(1, 3, figsize=(W2, 3.1))
    ax = axs[0]; src = []
    for e in EPS_ORDER:
        g = A1[A1.host == f"eps={e}"].sort_values("kT")
        ax.plot(g.kT, g.over_static, "-" + EPS_MK[e], ms=3, lw=1.0, color=EPS_COL[e], label=f"ε = {e:g}"); src.append(g)
    g = A1[A1.host == "instant"].sort_values("kT"); ax.plot(g.kT, g.over_static, "-o", ms=3, color=ORANGE, label="instant"); src.append(g)
    g = A1[A1.host.str.startswith("reduced")].sort_values("kT"); ax.plot(g.kT, g.over_static, "--", color=INK, label="ε → 0"); src.append(g)
    ax.axhline(1, color=MUTED, lw=0.6, ls=":"); ax.set_xscale("log"); log_ticks(ax, [0.5, 1, 2, 4, 8])
    ax.set_ylim(0.97, 1.98)
    ax.set_xlabel("recall interval kT"); ax.set_ylabel("tolerated peak / u↑"); ax.legend(ncol=2, loc="upper right", columnspacing=0.6)
    panel(ax, "A", "Every memory rate tolerates\nmore than the instant host")
    ax = axs[1]
    ax.plot(S1.fold_eps0001, S1.reduced_map_fold, "o", ms=3, color=BLUE, mfc="none", mew=0.8, label="loss of the low orbit")
    rec = S1.eps0001 / S1.fold_eps0001 > 1.001
    ax.plot(S1.eps0001[rec], S1.reduced_map[rec], "x", ms=3.5, color=VIOLET, label="entrapment, where it differs")
    ax.plot([0.39, 1.08], [0.39, 1.08], color=MUTED, lw=0.6, ls=":"); ax.set_xlim(0.39, 1.08); ax.set_ylim(0.39, 1.08)
    ax.set_xlabel("exact threshold (ε = 0.001)"); ax.set_ylabel("reduced-map threshold (ε → 0)"); ax.legend(loc="lower right")
    panel(ax, "B", "Reduced map matches the\nexact threshold (240 sets)")
    ax = axs[2]; Ts = [10, 15, 20, 30, 40, 60]
    Tcol = dict(zip(Ts, ["#9ab7dd", "#6f97cf", "#3f75bd", "#2a5ea3", "#173f79", "#0a2650"]))
    g4 = S4[np.isfinite(S4.eps) & (S4.eps > 0)]
    for Tn, g in g4.groupby("T"):
        g = g.sort_values("eps"); ax.plot(g.eps, (g.over_instant - 1) * 100, "-o", ms=2.5, lw=1.0, color=Tcol[int(Tn)], label=f"T = {Tn:g}")
        o = S4o[S4o["T"] == Tn].iloc[0]
        if Tn < 60:
            ax.plot(o.eps_best, (o.over_instant_best - 1) * 100, "*", ms=8, color=Tcol[int(Tn)], mec="white", mew=0.4)
    ax.axhline(0, color=ORANGE, lw=1.0); ax.set_xscale("log"); ax.set_xlabel("memory rate ε"); ax.set_ylabel("tolerated peak above instant (%)")
    ax.set_ylim(-1, 27); ax.legend(ncol=3, loc="upper left", columnspacing=0.6); panel(ax, "C", "Best memory rate for entrapment\ndepends on the interval")
    fig.tight_layout(w_pad=1.2)
    return fig, "FigS7_recall_map_details", dict(A=pd.concat(src), B=S1, C=g4, C_best=S4o)


def fig_S8():
    """Latency details: local exponent and late warning (old S8 inset and D)."""
    B1 = rd("e18", "B1_latency.csv"); B2 = rd("e18", "B2_exponent.csv")
    fig, axs = plt.subplots(1, 2, figsize=(W2 * 0.7, 2.7))
    ax = axs[0]
    for e, g in B2[(B2.kind == "local") & (B2.distance <= 2e-2)].groupby("eps"):
        g = g.sort_values("distance"); ax.semilogx(g.distance, g.exponent, "-" + EPS_MK[e], ms=3, lw=0.9, color=EPS_COL[e], mfc="white", label=f"ε = {e:g}")
    ax.axhline(0.5, color=INK, lw=0.7, ls=":"); ax.set_xlabel("distance above the saddle-node, x"); ax.set_ylabel("local exponent of N in x")
    ax.legend(loc="lower left"); panel(ax, "A", "Local exponent tends to 1/2\nat the saddle-node")
    ax = axs[1]
    for e, g in B1.groupby("eps"):
        g = g.sort_values("distance")
        ax.semilogx(g.distance, (g.conversion_cycle - g.first_damaging_recall) * e * 60, "-" + EPS_MK[e], ms=3, lw=0.9, color=EPS_COL[e], mfc="white")
    ax.set_ylim(0, 35); ax.set_xlabel("distance above the saddle-node, x"); ax.set_ylabel("lead of first damaging recall\n(memory times)")
    panel(ax, "B", "First attachment loss leads\npersistence by 3.5–32 memory times")
    fig.tight_layout(w_pad=1.5)
    return fig, "FigS8_latency_details", dict(A=B2, B=B1)


def fig_S9():
    """Experiment 32A: recall spacing at a matched plaque profile, per set."""
    A = rd("e32", "A_recall_spacing.csv"); A["thr"] = A.damage_asym / A.u_up; A["ent"] = A.entrapment / A.u_up
    P = rd("e32", "B_panel_memory_interval.csv")
    fig, axs = plt.subplots(2, 2, figsize=(W2, 5.0), sharex=True); axs = axs.ravel()
    for k, kT in enumerate((3.0, 1.5)):
        ax = axs[k]
        for host, col in (("instant", ORANGE), ("eps0.01", BLUE)):
            g = A[(A.kT == kT) & (A.host == host)]
            for sid, gs in g.groupby("set_id"):
                ax.plot(gs["T"], gs.thr, "-", color=col, lw=0.5, alpha=0.5)
            m = g.groupby("T").thr.median(); ax.plot(m.index, m.values, "-o", color=col, lw=1.8, ms=3.5)
        ax.set_ylabel("damage threshold / u↑"); panel(ax, "AB"[k], f"kT = {kT:g}: longer T erodes mainly the instant host")
        ax.axhline(1, color=MUTED, lw=0.6, ls=":")
    axs[0].legend(handles=[Line2D([], [], color=BLUE, lw=1.8, marker="o", label="slow (ε = 0.01), median"),
                           Line2D([], [], color=ORANGE, lw=1.8, marker="o", label="instant, median")], loc="upper right")
    ax = axs[2]
    for kT, ls in ((3.0, "-"), (1.5, "--")):
        for host, col, mk in (("instant", ORANGE, "s"), ("eps0.01", BLUE, "o")):
            m = A[(A.kT == kT) & (A.host == host)].groupby("T").ent.median()
            ax.plot(m.index, m.values, ls + mk, color=col, ms=3.5, mfc="white" if ls == "--" else col)
    ax.set_ylabel("entrapment threshold / u↑ (median)"); ax.set_xlabel("recall interval T")
    ax.legend(handles=[Line2D([], [], color=INK2, ls="-", label="kT = 3"), Line2D([], [], color=INK2, ls="--", label="kT = 1.5")], loc="lower left")
    panel(ax, "C", "Entrapment: slow above instant at every T")
    ax = axs[3]; rows = []
    for lab, df, ls, mk in (("kT = 3", A[A.kT == 3.0], "-", "o"), ("kT = 1.5", A[A.kT == 1.5], "--", "s"),
                            ("k = 0.05 (fixed)", P[P.host.isin(["eps0.01", "instant"])], ":", "D")):
        w = df.pivot_table(index=["T", "set_id"], columns="host", values="damage_asym")
        mg = (w["eps0.01"] / w["instant"]).groupby("T").median()
        ax.plot(mg.index, mg.values, ls + mk, color=BLUE, ms=3.5, mfc="white", label=lab); rows.append(mg.rename("margin").reset_index().assign(profile=lab))
    ax.axhline(1, color=ORANGE, lw=1.0); ax.set_xlabel("recall interval T"); ax.set_ylabel("damage margin, slow / instant (median)")
    ax.legend(loc="lower right"); panel(ax, "D", "With plaque profile matched, margin grows with T")
    for ax in axs:
        ax.set_xscale("log"); log_ticks(ax, [10, 20, 30, 60, 120])
    fig.tight_layout(h_pad=1.5, w_pad=1.5)
    return fig, "FigS9_matched_profile", dict(ABC=A, D=pd.concat(rows))


def fig_S10():
    """Experiment 32B: asymptotic against finite-horizon damage margins; margin by memory rate at each interval."""
    M = rd("e32", "B_margins_sample.csv"); P = rd("e32", "B_panel_memory_interval.csv")
    cols = [c for c in M.columns if c.startswith("damage_d")]
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.9))
    ax = axs[0]
    for src, mk, col in (("18C", "o", BLUE), ("18D", "s", VIOLET)):
        g = M[M.source == src]
        ax.plot(g.damage_asym, g["damage_d0.001_h100"], mk, ms=3, color=col, mfc="none", mew=0.8, label=f"{'240 sets' if src == '18C' else '242 grid points'}")
    lo, hi = M.damage_asym.min() - 0.01, M.damage_asym.max() + 0.01
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.6, ls="--"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("asymptotic margin"); ax.set_ylabel("margin, 100 recalls, δ = 0.001"); ax.legend(loc="upper left")
    panel(ax, "A", "Finite follow-up matches\nthe asymptotic margin")
    ax = axs[1]
    d = pd.DataFrame({c.replace("damage_d", "δ ").replace("_h", ", ") + " recalls": (M[c] - M.damage_asym).abs().max() for c in cols}, index=[0]).T[0]
    ax.barh(range(len(d)), d.values, color=BLUE); ax.set_yticks(range(len(d))); ax.set_yticklabels(d.index)
    ax.set_xlabel("max |finite − asymptotic margin|"); panel(ax, "B", "Largest difference < 0.008\n(482 cases)", dx=-0.45)
    ax = axs[2]
    inst = P[P.host == "instant"].set_index(["T", "set_id"]).damage_asym
    S = P[P.host.str.startswith("eps")].copy(); S["margin"] = S.damage_asym.values / inst.loc[list(zip(S["T"], S.set_id))].values
    S["eps"] = S.host.map(eps_of); md = S.groupby(["T", "eps"]).margin.median().reset_index()
    Ts = sorted(md["T"].unique()); Tcol = dict(zip(Ts, ["#9ab7dd", "#6f97cf", "#3f75bd", "#2a5ea3", "#173f79", "#0a2650"]))
    for Tn, g in md.groupby("T"):
        ax.semilogx(g.eps, g.margin, "-o", ms=3, lw=1.0, color=Tcol[Tn], label=f"T = {Tn:g}")
        b = g.loc[g.margin.idxmax()]; ax.plot(b.eps, b.margin, "*", ms=8, color=Tcol[Tn], mec="white", mew=0.4)
    ax.axhline(1, color=ORANGE, lw=1.0); ax.set_xlabel("memory rate ε"); ax.set_ylabel("damage margin (median, 12 sets)")
    ax.set_ylim(0.955, None); ax.legend(ncol=2, loc="lower left", columnspacing=0.6); panel(ax, "C", "Longer intervals favour\nslower memory")
    fig.tight_layout(w_pad=1.2)
    return fig, "FigS10_asymptotic_threshold", dict(A=M, B=d.rename("max_abs_diff").reset_index(), C=md)


def fig_S11():
    """Slow recolonization (old S9)."""
    C3 = rd("e20", "C1_r003.csv")
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    for s_, (mk, col, lab) in {"entrapped": ("o", BLUE, "persistent"), "recurrent": ("x", VIOLET, "recurrent"), "undetermined": ("s", GREY, "undetermined")}.items():
        g = C3[C3.post_fold_eps001 == s_]
        if len(g):
            ax.plot(g.margin_r1, g.margin_r003, mk, ms=3.2, color=col, mfc="none" if mk != "x" else col, mew=0.8, label=f"{lab} at r = 1 ({len(g)})")
    ax.axhline(1, color=INK2, lw=0.6); ax.axvline(1, color=INK2, lw=0.6); ax.plot([0.98, 1.25], [0.98, 1.25], ":", color=MUTED, lw=0.6)
    ax.set_xlim(0.55, 1.25); ax.set_ylim(0.8, 1.25)
    ax.set_xlabel("margin by persistent inflammation, r = 1"); ax.set_ylabel("same, r = 0.03"); ax.legend(loc="lower right")
    fig.tight_layout()
    return fig, "FigS11_slow_recolonization", dict(A=C3)


def fig_S12():
    """Experiment 32C details: memory axis per set, slow microbial return, sets below 1, entry sensitization."""
    C, T = _therapy_margins()
    fig, axs = plt.subplots(2, 2, figsize=(W2, 5.2)); axs = axs.ravel()
    ax = axs[0]; nv = C[(C.start == "never") & (C.r == 1.0)].copy()
    inst = nv[nv.host == "instant"].set_index("set_id").thr; nv["margin"] = nv.thr.values / inst.loc[nv.set_id].values
    order = ["eps0.3", "eps0.1", "eps0.03", "eps0.01", "eps0.003", "eps0.001", "alpha0"]
    data = [nv[nv.host == h].margin.values for h in order]
    bp = ax.boxplot(data, widths=0.6, patch_artist=True, medianprops=dict(color=INK), flierprops=dict(ms=2))
    for b, h in zip(bp["boxes"], order):
        b.set(facecolor="white", edgecolor=EPS_COL.get(eps_of(h), ALPHA0))
    ax.set_xticks(range(1, 8)); ax.set_xticklabels(["3.3", "10", "33", "100", "333", "1000", "α = 0"])
    ax.axhline(1, color=ORANGE, lw=1.0); ax.set_xlabel("memory time 1/ε"); ax.set_ylabel("damage margin, never inflamed (r = 1)")
    panel(ax, "A", "Never inflamed: margin > 1 at every memory time")
    ax = axs[1]; rows = []
    for e in (0.003, 0.01, 0.03, 0.1, 0.3):
        g = T[(T.r == 0.03) & (T.host == f"eps{e:g}") & T.ok].groupby("months").margin.median()
        ax.plot(g.index, g.values, "-" + EPS_MK[e], color=EPS_COL[e], ms=3.5, label=f"ε = {e:g}"); rows.append(g.rename("margin").reset_index().assign(eps=e))
    ax.axhline(1, color=ORANGE, lw=1.0); ax.set_xticks([0, 1, 3, 6, 12]); ax.set_xlabel("months of plaque control (illustrative)")
    ax.set_ylabel("damage margin after therapy"); ax.legend(loc="lower right"); panel(ax, "B", "Slow return: long memory recovers more slowly")
    ax = axs[2]
    for e in (0.003, 0.01, 0.03):
        g = T[(T.r == 1.0) & (T.host == f"eps{e:g}") & T.ok].groupby("months").margin.apply(lambda x: (x < 1).mean() * 100)
        ax.plot(g.index, g.values, "-" + EPS_MK[e], color=EPS_COL[e], ms=3.5, label=f"ε = {e:g}")
    ax.set_xticks([0, 1, 3, 6, 12]); ax.set_xlabel("months of plaque control (illustrative)")
    ax.set_ylabel("resolved sites with margin < 1 (%)"); ax.legend(loc="upper right"); panel(ax, "C", "Harmed sites decline with plaque control (r = 1)")
    ax = axs[3]
    g = T[(T.months == 0) & (T.r == 1.0)].copy(); g["mem"] = g.host.map(lambda h: 1 / eps_of(h) if h != "instant" else 0.5)
    s = g.groupby("mem").phi_entry.median()
    ax.semilogx(s.index[s.index > 1], s.values[s.index > 1], "-o", color=BLUE, ms=3.5)
    ax.semilogx([0.5], [s.loc[0.5]], "s", color=ORANGE, ms=4.5); ax.text(0.6, s.loc[0.5] + 0.04, "instant", color=ORANGE, fontsize=7)
    log_ticks(ax, [0.5, 3.3, 10, 33, 100, 333], labels=["inst.", "3.3", "10", "33", "100", "333"])
    ax.set_xlabel("memory time 1/ε"); ax.set_ylabel("sensitization at entry, A/A_dis (median)"); ax.set_ylim(0, 1.05)
    panel(ax, "D", "Longer memory enters maintenance more sensitized")
    fig.tight_layout(h_pad=1.5, w_pad=1.5)
    return fig, "FigS12_memory_axis_details", dict(A=nv, B=pd.concat(rows), CD=T)


LAWS = ["threshold", "linear", "square", "quartic", "sigmoid"]
LAWLAB = ["[H − 0.8]₊", "H", "H²", "H⁴", "sigmoid"]


def fig_S13():
    """Damage laws: Experiment 24A and the power-law family of Experiment 32K."""
    AL = rd("e24", "A1_burden_all.csv", sub="24A_damage_laws"); TL = rd("e24", "A2_tolerance_all.csv", sub="24A_damage_laws")
    KB = rd("e32K", "K_burden_summary.csv")
    fig, axs = plt.subplots(2, 2, figsize=(W2, 5.2)); axs = axs.ravel()
    ax = axs[0]
    for j, (pos, col, hatch) in enumerate((("0.95 x fold", BLUE, ""), ("1.05 x fold", ORANGE, "///"))):
        data = [np.log10(AL[(AL.law == law) & (AL.position == pos)].ratio.clip(1e-4, 1e4)) for law in LAWS]
        bp = ax.boxplot(data, positions=np.arange(len(LAWS)) * 3 + j, widths=0.8, patch_artist=True, showfliers=False, medianprops=dict(color=INK))
        for b in bp["boxes"]:
            b.set(facecolor="white", edgecolor=col, hatch=hatch)
    ax.axhline(0, color=INK2, lw=0.6); ax.set_xticks(np.arange(len(LAWS)) * 3 + 0.5); ax.set_xticklabels(LAWLAB)
    ax.set_ylabel("log₁₀ damage, slow / instant")
    ax.legend(handles=[Patch(facecolor="white", edgecolor=BLUE, label="0.95 × slow tolerance"), Patch(facecolor="white", edgecolor=ORANGE, hatch="///", label="1.05 × slow tolerance")], loc="lower left")
    panel(ax, "A", "Below its tolerance, slow host accrues far less")
    ax = axs[1]
    ab = AL[AL.position.isin(["1.05 x fold", "1.2 x fold", "entrapment gap"])]
    for k_, (grp, col, hatch, lab) in enumerate((("recurrent", VIOLET, "", "recurrent"), ("straight to entrapment", BLUE, "///", "straight to persistent (≈ 0)"),
                                                 ("entrapment-margin < 1", GREY, "...", "persistence margin < 1"))):
        fr = [ab[(ab.group == grp) & (ab.law == law)].memory_more.mean() for law in LAWS]
        ax.bar(np.arange(len(LAWS)) + 0.27 * (k_ - 1), fr, 0.27, color=col, hatch=hatch, edgecolor="white", lw=0, label=lab)
    ax.set_xticks(range(len(LAWS))); ax.set_xticklabels(LAWLAB); ax.set_ylim(0, 1.4)
    ax.set_ylabel("fraction of runs, slow > instant"); ax.legend(loc="upper left", ncol=1); panel(ax, "B", "Above its tolerance, slow host mostly loses more")
    ax = axs[2]
    bp = ax.boxplot([TL[(TL.law == law) & TL.defined].margin for law in LAWS], patch_artist=True, showfliers=True, medianprops=dict(color=INK), flierprops=dict(ms=2))
    for b in bp["boxes"]:
        b.set(facecolor="white", edgecolor=BLUE)
    ax.axhline(1, color=ORANGE, lw=1.0); ax.set_xticks(range(1, 6)); ax.set_xticklabels(LAWLAB)
    ax.set_ylabel("damage margin (calibrated laws)"); panel(ax, "C", "No calibrated damage law gives a margin below 1")
    ax = axs[3]
    for fr, col, mk in ((0.5, "#6f97cf", "s"), (0.9, BLUE, "o"), (0.95, "#0a2650", "D")):
        g = KB[(KB.frac_fold == fr) & (KB.law > 0)].sort_values("law")
        ax.semilogy(g.law, g.median_ratio, "-" + mk, color=col, ms=3.5, label=f"{fr:g} × slow tolerance")
    ax.axhline(1, color=ORANGE, lw=1.0); ax.set_xscale("log"); log_ticks(ax, [0.5, 0.75, 1, 1.5, 2, 4])
    ax.set_xlabel("damage-law exponent p (dD/dt ∝ H^p)"); ax.set_ylabel("D at recall 100, slow / instant")
    ax.legend(loc="lower left"); panel(ax, "D", "Power laws: below tolerance, slow never accrues more", dx=-0.22)
    fig.tight_layout(h_pad=1.5, w_pad=1.5)
    return fig, "FigS13_damage_laws", dict(AB=AL, C=TL, D=KB)


def fig_S14():
    """Prescribed residual sensitization (old S13, Experiment 24B)."""
    MG = rd("e24", "B2_margins.csv", sub="24B_prescribed_start"); CX = rd("e24", "B4_crossover.csv", sub="24B_prescribed_start")
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.9))
    ax = axs[0]; ecol = {0.003: EPS_COL[0.003], 0.01: BLUE, 0.03: EPS_COL[0.03], 0.1: EPS_COL[0.1]}
    for e in sorted(MG.eps.unique()):
        g = MG[(MG.eps == e) & (MG.D0 == 0)].groupby("phi").margin
        ax.plot(g.median().index, g.median().values, "-" + EPS_MK.get(e, "o"), ms=3, color=ecol[e], label=f"ε = {e:g}")
    g = MG[(MG.eps == 0.01) & (MG.D0 == 0.1)].groupby("phi").margin
    ax.plot(g.median().index, g.median().values, "--", color=BLUE, label="ε = 0.01, D₀ 0.1")
    ax.axhline(1, color=ORANGE, lw=1.0); ax.set_xlabel("residual A at entry / A_dis"); ax.set_ylabel("damage margin, slow / instant")
    ax.legend(loc="lower left"); panel(ax, "A", "Residual sensitization at entry\ncan reverse the margin")
    ax = axs[1]; c = CX[(CX.eps == 0.01) & (CX.D0 == 0)]
    for st_, (mk, col) in {"entrapped": ("o", BLUE), "recurrent": ("x", VIOLET), "undetermined": ("s", GREY)}.items():
        g = c[c.post_fold_eps001 == st_]
        ax.plot(g.fold_ratio, g.phi_star, mk, ms=3, color=col, mfc="none" if mk != "x" else col, mew=0.8,
                label=f"{'persistent' if st_ == 'entrapped' else st_} ({len(g)})")
    ax.set_xlabel("u↓ / u↑"); ax.set_ylabel("crossover φ* (ε = 0.01)"); ax.legend(loc="upper left")
    panel(ax, "B", "Low-u↓/u↑ sites are harmed by\nless residual sensitization")
    ax = axs[2]; es = [e for e in sorted(CX.eps.unique()) if (CX[(CX.eps == e) & (CX.D0 == 0)].kind == "crossover").any()]
    data = [CX[(CX.eps == e) & (CX.D0 == 0) & (CX.kind == "crossover")].months_star for e in es]
    bp = ax.boxplot(data, patch_artist=True, medianprops=dict(color=INK), flierprops=dict(ms=2))
    for b, e in zip(bp["boxes"], es):
        b.set(facecolor="white", edgecolor=ecol[e])
    ax.set_xticks(range(1, len(es) + 1)); ax.set_xticklabels([f"{1 / e / MONTH:.2g} mo" for e in es])
    ax.set_xlabel("memory time (illustrative)"); ax.set_ylabel("months for A to decay to φ*"); ax.set_yscale("log")
    panel(ax, "C", "Longer memory, longer\nwindow of vulnerability")
    fig.tight_layout(w_pad=1.2)
    return fig, "FigS14_prescribed_start", dict(A=MG, BC=CX)


def fig_S15():
    """Generated history after therapy (old S14, Experiment 24D)."""
    DM = rd("e24", "D2_margins.csv", sub="24D_generated_history"); SD = rd("e24", "D3_summary.csv", sub="24D_generated_history")
    RT = rd("e24", "D4_reference_trajectories.csv", sub="24D_generated_history")
    fig, axs = plt.subplots(2, 3, figsize=(W2, 5.3)); axs = axs.ravel()
    ecol = {0.003: EPS_COL[0.003], 0.01: BLUE, 0.03: EPS_COL[0.03]}
    NM = rd("e33", "C_not_maintained.csv"); NM = NM[NM.protocol == "equilibrium"]
    main = NM.groupby(["eps", "D0"]).maintained.agg(lambda s_: 100 * (~s_.astype(bool)).mean()).rename("pct").reset_index()
    ax = axs[0]; d0s = sorted(main.D0.unique()); x = np.arange(len(d0s)); w = 0.25
    for k_, e in enumerate(sorted(main.eps.unique())):
        g = main[main.eps == e].set_index("D0").reindex(d0s)
        ax.bar(x + (k_ - 1) * w, g.pct, w, color=ecol[e], label=f"ε = {e:g}")
    ax.set_xticks(x); ax.set_xticklabels([f"D₀ {d:g}" for d in d0s]); ax.set_ylabel("sites not maintained (%)")
    ax.legend(loc="upper left"); panel(ax, "A", "Residual loss blocks maintenance")
    ax = axs[1]; g = SD[(SD.eps == 0.01) & (SD.D0 == 0) & (SD.r == 1.0) & (SD["T"] == 60.0)].sort_values("months")
    for col_, ls in (("memory_more_loss_4", "-"), ("memory_more_loss_10", "--"), ("memory_more_loss_30", "-."), ("memory_more_loss_100", ":")):
        ax.plot(g.months, g[col_] / g.n_compared, ls, marker="o", ms=3, color=BLUE, label=f"by recall {col_.split('_')[-1]}")
    ax.set_xticks([0, 1, 3, 6, 12]); ax.set_xlabel("months from therapy to entry"); ax.set_ylabel("fraction, slow > instant new loss")
    ax.legend(loc="upper right"); panel(ax, "B", "Excess loss only with early entry")
    ax = axs[2]
    base = SD[(SD.eps == 0.01) & (SD.D0 == 0) & (SD.r == 1.0) & (SD["T"] == 60.0)].sort_values("months")
    ax.plot(base.months, base.margin_median, "-o", ms=3, color=BLUE, label="r = 1, T = 60")
    for (r_, Tr), col, mk, lab in (((0.03, 60.0), GREEN, "s", "r = 0.03, T = 60"), ((1.0, 40.0), "#6f97cf", "^", "r = 1, T = 40"), ((1.0, 120.0), VIOLET, "D", "r = 1, T = 120")):
        g = SD[(SD.eps == 0.01) & (SD.D0 == 0) & (SD.r == r_) & (SD["T"] == Tr)].sort_values("months")
        ax.plot(g.months, g.margin_median, "--" + mk, ms=3, color=col, label=lab)
    ax.axhline(1, color=ORANGE, lw=1.0); ax.set_xticks([0, 1, 3, 6, 12]); ax.set_xlabel("months from therapy to entry"); ax.set_ylabel("margin, slow / instant")
    ax.legend(loc="lower right"); panel(ax, "C", "Same recovery at other r and T")
    ax = axs[3]; g = DM[(DM.eps == 0.01) & (DM.D0_target == 0) & (DM.r == 1.0) & (DM["T"] == 60.0)]
    s = g.groupby("months")[["A_entry_rel", "A_rel_exponential"]].median()
    ax.plot(s.index, s.A_entry_rel, "-o", ms=3.5, color=BLUE, label="full model"); ax.plot(s.index, s.A_rel_exponential, "--", color=INK2, label="exponential decay")
    ax.set_xticks([0, 1, 3, 6, 12]); ax.set_xlabel("months after therapy"); ax.set_ylabel("A at entry / A in disease")
    ax.legend(loc="upper right"); panel(ax, "D", "A decays near-exponentially")
    ax = axs[4]; gg = RT[np.isclose(RT.peak, 0.53)]
    gi = gg[(gg.host == "instant") & (gg.start == "never diseased")]
    ax.plot(gi.cycle, gi.new_loss, "-", color=ORANGE, lw=1.6, label="instant (any start)")
    for st_, col, ls in (("0 months after therapy", "#0a2650", "-"), ("3 months after therapy", "#2a5ea3", "-"), ("12 months after therapy", "#6f97cf", "-"), ("never diseased", BLUE, ":")):
        g2 = gg[(gg.host != "instant") & (gg.start == st_)]
        ax.plot(g2.cycle, g2.new_loss, ls, color=col, lw=1.1, label="slow, never inflamed" if st_ == "never diseased" else "slow, " + st_.replace(" months after therapy", " mo"))
    ax.set_xlim(0, 100); ax.set_xlabel("recall after entry (reference, peak 0.53)"); ax.set_ylabel("new attachment loss")
    ax.legend(loc="upper left"); panel(ax, "E", "Entry at 12 mo spares slow host")
    ax = axs[5]; m = DM[(DM.r == 1) & (DM["T"] == 60) & (DM.eps == 0.01)]; rows = []
    for d0, col, mk in ((0.0, BLUE, "o"), (0.05, "#6f97cf", "s"), (0.1, "#0a2650", "^")):
        q = m[m.D0_target == d0]; okk = q.groupby("set_id").both_maintained.all(); keep = okk[okk].index
        h = q[q.set_id.isin(keep)].groupby("months").margin.median()
        ax.plot(h.index, h.values, "-" + mk, ms=3, color=col, label=f"D₀ {d0:g} ({len(keep)} sets)")
        rows.append(pd.DataFrame(dict(D0=d0, months=h.index, cohort_median=h.values, n_cohort=len(keep))))
    ax.axhline(1, color=ORANGE, lw=1.0); ax.set_xticks([0, 1, 3, 6, 12]); ax.set_xlabel("months from therapy to entry"); ax.set_ylabel("margin, slow / instant")
    ax.legend(loc="lower right"); panel(ax, "F", "D₀ barely shifts recovery")
    fig.tight_layout(h_pad=1.3, w_pad=0.9)
    return fig, "FigS15_generated_history", dict(A=main, BC=SD, D=s.reset_index(), E=gg, F=pd.concat(rows))


def fig_S16():
    """Experiment 32D details (top) and Experiment 33 full-model checks of the recovery mechanism (bottom)."""
    CR = rd("e32", "D_averaged_map_criteria.csv")
    W = rd("e33", "A_full_model_windows.csv"); TRJ = rd("e33", "D_reference_trajectories.csv")
    MB = rd("e33", "B_post_treatment_mechanism.csv")
    fig, axs = plt.subplots(2, 3, figsize=(W2, 5.6)); axs = axs.ravel()
    ax = axs[0]
    for e in (0.003, 0.01, 0.03):
        ax.plot(CR[f"months_sim_eps{e:g}"], CR[f"months_map_eps{e:g}"], EPS_MK[e], ms=3, color=EPS_COL[e], mfc="none", mew=0.8, label=f"ε = {e:g}")
    hi = np.nanmax(CR[[c for c in CR.columns if c.startswith("months_")]].values) * 1.05
    ax.plot([0, hi], [0, hi], color=INK2, lw=0.6, ls="--"); ax.set_xlim(-0.5, hi); ax.set_ylim(-0.5, hi)
    ax.set_xlabel("months of plaque control, simulation"); ax.set_ylabel("months, averaged map"); ax.legend(loc="upper left")
    panel(ax, "A", "Averaged map slightly overestimates\nthe time to the crossover")
    ax = axs[1]; es = [0.001, 0.003, 0.01, 0.03]
    data = [(CR[f"phi_map_eps{e:g}"] - CR[f"phi_sim_eps{e:g}"]).dropna() for e in es]
    bp = ax.boxplot(data, patch_artist=True, medianprops=dict(color=INK), flierprops=dict(ms=2))
    for b, e in zip(bp["boxes"], es):
        b.set(facecolor="white", edgecolor=EPS_COL[e])
    ax.set_xticks(range(1, 5)); ax.set_xticklabels([f"{e * 60:.2g}" for e in es]); ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xlabel("εT"); ax.set_ylabel("φ*, map − simulation"); panel(ax, "B", "Map error at the tested\nresponse rates")
    ax = axs[2]; w1 = W[W.eps == 0.001].set_index("set_id").reindex(CR.set_id)
    ax.plot(CR.fold_ratio, CR.A_d / CR.A_dis, "o", ms=3, color=RED, mfc="none", mew=0.8, label="A_d (D fixed)")
    ax.plot(CR.fold_ratio, CR.A_s / CR.A_dis, "s", ms=3, color=INK2, mfc="none", mew=0.8, label="A_s (D fixed)")
    ax.plot(CR.fold_ratio, w1.phi_esc_no_feedback.values, "v", ms=3, color=GREY, mfc="none", mew=0.8, label="tips, full model, D fixed")
    ax.plot(CR.fold_ratio, w1.phi_esc.values, "^", ms=3, color=VIOLET, mfc="none", mew=0.8, label="tips, full model, damage on")
    ax.set_xlabel("u↓ / u↑"); ax.set_ylabel("boundary / A in disease"); ax.set_ylim(0, 1.55); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.legend(loc="upper left", fontsize=7)
    panel(ax, "C", "Damage feedback lowers the\ntipping start in every set")
    # D, E: reference set at the instant host's comparison peak, eps = 0.001
    cases = [((0.45, 0.001), BLUE, "-", "A₀ = 0.45, damage on"), ((0.50, 0.001), VIOLET, "-", "A₀ = 0.50, damage on"),
             ((0.50, 0.0), GREY, "--", "A₀ = 0.50, D fixed at 0")]
    ax = axs[3]
    for (a0, de), col, ls, lab in cases:
        g = TRJ[(TRJ.A0 == a0) & (TRJ.delta == de)]
        ax.plot(g.recall, g.H_max, ls, color=col, lw=1.1, label=lab)
    ax.axhline(HD, color=RED, lw=0.6, ls=":"); ax.set_xlim(0, 160); ax.set_ylim(0, 1.05)
    ax.set_xlabel("recall (reference set, ε = 0.001)"); ax.set_ylabel("highest H in the interval"); ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.63), fontsize=7)
    panel(ax, "D", "Same start, damage on or off:\nfeedback decides recovery")
    ax = axs[4]
    for (a0, de), col, ls, lab in cases[:2]:
        g = TRJ[(TRJ.A0 == a0) & (TRJ.delta == de)]
        ax.semilogy(g.recall, g.D.clip(lower=1e-4), ls, color=col, lw=1.1, label=lab)
    ax.axhline(0.01, color=MUTED, lw=0.6, ls=":"); ax.set_xlim(0, 160); ax.set_ylim(1e-3, 1.5)
    ax.set_xlabel("recall (reference set, ε = 0.001)"); ax.set_ylabel("attachment loss D")
    panel(ax, "E", "Loss then recovery (A₀ = 0.45)\nor tipping (A₀ = 0.50)")
    # F: how the gradual host reaches its own loss threshold after therapy
    ax = axs[5]; GS = rd("e33", "G_peak_offset_sensitivity.csv")
    for e in (0.003, 0.01, 0.03):
        g = GS[(GS.eps == e) & (GS.offset == 1.001)].groupby("months").state_100.agg(lambda s_: 100 * (s_ == "recovered").mean())
        ax.plot(g.index, g.values, "-" + EPS_MK[e], ms=3.5, color=EPS_COL[e], label=f"{e:g}, 0.1%")
    for off, ls in ((1.01, "--"), (1.05, ":")):
        g = GS[(GS.eps == 0.01) & (GS.offset == off)].groupby("months").state_100.agg(lambda s_: 100 * (s_ == "recovered").mean())
        ax.plot(g.index, g.values, ls, color=EPS_COL[0.01], lw=1.1, label=f"0.01, {(off - 1) * 100:g}%")
    ax.set_xticks([0, 1, 3, 6, 12]); ax.set_ylim(-3, 150); ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("months of plaque control after therapy"); ax.set_ylabel("lose, then recover (% of sites)")
    ax.legend(loc="upper left", fontsize=7, ncol=2, columnspacing=0.8, handlelength=1.6, title="ε, peak above threshold", title_fontsize=7)
    panel(ax, "F", "Recovery with loss at the threshold,\nrarer 1–5% above it")
    fig.tight_layout(w_pad=1.2, h_pad=1.6)
    src_F = GS.groupby(["eps", "months", "offset"]).state_100.value_counts().rename("n").reset_index()
    return fig, "FigS16_averaged_map_details", dict(A=CR, C_full=W, DE=TRJ, F=src_F)


def fig_S17():
    """Experiment 32G: the recurrent window, its cutoff, both hosts, and entrapment at slow return."""
    G = rd("e32", "G_recurrent_condition.csv"); A2 = rd("e20", "A2_recurrent_sets.csv")
    rec35 = set(A2[A2.host != "instant"].set_id.unique())
    fig, axs = plt.subplots(2, 2, figsize=(W2, 5.2)); axs = axs.ravel()
    ax = axs[0]; g = G[(G.host == "eps0.01") & (G.r == 1.0) & G.analysed]
    w = g.recurrent_window.clip(lower=1e-5); bins = np.logspace(-5, 0, 41)
    ax.hist(w[~g.set_id.isin(rec35)], bins=bins, color=GREY, alpha=0.7, label="other analysed sets")
    ax.hist(w[g.set_id.isin(rec35)], bins=bins, color=VIOLET, alpha=0.85, label="the 35 recurrent sets (Exp. 18S/20)")
    for c, lab in ((0.02, "2%"), (0.05, "5%")):
        ax.axvline(c, color=INK, lw=0.8, ls="--"); ax.text(c * 1.1, ax.get_ylim()[1] * 0.9, lab, fontsize=7)
    ax.set_xscale("log"); ax.set_xlabel("recurrent window (entrapment / first-inflamed threshold − 1)"); ax.set_ylabel("sets")
    ax.legend(loc="center left", bbox_to_anchor=(0.12, 0.62)); panel(ax, "A", "Recurrent sets have the widest windows")
    rows = []
    for k, (host, col) in enumerate((("eps0.01", BLUE), ("instant", ORANGE))):
        ax = axs[1 + k]
        for cut, ls in ((0.02, "--"), (0.05, "-")):
            for an, mk in ((True, "o"), (False, "s")):
                q = G[(G.host == host) & (G.analysed == an)].groupby("r").recurrent_window.apply(lambda x: (x > cut).mean() * 100)
                ax.plot(q.index, q.values, ls + mk, color=col, ms=3.5, mfc=col if an else "white")
                rows.append(q.rename("pct").reset_index().assign(host=host, analysed=an, cutoff=cut))
        ax.set_xscale("log"); log_ticks(ax, [0.03, 0.1, 0.3, 1]); ax.set_ylim(-3, 135); ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel("rate of microbial return r"); ax.set_ylabel("recurrent sets (%)")
        panel(ax, "BC"[k], ('Slow host: analysed sets recur only at fast return' if host != 'instant' else 'Instant host: analysed sets recur most at r = 0.1'))
    axs[1].legend(handles=[Line2D([], [], color=INK2, ls="-", label="window > 5%"), Line2D([], [], color=INK2, ls="--", label="window > 2%"),
                           Line2D([], [], color=INK2, marker="o", ls="", label="u↓/u↑ < 0.43 (240)"),
                           Line2D([], [], color=INK2, marker="s", mfc="white", ls="", label="u↓/u↑ ≥ 0.43 (61)")], loc="upper left", ncol=2, columnspacing=0.8, bbox_to_anchor=(0.0, 1.02))
    ax = axs[3]
    p = G.pivot_table(index=["host", "set_id"], columns="r", values="entrapment")
    rel = p.div(p[1.0], axis=0)
    for host, col, mk in (("eps0.01", BLUE, "o"), ("instant", ORANGE, "s")):
        m = rel.loc[host].median()
        ax.plot(m.index, m.values, "-" + mk, color=col, ms=3.5, label="slow" if host != "instant" else "instant")
    ax.set_xscale("log"); log_ticks(ax, [0.03, 0.1, 0.3, 1]); ax.axhline(1, color=MUTED, lw=0.6, ls=":")
    ax.set_xlabel("rate of microbial return r"); ax.set_ylabel("entrapment threshold, r / r = 1 (median)"); ax.legend(loc="upper right")
    panel(ax, "D", "Return rate shifts entrapment thresholds ≤ 3%", dx=-0.24)
    fig.tight_layout(h_pad=1.5, w_pad=1.5)
    return fig, "FigS17_recurrent_condition", dict(A=g, BC=pd.concat(rows), D=rel.reset_index())


def fig_S18():
    """Re-instrumentation across the sample (old S15, Experiment 24C)."""
    SC = rd("e24", "C1_summary.csv", sub="24C_reinstrumentation_sample")
    fig, ax = plt.subplots(figsize=(3.8, 2.8))
    for (r_, prot), gg in SC[SC.group == "all"].groupby(["r", "protocol"]):
        ax.plot(gg.recall, gg.memory_more / gg.n, ("o-" if prot == "on_detection" else "s:"), ms=3.5,
                color=BLUE if r_ == 1.0 else GREEN, mfc="white" if prot != "on_detection" else None,
                label=f"r = {r_:g}, {'debridement at inflamed recalls' if prot == 'on_detection' else 'no debridement'}")
    ax.set_ylim(-0.02, 1.02); ax.set_xlabel("recall (240 sets at 1.1 × slow tolerance)"); ax.set_ylabel("fraction, slow > instant D")
    ax.legend(loc="center right")
    fig.tight_layout()
    return fig, "FigS18_reinstrumentation_sample", dict(A=SC)


def fig_S19():
    """Episodic activity (old S10)."""
    O = rd("e12", "no_therapy_onset.csv"); RD = rd("e16", "Figure4_D_data.csv"); EF = rd("e16", "Figure4_E_F_data.csv")
    HC = {"instant": ORANGE, "eps=0.03": EPS_COL[0.03], "eps=0.01": BLUE}; HL = {"instant": "instant", "eps=0.03": "ε = 0.03", "eps=0.01": "ε = 0.01"}
    HM = {"instant": "s", "eps=0.03": "^", "eps=0.01": "o"}
    fig = plt.figure(figsize=(W2, 5.3)); gs = fig.add_gridspec(2, 3, hspace=0.55, wspace=0.5, top=0.94, bottom=0.09, left=0.08, right=0.98)
    ax = fig.add_subplot(gs[0, 0])
    for h, g in O[O.cv == 0.30].groupby("host"):
        g = g.sort_values("mean_peak"); ok = g.converted > 0
        ax.errorbar(g.mean_peak[ok], g.onset_median[ok], yerr=[g.onset_median[ok] - g.onset_q25[ok], g.onset_q75[ok] - g.onset_median[ok]],
                    fmt="-" + HM[h], ms=3.5, lw=1.0, capsize=1.5, color=HC[h], label=HL[h])
    ax.set_xlabel("mean plaque peak (CV 0.30)"); ax.set_ylabel("intervals to conversion"); ax.legend(loc="upper right"); panel(ax, "A", "Slow memory delays conversion")
    ax = fig.add_subplot(gs[0, 1:])
    for h, col in (("instant host", ORANGE), ("ε = 0.01", BLUE)):
        g = RD[RD.host == h]; ax.vlines(g.interval, g.row - 0.4, g.row + 0.4, color=col, lw=0.9)
    ax.set_yticks([2.5, 9.1]); ax.set_yticklabels(["instant", "ε = 0.01"]); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 150); ax.set_xlabel("recall interval (debridement when found inflamed)"); panel(ax, "B", "Treatment on detection: slow host's activity comes in bursts", dx=-0.07)
    for j, (col_, ylab, L, ttl) in enumerate([("lag1_autocorr", "lag-1 autocorrelation", "C", "Slow activity clusters more"),
                                               ("top10_share", "share of loss in top 10%", "D", "Loss concentrates in both hosts"),
                                               (None, "quiet run, last / first third", "E", "Quiet runs shorten in both hosts")]):
        ax = fig.add_subplot(gs[1, j])
        for (h, cv), g in EF[EF.part == "scan"].groupby(["host", "cv"]):
            g = g.sort_values("active_fraction"); y = g[col_] if col_ else g.quiet_run_last_third / g.quiet_run_first_third
            ax.plot(g.active_fraction, y, "-" if cv == 0.15 else "--", color=HC[h], lw=1.0)
        if col_:
            for (h, cv), g in EF[EF.part == "matched"].groupby(["host", "cv"]):
                ax.plot(g.active_fraction, g[col_], HM[h], ms=3.5, mfc="white", mec=HC[h], mew=0.9)
        ax.set_xlabel("fraction of active intervals"); ax.set_ylabel(ylab); ax.set_xlim(0, 1)
        if L == "C":
            ax.legend(handles=[Line2D([], [], color=HC[h], label=HL[h]) for h in HC] +
                      [Line2D([], [], color=INK2, ls="-", label="CV 0.15"), Line2D([], [], color=INK2, ls="--", label="CV 0.30")], loc="upper left")
        if L in "DE":
            ax.axhline(0.1 if L == "D" else 1, color=MUTED, lw=0.6, ls=":")
        panel(ax, L, ttl)
    return fig, "FigS19_episodic", dict(A=O, B=RD, CDE=EF)


def fig_S20():
    """Reviewer checks (old S16, Experiment 25)."""
    SA = rd("e25", "A5_summary.csv"); TB = rd("e25", "B2_thresholds.csv"); SC = rd("e25", "C3_summary.csv"); PV = rd("e25", "C4_memory_vs_instant_100.csv")
    fig, axs = plt.subplots(2, 2, figsize=(W2, 5.3)); axs = axs.ravel()
    lc = {"threshold": BLUE, "square": VIOLET, "linear": ORANGE}; lm = {"threshold": "o", "square": "s", "linear": "^"}
    ax = axs[0]
    for law in ("threshold", "square", "linear"):
        g = SA[(SA.law == law) & (SA.start != "never")].copy(); g["m"] = g.start.str.split().str[0].astype(float)
        ax.plot(g.m, g.margin_median, "-" + lm[law], ms=3, color=lc[law], label=law if law != "square" else "H²")
        ax.fill_between(g.m, g.margin_q25, g.margin_q75, color=lc[law], alpha=0.1, lw=0)
    ax.axhline(1, color=INK2, lw=0.6); ax.set_xticks([0, 1, 3, 6, 12]); ax.set_xlabel("months from therapy to entry")
    ax.set_ylabel("margin, slow / instant"); ax.legend(loc="lower right"); panel(ax, "A", "Damage law sets how far the margin recovers")
    ax = axs[1]
    for law in ("threshold", "square", "linear"):
        g = SA[(SA.law == law) & (SA.start != "never")].copy(); g["m"] = g.start.str.split().str[0].astype(float)
        ax.plot(g.m, g.memory_more_loss_4 / g.n_compared, "-" + lm[law], ms=3, color=lc[law], label=f"{law if law != 'square' else 'H²'}, recall 4")
        ax.plot(g.m, g.memory_more_loss_30 / g.n_compared, ":" + lm[law], ms=3, mfc="white", color=lc[law], label=f"{law if law != 'square' else 'H²'}, recall 30")
    ax.set_ylim(-0.02, 1.62); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xticks([0, 1, 3, 6, 12]); ax.set_xlabel("months from therapy to entry")
    ax.set_ylabel("fraction, slow > instant new loss"); ax.legend(loc="upper right", ncol=3, columnspacing=0.6); panel(ax, "B", "Damage law sets how long excess loss lasts")
    ax = axs[2]; fst = {"21B": "-", "6000 units": "--", "12000 units": ":"}
    for fu, ls in fst.items():
        for h, col, mk in (("eps=0.01", BLUE, "o"), ("instant", ORANGE, "s")):
            g = TB[(TB.follow_up == fu) & (TB.host == h)].groupby("T").over_u_up.median()
            ax.plot(g.index * DAYS / 30.44, g.values, ls + mk, ms=3, color=col)
    ax.axhline(1, color=INK2, lw=0.6); ax.set_xlabel("recall interval, months (illustrative)"); ax.set_ylabel("tolerated without loss / u↑ (median)")
    ax.legend(handles=[Line2D([], [], color=BLUE, label="slow"), Line2D([], [], color=ORANGE, label="instant"),
                       Line2D([], [], color=INK2, ls="-", label="21B follow-up"), Line2D([], [], color=INK2, ls="--", label="6000 units"),
                       Line2D([], [], color=INK2, ls=":", label="12000 units")], loc="upper right")
    panel(ax, "C", "Tolerance unchanged at fixed elapsed time")
    ax = axs[3]; fr = [1.0, 0.8, 0.5]; x = np.arange(len(fr)); w = 0.2
    for k_, (r_, h, col, hatch) in enumerate(((1.0, "eps=0.01", BLUE, ""), (1.0, "instant", ORANGE, ""), (0.03, "eps=0.01", BLUE, "///"), (0.03, "instant", ORANGE, "///"))):
        g = SC[(SC.r == r_) & (SC.host == h)].set_index("frac").reindex(fr)
        ax.bar(x + (k_ - 1.5) * w, g.D_median_100, w, color=col if hatch == "" else "white", hatch=hatch, edgecolor=col, lw=0.8,
               label=f"{'slow' if h != 'instant' else 'instant'}, r = {r_:g}")
    ax.set_xticks(x); ax.set_xticklabels([f"{f_:g}" for f_ in fr]); ax.set_ylim(0, 1.05)
    ax.set_xlabel("fraction of microbial activity removed"); ax.set_ylabel("median D at recall 100 (35 sets)")
    ax.legend(loc="upper right", ncol=2, columnspacing=0.6); panel(ax, "D", "Partial debridement: slow return spares slow host")
    fig.tight_layout(h_pad=1.5, w_pad=1.5)
    return fig, "FigS20_reviewer_checks", dict(A=SA, C=TB, D=SC, D_counts=PV)


SI = [f"S{i}" for i in range(2, 21)]

FIGURE_MAP = """
New figure <- source (old figure in the 151226 dental draft, or experiment)
Main
 Fig 1  <- old Fig 1 (A schematic redrawn; B, C recomputed)
 Fig 2  A <- old S7B; B <- old 2A; C <- Exp 32B (new); D <- Exp 32A (new)
 Fig 3  A, B <- old S8A, S8B; C <- old 2D (recalls renumbered 12/21/33); D <- old S8C
 Fig 4  A <- old 4A with Exp 32B asymptotic margins; B <- Exp 32C (new); C <- Exp 32B (new); D <- Exp 32K (new)
 Fig 5  A, B <- Exp 32D (new); C, D <- Exp 32C (new; replaces old 4C)
 Fig 6  A <- old 3A; B <- Exp 32G (new); C <- Exp 32E (new); D, E <- old 3C, 3D
Supporting Information
 S1  unchanged (old S1, Exp 10; not redrawn here)
 S2  <- old S2 (verification)            S3  <- old S3 (entrapment margin)
 S4  <- old S4 (scope)                   S5  <- old S5 (recolonization, gingivitis)
 S6  <- old S6 (slow ramps)              S7  <- old S7 A, C, D (B moved to Fig 2A)
 S8  <- old S8 inset and D (A-C moved to Fig 3)
 S9  new, Exp 32A (matched profile)      S10 new, Exp 32B (asymptotic threshold)
 S11 <- old S9 (slow recolonization)     S12 new, Exp 32C (memory axis details)
 S13 <- old S12 + Exp 32K (damage laws)  S14 <- old S13 (prescribed start)
 S15 <- old S14 (generated history)      S16 new, Exp 32D (averaged-map details)
 S17 new, Exp 32G (recurrent condition)  S18 <- old S15 (re-instrumentation sample)
 S19 <- old S10 (episodic)               S20 <- old S16 (reviewer checks)
Dropped: old Fig 3B (damage on the recurrent orbit; numbers kept in the text), old Fig 3E (detectable loss),
 old Fig 4B, 4D-F (replaced by Exp 32), old Fig 5 and S11 (residual attachment loss; moved to paper A2).
"""

MAIN = ["F1", "F2", "F3", "F4", "F5", "F6"]

if __name__ == "__main__":
    setup()
    for w in (sys.argv[3:] or MAIN + SI):
        fig, name, src = globals()[f"fig_{w}"]()
        save(fig, OUT, name, src); plt.close(fig); print("wrote", name)
