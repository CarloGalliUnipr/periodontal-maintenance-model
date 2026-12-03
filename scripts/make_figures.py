"""Figures of the paper (Galli et al., "Why do maintained periodontal sites progress?"): main-text Figs. 1-4 and
Supporting Information Figs. S1-S16, drawn from the archived experiment exports.

Fig. 1B-C and Fig. S11A are recomputed from the model equations (periomemory 1.0.0); every other panel reads an export.

Usage (from the repository root, after `python -I scripts/prepare_figure_data.py figure_data`):
    python -I scripts/make_figures.py figure_data figures [F1 F2 ... S16]

DATA_DIR holds the unzipped exports, one folder each (matched by glob): e06b, e07, e09, e10, e12, e13, e16, e18, e18s,
e20, e21, e22, e23, e24, e25. OUT_DIR receives PDF, 600-dpi PNG and LZW TIFF, and one source-data CSV per panel group.

Which export each figure reads:
    Fig. 1   B-C model; Fig. 1C also e18s
    Fig. 2   e18 (A), e21 (B), e07 (C, D)
    Fig. 3   e18s (A), e20 (B), e23 (C-E)
    Fig. 4   e20 (A), e22 (B), e24 and e25 (C-F)
    Fig. S1  e10           Fig. S2  e07, e18, e18s     Fig. S3  e18s           Fig. S4  e20, e21
    Fig. S5  e23           Fig. S6  e06b               Fig. S7  e18, e18s      Fig. S8  e18
    Fig. S9  e20           Fig. S10 e12, e16           Fig. S11 model, e09, e13
    Fig. S12 e24 (24A)     Fig. S13 e24 (24B)          Fig. S14 e24 (24D)      Fig. S15 e24 (24C)
    Fig. S16 e25
This file replaces the working script used while drafting, whose later revisions redefined several functions;
only the final definition of each is kept here, and the deleted Fig. 5 is no longer drawn.
"""
import os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, FancyBboxPatch, FancyArrowPatch
from style import setup, save, panel, BLUE, ORANGE, AQUA, GREY, INK, INK2, MUTED, VIOLET, RED, GREEN

DATA = sys.argv[1] if len(sys.argv) > 1 else "figure_data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures"
ALL = ["F1", "F2", "F3", "F4", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11", "S12", "S13", "S14",
       "S15", "S16"]
WHICH = sys.argv[3:] or ALL
W2 = 7.2
STATIC_FOLD = 0.4682392215
EPS_ORDER = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
EPS_COL = dict(zip(EPS_ORDER, ["#0b2f5e", "#104281", "#1c5cab", "#3987e5", "#6da7ec", "#9ec5f4"]))
SLOW, INST, NOAD = "slow adaptation (ε = 0.01)", "instant adaptation", "no adaptation (α = 0)"
DAYS = 100 / 60                                   # illustrative: one model unit = 1.67 days


def f(*parts):
    hits = glob.glob(os.path.join(DATA, parts[0], "**", *parts[1:]), recursive=True)
    if not hits:
        raise FileNotFoundError(os.path.join(DATA, *parts))
    return hits[0]


rd = lambda *p: pd.read_csv(f(*p))
eps_label = lambda e: f"ε = {e:g}"
HLB = lambda h: "instant" if h == "instant" else "ε = " + h.split("=")[1]


# =========================================================================================== panel functions
def p_schematic(ax):
    ax.set_xlim(-0.05, 1.03); ax.set_ylim(0, 1); ax.axis("off")
    nodes = {"u": (0.10, 0.82, "plaque\nu"), "M": (0.10, 0.40, "subgingival\ncommunity M"),
             "H": (0.48, 0.61, "inflammation\nH"), "A": (0.88, 0.61, "response\nstate A"),
             "D": (0.48, 0.18, "attachment\nloss D")}
    for k, (x, y, s_) in nodes.items():
        fc = "#eef4fc" if k in "HA" else "#f4f3ef"; ec = BLUE if k == "A" else (RED if k == "D" else INK2)
        ax.add_patch(FancyBboxPatch((x - 0.13, y - 0.09), 0.26, 0.18, boxstyle="round,pad=0.01,rounding_size=0.03",
                                    fc=fc, ec=ec, lw=0.9 if k in "AD" else 0.6))
        ax.text(x, y, s_, ha="center", va="center", fontsize=5.8, color=INK)

    def arrow(p, q, rad=0.0, color=INK2, lw=0.9):
        ax.add_patch(FancyArrowPatch(p, q, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=7, color=color, lw=lw))
    arrow((0.235, 0.80), (0.345, 0.68)); arrow((0.235, 0.43), (0.345, 0.56))
    arrow((0.40, 0.515), (0.235, 0.36), rad=-0.3); ax.text(0.285, 0.47, "G(H)", fontsize=6, color=INK2)
    ax.text(0.48, 0.73, "F(M + u; θ)", fontsize=6, color=INK2, ha="center")
    arrow((0.615, 0.65), (0.745, 0.65)); ax.text(0.68, 0.68, "rate ε", fontsize=5.8, color=INK2, ha="center")
    arrow((0.86, 0.515), (0.56, 0.515), rad=-0.45, color=BLUE); ax.text(0.86, 0.40, "θ = θ₀ exp(−A)", fontsize=6, color=BLUE, ha="center")
    arrow((0.48, 0.515), (0.48, 0.275), color=RED); ax.text(0.495, 0.39, "H > h_D", fontsize=5.6, color=RED)
    arrow((0.345, 0.17), (0.12, 0.305), rad=-0.25, color=RED); ax.text(0.16, 0.16, "γD", fontsize=6, color=RED)
    ax.text(0.10, 0.70, "regrows; removed\nat each recall", fontsize=5.2, color=INK2, ha="center", va="top")
    ax.text(0.64, 0.04, "Instant adaptation:\nA = αH at every moment\n(same equilibria, no memory)", fontsize=5.2, color=INK2)


def p_cycles(ax):
    import periomemory as pm
    p = pm.REFERENCE; T, pk, k = 60.0, 0.56, pm.K_REGROW
    umax = pk / (1 - np.exp(-k * T)); ncyc = 6; rows = []
    for host, inst, eps in (("eps=0.01", False, 0.01), ("instant", True, 0.1)):
        m = pm.Model(**p, eps=eps, instant=inst); st = (0.0, 0.0, 0.0, 0.0)
        for c in range(ncyc):
            tr = []
            def mon(t, H, M, A, D):
                tr.append((c * T + t, umax * (1 - np.exp(-k * t)), float(H), float(A)))
            st, _ = m.run(st, lambda t: umax * (1 - np.exp(-k * t)), 0.0, T, monitor=mon)
            rows += [dict(host=host, t=a, plaque=b, H=h, A=aa) for a, b, h, aa in tr[::5]]
    TB = pd.DataFrame(rows)
    g = TB[TB.host == "instant"]; ax.fill_between(g.t / T, 0, g.plaque, color=GREY, alpha=0.2, lw=0, label="plaque")
    for host, col, lab in (("instant", ORANGE, "instant"), ("eps=0.01", BLUE, "slow")):
        g = TB[TB.host == host]
        ax.plot(g.t / T, g.H, "-", color=col, lw=1.1, label=f"H, {lab}")
        if host == "eps=0.01":
            ax.plot(g.t / T, g.A, "--", color=col, lw=1.0, label="A, slow")
    ax.axhline(0.5, color=MUTED, lw=0.5, ls=":")
    for c in range(1, ncyc + 1):
        ax.plot([c, c], [1.0, 1.05], color=INK2, lw=0.8)
    ax.set_xlim(0, ncyc); ax.set_ylim(0, 1.05); ax.set_xlabel("recall intervals (about 3 months each)"); ax.set_ylabel("H, A, plaque")
    ax.legend(loc="center right", fontsize=5.4)
    return TB


def p_equilibria(ax):
    import periomemory as pm
    C = rd("e18s", "18S2_completed_tables", "C1_sample_thresholds_completed.csv")
    rowsC = []; fr = {}
    r122 = C[C.set_id == 122].iloc[0]
    for name, pp, col in (("reference set", dict(pm.REFERENCE), BLUE),
                          ("set 122", dict(n=r122.n, q=r122.q, K=r122.K, th0=r122.th0, r=1.0, a=r122.a), VIOLET)):
        u = pm.u_curve(pp); Hg = pm.equilibria.HG; stb = np.gradient(u) > 0; kk = slice(None, None, 40)
        ax.plot(np.where(stb[kk], u[kk], np.nan), Hg[kk], "-", color=col, lw=1.3)
        ax.plot(np.where(~stb[kk], u[kk], np.nan), Hg[kk], "--", color=col, lw=0.9)
        fo = pm.folds(pp); fr[name] = fo[3] / fo[1]
        ax.plot([fo[1], fo[3]], [fo[0], fo[2]], "o", ms=3.2, color=col)
        rowsC.append(pd.DataFrame(dict(set=name, u=u[kk], H=Hg[kk], stable=stb[kk])))
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_xlim(-0.03, 0.8); ax.set_ylim(0, 1.02)
    ax.set_xlabel("constant plaque u"); ax.set_ylabel("equilibrium inflammation H*")
    ax.legend(loc="center right", bbox_to_anchor=(1.03, 0.55), fontsize=5.0, handlelength=1.4,
              handles=[Line2D([], [], color=BLUE, label=f"reference ({fr['reference set']:.2f})"),
                       Line2D([], [], color=VIOLET, label=f"set 122 ({fr['set 122']:.2f})"),
                       Line2D([], [], color=INK2, ls="--", label="unstable"),
                       Line2D([], [], color=INK2, marker="o", ls="", label="folds u↑, u↓")])
    return pd.concat(rowsC)


def p_tolerated_vs_interval(ax, full=True):
    A1 = rd("e18", "18A_tolerated_peak", "A1_thresholds.csv"); src = []
    for e in (EPS_ORDER if full else [0.01]):
        g = A1[A1.host == f"eps={e}"].sort_values("kT")
        ax.plot(g.kT, g.over_static, "-o", ms=2.3, lw=1.0 if full else 1.4, color=EPS_COL[e] if full else BLUE,
                label=eps_label(e) if full else "slow adaptation (ε = 0.01)"); src.append(g)
    g = A1[A1.host == "instant"].sort_values("kT")
    ax.plot(g.kT, g.over_static, "-o", ms=2.3, lw=1.4, color=ORANGE, label="instant" if full else "instant adaptation"); src.append(g)
    g = A1[A1.host.str.startswith("reduced")].sort_values("kT")
    ax.plot(g.kT, g.over_static, "--", lw=1.0, color=INK, label="slow limit (ε → 0)"); src.append(g)
    ax.axhline(1, color=MUTED, lw=0.6, ls=":")
    ax.set_xscale("log"); ax.set_xticks([0.5, 1, 2, 4, 8]); ax.set_xticklabels(["0.5", "1", "2", "4", "8"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    sec = ax.secondary_xaxis("top", functions=(lambda x: x / 0.05 * DAYS / 30.44, lambda m: m * 30.44 / DAYS * 0.05))
    sec.set_xticks([0.5, 1, 3, 6]); sec.set_xticklabels(["0.5", "1", "3", "6"]); sec.tick_params(labelsize=5.5)
    sec.set_xlabel("recall interval, months (illustrative)", fontsize=5.8)
    ax.set_xlabel("recall interval kT (plaque regrowth times)"); ax.set_ylabel("tolerated peak / u↑")
    ax.legend(ncol=2 if full else 1, loc="upper right", fontsize=5.0 if full else 5.6)
    return pd.concat(src)[["T", "kT", "host", "eps", "threshold", "over_static", "method"]]


def p_damage_by_interval(ax):
    M = rd("e21", "B1_eps_T_map.csv")
    r = M[(M.set_id == 0) & np.isclose(M.eps, 0.01)].sort_values("T").copy()
    r["months"] = r["T"] * DAYS / 30.44
    ax.plot(r.months, r.damage_mem / r.u_up, "-o", ms=3, color=BLUE, label="slow adaptation (ε = 0.01)")
    ax.plot(r.months, r.damage_instant / r.u_up, "-o", ms=3, color=ORANGE, label="instant adaptation")
    ax.axhline(1, color=MUTED, lw=0.6, ls=":")
    ax.set_xlabel("recall interval, months (illustrative)"); ax.set_ylabel("plaque peak tolerated\nwithout attachment loss / u↑")
    ax.legend(loc="upper right", fontsize=5.6)
    return r[["set_id", "T", "months", "u_up", "damage_mem", "damage_instant", "damage_margin"]]


def p_theta(ax):
    R = rd("e07", "fig07_01_example_ratchets_data.csv"); pk_ls = {0.56: ":", 0.575: "-", 0.62: "--"}
    for pk, ls in pk_ls.items():
        g = R[(R.host.str.startswith("slow")) & np.isclose(R.peak, pk)]; ax.plot(g.cycle, g.theta_at_reset, ls, color=BLUE, lw=1.2)
        g = R[(R.host == "instant") & np.isclose(R.peak, pk)]; ax.plot(g.cycle, g.theta_at_reset, ls, color=ORANGE, lw=1.0)
    ax.set_xlabel("recall"); ax.set_ylabel("response threshold θ at recall\n(lower = more reactive)")
    ax.legend(handles=[Line2D([], [], color=INK2, ls=ls, label=f"peak {pk:g}") for pk, ls in pk_ls.items()] +
              [Line2D([], [], color=BLUE, label="slow (ε = 0.01)"), Line2D([], [], color=ORANGE, label="instant")],
              loc="center right", fontsize=5.4)
    return R


def p_hmin(ax):
    R = rd("e07", "fig07_01_example_ratchets_data.csv"); pk_ls = {0.56: ":", 0.575: "-", 0.62: "--"}
    for pk, ls in pk_ls.items():
        g = R[(R.host.str.startswith("slow")) & np.isclose(R.peak, pk)]
        ax.plot(g.cycle, g.H_min, ls, color=BLUE, lw=1.3)
        if pk == 0.575:
            ax.plot(g.cycle, g.H_peak, "-", color=AQUA, lw=0.9)
    ax.axhline(0.5, color=MUTED, lw=0.6, ls=":")
    for c, lab, y in ((11, "inflamed", 0.72), (20, "damaging", 0.62), (32, "persistent", 0.3)):
        ax.axvline(c, color=INK2, lw=0.6, ls="--")
        ax.text(c + 0.6, y, f"{c}: {lab}", fontsize=5.0, color=INK2, va="center")
    ax.legend(handles=[Line2D([], [], color=BLUE, label="lowest H in the interval"),
                       Line2D([], [], color=AQUA, label="highest H, peak 0.575")], loc="lower right", bbox_to_anchor=(1.0, 0.08), fontsize=5.4)
    ax.set_xlabel("recall"); ax.set_ylabel("H in each interval")


def p_orbit(ax, cid, TR, CS, title):
    for host, col in (("instant", ORANGE), ("eps=0.01", BLUE)):
        g = TR[(TR.case == cid) & (TR.host == host)]; t = (g.t - g.t.min()) / 60
        ax.plot(t, g.H, "-", color=col, lw=1.2); ax.plot(t, g.A, "--", color=col, lw=0.9)
        if host == "instant":
            ax.fill_between(t, 0, g.plaque, color=GREY, alpha=0.18, lw=0)
    ax.axhline(0.5, color=MUTED, lw=0.5, ls=":")
    c = CS[CS.case == cid].iloc[0]
    ax.set_ylim(0, 1.12); ax.set_xlim(0, 3)
    ax.set_xlabel(f"last three intervals\nset {int(c.set_id)}, peak {c.peak:.3f}", fontsize=6)
    ax.set_title(title, fontsize=6.8)


def p_damage_recurrent(ax):
    A1 = rd("e20", "20A_damage_on_orbits", "A1_per_cycle.csv"); A2 = rd("e20", "20A_damage_on_orbits", "A2_recurrent_sets.csv")
    for cid, ls in (("set122_recurrent", "-"), ("set122_low", "--")):
        for host, col in (("instant", ORANGE), ("eps=0.01", BLUE)):
            g = A1[(A1.case == cid) & (A1.host == host) & np.isclose(A1.delta, 0.001)].sort_values("cycle")
            ax.plot(g.cycle, g.D, ls, color=col, lw=1.2)
            ent = g.entrapped.values; tail = np.flip(np.cumprod(np.flip(ent))).astype(bool)
            if tail.any():
                ax.plot(int(g.cycle.values[np.argmax(tail)]), float(g.D.values[np.argmax(tail)]), "o", ms=3.5, mfc="white", mec=col, mew=1.0)
    ax.set_xlim(0, 100); ax.set_ylim(-0.02, 1.0)
    ax.set_xlabel("recall (set 122)"); ax.set_ylabel("attachment loss D")
    ax.legend(handles=[Line2D([], [], color=INK2, label="recurrent pattern (peak 0.755)"),
                       Line2D([], [], color=INK2, ls="--", label="below slow tolerance (0.603)"),
                       Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, label="persistent from here")],
              loc="upper left", bbox_to_anchor=(0.0, 0.86), fontsize=5.0)
    n_ent = int((A2[A2.host == "eps=0.01"].final_state == "entrapped").sum()); n_all = int((A2.host == "eps=0.01").sum())
    ax.text(0.03, 0.97, f"all {n_ent}/{n_all} recurrent sets lose attachment\nand end persistently inflamed", transform=ax.transAxes,
            fontsize=5.2, color=INK2, va="top")
    return A1[A1.case.isin(["set122_recurrent", "set122_low"])]


def p_retreated(ax, r_):
    S23 = rd("e23", "23A_recurrent_sites_treated", "A2_summary.csv"); src = []
    for host, col, z in (("instant", ORANGE, 1), ("eps=0.01", BLUE, 2)):
        g = rd("e23", "23A_recurrent_sites_treated", f"A_r{r_:g}{'.0' if r_ == 1 else ''}_{host}_on_detection_per_cycle.csv.gz")
        g = g[g.position == "mid"].sort_values(["set_id", "cycle"])
        for sid, gs in g.groupby("set_id"):
            ax.plot(gs.cycle, gs.D, "-", color=col, lw=0.5, alpha=0.45, zorder=z)
        src.append(g[["set_id", "cycle", "D", "inflamed_at_recall", "entrapped", "debrided"]].assign(r=r_, host=host))
    s = S23[np.isclose(S23.r, r_) & (S23.position == "mid")].set_index(["host", "protocol"])
    mem, ins = s.loc[("eps=0.01", "on_detection")], s.loc[("instant", "on_detection")]
    txt = (f"within 300 recalls, losing attachment:\nslow {int(mem.losing)}/{int(mem.n)}, instant {int(ins.losing)}/{int(ins.n)}\n"
           f"persistent inflammation, slow: {int(mem.entrapped)}/{int(mem.n)}")
    ax.text(0.02, 0.99, txt, transform=ax.transAxes, fontsize=4.6, color=INK2, va="top")
    ax.set_xlim(0, 120); ax.set_ylim(-0.02, 1.3); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.axhline(0.15, color=RED, lw=0.6, ls=":"); ax.text(119, 0.16, "≈ 2 mm", fontsize=5.0, color=RED, ha="right", va="bottom")
    ax.set_xlabel(f"recall (35 sets, r = {r_:g})"); ax.set_ylabel("attachment loss D")
    return pd.concat(src)


def p_detect(ax):
    """Fraction of the 35 recurrent sets past D > 0.01 (onset) and D > 0.15 (about 2 mm), re-instrumented at inflamed recalls."""
    rows = []
    for r_, ls in ((1.0, "-"), (0.03, "--")):
        for host, col in (("eps=0.01", BLUE), ("instant", ORANGE)):
            g = rd("e23", "23A_recurrent_sites_treated", f"A_r{r_:g}{'.0' if r_ == 1 else ''}_{host}_on_detection_per_cycle.csv.gz")
            g = g[(g.position == "mid") & (g.cycle <= 120)]
            n = g.set_id.nunique()
            c = g.groupby("cycle").D.agg(lambda d: (d > 0.15).sum() / n)
            ax.plot(c.index, c.values, ls, color=col, lw=1.2)
            if host == "eps=0.01":
                o = g.groupby("cycle").D.agg(lambda d: (d > 0.01).sum() / n)
                ax.plot(o.index, o.values, ls, color=col, lw=0.7, alpha=0.6)
            rows.append(pd.DataFrame(dict(r=r_, host=host, cycle=c.index, frac_over_2mm=c.values)))
    for c_ in (20, 40):
        ax.axvline(c_, color=MUTED, lw=0.5, ls=":")
    ax.set_xlim(0, 120); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("recall (35 sets)"); ax.set_ylabel("fraction of 35 sites")
    ax.legend(handles=[Line2D([], [], color=BLUE, label="slow, D > 0.15 (≈ 2 mm)"), Line2D([], [], color=BLUE, lw=0.7, alpha=0.6, label="slow, D > 0.01 (onset)"),
                       Line2D([], [], color=ORANGE, label="instant, D > 0.15"), Line2D([], [], color=INK2, ls="-", label="r = 1"),
                       Line2D([], [], color=INK2, ls="--", label="r = 0.03")], loc="center right", bbox_to_anchor=(1.0, 0.45), fontsize=4.4)
    return pd.concat(rows)


def p_alpha0(ax):
    P = rd("e22", "alpha0_panel.csv").copy()
    P["months"] = P["T"] * DAYS / 30.44
    for col_, colr, lab in (("damage_alpha0", GREY, NOAD), ("damage_mem", BLUE, SLOW), ("damage_instant", ORANGE, INST)):
        y = P[col_] / P.u_up
        g = P.assign(y=y).groupby("months").y
        ax.plot(g.median().index, g.median().values, "-o", ms=3, color=colr, label=lab)
        ax.fill_between(g.median().index, g.quantile(0.25).values, g.quantile(0.75).values, color=colr, alpha=0.15, lw=0)
    ax.axhline(1, color=MUTED, lw=0.6, ls=":")
    ax.set_xlabel("recall interval, months (illustrative)"); ax.set_ylabel("plaque tolerated without\nattachment loss / u↑")
    ax.legend(loc="upper right", fontsize=5.4, title="12 sets; median and IQR", title_fontsize=5.2)
    return P


def p_margins(ax):
    B = rd("e20", "20B_damage_tolerance", "B1_damage_tolerance.csv")
    st_style = {"entrapped": ("o", BLUE, "persistent past the fold"), "recurrent": ("x", ORANGE, "recurrent past the fold"),
                "undetermined": ("s", GREY, "undetermined"), "no fold (low branch entrapped)": ("D", VIOLET, "no fold (grid)")}
    for s_, (mk, col, lab) in st_style.items():
        g = B[B.state == s_]
        if len(g):
            ax.plot(g.entrapment_margin, g.damage_margin, mk, ms=2.3, color=col, mew=0.8, alpha=0.85, label=f"{lab} ({len(g)})")
    ax.axhline(1, color=INK2, lw=0.6); ax.axvline(1, color=INK2, lw=0.6)
    ax.axvspan(0.5, 1, color="#fbe9e1", lw=0, zorder=0)
    ax.set_xlim(0.5, 1.25); ax.set_ylim(0.8, 1.25)
    ax.set_xlabel("margin by persistent inflammation"); ax.set_ylabel("margin by attachment loss")
    ax.legend(loc="lower right", fontsize=4.8, handletextpad=0.2)
    return B


def p_history_margin_n(ax):
    """24D margins (eps 0.003/0.01/0.03, D0 = 0; median and IQR) with the number of sets compared at eps = 0.01."""
    SD = rd("e24", "24D_generated_history", "D3_summary.csv")
    g0 = SD[(SD.r == 1.0) & (SD["T"] == 60.0) & (SD.D0 == 0.0)]
    for e, col in ((0.003, EPS_COL[0.003]), (0.01, BLUE), (0.03, AQUA)):
        g = g0[g0.eps == e].sort_values("months")
        ax.plot(g.months, g.margin_median, "-o", ms=2.8, color=col, lw=1.1, label=f"ε = {e:g} ({1 / e * DAYS / 30.44:.1f} mo)")
        ax.fill_between(g.months, g.margin_q25, g.margin_q75, color=col, alpha=0.12, lw=0)
    MG = rd("e25", "25A_history_damage_laws", "A4_margins.csv")
    c = MG[(MG.law == "threshold") & MG.in_cohort & (MG.start != "never")].copy(); c["m"] = c.start.str.split().str[0].astype(float)
    cm = c.groupby("m").margin.median()
    ax.plot(cm.index, cm.values, "s", ms=3.2, mfc="white", mec=BLUE, mew=0.9, label="ε = 0.01, same 200 sets")
    ax.axhline(1, color=INK2, lw=0.7)
    ax.text(12.2, 1.005, "equal tolerated plaque", fontsize=5.0, color=INK2, ha="right", va="bottom")
    nn = g0[g0.eps == 0.01].sort_values("months").n_compared.astype(int).tolist()
    ax.text(0.02, 0.97, f"ε = 0.01: n = {nn[0]} at 0 months,\n{nn[1]} at 1–12 months (maintained in both)", transform=ax.transAxes,
            fontsize=4.8, color=BLUE, va="top")
    ax.set_xticks([0, 1, 3, 6, 12]); ax.set_xlabel("months from therapy to entry")
    ax.set_ylabel("margin by attachment loss\n(slow / instant)"); ax.set_ylim(0.44, 1.36)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.02), fontsize=4.8)
    return g0


def p_history_laws(ax):
    SA = rd("e25", "25A_history_damage_laws", "A5_summary.csv")
    for law, col, lab in (("threshold", BLUE, "threshold (main)"), ("square", VIOLET, "H²"), ("linear", ORANGE, "H (linear)")):
        g = SA[(SA.law == law) & (SA.start != "never")].copy(); g["m"] = g.start.str.split().str[0].astype(float)
        ax.plot(g.m, g.cohort_median, "-o", ms=2.8, color=col, lw=1.1, label=lab)
        nv = SA[(SA.law == law) & (SA.start == "never")].cohort_median.iloc[0]
        ax.plot(13.2, nv, "<", ms=4, color=col, clip_on=False)
    ax.axhline(1, color=INK2, lw=0.7)
    ax.set_xticks([0, 1, 3, 6, 12]); ax.set_xlim(-0.5, 13.6); ax.set_xlabel("months from therapy to entry")
    ax.set_ylabel("margin by attachment loss (same 200 sets)"); ax.set_ylim(0.75, 1.18)
    ax.text(13.0, 0.77, "◀ never\ninflamed", fontsize=4.8, color=INK2, ha="right")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.12), fontsize=5.0, title="damage law", title_fontsize=5.0)
    return SA


def p_prescribed(ax):
    MG = rd("e24", "24B_prescribed_start", "B2_margins.csv")
    for e, col in ((0.003, EPS_COL[0.003]), (0.01, BLUE), (0.03, AQUA)):
        g = MG[(MG.eps == e) & (MG.D0 == 0)].groupby("phi").margin
        ax.plot(g.median().index, g.median().values, "-o", ms=2.4, color=col, label=f"ε = {e:g}")
        ax.fill_between(g.median().index, g.quantile(0.25).values, g.quantile(0.75).values, color=col, alpha=0.12, lw=0)
    ax.axhline(1, color=INK2, lw=0.7)
    ax.set_xlabel("response state at entry / level in disease"); ax.set_ylabel("margin by attachment loss")
    ax.legend(fontsize=5.0, loc="lower left")
    return MG


def p_newloss_abs(ax):
    EA = rd("e25", "25A_history_damage_laws", "A3_early_threshold.csv")
    MG = rd("e25", "25A_history_damage_laws", "A4_margins.csv")
    ok = MG[(MG.law == "threshold")][["set_id", "start", "compared"]]
    E = EA.merge(ok, on=["set_id", "start"]); E = E[E.compared]
    order = ["never", "0 months", "1 months", "3 months", "6 months", "12 months"]; x = np.arange(len(order)); src = []
    for j, (h, col) in enumerate((("eps=0.01", BLUE), ("instant", ORANGE))):
        for i, st in enumerate(order):
            v = E[(E.host == h) & (E.start == st)].new_loss_30
            q = v.quantile([0.25, 0.5, 0.75]).values; xx = x[i] + (j - 0.5) * 0.3
            ax.plot([xx, xx], [q[0], q[2]], color=col, lw=2.2, alpha=0.5); ax.plot(xx, q[1], "o", ms=3.2, color=col)
            src.append(dict(host=h, start=st, q25=q[0], median=q[1], q75=q[2], n=len(v)))
    ax.set_xticks(x); ax.set_xticklabels(["never", "0", "1", "3", "6", "12"], fontsize=6)
    ax.set_xlabel("months from therapy to entry"); ax.set_ylabel("new attachment loss by recall 30\n(about 8 years)")
    sec = ax.secondary_yaxis("right", functions=(lambda d: d * 13, lambda mm: mm / 13)); sec.set_ylabel("≈ mm (illustrative)", fontsize=5.8)
    sec.tick_params(labelsize=5.5)
    ax.set_ylim(-0.02, 0.42)
    ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", label="slow (ε = 0.01)"), Line2D([], [], color=ORANGE, marker="o", label="instant")],
              loc="upper right", fontsize=5.0, ncol=2)
    ax.text(0.02, 0.86, "at 0.95 × the peak a never-inflamed\nslow site tolerates; median and IQR", transform=ax.transAxes, fontsize=4.8, color=INK2, va="top")
    return pd.DataFrame(src)


def p_history_traj(ax):
    RT = rd("e24", "24D_generated_history", "D4_reference_trajectories.csv")
    g = RT[np.isclose(RT.peak, 0.53)]
    shades = {"0 months after therapy": "#0b2f5e", "1 months after therapy": "#1c5cab", "3 months after therapy": "#3987e5",
              "6 months after therapy": "#6da7ec", "12 months after therapy": "#9ec5f4", "never diseased": BLUE}
    gi = g[(g.host == "instant") & (g.start == "never diseased")]
    ax.plot(gi.cycle, gi.new_loss, "-", color=ORANGE, lw=1.6, label="instant (any start)")
    for st_, col in shades.items():
        gg = g[(g.host != "instant") & (g.start == st_)]
        lab = "slow, never inflamed" if st_ == "never diseased" else "slow, " + st_.replace("months after therapy", "mo after therapy").replace("1 mo", "1 mo")
        ax.plot(gg.cycle, gg.new_loss, ":" if st_ == "never diseased" else "-", color=col, lw=1.1, label=lab)
    ax.set_xlim(0, 100); ax.set_ylim(-0.02, 0.8)
    ax.set_xlabel("recall after entry (reference set, plaque peak 0.53)"); ax.set_ylabel("new attachment loss D − D₀")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.07), fontsize=4.9)
    return g


def p_stages(ax):
    SM = rd("e09", "summary.csv").set_index("item").value
    Dirr, Dsp = float(SM["D_irr (analytic)"]), float(SM["D_spont (analytic)"])
    Dg = np.linspace(0, 1, 101); uu, ud, gm = 0.4682392215, 0.0630204768, 0.8
    ax.plot(Dg, uu - gm * Dg, color=INK, lw=1.2, label="u↑ − γD"); ax.plot(Dg, ud - gm * Dg, "--", color=INK, lw=1.0, label="u↓ − γD")
    ax.axhline(0, color=INK2, lw=0.6)
    for x_ in (Dirr, Dsp):
        ax.axvline(x_, color=RED, lw=0.7, ls=":")
    for x0, x1, lab_ in ((0, Dirr, "1"), (Dirr, Dsp, "2"), (Dsp, 1, "3")):
        ax.text((x0 + x1) / 2, 0.03, lab_, ha="center", fontsize=7, color=RED, fontweight="bold")
    ax.text(0.61, 0.22, "1 plaque control restores\n2 debridement can restore\n3 only defect reduction", fontsize=5.0, color=RED)
    ax.set_ylim(-0.7, 0.5); ax.set_xlabel("residual attachment loss D"); ax.set_ylabel("fold position in plaque u")
    ax.legend(loc="lower left", fontsize=5.4)
    return Dirr, Dsp


def p_reach(ax, Dsp):
    TLd = rd("e09", "treatment_ladder_Dmax.csv"); DCAP = np.floor(Dsp * 100) / 100
    SM = rd("e09", "summary.csv").set_index("item").value; Dirr = float(SM["D_irr (analytic)"])
    th = ["hygiene", "debridement", "repeated debridement", "structural correction"]
    lab = ["hygiene", "debride-\nment", "repeated", "defect\nreduction"]; x = np.arange(len(th)); wdt = 0.36
    for j, (h, col) in enumerate((("eps=0.01", BLUE), ("instant", ORANGE))):
        for i, t_ in enumerate(th):
            v3 = min(TLd[(TLd.host == h) & (TLd.therapy == t_) & np.isclose(TLd.r, 0.03)].D_max_resolved.iloc[0], DCAP)
            v1 = min(TLd[(TLd.host == h) & (TLd.therapy == t_) & np.isclose(TLd.r, 1.0)].D_max_resolved.iloc[0], DCAP)
            xx = x[i] + (j - 0.5) * wdt
            ax.bar(xx, v3, wdt * 0.9, color=col, alpha=0.85); ax.plot([xx - wdt * 0.4, xx + wdt * 0.4], [v1, v1], color=INK, lw=1.1)
    ax.axhline(Dirr, color=RED, lw=0.6, ls=":"); ax.axhline(Dsp, color=RED, lw=0.6, ls=":")
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=5.8); ax.set_ylabel("largest D restored")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE, label="slow, r = 0.03"), plt.Rectangle((0, 0), 1, 1, color=ORANGE, label="instant, r = 0.03"),
                       Line2D([], [], color=INK, label="r = 1")], loc="upper center", ncol=3, fontsize=4.9, handlelength=1.2, columnspacing=0.8)
    ax.set_ylim(0, 0.76)
    return TLd


def p_reach_r(ax, Dsp):
    RR = rd("e09", "fig09_04_debridement_reach_data.csv"); DCAP = np.floor(Dsp * 100) / 100
    for h, col in (("instant", ORANGE), ("eps=0.1", "#9ec5f4"), ("eps=0.03", AQUA), ("eps=0.01", BLUE)):
        g = RR[RR.host == h].sort_values("r")
        ax.semilogx(g.r, g.D_max_resolved.clip(upper=DCAP), "o-", ms=3, lw=1.1, color=col, label=HLB(h))
    ax.set_xlabel("rate r at which microbial activity returns"); ax.set_ylabel("largest D restored by one debridement")
    ax.legend(loc="lower left", fontsize=5.4)
    return RR


# =========================================================================================== main figures
def fig_F1():
    fig = plt.figure(figsize=(W2, 2.55)); gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], wspace=0.38, left=0.01, right=0.99, top=0.88, bottom=0.18)
    ax = fig.add_subplot(gs[0]); p_schematic(ax); panel(ax, "A", "One periodontal site")
    ax = fig.add_subplot(gs[1]); TB = p_cycles(ax); panel(ax, "B", "Same equilibria, different fate")
    ax = fig.add_subplot(gs[2]); EQ = p_equilibria(ax); panel(ax, "C", "Inflammation with and without plaque")
    save(fig, OUT, "Fig1_model", dict(B=TB, C=EQ))


def fig_F2():
    fig, axs = plt.subplots(2, 2, figsize=(W2, 5.2))
    A = p_tolerated_vs_interval(axs[0, 0], full=False); panel(axs[0, 0], "A", "Tolerated plaque against recall interval")
    B = p_damage_by_interval(axs[0, 1]); panel(axs[0, 1], "B", "Tolerated without attachment loss")
    R = p_theta(axs[1, 0]); panel(axs[1, 0], "C", "Responsiveness accumulates")
    p_hmin(axs[1, 1]); panel(axs[1, 1], "D", "Years of stability, then conversion")
    fig.tight_layout(h_pad=1.4)
    save(fig, OUT, "Fig2_recall_and_latency", dict(A=A, B=B, CD=R))


def fig_F3():
    TR = rd("e18s", "18S3_orbits", "S3_traces_last3.csv"); CS = rd("e18s", "18S3_orbits", "S3_cases.csv")
    fig = plt.figure(figsize=(W2, 5.0))
    top = fig.add_gridspec(1, 3, wspace=0.42, left=0.08, right=0.99, top=0.93, bottom=0.6)
    bot = fig.add_gridspec(1, 4, wspace=0.5, left=0.07, right=0.99, top=0.44, bottom=0.1)
    cases = [("reference_instant_entrapped", "low (slow) / persistent (instant)"), ("set122_recurrent", "recurrent (both)"),
             ("set122_memory_entrapped", "persistent (slow) / recurrent (instant)")]
    for k, (cid, ttl) in enumerate(cases):
        ax = fig.add_subplot(top[0, k]); p_orbit(ax, cid, TR, CS, ttl)
        if k == 0:
            ax.set_ylabel("H (solid), A (dashed)")
            ax.text(-0.25, 1.17, "A  Three patterns under periodic cleaning", transform=ax.transAxes, fontsize=7.8, fontweight="bold")
            ax.legend(handles=[Line2D([], [], color=BLUE, label="slow"), Line2D([], [], color=ORANGE, label="instant"),
                               Patch(color=GREY, alpha=0.3, label="plaque")], loc="center right", fontsize=5.0)
    ax = fig.add_subplot(bot[0, 0]); D = p_damage_recurrent(ax); panel(ax, "B", "No debridement")
    ax = fig.add_subplot(bot[0, 1]); C1 = p_retreated(ax, 1.0); panel(ax, "C", "Fast return")
    ax = fig.add_subplot(bot[0, 2]); C3 = p_retreated(ax, 0.03); panel(ax, "D", "Slow return")
    ax.legend(handles=[Line2D([], [], color=BLUE, label="slow"), Line2D([], [], color=ORANGE, label="instant")],
              loc="upper left", bbox_to_anchor=(0.0, 0.8), ncol=2, fontsize=5.0)
    ax = fig.add_subplot(bot[0, 3]); E = p_detect(ax); panel(ax, "E", "Detectable loss")
    for a_ in fig.axes:
        a_.tick_params(labelsize=5.8)
    save(fig, OUT, "Fig3_bleeding_and_trajectories", dict(A_traces=TR, A_cases=CS, B=D, CD=pd.concat([C1, C3]), E=E))


def fig_F4():
    fig, axs = plt.subplots(2, 3, figsize=(W2, 5.0)); axs = axs.ravel()
    A = p_margins(axs[0]); panel(axs[0], "A", "Never inflamed: two endpoints")
    B = p_alpha0(axs[1]); panel(axs[1], "B", "Timing within sensitization")
    C = p_history_margin_n(axs[2]); panel(axs[2], "C", "Entry after therapy")
    D = p_history_laws(axs[3]); panel(axs[3], "D", "Other damage laws")
    E = p_prescribed(axs[4]); panel(axs[4], "E", "Prescribed sensitization")
    F = p_newloss_abs(axs[5]); panel(axs[5], "F", "Absolute new loss")
    for a_ in axs:
        a_.tick_params(labelsize=5.8)
    fig.tight_layout(h_pad=1.3, w_pad=0.8)
    save(fig, OUT, "Fig4_inflammatory_history", dict(A=A, B=B, C=C, D=D, E=E, F=F))


# =========================================================================================== Supporting Information
def fig_S1():
    """Daily brushing nested in recall: explicit daily cycles against their daily mean (Experiment 10)."""
    FO = rd("e10", "fig10_01_forcing_data.csv")
    TH = rd("e10", "thresholds_explicit_vs_averaged.csv")
    LA = rd("e10", "latency_explicit_vs_averaged.csv")
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.3))
    ax = axs[0]; g = FO[FO.t <= 6]
    ax.plot(g.t, g.accessible, color=AQUA, lw=1.0, label="accessible (brushed daily)")
    ax.plot(g.t, g.accessible_mean, "--", color=INK, lw=1.0, label="its daily mean")
    ax.plot(g.t, g.retained, color=GREY, lw=1.0, label="retained (not brushed)")
    ax.set_xlabel("time (model units)"); ax.set_ylabel("plaque"); ax.legend(loc="upper left", fontsize=5.4)
    panel(ax, "A", "Forcing")
    ax = axs[1]
    p = TH.pivot_table(index=["host", "U_a", "eta"], columns="variant", values="threshold_retained_peak").reset_index()
    HCOL = {"instant": ORANGE, "eps=0.03": AQUA, "eps=0.01": BLUE}
    for h, g in p.groupby("host"):
        ax.plot(g.averaged, g.explicit, "o", ms=3, color=HCOL.get(h, GREY), label=HLB(h))
    lo, hi = p[["averaged", "explicit"]].min().min() - 0.02, p[["averaged", "explicit"]].max().max() + 0.02
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.6, ls=":")
    ax.set_xlabel("threshold, daily mean"); ax.set_ylabel("threshold, explicit brushing"); ax.legend(loc="upper left", fontsize=5.6)
    panel(ax, "B", "Tolerated retained peak")
    ax = axs[2]
    q = LA.pivot_table(index=["host", "U_a", "eta", "above_threshold"], columns="variant", values="cycles").reset_index()
    for h, g in q.groupby("host"):
        ax.plot(g.averaged, g.explicit, "o", ms=3, color=HCOL.get(h, GREY))
    m_ = np.nanmax(q[["averaged", "explicit"]].values) * 1.1
    ax.plot([0, m_], [0, m_], color=MUTED, lw=0.6, ls=":")
    ax.set_xlabel("cycles to entrapment, daily mean"); ax.set_ylabel("explicit brushing"); panel(ax, "C", "Latency")
    fig.tight_layout()
    save(fig, OUT, "FigS1_daily_brushing", dict(A=FO, B=TH, C=LA))


def fig_S2():
    V = rd("e07", "validation_vs_LSODA.csv"); A1 = rd("e18", "18A_tolerated_peak", "A1_thresholds.csv")
    S1 = rd("e18s", "18S1_reduced_map", "S1_reduced_map.csv")
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.3))
    ax = axs[0]; x = np.arange(len(V))
    ax.bar(x - 0.18, V.max_abs_theta_diff, 0.36, color=BLUE, label="threshold θ"); ax.bar(x + 0.18, V.max_abs_Hmin_diff, 0.36, color=AQUA, label="minimum H")
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([f"p {r.peak:g}\nT {r.T:g}\nε {r.eps:g}" for r in V.itertuples()], fontsize=5.2)
    ax.set_ylabel("max |RK4 − LSODA|"); ax.legend(loc="upper left", fontsize=5.6); panel(ax, "A", "Integrator")
    ax = axs[1]; m = A1[A1.method == "fold"].copy(); m["eT"] = m.eps * m["T"]
    ax.loglog(m.eT, (m.multiplier_at_fold - 1).abs().clip(lower=1e-6), "o", ms=3, color=BLUE)
    ax.axhline(0.01, color=RED, lw=0.6, ls=":"); ax.set_xlabel("εT"); ax.set_ylabel("|leading multiplier − 1| at the fold"); panel(ax, "B", "Saddle-nodes")
    ax = axs[2]; ax.hist(S1.rm_fold_error_eps0001 * 100, bins=30, color=BLUE, alpha=0.85)
    ax.set_xlabel("reduced map / exact fold − 1 (%)"); ax.set_ylabel("parameter sets"); panel(ax, "C", "Reduced map (240 sets)")
    fig.tight_layout(); save(fig, OUT, "FigS2_verification", dict(A=V, B=m))


def fig_S3():
    C = rd("e18s", "18S2_completed_tables", "C1_sample_thresholds_completed.csv"); D = rd("e18s", "18S2_completed_tables", "D1_margin_grid_completed.csv")
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.5))
    st_style = {"entrapped": ("o", BLUE, "entrapped past fold"), "recurrent": ("x", ORANGE, "recurrent past fold"), "undetermined": ("s", GREY, "undetermined")}
    for s_, (mk, col, lab) in st_style.items():
        g = C[C.post_fold_eps0001 == s_]
        axs[0].plot(g.fold_ratio, g.margin_eps0001, mk, ms=2.8, color=col, label=f"{lab} ({len(g)})", mew=0.9)
        axs[1].plot(g.instant_over_static, g.margin_eps0001, mk, ms=2.8, color=col, mew=0.9)
    for ax in axs[:2]:
        ax.axhline(1, color=INK2, lw=0.6); ax.set_ylabel("tolerated peak, ε = 0.001 / instant host")
    axs[0].set_xlabel("u↓ / u↑"); axs[0].legend(loc="lower left", fontsize=5.4); panel(axs[0], "A", "240 sampled sets")
    axs[1].set_xscale("log"); axs[1].set_xticks([1, 1.5, 2, 2.5]); axs[1].set_xticklabels(["1", "1.5", "2", "2.5"])
    axs[1].set_xlabel("instant host: tolerated peak / u↑"); panel(axs[1], "B", "Where removal alone protects")
    ax = axs[2]; off = np.where(np.isclose(D.th0, 0.7), 0.035, 0.0)
    sc = ax.scatter(D.fold_ratio, D.a + off, c=D.margin, cmap="RdBu", vmin=0.6, vmax=1.4, s=11, marker="s", lw=0)
    for s_, mk in (("recurrent", "o"), ("no fold (low branch entrapped)", "D")):
        g = D[D.state == s_]; o = np.where(np.isclose(g.th0, 0.7), 0.035, 0)
        ax.scatter(g.fold_ratio, g.a + o, s=24, facecolors="none", edgecolors=INK, lw=0.5, marker=mk, label="recurrent past the fold" if s_ == "recurrent" else "no fold")
    ax.axvline(0.326, color=INK, lw=0.7, ls=":")
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02); cb.set_label("ε = 0.01 / instant host", fontsize=6); cb.ax.tick_params(labelsize=5.5)
    ax.set_xlabel("u↓ / u↑"); ax.set_ylabel("α (θ0 = 0.7 offset by +0.035)"); ax.legend(loc="lower left", fontsize=5.5); panel(ax, "C", "Grid: sign splits at 0.33")
    fig.tight_layout(); save(fig, OUT, "FigS3_entrapment_margin", dict(AB=C, C=D))


def fig_S4():
    A = rd("e21", "A1_unfiltered.csv"); A = A[~A.anchor.astype(bool)]
    B20 = rd("e20", "20B_damage_tolerance", "B1_damage_tolerance.csv"); M = rd("e21", "B1_eps_T_map.csv")
    C = rd("e21", "C1_hD_delta.csv"); D = rd("e21", "D1_r003_damage.csv")
    fig, axs = plt.subplots(2, 3, figsize=(W2, 4.9)); axs = axs.ravel()
    ax = axs[0]
    ax.plot(B20.entrapment_margin, B20.damage_margin, "o", ms=2, color=GREY, alpha=0.5, label=f"analysed ({len(B20)})")
    ax.plot(A.entrapment_margin, A.damage_margin, "o", ms=2.6, color=ORANGE, label=f"excluded, u↓/u↑ ≥ 0.43 ({len(A)})")
    ax.axhline(1, color=INK2, lw=0.6); ax.axvline(1, color=INK2, lw=0.6)
    ax.set_xlabel("margin by entrapment"); ax.set_ylabel("margin by attachment loss"); ax.legend(loc="lower right", fontsize=5.5); panel(ax, "A", "Plaque-dependent sets")
    ax = axs[1]
    M = M.assign(margin_capped=np.minimum(M.damage_mem, M.p_fold.where(M.kind == "fold", np.inf)) / M.damage_instant)
    mt = M.pivot_table(index="eps", columns="T", values="margin_capped", aggfunc="min")
    ax.imshow(mt.values, origin="lower", cmap="Blues", vmin=1.0, vmax=1.2, aspect="auto")
    ax.set_xticks(range(len(mt.columns))); ax.set_xticklabels([f"{c:g}" for c in mt.columns])
    ax.set_yticks(range(len(mt.index))); ax.set_yticklabels([f"{c:g}" for c in mt.index])
    for i_ in range(mt.shape[0]):
        for j_ in range(mt.shape[1]):
            ax.text(j_, i_, f"{mt.values[i_, j_]:.2f}", ha="center", va="center", fontsize=5.2, color="white" if mt.values[i_, j_] > 1.12 else INK)
    ax.set_xlabel("recall interval T"); ax.set_ylabel("memory rate ε"); panel(ax, "B", "Smallest margin, fold-capped")
    ax = axs[2]; Tcol = dict(zip(sorted(M["T"].unique()), ["#9ec5f4", "#6da7ec", "#3987e5", "#1c5cab", "#104281", "#0b2f5e"]))
    for Tn, g in M[M.kind == "fold"].groupby("T"):
        gg = g.groupby("eps").damage_over_fold.median(); ax.semilogx(gg.index, gg.values, "o-", ms=2.4, lw=1.0, color=Tcol[Tn], label=f"T = {Tn:g}")
    ax.axhline(1, color=INK2, lw=0.6); ax.set_xlabel("memory rate ε"); ax.set_ylabel("damage threshold / fold (median)"); ax.legend(fontsize=5, ncol=2)
    panel(ax, "C", "Damage onset vs fold")
    ax = axs[3]
    conds = [(0.5, 0.001), (0.6, 0.001), (0.7, 0.001), (0.8, 0.001), (0.9, 0.001), (0.8, 0.0001), (0.8, 0.0003), (0.8, 0.003)]
    bp = ax.boxplot([C[np.isclose(C.hD, h) & np.isclose(C.delta, d)].damage_margin.values for h, d in conds], widths=0.55, patch_artist=True,
                    medianprops=dict(color=INK), flierprops=dict(ms=2))
    for b in bp["boxes"]:
        b.set(facecolor="#dbe8f8", edgecolor=BLUE)
    ax.set_xticks(range(1, len(conds) + 1))
    ax.set_xticklabels([f"h_D {h:g}" for h, d in conds[:5]] + [f"δ {d:g}" for h, d in conds[5:]], fontsize=5, rotation=45, ha="right")
    ax.axhline(1, color=INK2, lw=0.6); ax.set_ylabel("margin by attachment loss"); panel(ax, "D", "Damage threshold and rate")
    ax = axs[4]; g = D[D.source == "18D"]
    sc = ax.scatter(g.margin_eps001, g.entrapment_margin_r003, c=g.fold_ratio.clip(lower=0), cmap="viridis", vmin=0, vmax=0.9, s=9)
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02); cb.set_label("u↓/u↑", fontsize=6); cb.ax.tick_params(labelsize=5.5)
    ax.plot([0.45, 1.25], [0.45, 1.25], color=MUTED, lw=0.6, ls=":"); ax.axhline(1, color=INK2, lw=0.6); ax.axvline(1, color=INK2, lw=0.6)
    ax.set_xlabel("margin by entrapment, r = 1"); ax.set_ylabel("margin by entrapment, r = 0.03"); panel(ax, "E", "Grid, entrapment at r = 0.03")
    ax = axs[5]
    for src, mk, col, lab in (("18C", "o", BLUE, "sample"), ("18D", "s", ORANGE, "grid")):
        g = D[D.source == src]; ax.plot(g.entrapment_margin_r003, g.damage_margin_r003, mk, ms=2.6, color=col, label=f"{lab} ({len(g)})")
    ax.axhline(1, color=INK2, lw=0.6); ax.axvline(1, color=INK2, lw=0.6)
    ax.set_xlabel("margin by entrapment, r = 0.03"); ax.set_ylabel("margin by attachment loss, r = 0.03"); ax.legend(fontsize=5.5); panel(ax, "F", "Slow recolonization")
    fig.tight_layout(); save(fig, OUT, "FigS4_scope", dict(A=A, BC=M, D=C, EF=D))


def fig_S5():
    C1 = (rd("e23", "23C_recurrent_vs_r", "C1_state_by_r.csv"))
    LOE = (rd("e23", "23D_experimental_gingivitis", "D1_experimental_gingivitis.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.4))

    # A: the recurrent state without debridement needs a fast community
    ax = axs[0]
    rs = np.sort(C1.r.unique())
    cnt = C1.groupby("r").post_fold.value_counts().unstack(fill_value=0).reindex(rs, fill_value=0)
    for st_, col, mk in (("recurrent", ORANGE, "o"), ("entrapped", BLUE, "s"), ("undetermined", GREY, "^")):
        if st_ in cnt:
            ax.semilogx(cnt.index, cnt[st_], "-" + mk, ms=3, lw=1.0, color=col, label=st_)
    ax.set_xticks(rs); ax.set_xticklabels([f"{r:g}" for r in rs], fontsize=5.6); ax.minorticks_off()
    ax.set_xlabel("community rate r (1/r = 1.7–56 days)"); ax.set_ylabel("sets (recurrent at r = 1)")
    ax.set_ylim(-1, 37); ax.legend(loc="center left", fontsize=5.4)
    panel(ax, "A", "Recurrent state needs fast return")

    # B: experimental gingivitis, days to stop bleeding by history (eps = 0.01, r = 1, perfect hygiene)
    ax = axs[1]
    g0 = LOE[(LOE.residual_over_u_up == 0) & np.isclose(LOE.r, 1.0)]
    for a0, col in zip(sorted(g0[g0.host == "eps=0.01"].A0.unique()), ["#9ec5f4", "#3987e5", "#104281"]):
        g = g0[(g0.host == "eps=0.01") & np.isclose(g0.A0, a0) & (g0.H_day21 > 0.5)].sort_values("target_over_u_up")
        ax.plot(g.target_over_u_up, g.days_to_H_below_05, "-o", ms=3, lw=1.1, color=col, label=f"ε = 0.01, start A = {a0:g}")
    g = g0[(g0.host == "instant") & (g0.H_day21 > 0.5)].sort_values("target_over_u_up")
    ax.plot(g.target_over_u_up, g.days_to_H_below_05, "-o", ms=3, lw=1.1, color=ORANGE, label="instant host")
    ax.axhline(7, color=MUTED, lw=0.6, ls=":"); ax.text(2.95, 7.3, "one week", fontsize=5.4, color=INK2, ha="right")
    ax.set_xlabel("plaque at day 21 (× u↑)"); ax.set_ylabel("days to stop bleeding after hygiene")
    ax.legend(loc="upper left", fontsize=5.0, bbox_to_anchor=(0.0, 1.0)); ax.set_ylim(-0.5, 13.5)
    panel(ax, "B", "Gingivitis resolves")

    # C: naive sites, days to stop bleeding against the community rate (plaque 3 u_up at day 21)
    ax = axs[2]
    g1 = LOE[(LOE.residual_over_u_up == 0) & np.isclose(LOE.A0, 0) & np.isclose(LOE.target_over_u_up, LOE.target_over_u_up.max())]
    for host, col in (("instant", ORANGE), ("eps=0.01", BLUE), ("eps=0.003", "#104281")):
        g = g1[g1.host == host].sort_values("r")
        ax.semilogx(g.r, g.days_to_H_below_05, "-o", ms=3, lw=1.1, color=col,
                    label="instant host" if host == "instant" else "ε = " + host.split("=")[1])
    ax.axhline(7, color=MUTED, lw=0.6, ls=":")
    rr = np.sort(g1.r.unique()); ax.set_xticks(rr); ax.set_xticklabels([f"{r:g}" for r in rr], fontsize=5.6); ax.minorticks_off()
    ax.set_xlabel("community rate r"); ax.set_ylabel("days to stop bleeding after hygiene"); ax.set_ylim(-0.5, 13.5)
    ax.legend(loc="upper left", fontsize=5.2)
    panel(ax, "C", f"Naive site, {LOE.target_over_u_up.max():g} u↑ at day 21")
    fig.tight_layout(w_pad=1.6)
    save(fig, OUT, "FigS5_recolonization_and_gingivitis", dict(A=C1, BC=LOE))


def fig_S6():
    RW = rd("e06b", "fig01_corrected_width_vs_speed_data.csv"); W6 = rd("e06b", "experiment06B_summary.csv")
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for reg, col, lab in (("bistable_equilibrium_hysteresis", BLUE, "bistable (reference set)"), ("monostable_dynamic_lag", GREY, "single-state set")):
        g = RW[(RW.regime == reg) & RW.complete_cycle].sort_values("ramp_speed"); ax.loglog(g.ramp_speed, g.H05_hysteresis_width, "o-", ms=3, color=col, label=lab)
    weq = float(W6[W6.metric == "equilibrium_bistable_width"].value.iloc[0])
    ax.axhline(weq, color=BLUE, lw=0.7, ls=":"); ax.text(4e-3, weq * 0.86, f"equilibrium width {weq:.3f}", fontsize=5.8, color=BLUE, ha="right")
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("ramp speed |du/dt|"); ax.set_ylabel("width of the H = 0.5 loop in u"); ax.legend(loc="lower right", fontsize=5.6)
    fig.tight_layout(); save(fig, OUT, "FigS6_slow_ramps", dict(A=RW))


def fig_S7():
    A1 = rd("e18", "18A_tolerated_peak", "A1_thresholds.csv"); A2 = rd("e18", "18A_tolerated_peak", "A2_branch_T60.csv")
    S1 = rd("e18s", "18S1_reduced_map", "S1_reduced_map.csv"); S4 = rd("e18s", "18S4_eps_scan", "S4_eps_scan.csv"); S4o = rd("e18s", "18S4_eps_scan", "S4_optimum.csv")
    fig, axs = plt.subplots(2, 2, figsize=(W2, 5.0)); axs = axs.ravel()
    F = p_tolerated_vs_interval(axs[0], full=True); panel(axs[0], "A", "Tolerated peak, all memory rates")
    ax = axs[1]
    for e in [0.001, 0.01, 0.1, 0.3]:
        g = A2[A2.label == f"eps={e}"].sort_values("s"); st = g.multiplier < 1
        ax.plot(g.peak.where(st), g.A_reset.where(st), "-", color=EPS_COL[e], lw=1.3, label=eps_label(e))
        ax.plot(g.peak.where(~st), g.A_reset.where(~st), "--", color=EPS_COL[e], lw=1.0)
        j = g.peak.idxmax(); ax.plot(g.peak[j], g.A_reset[j], "o", ms=3.5, mfc="white", mec=EPS_COL[e], mew=1.0)
    inst = float(A1[(A1["T"] == 60) & (A1.host == "instant")].threshold.iloc[0])
    ax.axvline(STATIC_FOLD, color=MUTED, lw=0.7, ls=":"); ax.axvline(inst, color=ORANGE, lw=1.0)
    ax.set_xlim(0.45, 0.585); ax.set_ylim(0, 0.75); ax.set_xlabel("plaque peak (T = 60)"); ax.set_ylabel("A at removal on the periodic orbit")
    ax.legend(loc="upper left", fontsize=5.4); panel(ax, "B", "Saddle-node of the recall map")
    ax = axs[2]
    ax.plot(S1.fold_eps0001, S1.reduced_map_fold, "o", ms=2.4, color=BLUE, alpha=0.8, label="loss of the low orbit")
    rec = S1.eps0001 / S1.fold_eps0001 > 1.001
    ax.plot(S1.eps0001[rec], S1.reduced_map[rec], "x", ms=3, color=ORANGE, label="entrapment, where it differs")
    ax.plot([0.39, 1.08], [0.39, 1.08], color=MUTED, lw=0.6, ls=":"); ax.set_xlim(0.39, 1.08); ax.set_ylim(0.39, 1.08)
    ax.set_xlabel("exact threshold (ε = 0.001)"); ax.set_ylabel("reduced-map threshold (ε → 0)"); ax.legend(loc="upper left", fontsize=5.4)
    panel(ax, "C", "Reduced map, 240 sets")
    ax = axs[3]; Tcol = dict(zip([10, 15, 20, 30, 40, 60], ["#9ec5f4", "#6da7ec", "#3987e5", "#1c5cab", "#104281", "#0b2f5e"]))
    g4 = S4[np.isfinite(S4.eps) & (S4.eps > 0)]
    for Tn, g in g4.groupby("T"):
        g = g.sort_values("eps"); ax.plot(g.eps, (g.over_instant - 1) * 100, "-o", ms=2.2, lw=1.0, color=Tcol[int(Tn)], label=f"T = {Tn:g}")
        o = S4o[S4o["T"] == Tn].iloc[0]
        if Tn < 60:
            ax.plot(o.eps_best, (o.over_instant_best - 1) * 100, "*", ms=7, color=Tcol[int(Tn)], mec="white", mew=0.4)
    ax.axhline(0, color=ORANGE, lw=1.0); ax.set_xscale("log"); ax.set_xlabel("memory rate ε"); ax.set_ylabel("tolerated peak above instant host (%)")
    ax.legend(ncol=2, fontsize=5.0); panel(ax, "D", "Best memory time by interval")
    fig.tight_layout(); save(fig, OUT, "FigS7_recall_map", dict(A=F, B=A2, C=S1, D=g4, D_best=S4o))


def fig_S8():
    B1 = rd("e18", "18B_latency", "B1_latency.csv"); B2 = rd("e18", "18B_latency", "B2_exponent.csv")
    fig, axs = plt.subplots(2, 2, figsize=(W2, 4.6)); axs = axs.ravel()
    ax = axs[0]
    for e, g in B1.groupby("eps"):
        g = g.sort_values("distance"); ax.loglog(g.distance, g.conversion_cycle, "o", ms=2.6, color=EPS_COL[e], label=eps_label(e))
        ax.loglog(g.distance, g.ghost_passage, "-", lw=0.9, color=EPS_COL[e])
    ax.set_xlabel("distance above saddle-node x"); ax.set_ylabel("cycles to entrapment N"); ax.legend(loc="lower left", fontsize=5.4)
    ins = ax.inset_axes([0.6, 0.64, 0.38, 0.26])
    for e, g in B2[(B2.kind == "local") & (B2.distance <= 2e-2)].groupby("eps"):
        g = g.sort_values("distance"); ins.semilogx(g.distance, g.exponent, "-", lw=0.8, color=EPS_COL[e])
    ins.axhline(0.5, color=INK, lw=0.6, ls=":"); ins.set_ylim(0.38, 0.52); ins.tick_params(labelsize=5, length=1.5)
    panel(ax, "A", "Latency = ghost passage")
    ax = axs[1]
    for e, g in B1.groupby("eps"):
        g = g.sort_values("distance"); ax.loglog(g.distance, g.conversion_cycle * e * 60, "o-", ms=2.4, lw=0.8, color=EPS_COL[e])
    xx = np.logspace(-5, -1, 20); g1 = B1[np.isclose(B1.eps, 0.001)].iloc[0]
    ax.loglog(xx, 60 * np.pi / np.sqrt(g1.normal_form_ab / 0.001 ** 2 * xx * g1.p_star), color=INK, lw=0.9, ls="--", label="slow-memory limit")
    ax.set_xlabel("distance above saddle-node x"); ax.set_ylabel("εT·N (memory times)"); ax.legend(fontsize=5.4); panel(ax, "B", "One curve in slow time")
    ax = axs[2]
    for e, g in B1.groupby("eps"):
        g = g.sort_values("distance"); ax.semilogx(g.distance, g.first_inflamed_recall / g.conversion_cycle, "o-", ms=2.4, lw=0.8, color=EPS_COL[e])
    ax.set_ylim(0, 0.6); ax.set_xlabel("distance above saddle-node x"); ax.set_ylabel("first inflamed recall / N"); panel(ax, "C", "Early warning")
    ax = axs[3]
    for e, g in B1.groupby("eps"):
        g = g.sort_values("distance"); ax.semilogx(g.distance, (g.conversion_cycle - g.first_damaging_recall) * e * 60, "o-", ms=2.4, lw=0.8, color=EPS_COL[e])
    ax.set_ylim(0, 35); ax.set_xlabel("distance above saddle-node x"); ax.set_ylabel("lead of first damaging recall\n(memory times)"); panel(ax, "D", "Late warning")
    fig.tight_layout(); save(fig, OUT, "FigS8_latency", dict(ABCD=B1, A_inset=B2))


def fig_S9():
    C3 = rd("e20", "20C_slow_recolonization", "C1_r003.csv")
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    for s_, (mk, col, lab) in {"entrapped": ("o", BLUE, "entrapped"), "recurrent": ("x", ORANGE, "recurrent"), "undetermined": ("s", GREY, "undetermined")}.items():
        g = C3[C3.post_fold_eps001 == s_]
        if len(g):
            ax.plot(g.margin_r1, g.margin_r003, mk, ms=2.8, color=col, mew=0.9, label=f"{lab} at r = 1 ({len(g)})")
    ax.axhline(1, color=INK2, lw=0.6); ax.axvline(1, color=INK2, lw=0.6); ax.plot([0.5, 1.25], [0.5, 1.25], ":", color=MUTED, lw=0.6)
    ax.set_xlim(0.55, 1.25); ax.set_ylim(0.8, 1.25); ax.set_xlabel("margin by entrapment, r = 1"); ax.set_ylabel("margin by entrapment, r = 0.03")
    ax.legend(loc="lower left", fontsize=5.4); fig.tight_layout(); save(fig, OUT, "FigS9_slow_recolonization", dict(A=C3))


def fig_S10():
    O = rd("e12", "no_therapy_onset.csv"); RD = rd("e16", "Figure4_D_data.csv"); EF = rd("e16", "Figure4_E_F_data.csv")
    HC = {"instant": ORANGE, "eps=0.03": AQUA, "eps=0.01": BLUE}; HL = {"instant": "instant host", "eps=0.03": "ε = 0.03", "eps=0.01": "ε = 0.01"}
    fig = plt.figure(figsize=(W2, 4.9)); gs = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.5, top=0.94, bottom=0.09, left=0.08, right=0.98)
    ax = fig.add_subplot(gs[0, 0])
    for h, g in O[O.cv == 0.30].groupby("host"):
        g = g.sort_values("mean_peak"); ok = g.converted > 0
        ax.errorbar(g.mean_peak[ok], g.onset_median[ok], yerr=[g.onset_median[ok] - g.onset_q25[ok], g.onset_q75[ok] - g.onset_median[ok]],
                    fmt="o-", ms=3, lw=1.0, capsize=1.5, color=HC[h], label=HL[h])
        for _, rr in g[ok].iterrows():
            if rr.converted < 1:
                ax.text(rr.mean_peak + 0.004, rr.onset_q75 + 2, f"{rr.converted:.0%}", fontsize=5.3, color=HC[h])
    ax.set_xlabel("mean plaque peak (CV 0.30)"); ax.set_ylabel("intervals to conversion (median, IQR)"); ax.legend(loc="upper right"); panel(ax, "A", "Onset without therapy")
    ax = fig.add_subplot(gs[0, 1:])
    for h, col in (("instant host", ORANGE), ("ε = 0.01", BLUE)):
        g = RD[RD.host == h]; ax.vlines(g.interval, g.row - 0.4, g.row + 0.4, color=col, lw=0.9)
    ax.set_yticks([2.5, 9.1]); ax.set_yticklabels(["instant", "ε = 0.01"], fontsize=6); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 150); ax.set_xlabel("recall interval (debridement when found inflamed)"); panel(ax, "B", "Treatment on detection, ~20% of intervals active")
    for j, (col_, ylab, L, ttl) in enumerate([("lag1_autocorr", "lag-1 autocorrelation of activity", "C", "Activity clusters"),
                                               ("top10_share", "share of loss in top 10% intervals", "D", "Loss concentration"),
                                               (None, "quiet run, last / first third", "E", "Quiet periods shorten")]):
        ax = fig.add_subplot(gs[1, j])
        for (h, cv), g in EF[EF.part == "scan"].groupby(["host", "cv"]):
            g = g.sort_values("active_fraction"); y = g[col_] if col_ else g.quiet_run_last_third / g.quiet_run_first_third
            ax.plot(g.active_fraction, y, "-" if cv == 0.15 else "--", color=HC[h], lw=1.0)
        if col_:
            for (h, cv), g in EF[EF.part == "matched"].groupby(["host", "cv"]):
                ax.plot(g.active_fraction, g[col_], "o", ms=3, mfc="white", mec=HC[h], mew=0.9)
        ax.set_xlabel("fraction of active intervals"); ax.set_ylabel(ylab); ax.set_xlim(0, 1)
        if L == "C":
            ax.legend(handles=[Line2D([], [], color=HC[h], label=HL[h]) for h in HC] +
                      [Line2D([], [], color=INK2, ls="-", label="CV 0.15"), Line2D([], [], color=INK2, ls="--", label="CV 0.30"),
                       Line2D([], [], color=INK2, marker="o", mfc="white", ls="", label="matched activity")], loc="upper left", fontsize=5.2)
        if L in "DE":
            ax.axhline(0.1 if L == "D" else 1, color=MUTED, lw=0.6, ls=":")
        panel(ax, L, ttl)
    save(fig, OUT, "FigS10_episodic", dict(A=O, B=RD, CDE=EF))


def fig_S11():
    import periomemory as pm
    SM = rd("e09", "summary.csv").set_index("item").value; NH = rd("e09", "fig09_02_natural_history_data.csv"); SB = rd("e13", "stage_boundaries.csv")
    Dirr, Dsp = float(SM["D_irr (analytic)"]), float(SM["D_spont (analytic)"])
    fig, axs = plt.subplots(2, 3, figsize=(W2, 4.9)); axs = axs.ravel()
    ax = axs[0]; Ds = [0.0, Dirr, 0.3, Dsp]; Dcol = dict(zip(Ds, ["#0b2f5e", "#1c5cab", "#6da7ec", "#9ec5f4"])); rowsA = []
    u0 = pm.u_curve(pm.REFERENCE); Hg = pm.equilibria.HG; stb = np.gradient(u0) > 0; kk = slice(None, None, 40)
    for D_ in Ds:
        uD = u0[kk] - 0.8 * D_
        ax.plot(np.where(stb[kk], uD, np.nan), Hg[kk], "-", color=Dcol[D_], lw=1.2, label=f"D = {D_:.3g}")
        ax.plot(np.where(~stb[kk], uD, np.nan), Hg[kk], "--", color=Dcol[D_], lw=0.8); rowsA.append(pd.DataFrame(dict(D=D_, u=uD, H=Hg[kk], stable=stb[kk])))
    ax.axvspan(-0.6, 0, color="#f4f3ef", lw=0); ax.axvline(0, color=INK2, lw=0.6); ax.set_xlim(-0.6, 0.8)
    ax.set_xlabel("plaque u"); ax.set_ylabel("equilibrium H*"); ax.legend(loc="center right", fontsize=5.2); panel(ax, "A", "D acts as plaque γD")
    p_stages(axs[1]); panel(axs[1], "B", "Three regimes at u = 0")
    ax = axs[2]
    ax.plot(SB.c, SB.D_irr, color=INK, lw=1.2, label="D_irr"); ax.plot(SB.c, SB.D_spont.replace(np.inf, np.nan), "--", color=INK, lw=1.2, label="D_spont")
    ax.axhline(1, color=MUTED, lw=0.6, ls=":"); ax.set_ylim(0, 1.6); ax.set_xlabel("persistent niche fraction c"); ax.set_ylabel("regime boundary (D)")
    ax.legend(loc="upper right", fontsize=5.4); panel(ax, "C", "Persistent niche")
    ax = axs[3]
    for (h, pk), g in NH[NH.delta == 0.001].groupby(["host", "peak"]):
        ax.plot(g.cycle, g.D, "-" if pk == 0.62 else "--", color=ORANGE if h == "instant" else BLUE, lw=1.1)
    for y_ in (Dirr, Dsp):
        ax.axhline(y_, color=RED, lw=0.6, ls=":")
    ax.set_xlabel("recall (T = 60, δ = 0.001)"); ax.set_ylabel("attachment loss D")
    ax.legend(handles=[Line2D([], [], color=BLUE, label="ε = 0.01"), Line2D([], [], color=ORANGE, label="instant host"),
                       Line2D([], [], color=INK2, ls="--", label="peak 0.55"), Line2D([], [], color=INK2, label="peak 0.62")], loc="upper left", fontsize=5.2)
    panel(ax, "D", "Natural history")
    E = p_reach(axs[4], Dsp); panel(axs[4], "E", "Reach of therapy")
    F = p_reach_r(axs[5], Dsp); panel(axs[5], "F", "Microbial return and memory")
    for a_ in axs:
        a_.tick_params(labelsize=5.8)
    fig.tight_layout(); save(fig, OUT, "FigS11_residual_attachment_loss", dict(A=pd.concat(rowsA), C=SB, D=NH, E=E, F=F))


LAWS = ["threshold", "linear", "square", "quartic", "sigmoid"]
LAWLAB = ["[H − 0.8]₊", "H", "H²", "H⁴", "sigmoid"]


def fig_S12():
    AL = rd("e24", "24A_damage_laws", "A1_burden_all.csv"); TL = rd("e24", "24A_damage_laws", "A2_tolerance_all.csv")
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.6))
    ax = axs[0]
    for j, (pos, col) in enumerate((("0.95 x fold", BLUE), ("1.05 x fold", ORANGE))):
        data = [np.log10(AL[(AL.law == law) & (AL.position == pos)].ratio.clip(1e-4, 1e4)) for law in LAWS]
        bp = ax.boxplot(data, positions=np.arange(len(LAWS)) * 3 + j, widths=0.8, patch_artist=True, showfliers=False, medianprops=dict(color=INK))
        for b in bp["boxes"]:
            b.set(facecolor=col, alpha=0.5)
    ax.axhline(0, color=INK2, lw=0.6); ax.set_xticks(np.arange(len(LAWS)) * 3 + 0.5); ax.set_xticklabels(LAWLAB, fontsize=6)
    ax.set_ylabel("log₁₀ cumulative damage, slow / instant")
    ax.legend(handles=[Patch(color=BLUE, alpha=0.5, label="0.95 × slow tolerance"), Patch(color=ORANGE, alpha=0.5, label="1.05 × slow tolerance")], fontsize=5.2, loc="lower left")
    panel(ax, "A", "Cumulative damage (240 sets)")
    ax = axs[1]
    ab = AL[AL.position.isin(["1.05 x fold", "1.2 x fold", "entrapment gap"])]
    for k_, (grp, col) in enumerate((("recurrent", ORANGE), ("straight to entrapment", BLUE), ("entrapment-margin < 1", VIOLET))):
        fr = [ab[(ab.group == grp) & (ab.law == law)].memory_more.mean() for law in LAWS]
        ax.bar(np.arange(len(LAWS)) + 0.27 * (k_ - 1), fr, 0.27, color=col, label={"recurrent": "recurrent", "straight to entrapment": "straight to persistent inflammation (≈ 0)", "entrapment-margin < 1": "margin by persistent infl. < 1"}[grp])
    ax.set_xticks(range(len(LAWS))); ax.set_xticklabels(LAWLAB, fontsize=6); ax.set_ylim(0, 1)
    ax.set_ylabel("fraction of runs, slow > instant"); ax.legend(fontsize=5.0, loc="upper left"); panel(ax, "B", "Above slow tolerance")
    ax = axs[2]
    bp = ax.boxplot([TL[(TL.law == law) & TL.defined].margin for law in LAWS], patch_artist=True, showfliers=True, medianprops=dict(color=INK), flierprops=dict(ms=2))
    for b in bp["boxes"]:
        b.set(facecolor="#dbe8f8", edgecolor=BLUE)
    ax.axhline(1, color=INK2, lw=0.6); ax.set_xticks(range(1, 6)); ax.set_xticklabels(LAWLAB, fontsize=6)
    ax.set_ylabel("damage margin (calibrated laws)"); panel(ax, "C", "Tolerance by damage law")
    fig.tight_layout(); save(fig, OUT, "FigS12_damage_laws", dict(AB=AL, C=TL))


def fig_S13():
    MG = rd("e24", "24B_prescribed_start", "B2_margins.csv"); CX = rd("e24", "24B_prescribed_start", "B4_crossover.csv")
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.6))
    ax = axs[0]; ecol = {0.003: EPS_COL[0.003], 0.01: BLUE, 0.03: AQUA, 0.1: "#9ec5f4"}
    for e in sorted(MG.eps.unique()):
        g = MG[(MG.eps == e) & (MG.D0 == 0)].groupby("phi").margin
        ax.plot(g.median().index, g.median().values, "-o", ms=2.6, color=ecol[e], label=f"memory {1 / e * DAYS / 30.44:.1f} mo")
        ax.fill_between(g.median().index, g.quantile(0.25).values, g.quantile(0.75).values, color=ecol[e], alpha=0.12, lw=0)
    g = MG[(MG.eps == 0.01) & (MG.D0 == 0.1)].groupby("phi").margin
    ax.plot(g.median().index, g.median().values, "--s", ms=2.4, color=BLUE, label="memory 5.5 mo, D₀ 0.1")
    ax.axhline(1, color=INK2, lw=0.6); ax.set_xlabel("residual response state at entry, A₀ / A_dis"); ax.set_ylabel("damage margin, slow / instant")
    ax.legend(fontsize=5.0, loc="lower left"); panel(ax, "A", "Prescribed residual sensitization")
    ax = axs[1]; c = CX[(CX.eps == 0.01) & (CX.D0 == 0)]
    for st_, (mk, col) in {"entrapped": ("o", BLUE), "recurrent": ("x", ORANGE), "undetermined": ("s", GREY)}.items():
        g = c[c.post_fold_eps001 == st_]
        ax.plot(g.fold_ratio, g.phi_star, mk, ms=2.6, color=col, label=f"{'persistent' if st_ == 'entrapped' else st_} past the fold ({len(g)})")
    ax.set_xlabel("u↓ / u↑ (inflammation needs plaque →)"); ax.set_ylabel("crossover φ* (memory 5.5 mo)"); ax.legend(fontsize=5.0, loc="upper left")
    panel(ax, "B", "Which sites are most vulnerable")
    ax = axs[2]; es = [e for e in sorted(CX.eps.unique()) if (CX[(CX.eps == e) & (CX.D0 == 0)].kind == "crossover").any()]
    data = [CX[(CX.eps == e) & (CX.D0 == 0) & (CX.kind == "crossover")].months_star for e in es]
    bp = ax.boxplot(data, patch_artist=True, medianprops=dict(color=INK), flierprops=dict(ms=2))
    for b, e in zip(bp["boxes"], es):
        b.set(facecolor=ecol[e], alpha=0.5)
    ax.set_xticks(range(1, len(es) + 1)); ax.set_xticklabels([f"{1 / e * DAYS / 30.44:.1f} mo" for e in es], fontsize=6)
    ax.set_xlabel("memory time (illustrative)"); ax.set_ylabel("months for A to decay to φ*"); ax.set_yscale("log")
    panel(ax, "C", "Window of vulnerability")
    fig.tight_layout(); save(fig, OUT, "FigS13_prescribed_start", dict(A=MG, BC=CX))


def fig_S14():
    DM = rd("e24", "24D_generated_history", "D2_margins.csv"); SD = rd("e24", "24D_generated_history", "D3_summary.csv")
    fig, axs = plt.subplots(2, 3, figsize=(W2, 4.9)); axs = axs.ravel()
    ax = axs[0]; ecol = {0.003: EPS_COL[0.003], 0.01: BLUE, 0.03: AQUA}
    main = SD[(SD.r == 1.0) & (SD["T"] == 60.0) & (SD.months == 12)]
    d0s = sorted(main.D0.unique()); x = np.arange(len(d0s)); w = 0.22
    for k_, e in enumerate(sorted(main.eps.unique())):
        g = main[main.eps == e].set_index("D0").reindex(d0s)
        ax.bar(x + (k_ - 1) * w, g.not_maintained_memory / g.n * 100, w, color=ecol[e], label=f"ε = {e:g}")
    ax.plot(x, [0] * len(x), "_", ms=12, color=ORANGE, mew=2, label="instant (0)")
    r3 = SD[(SD.r == 0.03) & (SD.months == SD[(SD.r == 0.03)].months.max())]
    ax.plot(0, r3.not_maintained_memory.iloc[0] / r3.n.iloc[0] * 100, "v", color=GREEN, ms=5, label="ε = 0.01, r = 0.03")
    ax.set_xticks(x); ax.set_xticklabels([f"D₀ {d:g}" for d in d0s]); ax.set_ylabel("sites not maintained (%)")
    ax.legend(fontsize=4.9, loc="upper left"); panel(ax, "A", "Not reaching maintenance")
    ax = axs[1]; g = SD[(SD.eps == 0.01) & (SD.D0 == 0) & (SD.r == 1.0) & (SD["T"] == 60.0)].sort_values("months")
    for col_, ls in (("memory_more_loss_4", "-"), ("memory_more_loss_10", "--"), ("memory_more_loss_30", "-."), ("memory_more_loss_100", ":")):
        ax.plot(g.months, g[col_] / g.n_compared, ls, marker="o", ms=2.6, color=BLUE, label=f"by recall {col_.split('_')[-1]}")
    ax.set_xticks([0, 1, 3, 6, 12]); ax.set_xlabel("months from therapy to entry"); ax.set_ylabel("fraction, slow > instant new loss")
    ax.legend(fontsize=5.0); panel(ax, "B", "Excess loss is early")
    ax = axs[2]
    base = SD[(SD.eps == 0.01) & (SD.D0 == 0) & (SD.r == 1.0) & (SD["T"] == 60.0)].sort_values("months")
    ax.plot(base.months, base.margin_median, "-o", ms=2.6, color=BLUE, label="r = 1, T = 60")
    for (r_, Tr), col, lab in (((0.03, 60.0), GREEN, "r = 0.03, T = 60"), ((1.0, 40.0), "#6da7ec", "r = 1, T = 40"), ((1.0, 120.0), VIOLET, "r = 1, T = 120")):
        g = SD[(SD.eps == 0.01) & (SD.D0 == 0) & (SD.r == r_) & (SD["T"] == Tr)].sort_values("months")
        ax.plot(g.months, g.margin_median, "--s", ms=2.6, color=col, label=lab)
    ax.axhline(1, color=INK2, lw=0.6); ax.set_xticks([0, 1, 3, 6, 12]); ax.set_xlabel("months from therapy to entry"); ax.set_ylabel("margin, slow / instant")
    ax.legend(fontsize=5.0, loc="lower right"); panel(ax, "C", "Microbial return, recall interval")
    ax = axs[3]; g = DM[(DM.eps == 0.01) & (DM.D0_target == 0) & (DM.r == 1.0) & (DM["T"] == 60.0)]
    s = g.groupby("months")[["A_entry_rel", "A_rel_exponential"]].median()
    ax.plot(s.index, s.A_entry_rel, "-o", ms=3, color=BLUE, label="full model")
    ax.plot(s.index, s.A_rel_exponential, "--", color=INK2, label="exponential decay")
    ax.set_xticks([0, 1, 3, 6, 12]); ax.set_xlabel("months after therapy"); ax.set_ylabel("A at entry / A in disease")
    ax.legend(fontsize=5.0); panel(ax, "D", "Decay of the response state")
    T4 = p_history_traj(axs[4]); panel(axs[4], "E", "Reference set, peak 0.53")
    ax = axs[5]; m = DM[(DM.r == 1) & (DM["T"] == 60) & (DM.eps == 0.01)]; rows = []
    for d0, col, mk in ((0.0, BLUE, "o"), (0.05, "#6da7ec", "s"), (0.1, "#0b2f5e", "^")):
        q = m[m.D0_target == d0]; okk = q.groupby("set_id").both_maintained.all(); keep = okk[okk].index
        h = q[q.set_id.isin(keep)].groupby("months").margin.median()
        a_ = q[q.both_maintained].groupby("months").margin.median()
        ax.plot(h.index, h.values, "-" + mk, ms=2.8, color=col, label=f"D₀ {d0:g}, same {len(keep)} sets")
        ax.plot(a_.index, a_.values, ":", color=col, lw=0.9)
        rows.append(pd.DataFrame(dict(D0=d0, months=h.index, cohort_median=h.values, all_median=a_.reindex(h.index).values, n_cohort=len(keep))))
    ax.axhline(1, color=INK2, lw=0.6); ax.set_xticks([0, 1, 3, 6, 12]); ax.set_xlabel("months from therapy to entry"); ax.set_ylabel("margin, slow / instant")
    ax.legend(fontsize=4.8, loc="lower right", title="dotted: all sets compared", title_fontsize=4.6); panel(ax, "F", "Residual loss: fixed cohorts")
    for a_ in axs:
        a_.tick_params(labelsize=5.8)
    fig.tight_layout(); save(fig, OUT, "FigS14_generated_history", dict(ABC=SD, D=s.reset_index(), E=T4, F=pd.concat(rows)))


def fig_S15():
    SC = rd("e24", "24C_reinstrumentation_sample", "C1_summary.csv")
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for (r_, prot), gg in SC[SC.group == "all"].groupby(["r", "protocol"]):
        ax.plot(gg.recall, gg.memory_more / gg.n, "o-" if prot == "on_detection" else "o:", ms=3,
                color=BLUE if r_ == 1.0 else GREEN, label=f"r = {r_:g}, {'debridement at inflamed recalls' if prot == 'on_detection' else 'no debridement'}")
    ax.set_ylim(-0.02, 1.02); ax.set_xlabel("recall (240 sets at 1.1 × slow tolerance)"); ax.set_ylabel("fraction of sets, slow > instant D")
    ax.legend(fontsize=5.2, loc="center right"); fig.tight_layout(); save(fig, OUT, "FigS15_reinstrumentation_sample", dict(A=SC))


def fig_S16():
    SA = rd("e25", "25A_history_damage_laws", "A5_summary.csv"); TB = rd("e25", "25B_recall_interval_elapsed_time", "B2_thresholds.csv")
    SC = rd("e25", "25C_partial_debridement", "C3_summary.csv"); PV = rd("e25", "25C_partial_debridement", "C4_memory_vs_instant_100.csv")
    fig, axs = plt.subplots(2, 2, figsize=(W2, 5.0)); axs = axs.ravel()
    lc = {"threshold": BLUE, "square": VIOLET, "linear": ORANGE}
    ax = axs[0]
    for law in ("threshold", "square", "linear"):
        g = SA[(SA.law == law) & (SA.start != "never")].copy(); g["m"] = g.start.str.split().str[0].astype(float)
        ax.plot(g.m, g.margin_median, "-o", ms=2.6, color=lc[law], label=law if law != "square" else "H²")
        ax.fill_between(g.m, g.margin_q25, g.margin_q75, color=lc[law], alpha=0.1, lw=0)
    ax.axhline(1, color=INK2, lw=0.6); ax.set_xticks([0, 1, 3, 6, 12]); ax.set_xlabel("months from therapy to entry")
    ax.set_ylabel("margin, slow / instant (all compared)"); ax.legend(fontsize=5.2, loc="lower right"); panel(ax, "A", "History under three damage laws")
    ax = axs[1]
    for law in ("threshold", "square", "linear"):
        g = SA[(SA.law == law) & (SA.start != "never")].copy(); g["m"] = g.start.str.split().str[0].astype(float)
        ax.plot(g.m, g.memory_more_loss_4 / g.n_compared, "-o", ms=2.6, color=lc[law], label=f"{law if law != 'square' else 'H²'}, recall 4")
        ax.plot(g.m, g.memory_more_loss_30 / g.n_compared, ":s", ms=2.4, color=lc[law], label=f"{law if law != 'square' else 'H²'}, recall 30")
    ax.set_ylim(-0.02, 1.02); ax.set_xticks([0, 1, 3, 6, 12]); ax.set_xlabel("months from therapy to entry")
    ax.set_ylabel("fraction, slow > instant new loss"); ax.legend(fontsize=4.6, ncol=1, loc="lower left"); panel(ax, "B", "Early and late excess loss")
    ax = axs[2]; fst = {"21B": "-", "6000 units": "--", "12000 units": ":"}
    for fu, ls in fst.items():
        for h, col in (("eps=0.01", BLUE), ("instant", ORANGE)):
            g = TB[(TB.follow_up == fu) & (TB.host == h)].groupby("T").over_u_up.median()
            ax.plot(g.index * DAYS / 30.44, g.values, ls, marker="o", ms=2.6, color=col)
    ax.axhline(1, color=INK2, lw=0.6); ax.set_xlabel("recall interval, months (illustrative)"); ax.set_ylabel("tolerated without attachment loss / u↑\n(median, 12 sets)")
    ax.legend(handles=[Line2D([], [], color=BLUE, label="slow"), Line2D([], [], color=ORANGE, label="instant"),
                       Line2D([], [], color=INK2, ls="-", label="21B follow-up"), Line2D([], [], color=INK2, ls="--", label="27 years at every interval"),
                       Line2D([], [], color=INK2, ls=":", label="55 years at every interval")], fontsize=5.0, loc="upper right")
    panel(ax, "C", "Recall interval at fixed elapsed time")
    ax = axs[3]; fr = [1.0, 0.8, 0.5]; x = np.arange(len(fr)); w = 0.2
    for k_, (r_, h, col, hatch) in enumerate(((1.0, "eps=0.01", BLUE, ""), (1.0, "instant", ORANGE, ""), (0.03, "eps=0.01", BLUE, "//"), (0.03, "instant", ORANGE, "//"))):
        g = SC[(SC.r == r_) & (SC.host == h)].set_index("frac").reindex(fr)
        ax.bar(x + (k_ - 1.5) * w, g.D_median_100, w, color=col, alpha=0.85 if hatch == "" else 0.45, hatch=hatch, edgecolor="white", lw=0,
               label=f"{'slow' if h != 'instant' else 'instant'}, r = {r_:g}")
    for i, f_ in enumerate(fr):
        a1 = PV[(PV.r == 1.0) & (PV.frac == f_)].memory_more.sum()
        ax.text(x[i] - 0.2, 0.66, f"{int(a1)}/35", fontsize=5.0, color=BLUE, ha="center")
    ax.text(-0.45, 0.74, "slow > instant at recall 100, r = 1:", fontsize=5.0, color=BLUE)
    ax.set_xticks(x); ax.set_xticklabels([f"{f_:g}" for f_ in fr]); ax.set_ylim(0, 1.05)
    ax.set_xlabel("fraction of microbial activity removed at inflamed recalls"); ax.set_ylabel("median D at recall 100 (35 sets)")
    ax.legend(fontsize=4.8, loc="upper right", ncol=2); panel(ax, "D", "Partial debridement")
    for a_ in axs:
        a_.tick_params(labelsize=5.8)
    fig.tight_layout(); save(fig, OUT, "FigS16_reviewer_checks", dict(AB=SA, C=TB, D=SC))


if __name__ == "__main__":
    setup()
    for w in WHICH:
        globals()[f"fig_{w}"](); print("wrote", w)
