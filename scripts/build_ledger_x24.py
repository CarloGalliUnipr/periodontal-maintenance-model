"""Numbers ledger, Experiment 24 entries: every Experiment 24 number the paper quotes,
re-derived from the archived export. Companion to build_ledger_main.py (Experiments 06B-22) and build_ledger_x23.py.

Usage:
  python -I build_ledger_x24.py DATA_DIR LEDGER_X24.csv            write the entries
  python -I build_ledger_x24.py DATA_DIR LEDGER_X24.csv --check    re-derive every value and compare with the file
DATA_DIR holds the unzipped export e24 (folder name matched by glob).
Months use the illustrative mapping of Section 2: one recall interval (T = 60) = 100 days, 1 month = 30.44 days.
"""
import glob, os, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DATA, LEDGER = sys.argv[1], sys.argv[2]
CHECK = "--check" in sys.argv
ROWS = []
YR = 100 / 365.25


def f(name):
    hits = glob.glob(os.path.join(DATA, "e24", "**", name), recursive=True)
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def add(key, section, printed, raw, source, how):
    ROWS.append(dict(key=key, section=section, value_printed=str(printed), value_raw=raw if np.isscalar(raw) else str(raw),
                     source=source, derivation=how))


LAWS = ["threshold", "linear", "square", "quartic", "sigmoid"]
# ------------------------------------------------------------------------------------------- 24A damage laws
AL = pd.read_csv(f("A1_burden_all.csv"))
below = AL[AL.position.isin(["0.9 x fold", "0.95 x fold"])]
for law in LAWS:
    g = below[below.law == law]
    add(f"x24A_below_{law}", "3.4/S6", f"{int(g.memory_more.sum())}/{len(g)}", int(g.memory_more.sum()), "24A A1_burden_all.csv",
        f"{law} law, 0.9 and 0.95 x memory fold: runs with more cumulative damage in the memory host")
    add(f"x24A_below_ratio_{law}", "3.4/S6", f"{g.ratio.median():.3f}", g.ratio.median(), "24A", f"{law}: median ratio memory/instant below the fold")
above = AL[AL.position.isin(["1.05 x fold", "1.2 x fold", "entrapment gap"])]
for grp, lab in (("recurrent", "rec"), ("straight to entrapment", "str"), ("entrapment-margin < 1", "low")):
    g = above[above.group == grp]
    cnt = [int(g[g.law == law].memory_more.sum()) for law in LAWS]; n = int((g.law == LAWS[0]).sum())
    add(f"x24A_above_{lab}", "3.4/S6", f"{min(cnt)}–{max(cnt)}/{n}" if min(cnt) != max(cnt) else f"{min(cnt)}/{n}", "", "24A",
        f"above the memory fold, {grp}: runs with more damage in the memory host, range over the five laws")
TL = pd.read_csv(f("A2_tolerance_all.csv"))
for law in LAWS:
    g = TL[(TL.law == law) & TL.defined]
    add(f"x24A_tol_{law}", "3.4/S6", f"{g.margin.median():.3f} ({g.margin.min():.3f}–{g.margin.max():.3f})", g.margin.median(), "24A A2_tolerance_all.csv",
        f"{law} (calibrated): damage margin median (range)")
    add(f"x24A_tol_below1_{law}", "3.4/S6", f"{int((g.margin < 1).sum())}/{int((TL.law == law).sum())}", int((g.margin < 1).sum()), "24A",
        f"{law}: sets with damage margin below 1 (of sets with a defined tolerance: {len(g)})")
add("x24A_tol_anchor", "S6", f"{TL[TL.law == 'threshold'].margin.min():.2f}–{TL[TL.law == 'threshold'].margin.max():.2f}", "", "24A",
    "archived law: damage margin range (anchor 1.09-1.22)")

# ------------------------------------------------------------------------------------------- 24B prescribed starts
MG = pd.read_csv(f("B2_margins.csv"))
for e in sorted(MG.eps.unique()):
    for d0 in sorted(MG[MG.eps == e].D0.unique()):
        g = MG[(MG.eps == e) & (MG.D0 == d0)]
        for ph in (0.0, 0.5, 1.0):
            h = g[np.isclose(g.phi, ph)]
            add(f"x24B_e{e:g}_D{d0:g}_phi{ph:g}", "3.4/S7", f"{h.margin.median():.2f} [{int((h.margin < 1).sum())}/{len(h)}]", h.margin.median(),
                "24B B2_margins.csv", f"eps {e:g}, D0 {d0:g}, phi {ph:g}: median damage margin [sets below 1]")
UPM = 30.44 / (100 / 60)
rows = []
for (e, d0, sid), g in MG.groupby(["eps", "D0", "set_id"]):
    g = g.sort_values("phi"); x, y = g.phi.values, g.margin.values - 1
    if (y > 0).all():
        ph = 1.0; kind = "always"
    elif (y <= 0).all():
        ph = 0.0; kind = "never"
    else:
        i = int(np.argmax(y <= 0)); ph = x[i - 1] + (x[i] - x[i - 1]) * y[i - 1] / (y[i - 1] - y[i]); kind = "cross"
    rows.append(dict(eps=e, D0=d0, set_id=sid, phi=ph, kind=kind, months=-np.log(ph) / e / UPM if 0 < ph < 1 else np.nan,
                     fold_ratio=g.fold_ratio.iloc[0], post=g.post_fold_eps001.iloc[0]))
CX = pd.DataFrame(rows)
for (e, d0), g in CX.groupby(["eps", "D0"]):
    c = g[g.kind == "cross"]
    if len(c):
        add(f"x24B_phistar_e{e:g}_D{d0:g}", "3.4/S7", f"{c.phi.median():.2f} ({c.phi.quantile(.25):.2f}–{c.phi.quantile(.75):.2f})", c.phi.median(),
            "24B (interpolated from B2_margins.csv)", f"eps {e:g}, D0 {d0:g}: crossover phi* median (IQR), sets with a crossover")
        add(f"x24B_months_e{e:g}_D{d0:g}", "3.4/S7", f"{c.months.median():.1f} ({c.months.quantile(.25):.1f}–{c.months.quantile(.75):.1f})", c.months.median(),
            "24B", f"eps {e:g}, D0 {d0:g}: months for A to decay to phi* without inflammation, median (IQR), illustrative")
    add(f"x24B_always_e{e:g}_D{d0:g}", "3.4/S7", f"{int((g.kind == 'always').sum())}/{len(g)}", int((g.kind == 'always').sum()), "24B",
        f"eps {e:g}, D0 {d0:g}: sets protective at every phi")
c = CX[(CX.eps == 0.01) & (CX.D0 == 0)]
add("x24B_rho_phistar_foldratio", "3.4/S7", f"{spearmanr(c.phi, c.fold_ratio).correlation:.2f}", spearmanr(c.phi, c.fold_ratio).correlation, "24B",
    "eps 0.01, D0 0: Spearman correlation of phi* with u_down/u_up")
for post, lab in (("recurrent", "rec"), ("entrapped", "str")):
    h = c[c.post == post]
    add(f"x24B_phistar_{lab}", "3.4/S7", f"{h.phi.median():.2f} ({h.phi.min():.2f}–{h.phi.max():.2f})", h.phi.median(), "24B",
        f"eps 0.01, D0 0, {post} sets: phi* median (range)")

# ------------------------------------------------------------------------------------------- 24D generated history
DM = pd.read_csv(f("D2_margins.csv"))
main = DM[(DM.r == 1.0) & (DM["T"] == 60.0)]
for e in sorted(main.eps.unique()):
    for d0 in sorted(main.D0_target.unique()):
        for m in sorted(main.months.unique()):
            g = main[(main.eps == e) & (main.D0_target == d0) & (main.months == m)]
            ok = g[g.both_maintained]
            add(f"x24D_e{e:g}_D{d0:g}_m{m:g}", "3.4/S7", f"{ok.margin.median():.2f} [{int((ok.margin < 1).sum())}/{len(ok)}]", ok.margin.median(),
                "24D D2_margins.csv", f"eps {e:g}, D0 {d0:g}, entry {m:g} months after therapy: median margin [below 1 / compared, maintained in both hosts]")
        g = main[(main.eps == e) & (main.D0_target == d0) & (main.months == main.months.max())]
        add(f"x24D_fail_e{e:g}_D{d0:g}", "3.4/S7", f"{int((~g.maintained).sum())}/{len(g)}", int((~g.maintained).sum()), "24D",
            f"eps {e:g}, D0 {d0:g}: memory-host sites not resolved after the plaque-free week or relapsing within 12 months of recovery")
        add(f"x24D_fail_pct_e{e:g}_D{d0:g}", "3.4/S7", f"{100 * (~g.maintained).mean():.0f}%", 100 * (~g.maintained).mean(), "24D", "same, percent")
        h0 = main[(main.eps == e) & (main.D0_target == d0) & (main.months == 0)]
        add(f"x24D_unresolved_e{e:g}_D{d0:g}", "S7", f"{int((~h0.resolved).sum())}", int((~h0.resolved).sum()), "24D",
            f"eps {e:g}, D0 {d0:g}: not resolved by debridement and one plaque-free week")
        r1 = int(main[(main.eps == e) & (main.D0_target == d0) & (main.months == 1)].relapsed.sum())
        r12 = int(main[(main.eps == e) & (main.D0_target == d0) & (main.months == main.months.max())].relapsed.sum())
        add(f"x24D_relapse_firstmonth_e{e:g}_D{d0:g}", "S7", f"{r1}/{r12}", r1, "24D",
            f"eps {e:g}, D0 {d0:g}: relapses within the first month / within 12 months")
inst = DM[DM.host == "instant"] if "host" in DM else None
add("x24D_fail_instant", "3.4/S7", f"{int((~DM.maintained_instant).sum())}", int((~DM.maintained_instant).sum()), "24D",
    "instant host: sites not maintained, all conditions")
for (r_, Tr), lab in (((0.03, 60.0), "r003"), ((1.0, 40.0), "T40"), ((1.0, 120.0), "T120")):
    g = DM[(DM.r == r_) & (DM["T"] == Tr) & (DM.eps == 0.01) & (DM.D0_target == 0)]
    for m in sorted(g.months.unique()):
        h = g[(g.months == m) & g.both_maintained]
        add(f"x24D_{lab}_m{m:g}", "S7", f"{h.margin.median():.2f} [{int((h.margin < 1).sum())}/{len(h)}]", h.margin.median(), "24D",
            f"eps 0.01, D0 0, {lab}: entry {m:g} months, median margin [below 1 / compared]")
    h = g[g.months == g.months.max()]
    add(f"x24D_fail_{lab}", "S7", f"{int((~h.maintained).sum())}/{len(h)}", int((~h.maintained).sum()), "24D", f"eps 0.01, D0 0, {lab}: memory sites not maintained")
g = main[(main.eps == 0.01) & (main.D0_target == 0)]
for m in sorted(g.months.unique()):
    h = g[g.months == m]
    add(f"x24D_Arel_m{m:g}", "S7", f"{h.A_entry_rel.median():.2f} against {h.A_rel_exponential.median():.2f}", "", "24D",
        f"eps 0.01, D0 0, entry {m:g} months: A at entry / A in disease, coupled model against exponential decay")
for e in sorted(main.eps.unique()):
    g = main[(main.eps == e) & (main.D0_target == 0) & main.both_maintained]
    for m in sorted(g.months.unique()):
        h = g[g.months == m]
        add(f"x24D_early_e{e:g}_m{m:g}", "3.4/S7",
            " / ".join(f"{int((h[f'new_loss_{k}'] > h[f'new_loss_{k}_instant'] + 1e-6).sum())}" for k in (4, 10, 30, 100)) + f" of {len(h)}", "",
            "24D", f"eps {e:g}, D0 0, entry {m:g} months, fixed peak 0.95 x never-sensitized threshold: sets with more new loss in the memory host at recalls 4/10/30/100")
RT = pd.read_csv(f("D4_reference_trajectories.csv"))
end = RT[(RT.cycle == RT.cycle.max()) & np.isclose(RT.peak, 0.53)]
for _, r in end.iterrows():
    add(f"x24D_ref053_{r.host}_{r.start.replace(' ', '_')}", "3.4", f"{r.new_loss:.2f}", r.new_loss, "24D D4_reference_trajectories.csv",
        f"reference set, peak 0.53: new loss after {int(RT.cycle.max())} recalls, {r.host}, {r.start}")

# ------------------------------------------------------------------------------------------- 24C re-instrumentation across the sample
SC = pd.read_csv(f("C1_summary.csv"))
for r_ in (1.0, 0.03):
    for prot in ("none", "on_detection"):
        g = SC[(SC.r == r_) & (SC.protocol == prot) & (SC.group == "all")].set_index("recall")
        for k in (40, 100, 150):
            add(f"x24C_r{r_:g}_{prot}_{k}", "3.4/S7", f"{int(g.loc[k, 'memory_more'])}/{int(g.loc[k, 'n'])}", int(g.loc[k, 'memory_more']), "24C C1_summary.csv",
                f"r {r_:g}, {prot}: sets with more attachment loss in the memory host at recall {k}")
        add(f"x24C_r{r_:g}_{prot}_overtake", "3.4/S7", f"{g.first_overtake_median.iloc[0]:.0f}" if pd.notna(g.first_overtake_median.iloc[0]) else "none", "",
            "24C", f"r {r_:g}, {prot}: median first recall at which the memory host's loss exceeds the instant host's")
        add(f"x24C_r{r_:g}_{prot}_D100", "S7", f"{g.loc[100, 'D_memory_median']:.2f} against {g.loc[100, 'D_instant_median']:.2f}", "", "24C",
            f"r {r_:g}, {prot}: median D at recall 100, memory against instant")
g = SC[(SC.r == 0.03) & (SC.protocol == "on_detection") & (SC.group == "recurrent") & (SC.recall == 150)]
add("x24C_r0.03_det_recurrent_150", "S7", f"{int(g.memory_more.iloc[0])}/{int(g.n.iloc[0])}", "", "24C", "r 0.03, on detection, recurrent sets at recall 150")

# ------------------------------------------------------------------------------------------- write or check
Lg = pd.DataFrame(ROWS)
if not CHECK:
    Lg.to_csv(LEDGER, index=False); print(f"wrote {len(Lg)} entries to {LEDGER}")
else:
    old = pd.read_csv(LEDGER, dtype=str).set_index("key"); new = Lg.set_index("key")
    bad = [(k, old.loc[k, "value_printed"] if k in old.index else None, new.loc[k, "value_printed"])
           for k in new.index if k not in old.index or str(old.loc[k, "value_printed"]) != str(new.loc[k, "value_printed"])]
    for b in bad:
        print("MISMATCH", b)
    print(f"checked {len(new)} entries: {len(bad)} mismatches"); sys.exit(1 if bad else 0)
