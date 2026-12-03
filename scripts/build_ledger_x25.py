"""Numbers ledger, Experiment 25 entries, the fixed-cohort margins of Experiment 24D, and the detectability
counts of Section 3.3 (Experiment 23A per-cycle data).

Usage:
  python -I build_ledger_x25.py DATA_DIR LEDGER_X25.csv            write the entries
  python -I build_ledger_x25.py DATA_DIR LEDGER_X25.csv --check    re-derive every value and compare with the file
DATA_DIR holds the unzipped exports e23, e24 and e25 (folder names matched by glob).
"""
import sys, glob, os
import numpy as np, pandas as pd

D, OUTF = sys.argv[1], sys.argv[2]
CHECK = "--check" in sys.argv
g = lambda *p: glob.glob(os.path.join(D, p[0], "**", *p[1:]), recursive=True)[0]
L = []
add = lambda k, v, src: L.append(dict(key=k, value=v, source=src))
f2 = lambda x: f"{x:.2f}"; f3 = lambda x: f"{x:.3f}"

# 25A
SA = pd.read_csv(g("e25", "25A_history_damage_laws", "A5_summary.csv"))
src = "25A A5_summary.csv"
for r in SA.itertuples():
    s_ = r.start.replace(" months", "m")
    add(f"x25A_{r.law}_{s_}_median", f3(r.margin_median), src)
    add(f"x25A_{r.law}_{s_}_below", f"{r.below_1}/{r.n_compared}", src)
    add(f"x25A_{r.law}_{s_}_cohort", f"{r.cohort_median:.3f} [{r.cohort_below_1}/{r.n_cohort}]", src)
    add(f"x25A_{r.law}_{s_}_early", " / ".join(str(getattr(r, f"memory_more_loss_{k}")) for k in (4, 10, 30, 100)) + f" of {r.n_compared}", src)
MG = pd.read_csv(g("e25", "25A_history_damage_laws", "A4_margins.csv"))
for law in ("threshold", "linear", "square"):
    for st in ("0 months", "12 months"):
        x = MG[(MG.law == law) & (MG.start == st) & MG.compared].margin
        add(f"x25A_{law}_{st.replace(' months', 'm')}_range", f"{x.min():.3f}-{x.max():.3f}", "25A A4_margins.csv")
EA = pd.read_csv(g("e25", "25A_history_damage_laws", "A3_early_threshold.csv"))
for st in ("never", "0 months", "3 months", "6 months", "12 months"):
    for h in ("eps=0.01", "instant"):
        x = EA[(EA.start == st) & (EA.host == h)]
        add(f"x25A_newloss30_{st.replace(' months', 'm')}_{h}", f3(x.new_loss_30.median()), "25A A3_early_threshold.csv (median new loss by recall 30)")
# fixed-cohort effect of residual attachment loss (Experiment 24D, eps 0.01)
DM = pd.read_csv(g("e24", "24D_generated_history", "D2_margins.csv"))
m = DM[(DM.r == 1) & (DM["T"] == 60) & (DM.eps == 0.01)]
for d0 in (0.0, 0.05, 0.1):
    q = m[m.D0_target == d0]; ok = q.groupby("set_id").both_maintained.all(); keep = ok[ok].index
    h = q[q.set_id.isin(keep)]
    add(f"x24D_cohort_D{d0:g}", f"n={len(keep)}: " + ", ".join(f"{mo:g}m {x.margin.median():.2f} [{int((x.margin < 1).sum())}]"
                                                      for mo, x in h.groupby("months")), "24D D2_margins.csv, fixed cohort")
# 25B
TB = pd.read_csv(g("e25", "25B_recall_interval_elapsed_time", "B2_thresholds.csv"))
for fu, x in TB[TB.set_id == 0].groupby("follow_up"):
    p = x.pivot_table(index="T", columns="host", values="over_u_up")
    add(f"x25B_ref_{fu.replace(' ', '')}", "; ".join(f"T{t:g} {p.loc[t, 'eps=0.01']:.3f}/{p.loc[t, 'instant']:.3f}" for t in p.index), "25B B2_thresholds.csv")
W = pd.read_csv(g("e25", "25B_recall_interval_elapsed_time", "B3_margins.csv"))
for fu, x in W.groupby("follow_up"):
    add(f"x25B_margin_{fu.replace(' ', '')}", f"{x.margin.min():.3f}-{x.margin.max():.3f}; below1 {int((x.margin < 1).sum())}/{len(x)}", "25B B3_margins.csv")
for fu, x in TB.groupby("follow_up"):
    for h in ("eps=0.01", "instant"):
        p = x[x.host == h].pivot_table(index="set_id", columns="T", values="over_u_up")
        mono = (p.diff(axis=1).iloc[:, 1:] <= 1e-6).all(axis=1)
        add(f"x25B_mono_{fu.replace(' ', '')}_{h}", f"{int(mono.sum())}/{len(mono)}", "25B B2_thresholds.csv")
ref = TB[(TB.set_id == 0)].pivot_table(index=["T", "host"], columns="follow_up", values="over_u_up")
add("x25B_ref_maxshift", f"{(ref.sub(ref['21B'], axis=0)).abs().max().max():.3f}", "25B: largest change of the reference-set threshold / u_up from 21B")
# 25C
SC = pd.read_csv(g("e25", "25C_partial_debridement", "C3_summary.csv"))
for r in SC.itertuples():
    add(f"x25C_r{r.r:g}_f{r.frac:g}_{r.host}", f"lose {r.losing}/{r.n}; entrapped {r.entrapped}; D100 {r.D_median_100:.2f}; D300 {r.D_median_300:.2f}", "25C C3_summary.csv")
PV = pd.read_csv(g("e25", "25C_partial_debridement", "C4_memory_vs_instant_100.csv"))
for (r_, f_), x in PV.groupby(["r", "frac"]):
    add(f"x25C_r{r_:g}_f{f_:g}_memmore100", f"{int(x.memory_more.sum())}/{len(x)}", "25C C4_memory_vs_instant_100.csv")
# detectability (Experiment 23A, on detection, midpoint, 35 recurrent sets)
for host in ("eps=0.01", "instant"):
    for r_ in (1, 0.03):
        f_ = g("e23", "23A_recurrent_sites_treated", f"A_r{r_:g}{'.0' if r_ == 1 else ''}_{host}_on_detection_per_cycle.csv.gz")
        x = pd.read_csv(f_); x = x[x.position == "mid"]
        for c in (20, 30, 40, 60, 100):
            y = x[x.cycle == c]
            add(f"x23A_detect_r{r_:g}_{host}_c{c}", f"D>0.01 {int((y.D > 0.01).sum())}/{len(y)}; D>0.15 {int((y.D > 0.15).sum())}/{len(y)}", os.path.basename(f_))
out = pd.DataFrame(L)
if CHECK and os.path.exists(OUTF):
    old = pd.read_csv(OUTF, dtype=str).set_index("key").value; new = out.set_index("key").value.astype(str)
    bad = [(k, old[k], new[k]) for k in new.index if k in old.index and old[k] != new[k]]
    print(f"{len(bad)} mismatches"); [print(b) for b in bad]
    sys.exit(1 if bad else 0)
else:
    out.to_csv(OUTF, index=False); print(f"wrote {len(out)} entries")
