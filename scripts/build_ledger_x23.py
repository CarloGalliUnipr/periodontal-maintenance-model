"""Numbers ledger, Experiment 23 entries: every Experiment 23 number the paper quotes,
re-derived from the archived export. Companion to build_ledger_main.py, which covers Experiments 06B-22.

Usage:
  python -I build_ledger_x23.py DATA_DIR LEDGER_X23.csv            write the entries
  python -I build_ledger_x23.py DATA_DIR LEDGER_X23.csv --check    re-derive every value and compare with the file
DATA_DIR holds the unzipped exports e20 and e23 (folder names matched by glob).
Years use the illustrative mapping of the paper: one recall interval (T = 60) = 100 days.
"""
import glob, os, sys
import numpy as np
import pandas as pd

DATA, LEDGER = sys.argv[1], sys.argv[2]
CHECK = "--check" in sys.argv
ROWS = []
YR = 100 / 365.25                      # years per recall interval
DAYS_PER_UNIT = 100 / 60               # days per model time unit


def f(exp, name):
    hits = glob.glob(os.path.join(DATA, exp, "**", name), recursive=True)
    if not hits:
        raise FileNotFoundError(f"{exp}/{name}")
    return hits[0]


def rd(exp, name):
    return pd.read_csv(f(exp, name))


def add(key, section, printed, raw, source, how):
    ROWS.append(dict(key=key, section=section, value_printed=str(printed), value_raw=raw if np.isscalar(raw) else str(raw),
                     source=source, derivation=how))


# ------------------------------------------------------------------------------------------- 23A recurrent sets treated
MS = rd("e23", "A1_milestones_all.csv")
def sel(r, host, prot, pos="mid"):
    return MS[np.isclose(MS.r, r) & (MS.host == host) & (MS.protocol == prot) & (MS.position == pos)]

m_none, m_det = sel(1.0, "eps=0.01", "none"), sel(1.0, "eps=0.01", "on_detection")
add("x23_n_recurrent", "§2.4/§3.3", f"{len(m_det)}", len(m_det), "23A A1_milestones_all.csv", "recurrent sets (eps 0.01) at the midpoint")
add("x23_r1_mem_det_losing", "§3.3", f"{int((m_det.D_end > 0.01).sum())}/{len(m_det)}", int((m_det.D_end > 0.01).sum()), "23A", "r 1, eps 0.01, on detection: D_end > 0.01")
add("x23_r1_mem_det_first_loss_median", "§3.3", f"{m_det.cycle_D_001.median():.0f}", m_det.cycle_D_001.median(), "23A", "r 1, eps 0.01, on detection: median first recall with D > 0.01")
add("x23_r1_mem_none_first_loss_median", "§3.3", f"{m_none.cycle_D_001.median():.0f}", m_none.cycle_D_001.median(), "23A", "r 1, eps 0.01, no debridement: same")
same = int((m_det.set_index("set_id").cycle_D_001 == m_none.set_index("set_id").cycle_D_001).sum())
add("x23_r1_onset_unchanged_sets", "§3.3", f"{same}/{len(m_det)}", same, "23A", "sets whose first-loss recall is identical with and without debridement on detection (r 1, eps 0.01)")
dmax = int((m_det.set_index("set_id").cycle_D_001 - m_none.set_index("set_id").cycle_D_001).max())
add("x23_r1_mem_det_onset_delay_max", "§3.3/§4.2", f"{dmax}", dmax, "23A", "largest delay of the first-loss recall with debridement on detection (r 1, eps 0.01)")
i_none = sel(1.0, "instant", "none")
dmi = int((sel(1.0, "instant", "on_detection").set_index("set_id").cycle_D_001 - i_none.set_index("set_id").cycle_D_001).max())
add("x23_r1_inst_det_onset_delay_max", "§3.3", f"{dmi}", dmi, "23A", "same for the instant host")
add("x23_r1_mem_D100", "§3.3", f"{m_det.D_100.median():.2f} against {m_none.D_100.median():.2f}", "", "23A", "median D after 100 recalls, on detection against none (r 1, eps 0.01)")
add("x23_r1_mem_none_entrapped_median", "§3.3", f"{m_none.cycle_entrapped.median():.0f}", m_none.cycle_entrapped.median(), "23A", "r 1, eps 0.01, no debridement: median entrapment recall")
add("x23_r1_mem_det_entrapped_median", "§3.3", f"{m_det.cycle_entrapped.median():.0f}", m_det.cycle_entrapped.median(), "23A", "r 1, eps 0.01, on detection: median entrapment recall")
add("x23_r1_mem_none_entrapped_years", "§3.3", f"{m_none.cycle_entrapped.median() * YR:.1f}", m_none.cycle_entrapped.median() * YR, "23A", "same, in years")
add("x23_r1_mem_det_entrapped_years", "§3.3", f"{m_det.cycle_entrapped.median() * YR:.0f}", m_det.cycle_entrapped.median() * YR, "23A", "same, in years")
add("x23_r1_mem_det_entrapped_all", "§3.3", f"{int((m_det.final_state == 'entrapped').sum())}/{len(m_det)}", "", "23A", "r 1, eps 0.01, on detection: entrapped at the end of follow-up")
i_det = sel(1.0, "instant", "on_detection")
add("x23_r1_inst_det", "§3.3", f"{int((i_det.D_end > 0.01).sum())}/{len(i_det)} lose, {int((i_det.final_state == 'entrapped').sum())}/{len(i_det)} entrapped",
    "", "23A", "r 1, instant, on detection ('behaved alike')")

m3 = sel(0.03, "eps=0.01", "on_detection"); i3 = sel(0.03, "instant", "on_detection")
add("x23_r003_mem_det_entrapped", "§3.3", f"{int((m3.final_state == 'entrapped').sum())}/{len(m3)}", "", "23A", "r 0.03, eps 0.01, on detection: entrapped ('kept every site out')")
add("x23_r003_mem_det_losing", "abstract/§3.3/§4.4", f"{int((m3.D_end > 0.01).sum())}/{len(m3)}", int((m3.D_end > 0.01).sum()), "23A", "r 0.03, eps 0.01, on detection: D_end > 0.01")
add("x23_r003_mem_det_held", "abstract", f"{int((m3.D_end <= 0.01).sum())}/{len(m3)}", int((m3.D_end <= 0.01).sum()), "23A", "r 0.03, eps 0.01, on detection: D_end <= 0.01 (attachment loss stopped)")
add("x23_r003_mem_det_first_loss", "§3.3", f"{m3.cycle_D_001.median():.0f} ({m3.cycle_D_001.min():.0f}–{m3.cycle_D_001.max():.0f})", m3.cycle_D_001.median(), "23A", "median (range) first-loss recall among those losing")
add("x23_r003_mem_det_first_loss_years", "§3.3", f"{m3.cycle_D_001.median() * YR:.0f}", m3.cycle_D_001.median() * YR, "23A", "same median, in years")
add("x23_r003_mem_det_bleeding", "§3.3", f"{int((m3.final_state == 'recurrent').sum())} recurrent, {int((m3.final_state == 'intermittent').sum())} intermittent, {int((m3.final_state == 'low').sum())} low; median share of inflamed recalls {m3.frac_inflamed_recalls.median():.2f}",
    "", "23A", "r 0.03, eps 0.01, on detection: final states ('bleeding at almost every recall')")
for pos, lab in (("q25", "quarter"), ("q75", "three_quarters")):
    g = sel(0.03, "eps=0.01", "on_detection", pos)
    add(f"x23_r003_mem_det_losing_{lab}", "§3.3", f"{int((g.D_end > 0.01).sum())} of {len(g)}", "", "23A", f"r 0.03, eps 0.01, on detection, position {pos}: D_end > 0.01")
add("x23_r003_inst_det_losing", "abstract/§3.3/§4.4", f"{int((i3.D_end > 0.01).sum())}/{len(i3)}", "", "23A", "r 0.03, instant, on detection: D_end > 0.01")
add("x23_r003_inst_det_held", "abstract", f"{int((i3.D_end <= 0.01).sum())}", "", "23A", "r 0.03, instant, on detection: D_end <= 0.01 ('none of 35')")
add("x23_r003_inst_det_first_loss_median", "§3.3", f"{i3.cycle_D_001.median():.0f}", i3.cycle_D_001.median(), "23A", "r 0.03, instant, on detection: median first-loss recall")
add("x23_r003_inst_det_bleeding", "§4.4", f"{i3.frac_inflamed_recalls.median():.2f}", "", "23A", "r 0.03, instant, on detection: median share of inflamed recalls")
piv = MS.pivot_table(index=["r", "host", "position", "set_id"], columns="protocol", values="D_end")
add("x23_debridement_never_worse", "§3.3/A.3", f"{int((piv.on_detection > piv.none + 1e-9).sum())} + {int((piv.every_recall > piv.on_detection + 1e-9).sum())}", "", "23A",
    "site-runs where debridement on detection increased D_end over none, and every recall over on detection")
mid = piv.xs("mid", level="position")
add("x23_every_vs_detection_maxdiff", "§3.3", f"{(mid.every_recall - mid.on_detection).abs().max():.1e}", "", "23A", "max |D_end every recall - on detection| at the midpoint, all hosts and r")

# ------------------------------------------------------------------------------------------- anchors (A.3)
add("x23_anchor_exp20", "A.3", f"{len(m_none)}, {int((m_none.D_end > 0.01).sum())}, {int((m_none.final_state == 'entrapped').sum())}, {m_none.cycle_D_001.median():.0f}, {m_none.cycle_entrapped.median():.0f}",
    "", "23A vs Exp 20A A2", "no debridement, r 1: n, losing, entrapped, median first loss, median entrapment (Exp 20: 35, 35, 35, 9, 17)")
A20 = rd("e20", "A2_recurrent_sets.csv"); a20 = A20[A20.host == "eps=0.01"].set_index("set_id")
eq = int((a20.cycle_D_001 == m_none.set_index("set_id").cycle_D_001).sum() + 0)
add("x23_anchor_exp20_sets_identical", "A.3", f"{eq}/{len(a20)}", eq, "23A vs Exp 20A A2", "sets with the same first-loss recall in Exp 20 and 23 (no debridement)")

# ------------------------------------------------------------------------------------------- 23B reference set (Section 3.2)
B = rd("e23", "B1_milestones.csv")
def bsel(r, host, prot, dl, pk):
    return B[np.isclose(B.r, r) & (B.host == host) & (B.protocol == prot) & np.isclose(B.delta, dl) & np.isclose(B.peak, pk)].iloc[0]
n5, d5 = bsel(1.0, "eps=0.01", "none", 0.001, 0.575), bsel(1.0, "eps=0.01", "on_detection", 0.001, 0.575)
add("x23B_0575_same_warning", "§3.2", f"{(n5.first_inflamed_recall, n5.first_damaging_recall, n5.cycle_D_001) == (d5.first_inflamed_recall, d5.first_damaging_recall, d5.cycle_D_001)}",
    "", "23B B1_milestones.csv", "r 1, eps 0.01, peak 0.575, delta 0.001: first inflamed, first damaging and first-loss recalls equal with and without debridement")
dly = d5.cycle_entrapped - n5.cycle_entrapped
add("x23B_0575_entrapment_delay", "§3.2", f"{dly:.0f}", dly, "23B", "on-detection minus no-debridement entrapment recall")
add("x23B_0575_entrapment_delay_years", "§3.2", f"{dly * YR:.0f}", dly * YR, "23B", "same, in years")
low = bsel(0.03, "eps=0.01", "on_detection", 0.001, 0.575)
add("x23B_0575_r003_state", "§3.2", f"{low.final_state}, D {low.D_end:.2f}", "", "23B", "r 0.03, peak 0.575, on detection: final state ('below tolerance')")
n62, d62 = bsel(0.03, "eps=0.01", "none", 0.001, 0.62), bsel(0.03, "eps=0.01", "on_detection", 0.001, 0.62)
dl62 = d62.cycle_D_001 - n62.cycle_D_001
add("x23B_062_r003_onset_delay", "§3.2", f"{dl62:.0f}", dl62, "23B", "r 0.03, peak 0.62: delay of the first-loss recall with debridement on detection")
add("x23B_062_r003_onset_delay_years", "§3.2", f"{dl62 * YR:.0f}", dl62 * YR, "23B", "same, in years")
add("x23B_062_r003_D150", "§3.2", f"{d62.D_end:.2f} against {n62.D_end:.2f}", "", "23B", "r 0.03, peak 0.62: D after 150 recalls, on detection against none")

# ------------------------------------------------------------------------------------------- 23A/23B per cycle: detectable loss, hosts compared under treatment
# Illustrative reading of D: D = 1 is the whole attachment, about 13 mm of root; D = 0.15 is then about 2 mm.
ROOT_MM, D_DET = 13.0, 0.15
add("x23_D001_mm", "§2.3", f"{0.01 * ROOT_MM:.1f}", 0.01 * ROOT_MM, "definition", "D = 0.01 in mm on the 13-mm reading")
add("x23_Ddet_mm", "§2.3", f"{D_DET * ROOT_MM:.0f}", D_DET * ROOT_MM, "definition", "D = 0.15 in mm on the 13-mm reading")

def per(r, host, prot):
    d = pd.read_csv(f("e23", f"A_r{r:g}{'.0' if r == 1 else ''}_{host}_{prot}_per_cycle.csv.gz"))
    return d[d.position == "mid"].pivot_table(index="cycle", columns="site", values="D")

def first_above(p, thr):
    return np.array([float(p.index[(p[c] > thr).values][0]) if (p[c] > thr).any() else np.nan for c in p.columns])

P = {(r, h, pr): per(r, h, pr) for r in (1.0, 0.03) for h in ("eps=0.01", "instant") for pr in ("none", "on_detection")}
for pr, lab in (("on_detection", "det"), ("none", "none")):
    fa = first_above(P[(1.0, "eps=0.01", pr)], D_DET)
    add(f"x23_r1_mem_{lab}_Ddet_median", "§3.3", f"{np.nanmedian(fa):.0f}", np.nanmedian(fa), "23A per_cycle", f"r 1, eps 0.01, {pr}: median first recall with D > 0.15")
    add(f"x23_r1_mem_{lab}_Ddet_years", "§3.3", f"{np.nanmedian(fa) * YR:.1f}", np.nanmedian(fa) * YR, "23A per_cycle", "same, in years")
add("x23_r1_inst_det_first_loss_median", "§3.3", f"{i_det.cycle_D_001.median():.0f}", i_det.cycle_D_001.median(), "23A", "r 1, instant, on detection: median first recall with D > 0.01")
add("x23_r1_inst_det_entrapped_median", "§3.3", f"{i_det.cycle_entrapped.median():.0f}", i_det.cycle_entrapped.median(), "23A", "r 1, instant, on detection: median entrapment recall")
dm, di = P[(1.0, "eps=0.01", "on_detection")], P[(1.0, "instant", "on_detection")]
diff = dm - di
cross = np.array([float(diff.index[(diff[c] > 1e-6).values][0]) if (diff[c] > 1e-6).any() else np.nan for c in diff.columns])
add("x23_r1_det_overtake_n", "§3.3", f"{int(np.isfinite(cross).sum())}/{len(cross)}", int(np.isfinite(cross).sum()), "23A per_cycle",
    "r 1, on detection: sets in which the memory host's D exceeds the instant host's at some recall (300 recalls)")
add("x23_r1_det_overtake_median", "§3.3", f"{np.nanmedian(cross):.0f}", np.nanmedian(cross), "23A per_cycle", "median first such recall")
add("x23_r1_det_overtake_years", "§3.3", f"about {np.nanmedian(cross) * YR:.0f}", np.nanmedian(cross) * YR, "23A per_cycle", "same, in years")
k = 100
add("x23_r1_det_memmore_D100", "§3.4", f"{int((dm.loc[k] > di.loc[k] + 1e-6).sum())} of {dm.shape[1]}", int((dm.loc[k] > di.loc[k] + 1e-6).sum()), "23A per_cycle",
    "r 1, on detection: sets with memory D > instant D at recall 100")
add("x23_r1_det_D100_mem_vs_inst", "§3.4", f"{dm.loc[k].median():.2f} against {di.loc[k].median():.2f}", "", "23A per_cycle", "r 1, on detection: median D at recall 100, memory against instant")
add("x23_r1_inst_D100", "§3.4", f"{P[(1.0, 'instant', 'none')].loc[k].median():.2f} to {di.loc[k].median():.2f}", "", "23A per_cycle", "r 1, instant: median D at recall 100, none to on detection")
add("x23_r1_mem_D100_none_to_det", "§3.4", f"{P[(1.0, 'eps=0.01', 'none')].loc[k].median():.2f} to {dm.loc[k].median():.2f}", "", "23A per_cycle", "r 1, eps 0.01: median D at recall 100, none to on detection")
nm = P[(1.0, "eps=0.01", "none")] - P[(1.0, "instant", "none")]
add("x23_r1_none_memmore_any", "§3.4", f"{int((nm > 1e-6).any().sum())}/{nm.shape[1]}", int((nm > 1e-6).any().sum()), "23A per_cycle", "r 1, no debridement: sets with memory D > instant D at any recall")
s3 = P[(0.03, "eps=0.01", "on_detection")] - P[(0.03, "instant", "on_detection")]
s3 = s3.loc[:150]
add("x23_r003_det_memmore_150", "§3.4", f"{int((s3 > 1e-6).any().sum())}/{s3.shape[1]}", int((s3 > 1e-6).any().sum()), "23A per_cycle", "r 0.03, on detection: sets with memory D > instant D at any recall up to 150")
early = min(int(np.nanmin(first_above(P[key], D_DET))) for key in P if np.isfinite(first_above(P[key], D_DET)).any())
add("x23_first_Ddet_any", "§4.1", f"{early}", early, "23A per_cycle", "earliest recall at which any recurrent site (any r, host, protocol) reaches D > 0.15")
add("x23_first_Ddet_any_years", "§4.1", f"{early * YR:.1f}", early * YR, "23A per_cycle", "same, in years")
viol = 0
for key in [k_ for k_ in set(zip(MS.r, MS.host, MS.protocol)) if k_[2] == "on_detection"]:
    w = MS[np.isclose(MS.r, key[0]) & (MS.host == key[1]) & (MS.protocol == key[2])].pivot_table(index="set_id", columns="position", values="D_end")[["below_fold", "q25", "mid", "q75"]]
    viol += int((w.diff(axis=1).iloc[:, 1:] < -1e-6).sum().sum())
add("x23_D_monotone_violations", "A.3", f"{viol}", viol, "23A", "on detection: cases in which D_end decreases from one peak position to the next")
add("x23_Dirr_mm", "§4.6", f"{0.079 * ROOT_MM:.0f}", 0.079 * ROOT_MM, "definition", "D_irr = 0.079 (math ledger) in mm on the 13-mm reading")
add("x23_Dspont_mm", "§4.6", f"{0.585 * ROOT_MM:.1f}", 0.585 * ROOT_MM, "definition", "D_spont = 0.585 (math ledger) in mm on the 13-mm reading")
b75n, b75d = bsel(1.0, "eps=0.01", "none", 0.001, 0.575), bsel(1.0, "eps=0.01", "on_detection", 0.001, 0.575)
add("x23B_0575_r1_D100", "§3.2", f"{b75d.D_100:.2f} against {b75n.D_100:.2f}", "", "23B", "reference set, r 1, peak 0.575: D after 100 recalls, on detection against none")

# ------------------------------------------------------------------------------------------- 23C recurrent state against r
C1 = rd("e23", "C1_state_by_r.csv")
cnt = C1[C1.post_fold == "recurrent"].groupby("r").size().reindex(sorted(C1.r.unique()), fill_value=0)
for r_ in sorted(C1.r.unique(), reverse=True):
    add(f"x23C_recurrent_r{r_:g}", "§3.3", f"{int(cnt.loc[r_])}", int(cnt.loc[r_]), "23C C1_state_by_r.csv", f"sets recurrent past the fold at r = {r_:g}")
a = C1[np.isclose(C1.r, 1.0)]
add("x23C_fold_reproduction", "A.3", f"{np.max(np.abs(a.fold - a.fold_eps001)):.0e}", "", "23C", "max |fold at r 1 - 18S fold|")
rs = sorted(C1.r.unique())
add("x23C_days_range", "Fig A5", f"{DAYS_PER_UNIT / max(rs):.1f}–{DAYS_PER_UNIT / min(rs):.0f}", "", "definition", "1/r in days over the r values scanned")

# ------------------------------------------------------------------------------------------- 23D experimental gingivitis
L = rd("e23", "D1_experimental_gingivitis.csv")
naive = L[(L.A0 == 0) & (L.residual_over_u_up == 0) & L.host.str.startswith("eps") & (L.H_day21 > 0.5)]
add("x23D_naive_slow_days", "§2.4", f"{naive.days_to_H_below_05.min():.1f}–{naive.days_to_H_below_05.max():.1f}", "", "23D D1_experimental_gingivitis.csv",
    "slowly adapting hosts (eps 0.01, 0.003), A0 = 0, perfect hygiene, bleeding at day 21: days to H < 0.5, all r")
h6 = L[(L.host == "eps=0.01") & np.isclose(L.r, 1.0) & np.isclose(L.A0, 0.6) & (L.residual_over_u_up == 0) & (L.H_day21 > 0.5)]
add("x23D_history_days_max", "§2.4", f"about {h6.days_to_H_below_05.max():.0f}", h6.days_to_H_below_05.max(), "23D", "eps 0.01, r 1, A0 0.6, perfect hygiene: largest days to H < 0.5")
inst = L[(L.host == "instant") & (L.residual_over_u_up == 0) & (L.H_day21 > 0.5) & np.isclose(L.r, 1.0)]
add("x23D_instant_days_r1", "§2.2/Fig A5", f"{inst.days_to_H_below_05.min():.1f}–{inst.days_to_H_below_05.max():.1f}", "", "23D", "instant host, r 1, perfect hygiene: days to H < 0.5")
add("x23D_21_days_units", "A.3", f"{21 / DAYS_PER_UNIT:.1f}", 21 / DAYS_PER_UNIT, "definition", "21 days in model time units")

# ------------------------------------------------------------------------------------------- write or check
Lg = pd.DataFrame(ROWS)
if not CHECK:
    Lg.to_csv(LEDGER, index=False)
    print(f"wrote {len(Lg)} entries to {LEDGER}")
else:
    old = pd.read_csv(LEDGER, dtype=str).set_index("key"); new = Lg.set_index("key")
    bad = [(k, old.loc[k, "value_printed"] if k in old.index else None, new.loc[k, "value_printed"])
           for k in new.index if k not in old.index or str(old.loc[k, "value_printed"]) != str(new.loc[k, "value_printed"])]
    for b in bad:
        print("MISMATCH", b)
    print(f"checked {len(new)} entries: {len(bad)} mismatches")
    sys.exit(1 if bad else 0)
