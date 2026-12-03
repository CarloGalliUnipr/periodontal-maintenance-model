"""Numbers ledger: every number the paper quotes, re-derived from the archived exports.
Covers Experiments 06B-22; build_ledger_x23.py, _x24.py and _x25.py cover Experiments 23-25.
The "section" column gives the section of the draft in which each value was first used (the theoretical draft numbered
Results sections differently from the submitted manuscript); the key identifies the value.

Usage:
  python -I build_ledger_main.py DATA_DIR LEDGER.csv            write the ledger
  python -I build_ledger_main.py DATA_DIR LEDGER.csv --check    re-derive every value and compare with the ledger file
DATA_DIR holds the unzipped exports (prepare_figure_data.py): e06b e07 e09 e10 e12 e13 e14 e16 e18 e18s e20 e21 e22.
A few values come from the model equations themselves (periomemory 1.0.0); their source is given as "model".
"""
import glob, os, sys
import numpy as np
import pandas as pd

DATA = sys.argv[1]
LEDGER = sys.argv[2]
CHECK = "--check" in sys.argv
ROWS = []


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


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def rng(a, b, d=2):
    return f"{a:.{d}f}–{b:.{d}f}"


# =========================================================================================== §2 model and equilibria
import periomemory as pm
REF = dict(pm.REFERENCE)
fo1 = pm.folds(REF); fo0 = pm.folds(REF, a=0.0)
add("fold_up_ref", "§2", f"{fo1[1]:.3f}", fo1[1], "model", "pm.folds(REFERENCE): u_up")
add("fold_down_ref", "§2", f"{fo1[3]:.3f}", fo1[3], "model", "pm.folds(REFERENCE): u_down")
add("fold_ratio_ref", "§2", f"{fo1[3] / fo1[1]:.2f}", fo1[3] / fo1[1], "model", "u_down / u_up")
w0 = (fo0[1] - max(fo0[3], 0)) if fo0 is not None else 0.0
add("bistable_width_alpha0", "§2", f"{w0:.4f}", w0, "model", "pm.folds(REFERENCE, a=0): u_up - max(u_down, 0)")
W6 = rd("e06b", "experiment06B_summary.csv").set_index("metric").value
add("bistable_width_alpha1", "§2", f"{W6['equilibrium_bistable_width']:.3f}", W6["equilibrium_bistable_width"], "Exp 06B experiment06B_summary.csv", "equilibrium_bistable_width")
add("ramp_bistable_width_slowest", "§2", f"{W6['bistable_width_slowest']:.3f}", W6["bistable_width_slowest"], "Exp 06B experiment06B_summary.csv", "bistable_width_slowest")
add("ramp_monostable_width_slowest", "§2", f"{W6['monostable_width_slowest']:.3f}", W6["monostable_width_slowest"], "Exp 06B experiment06B_summary.csv", "monostable_width_slowest")
r122 = rd("e18s", "C1_sample_thresholds_completed.csv").set_index("set_id").loc[122]
add("fold_ratio_set122", "§2/§3.4", f"{r122.fold_ratio:.2f}", r122.fold_ratio, "18S2 C1_sample_thresholds_completed.csv", "set_id 122")

# =========================================================================================== §3.1 tipping (18A, 18S1, Exp 07, 14C)
A1 = rd("e18", "A1_thresholds.csv")
mem = A1[A1.host.str.startswith("eps")].copy(); mem["eT"] = mem.eps * mem["T"]
inst = A1[A1.host == "instant"].set_index("T")
rm = A1[A1.host.str.startswith("reduced")].set_index("T")
add("static_fold", "§3.1", f"{A1.static_fold.iloc[0]:.4f}", A1.static_fold.iloc[0], "18A A1_thresholds.csv", "static_fold")
add("instant_over_static_T10", "§3.1", f"{inst.loc[10, 'over_static']:.2f}", inst.loc[10, "over_static"], "18A A1", "instant, T=10, over_static")
m10 = mem[mem["T"] == 10].over_static
add("memory_over_static_T10", "§3.1", rng(m10.min(), m10.max()), (m10.min(), m10.max()), "18A A1", "memory hosts, T=10, over_static min-max")
add("instant_over_static_T160", "§3.1", f"{inst.loc[160, 'over_static']:.3f}", inst.loc[160, "over_static"], "18A A1", "instant, T=160")
for e in (0.03, 0.01, 0.003):
    v = float(mem[(mem["T"] == 60) & np.isclose(mem.eps, e)].threshold.iloc[0])
    add(f"fold_T60_eps{e:g}", "§3.1", f"{v:.6f}", v, "18A A1", f"eps={e}, T=60, threshold (= p_fold)")
add("instant_T60", "§3.1", f"{inst.loc[60, 'threshold']:.5f}", inst.loc[60, "threshold"], "18A A1", "instant, T=60")
add("reduced_map_T60", "§3.1", f"{rm.loc[60, 'threshold']:.5f}", rm.loc[60, "threshold"], "18A A1", "reduced map, T=60")
E07 = rd("e07", "latency_scaling_fits.csv")
pc = dict(zip(E07.host.astype(str), E07.pc))
dev = max(abs(float(mem[(mem["T"] == 60) & np.isclose(mem.eps, float(e))].threshold.iloc[0]) - pc[e]) for e in ("0.03", "0.01", "0.003"))
add("fold_vs_exp07_maxdiff", "§3.1", f"{dev:.1e}", dev, "18A A1; Exp 07 latency_scaling_fits.csv", "max |fold - pc| over eps 0.03, 0.01, 0.003")
mg = mem[mem.grid14C.notna()]
ok = (mg.threshold <= mg.grid14C + 1e-4) & ((mg.grid14C - mg.threshold) < 0.021)
add("grid14C_agreement", "§3.1", f"{int(ok.sum())}/{len(mg)}", int(ok.sum()), "18A A1", "rows with a 14C grid value: threshold <= grid14C + 1e-4 and grid14C - threshold < 0.021")
dm = (mem[mem.eT <= 16].multiplier_at_fold - 1).abs().max()
add("multiplier_dev_eT16", "§3.1", f"{dm:.4f}", dm, "18A A1", "max |multiplier_at_fold - 1| for eps T <= 16")
ab03 = mem[np.isclose(mem.eps, 0.3)].set_index("T").normal_form_ab
add("ab_eps03_T10", "§3.1", f"{ab03.loc[10]:.0f}", ab03.loc[10], "18A A1", "normal_form_ab, eps=0.3, T=10")
add("ab_eps03_T160", "§3.1", f"{ab03.loc[160]:.1e}", ab03.loc[160], "18A A1", "normal_form_ab, eps=0.3, T=160")
oi = mem.over_instant
add("memory_gain_range", "§3.1", f"{(oi.min() - 1) * 100:.1f}–{(oi.max() - 1) * 100:.1f}%", (oi.min(), oi.max()), "18A A1", "memory hosts over_instant min-max, as % gain")
j = oi.idxmax()
add("memory_gain_max_at", "§3.1", f"T = {mem.loc[j, 'T']:g}, ε = {mem.loc[j, 'eps']:g}", str((mem.loc[j, "T"], mem.loc[j, "eps"])), "18A A1", "argmax over_instant")
d1 = (mem[np.isclose(mem.eps, 0.001)].set_index("T").threshold - rm.threshold).abs().max()
add("reduced_map_vs_eps0001", "§3.1", f"{d1:.0e}", d1, "18A A1", "max over T |threshold(eps=0.001) - reduced map|")
for Tn, e in ((60, 0.03), (160, 0.03)):
    v = float(rm.loc[Tn, "threshold"] / mem[(mem["T"] == Tn) & np.isclose(mem.eps, e)].threshold.iloc[0] - 1)
    add(f"reduced_map_error_T{Tn}_eps{e:g}", "§3.1", pct(v), v, "18A A1", f"reduced map / eps={e} threshold - 1 at T={Tn} (eps T = {e * Tn:g})")
S1 = rd("e18s", "S1_reduced_map.csv")
add("rm_fold_error_range", "§3.1", f"{S1.rm_fold_error_eps0001.min() * 100:.3f}% to +{S1.rm_fold_error_eps0001.max() * 100:.3f}%",
    (S1.rm_fold_error_eps0001.min(), S1.rm_fold_error_eps0001.max()), "18S1 S1_reduced_map.csv", "rm_fold_error_eps0001 min-max (240 sets)")
add("rm_fold_error_absmax", "§3.1", pct(S1.rm_fold_error_eps0001.abs().max(), 2), S1.rm_fold_error_eps0001.abs().max(), "18S1", "max |rm_fold_error_eps0001|")
add("rm_entrapment_error_max", "§3.1", pct(S1.rm_error_eps0001.abs().max()), S1.rm_error_eps0001.abs().max(), "18S1", "max |rm_error_eps0001|")
add("n_sample_sets", "§3.1", f"{len(S1)}", len(S1), "18S1", "rows")

# =========================================================================================== §3.2 memory rate (18S4)
S4o = rd("e18s", "S4_optimum.csv").set_index("T")
S4x = rd("e18s", "S4_eps_scan.csv")
for Tn in S4o.index:
    o = S4o.loc[Tn]
    g = S4x[(S4x["T"] == Tn) & np.isfinite(S4x.eps) & (S4x.eps > 0) & (S4x.eps <= 0.01)]
    flat = (g.over_instant.max() - g.over_instant.min()) < 1e-3 and o.eps_best <= 0.01
    printed = (f"none: flat for ε ≤ 0.01 (spread {g.over_instant.max() - g.over_instant.min():.0e})" if flat else
               f"{o.eps_best:g}" + (f" ({o.eps_bracket_low:g}–{o.eps_bracket_high:g})" if o.interior else ""))
    add(f"best_eps_T{Tn:g}", "§3.2", printed, o.eps_best, "18S4 S4_optimum.csv; S4_eps_scan.csv",
        f"T={Tn}: eps_best (bracket); reported as flat when over_instant varies < 1e-3 over eps <= 0.01")
    add(f"best_gain_T{Tn:g}", "§3.2", f"+{(o.over_instant_best - 1) * 100:.1f}%", o.over_instant_best, "18S4", f"T={Tn}: over_instant_best")
S4 = rd("e18s", "S4_eps_scan.csv")
for Tn in (10, 30, 40, 60):
    v = float(S4[(S4["T"] == Tn) & np.isclose(S4.eps, 0.001)].over_instant.iloc[0])
    add(f"slow_gain_T{Tn}", "§3.2", f"+{(v - 1) * 100:.1f}%", v, "18S4 S4_eps_scan.csv", f"T={Tn}, eps=0.001, over_instant")
eT = S4o[S4o.interior & (S4o.index <= 40)].epsT_best
add("best_epsT_range_interior", "§3.2", rng(eT.min(), eT.max(), 0), (eT.min(), eT.max()), "18S4", "epsT_best, T = 10-40")
mt = 1 / eT
add("best_memory_time_over_T", "§3.2", rng(mt.min(), mt.max()), (mt.min(), mt.max()), "18S4", "1 / (eps_best T), T = 10-40")

# =========================================================================================== §3.3 latency (Exp 07, 18B)
R = rd("e07", "fig07_01_example_ratchets_data.csv")
g575 = R[R.host.str.startswith("slow") & np.isclose(R.peak, 0.575)]
add("ex575_first_inflamed", "§3.3", f"{int(g575[g575.H_peak > 0.5].cycle.min())}", int(g575[g575.H_peak > 0.5].cycle.min()), "Exp 07 fig07_01", "first cycle with H_peak > 0.5, eps=0.01, peak 0.575")
add("ex575_first_damaging", "§3.3", f"{int(g575[g575.H_peak > 0.8].cycle.min())}", int(g575[g575.H_peak > 0.8].cycle.min()), "Exp 07 fig07_01", "first cycle with H_peak > 0.8")
add("ex575_entrapped", "§3.3", f"{int(g575[g575.H_min > 0.5].cycle.min())}", int(g575[g575.H_min > 0.5].cycle.min()), "Exp 07 fig07_01", "first cycle with H_min > 0.5")
gi = R[R.host == "instant"]
add("ex_instant_entrapped_first_cycle", "§3.3", "all three peaks in cycle " + ",".join(str(int(gi[np.isclose(gi.peak, p)].pipe(lambda x: x[x.H_min > 0.5].cycle.min()))) for p in (0.56, 0.575, 0.62)),
    "", "Exp 07 fig07_01", "instant host: first cycle with H_min > 0.5 at peaks 0.56, 0.575, 0.62")
B1 = rd("e18", "B1_latency.csv"); B2 = rd("e18", "B2_exponent.csv")
loc = B2[B2.kind == "local"]
small = loc[np.isclose(loc.distance, loc.distance.min())]
add("local_exponent_1e-5", "§3.3", rng(small.exponent.min(), small.exponent.max(), 3), (small.exponent.min(), small.exponent.max()), "18B B2_exponent.csv", "local exponents at the smallest distance, all eps")
fit = B2[B2.kind == "fit 0.0001-0.01"]
add("fit_exponent_1e-4_1e-2", "§3.3", rng(fit.exponent.min(), fit.exponent.max()), (fit.exponent.min(), fit.exponent.max()), "18B B2", "fit 1e-4 to 1e-2, all eps")
c0 = B2[B2.kind.str.startswith("N = c0")].c0
add("offset_c0_range", "§3.3", rng(c0.min(), c0.max(), 0), (c0.min(), c0.max()), "18B B2", "N = c0 + c1/sqrt(x): c0 min-max")
g5 = B1[np.isclose(B1.distance, B1.distance.min())]
add("ghost_ratio_1e-5", "§3.3", rng(g5.ratio_to_ghost.min(), g5.ratio_to_ghost.max()), (g5.ratio_to_ghost.min(), g5.ratio_to_ghost.max()), "18B B1_latency.csv", "ratio_to_ghost at x = 1e-5, all eps")
for e in (0.01, 0.003, 0.001):
    ab = float(B1[np.isclose(B1.eps, e)].normal_form_ab.iloc[0])
    add(f"ab_over_eps2_eps{e:g}", "§3.3", f"{ab / e ** 2:,.0f}", ab / e ** 2, "18B B1", f"normal_form_ab / eps^2, eps={e}")
st = (g5.conversion_cycle * g5.eps * 60)
add("slow_time_latency_1e-5", "§3.3", ", ".join(f"{v:.0f}" for v in st.values), str(list(st.round(1))), "18B B1", "eps T N at x = 1e-5, eps = " + ", ".join(f"{e:g}" for e in g5.eps))
cst = float((g5[np.isclose(g5.eps, 0.001)].conversion_cycle * 0.06 * np.sqrt(g5[np.isclose(g5.eps, 0.001)].distance)).iloc[0])
add("slow_time_constant", "§3.3", f"{cst:.1f}", cst, "18B B1", "eps T N sqrt(x) at x = 1e-5, eps = 0.001")
conv = B1[B1.conversion_cycle.notna()]
add("inflamed_first_count", "§3.3", f"{int((conv.first_inflamed_recall <= conv.conversion_cycle).sum())}/{len(conv)}", int((conv.first_inflamed_recall <= conv.conversion_cycle).sum()), "18B B1", "first_inflamed_recall <= conversion_cycle")
sh = (B1.first_inflamed_recall / B1.conversion_cycle)[np.isclose(B1.eps, 0.001)]
add("inflamed_share_eps0001", "§3.3", rng(sh.min(), sh.max()), (sh.min(), sh.max()), "18B B1", "first_inflamed_recall / conversion_cycle, eps = 0.001")
for e in (0.001, 0.003, 0.01):
    g = B1[np.isclose(B1.eps, e) & np.isclose(B1.distance, B1.distance.min())].iloc[0]
    lead = g.conversion_cycle - g.first_damaging_recall
    add(f"damaging_lead_eps{e:g}", "§3.3", f"{lead:.0f} intervals ({lead * e * 60:.1f} memory times)", lead, "18B B1", f"conversion - first damaging recall at x = 1e-5, eps={e}")

# =========================================================================================== §3.4 memory protects (18S2, 18S3, 20)
C = rd("e18s", "C1_sample_thresholds_completed.csv")
vc = C.post_fold_eps0001.value_counts()
for s_ in ("entrapped", "recurrent", "undetermined"):
    add(f"n_{s_}_eps0001", "§3.4", f"{int(vc.get(s_, 0))}", int(vc.get(s_, 0)), "18S2 C1 completed", f"post_fold_eps0001 == {s_}")
Rr = C[C.post_fold_eps0001 == "recurrent"]
add("recurrent_fold_ratio_range", "§3.4", rng(Rr.fold_ratio.min(), Rr.fold_ratio.max(), 3), (Rr.fold_ratio.min(), Rr.fold_ratio.max()), "18S2", "fold_ratio of recurrent sets (eps 0.001)")
eo = Rr.entrapment_over_fold_eps0001
add("recurrent_entrapment_over_fold", "§3.4", rng(eo.min(), eo.max()), (eo.min(), eo.max()), "18S2", "entrapment / fold, recurrent sets")
add("recurrent_margin_lt1", "§3.4", f"{int((Rr.margin_eps0001 < 1).sum())}/{len(Rr)}", int((Rr.margin_eps0001 < 1).sum()), "18S2", "margin_eps0001 < 1 among recurrent")
Ee = C[C.post_fold_eps0001 == "entrapped"]
add("entrapped_margin_lt1", "§3.4", f"{int((Ee.margin_eps0001 < 1).sum())}/{len(Ee)}", int((Ee.margin_eps0001 < 1).sum()), "18S2", "margin_eps0001 < 1 among entrapped")
add("entrapped_margin_range", "§3.4", rng(Ee.margin_eps0001.min(), Ee.margin_eps0001.max()), (Ee.margin_eps0001.min(), Ee.margin_eps0001.max()), "18S2", "margin_eps0001, entrapped")
from scipy.stats import spearmanr
rho = spearmanr(Rr.instant_over_static, Rr.margin_eps0001).correlation
add("rho_margin_instant_tolerance", "§3.4", f"{rho:.2f}", rho, "18S2", "Spearman(instant_over_static, margin_eps0001), recurrent")
D = rd("e18s", "D1_margin_grid_completed.csv")
add("grid_ratio_split", "§3.4", f"{D[D.margin >= 1].fold_ratio.max():.3f} / {D[D.margin < 1].fold_ratio.min():.3f}", (D[D.margin >= 1].fold_ratio.max(), D[D.margin < 1].fold_ratio.min()), "18S2 D1 completed", "max fold ratio with margin >= 1 / min with margin < 1")
S3 = rd("e18s", "S3_cases.csv").set_index(["case", "host"])
add("orbit_ref_memory_A", "§3.4", rng(S3.loc[("reference_instant_entrapped", "eps=0.01"), "Amin_last"], S3.loc[("reference_instant_entrapped", "eps=0.01"), "A_at_removal"]), "", "18S3 S3_cases.csv", "reference case, memory host: Amin_last - A_at_removal")
add("orbit_122_memory_A", "§3.4", f"{S3.loc[('set122_memory_entrapped', 'eps=0.01'), 'Amin_last']:.2f}", S3.loc[("set122_memory_entrapped", "eps=0.01"), "Amin_last"], "18S3", "set 122 memory-entrapped case: Amin_last")
add("orbit_122_instant_Hmin", "§3.4", f"{S3.loc[('set122_memory_entrapped', 'instant'), 'Hmin_last']:.2f}", S3.loc[("set122_memory_entrapped", "instant"), "Hmin_last"], "18S3", "instant Hmin_last")
add("orbit_122_memory_Hmin", "§3.4", f"{S3.loc[('set122_memory_entrapped', 'eps=0.01'), 'Hmin_last']:.2f}", S3.loc[("set122_memory_entrapped", "eps=0.01"), "Hmin_last"], "18S3", "memory Hmin_last")
for cid, key in (("reference_instant_entrapped", "orbit_peak_ref"), ("set122_recurrent", "orbit_peak_122_recurrent"),
                 ("set122_memory_entrapped", "orbit_peak_122_entrapped")):
    add(key, "§3.4/Fig 4", f"{S3.loc[(cid, 'eps=0.01'), 'peak']:.3f}", S3.loc[(cid, "eps=0.01"), "peak"], "18S3 S3_cases.csv", f"{cid}: plaque peak")
A2 = rd("e20", "A2_recurrent_sets.csv"); m2 = A2[A2.host == "eps=0.01"]; i2 = A2[A2.host == "instant"]
add("rec_sets_lose_attachment", "§3.4", f"{int((m2.D_end > 0.01).sum())}/{len(m2)}", int((m2.D_end > 0.01).sum()), "20A A2_recurrent_sets.csv", "memory host D_end > 0.01")
add("rec_sets_end_entrapped", "§3.4", f"{int((m2.final_state == 'entrapped').sum())}/{len(m2)}", int((m2.final_state == "entrapped").sum()), "20A A2", "memory host final_state entrapped")
add("rec_first_loss_median_range", "§3.4", f"{m2.cycle_D_001.median():.0f} ({m2.cycle_D_001.min():.0f}–{m2.cycle_D_001.max():.0f})", m2.cycle_D_001.median(), "20A A2", "memory host cycle_D_001 median (range)")
add("rec_entrapped_median_range", "§3.4", f"{m2.cycle_entrapped.median():.0f} ({m2.cycle_entrapped.min():.0f}–{m2.cycle_entrapped.max():.0f})", m2.cycle_entrapped.median(), "20A A2", "memory host cycle_entrapped median (range)")
add("rec_instant_first_loss_range", "§3.4", rng(i2.cycle_D_001.min(), i2.cycle_D_001.max(), 0), (i2.cycle_D_001.min(), i2.cycle_D_001.max()), "20A A2", "instant host cycle_D_001 range")
add("rec_instant_entrapped_range", "§3.4", rng(i2.cycle_entrapped.min(), i2.cycle_entrapped.max(), 0), (i2.cycle_entrapped.min(), i2.cycle_entrapped.max()), "20A A2", "instant host cycle_entrapped range")
AC = rd("e20", "A1_cases.csv")
q = AC[(AC.case == "set122_low") & np.isclose(AC.delta, 0.001)].set_index("host")
add("set122_low_peak", "§3.4", f"{q.peak.iloc[0]:.3f}", q.peak.iloc[0], "20A A1_cases.csv", "set122_low peak")
add("set122_low_instant_first_loss", "§3.4", f"{q.loc['instant', 'cycle_D_001']:.0f}", q.loc["instant", "cycle_D_001"], "20A A1", "instant, delta 0.001")
add("set122_low_instant_entrapped", "§3.4", f"{q.loc['instant', 'cycle_entrapped']:.0f}", q.loc["instant", "cycle_entrapped"], "20A A1", "instant, delta 0.001")
mx = AC[(AC.case == "set122_low") & (AC.host == "eps=0.01")].D_end.max()
add("set122_low_memory_loss_all_delta", "§3.4", f"{mx:.0f}", mx, "20A A1", "memory host D_end, max over delta 0.0003-0.003")
B = rd("e20", "B1_damage_tolerance.csv")
for src, lab in (("18C", "sample"), ("18D", "grid")):
    g = B[B.source == src]
    add(f"damage_margin_{lab}", "§3.4", rng(g.damage_margin.min(), g.damage_margin.max()), (g.damage_margin.min(), g.damage_margin.max()), "20B B1_damage_tolerance.csv", f"{src}: damage_margin min-max")
    add(f"damage_margin_lt1_{lab}", "§3.4", f"{int((g.damage_margin < 1).sum())}/{len(g)}", int((g.damage_margin < 1).sum()), "20B", f"{src}: damage_margin < 1")
    add(f"entrapment_margin_lt1_{lab}", "§3.4", f"{int((g.entrapment_margin < 1).sum())}", int((g.entrapment_margin < 1).sum()), "20B", f"{src}: entrapment_margin < 1")
add("damage_margin_overall_pct", "§1/§3.4", f"{(B.damage_margin.min() - 1) * 100:.1f}–{(B.damage_margin.max() - 1) * 100:.1f}%", (B.damage_margin.min(), B.damage_margin.max()), "20B", "all 482 sites, gain %")
add("n_damage_sites", "§1/§3.4", f"{len(B)}", len(B), "20B", "rows (240 + 242)")
hasfold = B.state != "no fold (low branch entrapped)"
r_ = (B.damage_eps001 / B.fold_eps001)[hasfold]
add("slow_damage_over_fold", "§3.4", rng(r_.min(), r_.max(), 3), (r_.min(), r_.max()), "20B", f"damage_eps001 / fold_eps001, sites with a fold ({int(hasfold.sum())})")
r_ = B.damage_instant / B.u_up
add("instant_damage_over_uup", "§3.4", rng(r_.min(), r_.max()), (r_.min(), r_.max()), "20B", "damage_instant / u_up, all sites")
C3 = rd("e20", "C1_r003.csv")
add("r003_n_sets", "§3.4", f"{len(C3)}", len(C3), "20C C1_r003.csv", "rows")
add("r003_entrapped_past_fold", "§3.4", f"{int((C3.post_fold_r003 == 'entrapped').sum())}/{len(C3)}", int((C3.post_fold_r003 == "entrapped").sum()), "20C", "post_fold_r003 == entrapped")
add("r003_margin_range", "§3.4", rng(C3.margin_r003.min(), C3.margin_r003.max()), (C3.margin_r003.min(), C3.margin_r003.max()), "20C", "margin_r003 min-max")
add("r003_formerly_lt1", "§3.4", f"{int((C3.margin_r1 < 1).sum())}", int((C3.margin_r1 < 1).sum()), "20C", "margin_r1 < 1")
v = C3.fold_r003 / C3.fold_eps001
add("r003_fold_ratio_to_r1", "§3.4", rng(v.min(), v.max(), 3), (v.min(), v.max()), "20C", "fold_r003 / fold_eps001")
v = C3.instant_r003 / C3.instant
add("r003_instant_ratio_to_r1", "§3.4", rng(v.min(), v.max()), (v.min(), v.max()), "20C", "instant_r003 / instant")

# =========================================================================================== §3.5 episodic (Exp 12, 16)
O = rd("e12", "no_therapy_onset.csv")
o = O[np.isclose(O.mean_peak, 0.50) & np.isclose(O.cv, 0.30)].set_index("host")
add("onset_instant_q25_q75", "§3.5", f"{o.loc['instant', 'onset_q25']:.0f}–{o.loc['instant', 'onset_q75']:.0f}", "", "Exp 12 no_therapy_onset.csv", "instant, mean 0.50, CV 0.30: onset IQR")
k = [h for h in o.index if "0.01" in h][0]
add("onset_memory_converted", "§3.5", pct(o.loc[k, "converted"], 0), o.loc[k, "converted"], "Exp 12", f"{k}, mean 0.50, CV 0.30: fraction converted")
add("onset_memory_median_iqr", "§3.5", f"{o.loc[k, 'onset_median']:.0f} ({o.loc[k, 'onset_q25']:.0f}–{o.loc[k, 'onset_q75']:.0f})", o.loc[k, "onset_median"], "Exp 12", f"{k}: onset median (IQR)")
add("no_spontaneous_remission", "§3.5", f"{O.remission_intervals_per_site.max():.0f}", O.remission_intervals_per_site.max(), "Exp 12", "max remission_intervals_per_site, all hosts")
EF = rd("e16", "Figure4_E_F_data.csv"); Mt = EF[(EF.part == "matched") & np.isclose(EF.cv, 0.15)]
for tgt in (0.2, 0.5):
    g = Mt[np.isclose(Mt.target_active_fraction, tgt)].set_index("host")
    mm = g.drop("instant")
    add(f"lag1_memory_{int(tgt * 100)}", "§3.5", rng(mm.lag1_autocorr.min(), mm.lag1_autocorr.max()), "", "Exp 16 Figure4_E_F_data.csv", f"matched, CV 0.15, target {tgt}: memory hosts lag-1")
    add(f"lag1_instant_{int(tgt * 100)}", "§3.5", f"{g.loc['instant', 'lag1_autocorr']:.2f}", g.loc["instant", "lag1_autocorr"], "Exp 16", f"instant, target {tgt}")
    add(f"top10_memory_{int(tgt * 100)}", "§3.5", rng(mm.top10_share.min(), mm.top10_share.max()), "", "Exp 16", f"memory hosts top10_share, target {tgt}")
    add(f"top10_instant_{int(tgt * 100)}", "§3.5", f"{g.loc['instant', 'top10_share']:.2f}", g.loc["instant", "top10_share"], "Exp 16", f"instant top10_share, target {tgt}")

# =========================================================================================== §3.6 structural memory (Exp 09, 13, 14E)
SM = rd("e09", "summary.csv").set_index("item").value
add("D_irr", "§3.6", f"{float(SM['D_irr (analytic)']):.3f}", float(SM["D_irr (analytic)"]), "Exp 09 summary.csv", "D_irr (analytic)")
add("D_spont", "§3.6", f"{float(SM['D_spont (analytic)']):.3f}", float(SM["D_spont (analytic)"]), "Exp 09 summary.csv", "D_spont (analytic)")
LC = rd("e09", "lemma_check.csv")
lem = max((LC.sim_from_low - LC.analytic_low).abs().max(), (LC.sim_from_high - LC.analytic_high).abs().max())
add("lemma_max_error", "§3.6", f"{lem:.0e}", lem, "Exp 09 lemma_check.csv", "max |simulated - analytic| equilibria at u + gamma D")
NH = rd("e09", "fig09_02_natural_history_data.csv"); NH = NH[np.isclose(NH.delta, 0.001)]
for h, pk in (("instant", 0.55), ("eps=0.01", 0.55), ("eps=0.01", 0.62)):
    v = float(NH[(NH.host == h) & np.isclose(NH.peak, pk)].sort_values("cycle").D.iloc[99])
    add(f"natural_history_{h}_{pk}", "§3.6", f"{v:.2f}", v, "Exp 09 fig09_02", f"{h}, peak {pk}, D after 100 cycles")
TL = rd("e09", "treatment_ladder_Dmax.csv")
for th in ("hygiene", "debridement", "repeated debridement", "structural correction"):
    for h in ("eps=0.01", "instant"):
        for r in (0.03, 1.0):
            v = TL[(TL.host == h) & (TL.therapy == th) & np.isclose(TL.r, r)].D_max_resolved
            if len(v):
                add(f"reach_{th.replace(' ', '_')}_{h}_r{r:g}", "§3.6", f"{float(v.iloc[0]):.2f}", float(v.iloc[0]), "Exp 09 treatment_ladder_Dmax.csv", f"{th}, {h}, r={r}")
RR = rd("e09", "fig09_04_debridement_reach_data.csv")
v = RR[np.isclose(RR.r, 1.0) & RR.host.str.startswith("eps")].D_max_resolved
add("single_reach_r1_memory", "§3.6", rng(v.min(), v.max()), (v.min(), v.max()), "Exp 09 fig09_04", "single debridement reach at r = 1, memory hosts")
PT = rd("e09", "post_therapy_thresholds.csv"); pt = PT[(PT.host == "eps=0.01") & np.isclose(PT.A0, 0)].sort_values("D_res")
sl = np.polyfit(pt.D_res, pt.threshold_peak, 1)[0]
add("tolerance_drop_per_0.1D", "§3.6", f"{-sl * 0.1:.2f}", -sl * 0.1, "Exp 09 post_therapy_thresholds.csv", "eps=0.01, A0=0: slope of tolerated peak on D, x 0.1")
SB = rd("e13", "stage_boundaries.csv").sort_values("c")
sp = SB.D_spont.replace(np.inf, np.nan)
cs = np.interp(1.0, sp.dropna().values[::-1], SB.c[sp.notna()].values[::-1]) if (sp.dropna() > 1).any() else np.nan
add("c_third_stage_disappears", "§3.6", f"{cs:.2f}", cs, "Exp 13 stage_boundaries.csv", "c at which D_spont reaches 1 (linear interpolation)")
ES = rd("e14", "E_summary.csv").set_index("measure").value
n1 = int(ES["stage 1 exists (u_down > 0)"]); nb = int(ES["bistable at u >= 0"])
add("hygiene_only_stage_share", "§3.6", f"{n1}/{nb} ({n1 / nb:.0%})", n1 / nb, "Exp 14 E_summary.csv", "stage 1 exists / bistable at u >= 0")

# =========================================================================================== appendix (Exp 07, 10)
CK = rd("e10", "checks_and_summary.csv").set_index("check").value
add("brushing_max_threshold_diff", "Appendix", f"{float(CK['max |threshold explicit - averaged|']):.3f}", float(CK["max |threshold explicit - averaged|"]), "Exp 10 checks_and_summary.csv", "max |threshold explicit - averaged| (grid step 0.005)")
V = rd("e07", "validation_vs_LSODA.csv")
add("rk4_vs_lsoda_theta", "Appendix", f"{V.max_abs_theta_diff.max():.1e}", V.max_abs_theta_diff.max(), "Exp 07 validation_vs_LSODA.csv", "max |theta| difference")

# =========================================================================================== review fixes (B6)
g03 = A1[A1.host.str.startswith("eps") & np.isclose(A1.eps, 0.3) & A1["T"].between(60, 120)]
add("mult_eps03_T60_120", "§3.1", rng((g03.multiplier_at_fold - 1).abs().min(), (g03.multiplier_at_fold - 1).abs().max(), 3), "", "18A A1", "|multiplier - 1| at the fold, eps 0.3, T 60-120")
m_ = A1[A1.host.str.startswith("eps")]
ms_ = m_[m_.eps <= 0.01]
add("memory_gain_slow_range", "§1/§3.1", f"{(ms_.over_instant.min() - 1) * 100:.1f}–{(ms_.over_instant.max() - 1) * 100:.1f}%", (ms_.over_instant.min(), ms_.over_instant.max()), "18A A1", "memory hosts with eps <= 0.01: over_instant min-max, as % gain")
j = ms_.over_instant.idxmax()
add("memory_gain_slow_max_at", "§3.1", f"T = {ms_.loc[j, 'T']:g}, ε = {ms_.loc[j, 'eps']:g}", "", "18A A1", "argmax over_instant, eps <= 0.01")
g = m_[np.isclose(m_.eps, 0.3)].set_index("T")
add("ab_eps03_T60", "§3.1", f"{g.loc[60.0, 'normal_form_ab']:.1e}", g.loc[60.0, "normal_form_ab"], "18A A1", "normal_form_ab, eps=0.3, T=60 (multiplier at fold within 0.006 of 1)")
add("mult_eps03_T160", "§3.1", f"{g.loc[160.0, 'multiplier_at_fold']:.2f}", g.loc[160.0, "multiplier_at_fold"], "18A A1", "multiplier_at_fold, eps=0.3, T=160 (fold not resolved)")
gg = m_[m_.grid14C.notna()]; gap = gg.grid14C - gg.threshold
add("grid14C_gap_range", "§3.1", rng(gap.min(), gap.max(), 3), (gap.min(), gap.max()), "18A A1", "grid14C - exact threshold, memory hosts with a 14C value (grid step 0.01)")
add("grid14C_n", "§3.1", f"{len(gg)}", len(gg), "18A A1", "memory-host rows with a 14C grid value")
st5 = g5.set_index("eps").pipe(lambda x: x.conversion_cycle * x.index * 60)
dev = (st5[st5.index <= 0.01] / st5.loc[0.001] - 1).max()
add("slow_time_within_eps001", "§3.3", pct(dev, 0), dev, "18B B1", "max over eps <= 0.01 of (eps T N / value at eps 0.001) - 1, x = 1e-5")
g = B1[np.isclose(B1.eps, 0.03) & np.isclose(B1.distance, B1.distance.min())].iloc[0]; lead = g.conversion_cycle - g.first_damaging_recall
add("damaging_lead_eps0.03", "§3.3", f"{lead:.0f} intervals ({lead * 0.03 * 60:.1f} memory times)", lead, "18B B1", "conversion - first damaging recall at x = 1e-5, eps=0.03")
for e in (0.01, 0.03):
    sh = (B1.first_inflamed_recall / B1.conversion_cycle)[np.isclose(B1.eps, e)]
    add(f"inflamed_share_eps{e:g}", "§3.3", rng(sh.min(), sh.max()), (sh.min(), sh.max()), "18B B1", f"first_inflamed_recall / conversion_cycle, eps = {e}")
BR = rd("e18", "A2_branch_T60.csv")
for e in (0.01, 0.03, 0.1):
    g = BR[BR.label == f"eps={e:g}"]; pf = g.peak.max(); stb = g[g.multiplier < 1]
    lo = stb[stb.H_reset > 0.5].peak.min()
    add(f"lowband_inflamed_eps{e:g}", "§3.3", pct((pf - lo) / pf, 2 if e < 0.03 else 1), (pf - lo) / pf, "18A A2_branch_T60.csv", f"eps={e}: (fold - lowest stable-branch peak with H at removal > 0.5) / fold")
Ce = C.post_fold_eps001
add("n_recurrent_eps001", "§3.4", f"{int((Ce == 'recurrent').sum())}", int((Ce == "recurrent").sum()), "18S2 C1", "post_fold_eps001 == recurrent")
add("recurrent_margin_lt1_eps001", "§3.4", f"{int(((Ce == 'recurrent') & (C.margin_eps001 < 1)).sum())}", "", "18S2 C1", "recurrent at eps 0.01 with margin_eps001 < 1")
add("entrapped_margin_lt1_eps001", "§3.4", f"{int(((Ce == 'entrapped') & (C.margin_eps001 < 1)).sum())}", "", "18S2 C1", "entrapped at eps 0.01 with margin_eps001 < 1")
add("grid_n_no_fold", "§3.4", f"{int((D.state == 'no fold (low branch entrapped)').sum())}", "", "18S2 D1", "grid points with no fold (low branch entrapped)")
add("grid_n_bistable", "§2", f"{int(len(D))}", len(D), "18S2 D1", "grid points (all bistable)")
E14 = rd("e14", "E_sample_results.csv"); E14["fr"] = E14.u_down / E14.u_up
ex = E14[~E14.diseased_state_at_baseline.astype(bool)]
inc = E14[E14.diseased_state_at_baseline.astype(bool)]
add("sample_n_excluded", "§2", f"{len(ex)}", len(ex), "Exp 14 E_sample_results.csv", "sets without a diseased state at baseline 0.43 u_up")
add("sample_excluded_ratio_range", "§2", rng(ex.fr.min(), ex.fr.max()), (ex.fr.min(), ex.fr.max()), "Exp 14", "u_down/u_up of excluded sets")
add("sample_included_ratio_max", "§2", f"{inc.fr.max():.3f}", inc.fr.max(), "Exp 14", "max u_down/u_up of included sets")
f30 = C3[C3.margin_r1 < 1]; v = f30.instant_r003 / f30.instant
add("r003_instant_ratio_formerly_lt1", "§3.4", rng(v.min(), v.max()), (v.min(), v.max()), "20C", "instant_r003 / instant in the sets with margin_r1 < 1")
add("r003_instant_rose", "§3.4", f"{int((C3.instant_r003 > C3.instant).sum())}", "", "20C", "sets where the instant threshold rose at r = 0.03")
add("n_sites_with_fold", "§3.4", f"{int(hasfold.sum())}", int(hasfold.sum()), "20B", "sites with a fold")
missed = C[(C.margin_eps001 < 1) & ~C.set_id.isin(C3.set_id)]
add("r003_not_reexamined_lt1", "§3.4", f"{len(missed)}", len(missed), "18S2 C1 vs 20C", "sample sets with margin_eps001 < 1 not in 20C")
for e in (0.1, 0.3):
    g = BR[BR.label == f"eps={e:g}"]; pf = g.peak.max(); stb = g[g.multiplier < 1]
    lo = stb[stb.H_reset > 0.8].peak.min()
    add(f"lowband_damaging_eps{e:g}", "§3.4", pct((pf - lo) / pf, 1), (pf - lo) / pf, "18A A2_branch_T60.csv", f"eps={e}: (fold - lowest stable-branch peak with H at removal > h_D) / fold")
hf = [float(BR[BR.label == f"eps={e:g}"].sort_values("peak").H_reset.iloc[-1]) for e in (0.001, 0.003, 0.01)]
add("H_removal_at_fold_slow", "§3.4", rng(min(hf), max(hf)), str(hf), "18A A2_branch_T60.csv", "H at removal at the fold, eps = 0.001-0.01, T = 60")
# therapy reach capped at D_spont: by the Lemma no healthy state exists at u = 0 when D >= D_spont, so a 'resolved' flag there
# is a ghost passage at the end of finite follow-up; ordering (Proposition 1) makes the largest grid point below D_spont resolved.
cap = np.floor(float(SM["D_spont (analytic)"]) * 100) / 100
for th in ("debridement", "repeated debridement"):
    for h in ("eps=0.01", "instant"):
        v = float(TL[(TL.host == h) & (TL.therapy == th) & np.isclose(TL.r, 0.03)].D_max_resolved.iloc[0])
        add(f"reachcap_{th.replace(' ', '_')}_{h}_r0.03", "§3.6", f"{min(v, cap):.2f}", min(v, cap), "Exp 09 treatment_ladder_Dmax.csv", f"{th}, {h}, r=0.03, capped below D_spont ({cap})")
v = TL[TL.D_max_resolved > float(SM["D_spont (analytic)"])]
add("reach_above_dspont_rows", "§3.6", f"{len(v)}", len(v), "Exp 09 treatment_ladder_Dmax.csv", "ladder rows with D_max_resolved > D_spont (artefact)")

# =========================================================================================== Experiment 21 (scope)
A21 = rd("e21", "A1_unfiltered.csv"); e21 = A21[~A21.anchor.astype(bool)]
add("x21_n_excluded", "§3.4", f"{len(e21)}", len(e21), "21A A1_unfiltered.csv", "excluded sets analysed")
add("x21_excl_ratio_range", "§3.4", rng(e21.fold_ratio.min(), e21.fold_ratio.max()), "", "21A", "u_down/u_up of the excluded sets")
add("x21_excl_entr_margin_range", "§3.4", rng(e21.entrapment_margin.min(), e21.entrapment_margin.max()), "", "21A", "entrapment margin (eps 0.01), excluded sets")
add("x21_excl_entr_lt1", "§3.4", f"{int((e21.entrapment_margin < 1).sum())}/{len(e21)}", "", "21A", "excluded sets with entrapment margin < 1")
add("x21_excl_damage_margin_range", "§3.4", rng(e21.damage_margin.min(), e21.damage_margin.max()), "", "21A", "damage margin, excluded sets")
add("x21_excl_damage_lt1", "§3.4", f"{int((e21.damage_margin < 1).sum())}/{len(e21)}", "", "21A", "excluded sets with damage margin < 1")
add("x21_excl_no_fold", "§3.4", f"{int((e21.method != 'fold').sum())}", "", "21A", "excluded sets without a fold (low orbit entrapped directly)")
add("x21_excl_instant_over_static", "§3.4", rng((e21.instant / e21.u_up).min(), (e21.instant / e21.u_up).max(), 1), "", "21A", "instant entrapment threshold / u_up, excluded sets")
allm = pd.concat([rd("e20", "B1_damage_tolerance.csv").damage_margin, e21.damage_margin])
add("x21_n_all_sets", "§3.4", f"{len(allm)}", len(allm), "20B + 21A", "sampled sets (all 301 minus reference duplicate) + grid points with a damage margin")
add("x21_all_damage_pct", "abstract/§3.4", f"{(allm.min() - 1) * 100:.1f}–{(allm.max() - 1) * 100:.1f}%", (allm.min(), allm.max()), "20B + 21A", "damage margin - 1 over all sampled sets and grid points")
B21 = rd("e21", "B1_eps_T_map.csv")
add("x21_panel_n_sets", "§3.4", f"{B21.set_id.nunique()}", "", "21B", "sets in the eps x T panel")
add("x21_panel_damage_min", "§3.4", f"{B21.damage_margin.min():.3f}", B21.damage_margin.min(), "21B", "smallest damage margin over the eps x T panel")
j = B21.damage_margin.idxmin()
add("x21_panel_damage_min_at", "§3.4", f"ε = {B21.loc[j, 'eps']:g}, T = {B21.loc[j, 'T']:g}", "", "21B", "argmin")
add("x21_panel_damage_lt1", "§3.4", f"{int((B21.damage_margin < 1).sum())}/{len(B21)}", "", "21B", "panel combinations with damage margin < 1")
add("x21_panel_damage_max", "§3.4", f"{B21.damage_margin.max():.3f}", "", "21B", "largest damage margin over the panel")
fd = B21[B21.kind == "fold"]
lowd = fd[fd.damage_over_fold < 0.999]
add("x21_damage_before_fold_range", "§3.4", rng(lowd.damage_over_fold.min(), lowd.damage_over_fold.max(), 3), "", "21B", "damage threshold / fold where below 0.999")
add("x21_damage_before_fold_n", "§3.4", f"{len(lowd)}/{len(fd)}", "", "21B", "panel combinations with a fold where damage starts below the fold")
sl = fd[np.isclose(fd.eps, 0.01) & (fd["T"] >= 40)]
add("x21_slow_longT_damage_over_fold", "§3.4", rng(sl.damage_over_fold.min(), sl.damage_over_fold.max(), 3), "", "21B", "damage/fold, eps 0.01, T >= 40")
HZ = rd("e21", "B_horizon.csv")
h1 = HZ[HZ.eps.astype(str) == "0.001"].sort_values("horizon").damage_mem.values
add("x21_horizon_eps0001", "§3.4", pct(1 - h1[1] / h1[0], 1), 1 - h1[1] / h1[0], "21B B_horizon.csv", "reference set, T 60, eps 0.001: fall of the damage threshold when the horizon is tripled")
for e_ in (0.001, 0.1):
    v_ = float(B21[(B21.set_id == 0) & np.isclose(B21.eps, e_) & np.isclose(B21["T"], 30)].damage_margin.iloc[0])
    add(f"x21_ref_T30_eps{e_:g}", "§3.2", f"{v_:.3f}", v_, "21B", f"reference set, T = 30, eps = {e_}: damage margin")
cap_ = np.minimum(B21.damage_mem, B21.p_fold.where(B21.kind == "fold", np.inf)) / B21.damage_instant
add("x21_capped_min", "§3.4", f"{cap_.min():.3f}", cap_.min(), "21B", "damage margin with the memory threshold capped at its fold, min over the panel")
c1 = cap_[np.isclose(B21.eps, 0.001)]; r1 = B21.damage_margin[np.isclose(B21.eps, 0.001)]
add("x21_eps0001_row_raw", "Fig A4", rng(B21[np.isclose(B21.eps, 0.001)].pivot_table(index="T", values="damage_margin", aggfunc="min").damage_margin.min(),
    B21[np.isclose(B21.eps, 0.001)].pivot_table(index="T", values="damage_margin", aggfunc="min").damage_margin.max()), "", "21B", "eps 0.001 row of Fig A4B before capping (min over sets per T: range)")
dof = B21[(B21.kind == "fold") & (B21.eps <= 0.003)].damage_over_fold
add("x21_slow_over_fold_max", "§3.4", f"{dof.max():.3f}", dof.max(), "21B", "max damage/fold for eps <= 0.003 (finite-horizon overshoot)")
add("x21_excl_instant_damage_over_uup", "§3.4", rng(e21.damage_instant_over_uup.min(), e21.damage_instant_over_uup.max()), "", "21A", "instant damage threshold / u_up, excluded sets")
add("x21_excl_fold_n", "§3.4", f"{int((e21.method == 'fold').sum())}", "", "21A", "excluded sets with a fold")
H3 = rd("e22", "horizon3_low_cells.csv")
add("x21_h3_n", "§3.4", f"{len(H3)}", len(H3), "Exp 21 horizon check (horizon3_low_cells.csv)", "21B cells with damage margin < 1.05, recomputed with 3x horizon")
add("x21_h3_min", "§3.4", f"{H3.damage_margin3.min():.3f}", H3.damage_margin3.min(), "Exp 21 horizon check", "smallest damage margin with 3x horizon")
add("x21_h3_lt1", "§3.4", f"{int((H3.damage_margin3 < 1).sum())}/{len(H3)}", "", "Exp 21 horizon check", "cells with margin < 1 at 3x horizon")
C21 = rd("e21", "C1_hD_delta.csv")
add("x21_hd_delta_n", "§3.4", f"{C21.set_id.nunique()}", "", "21C", "sets in the h_D/delta analysis")
add("x21_hd_delta_range", "§3.4", rng(C21.damage_margin.min(), C21.damage_margin.max()), "", "21C", "damage margin over h_D 0.5-0.9 and delta 0.0001-0.003")
add("x21_hd_delta_lt1", "§3.4", f"{int((C21.damage_margin < 1).sum())}/{len(C21)}", "", "21C", "set-conditions with damage margin < 1")
D21 = rd("e21", "D1_r003_damage.csv"); ds, dg = D21[D21.source == "18C"], D21[D21.source == "18D"]
add("x21_r003_sample_n", "§3.4", f"{len(ds)}", "", "21D", "sampled sets at r = 0.03")
add("x21_r003_sample_entr_range", "§3.4", rng(ds.entrapment_margin_r003.min(), ds.entrapment_margin_r003.max()), "", "21D", "entrapment margin r = 0.03, sampled sets")
add("x21_r003_grid_n", "§3.4", f"{len(dg)}", "", "21D", "grid points at r = 0.03")
lt = dg[dg.margin_eps001 < 1]
add("x21_r003_grid_formerly_lt1", "§3.4", f"{len(lt)}", "", "21D", "grid points with entrapment margin < 1 at r = 1")
st = lt[lt.entrapment_margin_r003 < 1]
add("x21_r003_grid_still_lt1", "§3.4", f"{len(st)}", "", "21D", "of these, entrapment margin still < 1 at r = 0.03")
add("x21_r003_grid_still_ratio", "§3.4", rng(st.fold_ratio.min(), st.fold_ratio.max()), "", "21D", "u_down/u_up of those")
add("x21_r003_grid_still_margin", "§3.4", rng(st.entrapment_margin_r003.min(), st.entrapment_margin_r003.max()), "", "21D", "their entrapment margin at r = 0.03")
add("x21_r003_grid_recurrent", "§3.4", f"{int((dg.post_fold_r003 == 'recurrent').sum())}", "", "21D", "grid points recurrent past the fold at r = 0.03")
add("x21_r003_damage_range", "§3.4", rng(D21.damage_margin_r003.min(), D21.damage_margin_r003.max()), "", "21D", "damage margin at r = 0.03, all")
add("x21_r003_damage_lt1", "§3.4", f"{int((D21.damage_margin_r003 < 1).sum())}/{len(D21)}", "", "21D", "damage margin < 1 at r = 0.03")
add("x21_r003_n", "§3.4", f"{len(D21)}", len(D21), "21D", "sampled sets + grid points at r = 0.03")
E21 = rd("e21", "E1_no_variability.csv"); et = E21[E21.therapy.astype(bool)]
add("x21_E_conditions", "§3.5", f"{len(et)}", "", "21E", "conditions with treatment on detection (regular and constant plaque, 3 hosts)")
add("x21_E_switches_max", "§3.5", f"{int(et.switches.max())}", "", "21E", "max on/off switches of activity over 150 intervals")
F21 = rd("e21", "F1_cutoff.csv")
cnt = F21.groupby("cut").apply(lambda g: int((g.margin < 1).sum()))
add("x21_cut_lt1", "§3.4", f"{cnt.iloc[0]}/{F21.set_id.nunique()}", str(cnt.to_dict()), "21F", "sets with entrapment margin < 1, identical at cut-offs 0.4, 0.5, 0.6")
dm = (F21.pivot_table(index="set_id", columns="cut", values="margin").pipe(lambda x: (x.max(axis=1) - x.min(axis=1)).max()))
add("x21_cut_max_change", "§3.4", f"{dm:.3f}", dm, "21F", "largest change of a set's margin across cut-offs")

# =========================================================================================== alpha = 0 reference (alpha0.py)
A0 = rd("e22", "alpha0_panel.csv")
add("x22_alpha0_fold_ref", "§3.4", f"{A0[A0.set_id == 0].u_up_alpha0.iloc[0]:.2f}", A0[A0.set_id == 0].u_up_alpha0.iloc[0], "alpha0.py (alpha0_panel.csv)", "static upward fold of the reference set at alpha = 0")
add("x22_n", "§3.4", f"{len(A0)}", len(A0), "alpha0.py", "panel sets x recall intervals (eps = 0.01 rows of 21B)")
add("x22_n_sets", "§3.4", f"{A0.set_id.nunique()}", "", "alpha0.py", "panel sets")
add("x22_no_fold", "§3.4", f"{A0[A0['T'] == 60].u_up_alpha0.isna().sum()}", "", "alpha0.py", "panel sets with no fold at alpha = 0")
r_ = A0.damage_alpha0 / A0.u_up
add("x22_a0_damage_over_uup", "§3.4", rng(r_.min(), r_.max(), 1), "", "alpha0.py", "alpha = 0 damage threshold / static fold u_up of the adapting host")
add("x22_mem_over_a0", "§3.4", rng(A0.damage_mem_over_alpha0.min(), A0.damage_mem_over_alpha0.max()), "", "alpha0.py", "memory host (eps = 0.01) damage threshold / alpha = 0")
add("x22_inst_over_a0", "§3.4", rng(A0.damage_instant_over_alpha0.min(), A0.damage_instant_over_alpha0.max()), "", "alpha0.py", "instant host damage threshold / alpha = 0")
fr = (A0.damage_mem - A0.damage_instant) / (A0.damage_alpha0 - A0.damage_instant)
add("x22_recovered", "§3.4", f"{fr.min() * 100:.0f}–{pct(fr.max(), 0)}", "", "alpha0.py", "share of the instant host's damage-threshold deficit relative to alpha = 0 recovered by slow memory")
rf = A0[(A0.set_id == 0) & (A0['T'] == 60)].iloc[0]
add("x22_ref_T60_a0", "§3.4", f"{rf.damage_alpha0:.3f}", rf.damage_alpha0, "alpha0.py", "reference set, T = 60: alpha = 0 damage threshold")
add("x22_ref_T60_mem", "§3.4", f"{rf.damage_mem:.3f}", rf.damage_mem, "alpha0.py / 21B", "reference set, T = 60: memory host damage threshold")
add("x22_ref_T60_inst", "§3.4", f"{rf.damage_instant:.3f}", rf.damage_instant, "alpha0.py / 21B", "reference set, T = 60: instant host damage threshold")
e_ = A0.entrapment_alpha0 / A0.u_up
add("x22_a0_entr_over_uup", "§3.4", rng(e_.min(), e_.max(), 0), "", "alpha0.py", "alpha = 0 entrapment threshold / u_up of the adapting host")

# =========================================================================================== clinical version (illustrative time scale: one interval of T = 60 ~ 100 days)
YR = 100 / 365.25
def yrs(x):
    return f"{x * YR:.1f}"
for k_, v_ in (("cl_ex575_inflamed_years", g575[g575.H_peak > 0.5].cycle.min()), ("cl_ex575_damaging_years", g575[g575.H_peak > 0.8].cycle.min()),
               ("cl_ex575_entrapped_years", g575[g575.H_min > 0.5].cycle.min())):
    add(k_, "clinical §3.2", yrs(v_), v_ * YR, "Exp 07 fig07_01", "interval x 100 days / 365.25 (illustrative mapping)")
add("cl_rec_first_loss_years", "clinical §3.3", yrs(m2.cycle_D_001.median()), m2.cycle_D_001.median() * YR, "20A A2", "median first-loss interval of recurrent sets, in years")
add("cl_rec_entrapped_years", "clinical §3.3", yrs(m2.cycle_entrapped.median()), m2.cycle_entrapped.median() * YR, "20A A2", "median entrapment interval of recurrent sets, in years")
add("cl_rec_instant_first_loss_years", "clinical §3.3", f"{i2.cycle_D_001.min() * YR:.1f}–{i2.cycle_D_001.max() * YR:.1f}", "", "20A A2", "instant host first-loss interval range, in years")
g_ = B1[np.isclose(B1.eps, 0.01) & np.isclose(B1.distance, B1.distance.min())].iloc[0]
add("cl_damaging_lead_eps001_years", "clinical §3.2", yrs(g_.conversion_cycle - g_.first_damaging_recall), "", "18B B1", "lead of first damaging recall at eps 0.01, x = 1e-5, in years")
add("cl_onset_memory_median_years", "clinical §3.5", yrs(o.loc[k, "onset_median"]), "", "Exp 12", "median onset (eps 0.01, mean 0.50, CV 0.30), in years")
add("cl_onset_instant_years", "clinical §3.5", f"{o.loc['instant', 'onset_q25'] * YR:.1f}–{o.loc['instant', 'onset_q75'] * YR:.1f}", "", "Exp 12", "instant onset IQR, in years")
add("cl_horizon_years", "clinical §2", yrs(100), 100 * YR, "definition", "100-interval follow-up in years")
add("cl_set122_low_instant_first_loss_years", "clinical §3.3", yrs(q.loc["instant", "cycle_D_001"]), "", "20A A1", "set 122 low peak, instant first loss, years")
rp = A0[A0.set_id == 0].set_index("T")
for Tn in (30, 60, 120):
    add(f"cl_ref_damage_mem_T{Tn}", "clinical §3.1", f"{rp.loc[Tn, 'damage_mem'] / rp.loc[Tn, 'u_up']:.2f}", "", "21B via alpha0_panel.csv", f"reference set, eps 0.01, T = {Tn}: damage threshold / u_up")
    add(f"cl_ref_damage_inst_T{Tn}", "clinical §3.1", f"{rp.loc[Tn, 'damage_instant'] / rp.loc[Tn, 'u_up']:.2f}", "", "21B via alpha0_panel.csv", f"reference set, instant, T = {Tn}: damage threshold / u_up")
    add(f"cl_T{Tn}_months", "clinical §3.1", f"{Tn * 100 / 60 / 30.44:.0f}", "", "definition", f"T = {Tn} in months (60 units ~ 100 days)")

# =========================================================================================== write or check
L = pd.DataFrame(ROWS)
if not CHECK:
    L.to_csv(LEDGER, index=False)
    print(f"wrote {len(L)} entries to {LEDGER}")
else:
    old = pd.read_csv(LEDGER, dtype=str).set_index("key")
    new = L.set_index("key")
    bad = [(k, old.loc[k, "value_printed"] if k in old.index else None, new.loc[k, "value_printed"])
           for k in new.index if k not in old.index or str(old.loc[k, "value_printed"]) != str(new.loc[k, "value_printed"])]
    gone = [k for k in old.index if k not in new.index]
    for b in bad:
        print("MISMATCH", b)
    for k in gone:
        print("MISSING", k)
    print(f"checked {len(new)} entries: {len(bad)} mismatches, {len(gone)} missing")
    sys.exit(1 if bad or gone else 0)
