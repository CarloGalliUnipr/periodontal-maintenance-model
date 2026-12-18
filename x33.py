"""Experiment 33: checks requested in the 18 Dec 2026 review of Paper B (J Theor Biol).

Uses the model core of Experiment 32 (x32.py, imported unchanged).
Parts
  A  full-model recovery windows: 240 sets at the instant host's comparison peak p_I (Experiment 32D), start
     H = M = D = 0 and A0 = phi A_dis, delta = 0.001, r = 1, T = 60; phi_loss (D > 0.01 within 100 recalls) and
     phi_esc (persistent inflammation, H > 0.5 throughout interval 350) against the fixed-D map's phi_d and phi_s.
  B  how post-treatment loss arises: generated history (32C protocol, D0 = 0), slow host at 1.001 x its own
     finite-horizon threshold (D - D0 > 0.01 within 100 recalls); state at recall 100 and recall 400.
  C  sites not maintained after therapy, with the disease phase of 32C (inflamed equilibrium) for D0 = 0, 0.05, 0.1
     (D set to D0 at treatment), against the 24D induction (naive start for max(3/eps, 800) units).
  D  reference-set trajectories at p_I (eps = 0.001): A0 = 0.45 and 0.50, damage on and D frozen.
  E  instant reference host: recall of first inflamed recall and first persistently inflamed interval at 0.56,
     0.575, 0.62; leading multiplier of its low orbit approaching its threshold.
  F  12-set panel of Experiment 32B: smallest converged and smallest flagged asymptotic margin.
  G  sensitivity of part B to the plaque peak: 0.1%, 1% and 5% above each site's own threshold.
  H  finite duration of inflammation before therapy (216, 432, 864 units from a naive start, or the equilibrium lesion);
     100-recall loss thresholds of the instant host and eps = 0.003, 0.01 after immediate entry.
  I  eps = 0.01 against eps = 0.03 (never inflamed and after the generated history), the 200-set cohort split by the
     sign of the lower constant-plaque fold, and loss by the fourth recall (24D) in the same cohort.
  (A also gives the tipping start with damage switched off at the same eps, and samples one start strictly inside each band.)
Usage: python x33.py DATA_DIR OUT_DIR   (DATA_DIR as for make_figures_theory.py: e18s, e24, e32 unpacked)
"""
import os, sys, glob, time
import numpy as np, pandas as pd

DATA = sys.argv[1] if len(sys.argv) > 1 else "figure_data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "Experiment_33_Review_Checks_EXPORT"
os.makedirs(OUT, exist_ok=True)
os.environ.setdefault("X32_OUT", os.path.join(OUT, "_x32_scratch"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x32

def rd(exp, name):
    return pd.read_csv(sorted(glob.glob(os.path.join(DATA, exp, "**", name), recursive=True))[0])

def save(df, name):
    df.to_csv(os.path.join(OUT, name), index=False); print(f"  saved {name} ({len(df)} rows)")

C1 = rd("e18s", "C1_sample_thresholds_completed.csv")
DM = rd("e32", "D_averaged_map_criteria.csv")
C32 = rd("e32", "C_memory_duration.csv")
SETS = C1[C1.set_id.isin(DM.set_id)][['set_id', 'n', 'q', 'K', 'th0', 'a', 'u_up', 'fold_ratio']].reset_index(drop=True)
SETS = SETS.merge(DM[['set_id', 'p_I', 'A_dis', 'A_low', 'A_d', 'A_s', 'phi_basin', 'phi_damage_limit',
                      'phi_sim_eps0.001', 'phi_sim_eps0.003', 'phi_sim_eps0.01']], on='set_id')
R = x32.REF
NREC = 350

def bisect_phi(fn, lo=0.0, hi=1.3, iters=24):
    lo = np.full(len(SETS), lo, dtype=float); hi = np.full_like(lo, hi)
    fhi = fn(hi); bad = ~fhi
    for _ in range(iters):
        mid = 0.5 * (lo + hi); f = fn(mid)
        hi = np.where(f, mid, hi); lo = np.where(f, lo, mid)
    return np.where(bad, np.nan, hi)

def part_A():
    print("\n=== 33A full-model recovery windows at p_I ===")
    rows = []
    for eps in (0.001, 0.003, 0.01):
        d, P = x32.build(SETS, [(f'eps{eps}', 0., None, eps)], r=1.0, delta=0.001)
        Adis = SETS.A_dis.values; pk = SETS.p_I.values; N = len(d)
        def Y(phi):
            return np.column_stack([np.zeros(N), np.zeros(N), phi * Adis, np.zeros(N)])
        loss = lambda phi: x32.run(P, Y(phi), pk, ncyc=100, stop_loss=True, stop_conv=False)[:, 4] > 0
        esc = lambda phi: x32.run(P, Y(phi), pk, ncyc=NREC, stop_conv=False)[:, 10] > 0.5
        phi_loss = bisect_phi(loss); phi_esc = bisect_phi(esc)
        # feedback isolated: same full ODE and eps, damage switched off (D stays 0)
        d0_, P0 = x32.build(SETS, [(f'eps{eps}', 0., None, eps)], r=1.0, delta=0.0)
        esc0 = lambda phi: x32.run(P0, Y(phi), pk, ncyc=NREC, stop_conv=False)[:, 10] > 0.5
        phi_esc_nofb = bisect_phi(esc0)
        # one start strictly inside each positive-width band (review of 18 Dec: never below phi_loss)
        width = phi_esc - phi_loss
        inside = np.where(np.isfinite(phi_esc) & (width > 0), phi_esc - np.minimum(1e-4, width / 2), np.nan)
        o = x32.run(P, Y(np.nan_to_num(inside, nan=0.0)), pk, ncyc=NREC, stop_conv=False)
        o100 = x32.run(P, Y(np.nan_to_num(inside, nan=0.0)), pk, ncyc=100, stop_conv=False)
        for i in range(N):
            rows.append(dict(eps=eps, set_id=SETS.set_id[i], fold_ratio=SETS.fold_ratio[i], p_I=pk[i], A_dis=Adis[i],
                             phi_d=SETS.phi_damage_limit[i], phi_s=SETS.phi_basin[i], phi_loss=phi_loss[i], phi_esc=phi_esc[i],
                             phi_esc_no_feedback=phi_esc_nofb[i], phi_sampled=inside[i],
                             D_sampled_100=o100[i, 3] if np.isfinite(inside[i]) else np.nan,
                             D_sampled_350=o[i, 3] if np.isfinite(inside[i]) else np.nan,
                             maxH_last_sampled=o[i, 9] if np.isfinite(inside[i]) else np.nan,
                             persistent_sampled=bool(o[i, 10] > 0.5) if np.isfinite(inside[i]) else np.nan,
                             phi_sim_32D=SETS[f'phi_sim_eps{eps:g}'][i]))
        g = pd.DataFrame(rows); g = g[g.eps == eps]
        win = g.phi_esc > g.phi_loss
        ok = win & (g.D_sampled_100 > 0.01) & (g.persistent_sampled == False) & (g.maxH_last_sampled < x32.HD)
        print(f"  eps {eps}: phi_loss median {g.phi_loss.median():.3f}; phi_esc median {g.phi_esc.median():.3f}, without feedback "
              f"{g.phi_esc_no_feedback.median():.3f}; band in {win.sum()}/{len(g)} sets; sampled start crossed 0.01 and recovered in "
              f"{ok.sum()}; loss at sampled start {g.D_sampled_350[win].min():.5f}-{g.D_sampled_350[win].max():.5f} "
              f"(median {g.D_sampled_350[win].median():.5f})")
    df = pd.DataFrame(rows); save(df, "A_full_model_windows.csv"); return df

def classify(o):
    st = np.where(o[:, 10] > 0.5, 'persistent', np.where(o[:, 9] > x32.HD, 'damaging cycle', 'recovered'))
    return st

def part_B():
    print("\n=== 33B how post-treatment loss arises (generated history, 32C protocol) ===")
    rows = []
    for eps in (0.003, 0.01, 0.03):
        for m in (0, 1, 3, 6, 12):
            d, P = x32.build(SETS, [(f'eps{eps}', 0., None, eps)], r=1.0, delta=0.001)
            uu = d.u_up.values
            Y, ok, Adis, phi = x32.history_entry(P, uu, m)
            tf = x32.thr_finite(P, Y, 0.4 * uu, 2.0 * uu, D0=Y[:, 3], ceil=20 * uu)
            pk = np.where(np.isfinite(tf), 1.001 * tf, uu)
            o100 = x32.run(P, Y, pk, ncyc=100, stop_conv=False, D0=Y[:, 3])
            o400 = x32.run(P, Y, pk, ncyc=400, stop_conv=False, D0=Y[:, 3])
            s100, s400 = classify(o100), classify(o400)
            for i in range(len(d)):
                rows.append(dict(eps=eps, months=m, set_id=d.set_id[i], ok=bool(ok[i]), phi_entry=phi[i], thr_100=tf[i] / uu[i],
                                 state_100=s100[i], D_100=o100[i, 3], state_400=s400[i], D_400=o400[i, 3],
                                 first_persistent=o400[i, 7]))
            g = pd.DataFrame(rows); g = g[(g.eps == eps) & (g.months == m) & g.ok & np.isfinite(g.thr_100)]
            print(f"  eps {eps} m {m}: n {len(g)}; at recall 100 {g.state_100.value_counts().to_dict()}; "
                  f"at recall 400 {g.state_400.value_counts().to_dict()}")
    # never-inflamed contrast at eps = 0.01
    d, P = x32.build(SETS, [('eps0.01', 0., None, 0.01)], r=1.0, delta=0.001)
    uu = d.u_up.values; Y = x32.naive(len(d))
    tf = x32.thr_finite(P, Y, 0.8 * uu, 2.0 * uu, ceil=20 * uu)
    o100 = x32.run(P, Y, 1.001 * tf, ncyc=100, stop_conv=False); o400 = x32.run(P, Y, 1.001 * tf, ncyc=400, stop_conv=False)
    s100, s400 = classify(o100), classify(o400)
    for i in range(len(d)):
        rows.append(dict(eps=0.01, months=np.nan, set_id=d.set_id[i], ok=True, phi_entry=0.0, thr_100=tf[i] / uu[i],
                         state_100=s100[i], D_100=o100[i, 3], state_400=s400[i], D_400=o400[i, 3], first_persistent=o400[i, 7]))
    print(f"  never inflamed eps 0.01: recall 100 {pd.Series(s100).value_counts().to_dict()}; recall 400 {pd.Series(s400).value_counts().to_dict()}")
    df = pd.DataFrame(rows); save(df, "B_post_treatment_mechanism.csv"); return df

def part_C():
    print("\n=== 33C sites not maintained: disease phase at equilibrium (32C) vs 24D induction ===")
    rows = []
    for eps in (0.003, 0.01, 0.03):
        for D0 in (0.0, 0.05, 0.1):
            d, P = x32.build(SETS, [(f'eps{eps}', 0., None, eps)], r=1.0)
            uu = d.u_up.values; N = len(d)
            P0 = P.copy(); P0[:, 8] = 0.0
            for proto in ('equilibrium', 'naive_3_over_eps'):
                if proto == 'equilibrium':
                    y, _ = x32.disease_state(P, uu)
                else:
                    y = x32.batch_const(P0, np.zeros((N, 4)), 1.5 * uu, np.full(N, max(3 / eps, 800.)))[:, :4]
                A_at_tx = y[:, 2] / d.al.values
                y = y.copy(); y[:, 1] = 0.0; y[:, 3] = D0
                o = x32.batch_const(P0, y, np.zeros(N), np.full(N, x32.WEEK)); res = o[:, 0] < 0.5
                o2 = x32.batch_const(P0, o[:, :4].copy(), 0.43 * uu, np.full(N, 12 * x32.UNITS_PER_MONTH))
                rel = res & ~((o2[:, 0] < 0.5) & (o2[:, 4] < 0.5))
                for i in range(N):
                    rows.append(dict(eps=eps, D0=D0, protocol=proto, set_id=d.set_id[i], A_over_alpha_at_treatment=A_at_tx[i],
                                     resolved=bool(res[i]), relapsed=bool(rel[i]), maintained=bool(res[i] and not rel[i])))
            g = pd.DataFrame(rows); g = g[(g.eps == eps) & (g.D0 == D0)]
            print(f"  eps {eps} D0 {D0}: not maintained, equilibrium {int((~g[g.protocol=='equilibrium'].maintained).sum())}, "
                  f"24D induction {int((~g[g.protocol!='equilibrium'].maintained).sum())}; not resolved (equilibrium) "
                  f"{int((~g[g.protocol=='equilibrium'].resolved).sum())}")
    df = pd.DataFrame(rows); save(df, "C_not_maintained.csv"); return df

def part_D():
    print("\n=== 33D reference trajectories at p_I, eps = 0.001 ===")
    ref = SETS[SETS.set_id == 0].iloc[0]
    rows = []
    for A0 in (0.45, 0.50):
        for delta in (0.001, 0.0):
            P = x32.pvec(R['n'], R['q'], R['K'], R['th0'], R['al'], 0.001, 0.0, 1.0, delta)
            y = np.array([[0., 0., A0, 0.]])
            for k in range(1, NREC + 1):
                o = x32.run(P, y, ref.p_I, ncyc=1, stop_conv=False)
                rows.append(dict(A0=A0, delta=delta, recall=k, H_max=o[0, 9], H_min=o[0, 10], A=o[0, 2], D=o[0, 3]))
                y = np.array([[o[0, 0], o[0, 1], o[0, 2], o[0, 3]]])
    df = pd.DataFrame(rows); save(df, "D_reference_trajectories.csv")
    for (a0, de), g in df.groupby(['A0', 'delta']):
        print(f"  A0 {a0} delta {de}: D@100 {g[g.recall==100].D.iloc[0]:.4f}, D@350 {g.D.iloc[-1]:.4f}, maxH last {g.H_max.iloc[-1]:.3f}, minH last {g.H_min.iloc[-1]:.3f}")
    return df

def part_E():
    print("\n=== 33E instant reference host ===")
    Pi = x32.pvec(R['n'], R['q'], R['K'], R['th0'], R['al'], 0.0, 1.0, 1.0, 0.0)
    rows = []
    for p in (0.56, 0.575, 0.62):
        o = x32.run(Pi, np.zeros((1, 4)), p, ncyc=50, stop_conv=False)[0]
        rows.append(dict(kind='recalls', p=p, first_inflamed_recall=o[5], first_persistent_interval=o[7]))
        print(f"  p {p}: first inflamed recall {o[5]:.0f}, first interval with H > 0.5 throughout {o[7]:.0f}")
    def Pmap(x, p):
        return x32.run(Pi, np.array([[x[0], x[1], R['al'] * x[0], 0.]]), p, ncyc=1, stop_conv=False)[0, :2]
    def lowfp(p):
        x = x32.run(Pi, np.zeros((1, 4)), p, ncyc=20000, stop_conv=True)[0, :2].copy()
        for _ in range(30):
            f0 = Pmap(x, p) - x; J = np.zeros((2, 2)); h = 1e-8
            for i in range(2):
                dx = np.zeros(2); dx[i] = h; J[:, i] = (Pmap(x + dx, p) - x - dx - f0) / h
            st = np.linalg.solve(J, -f0); x = x + st
            if np.max(np.abs(st)) < 1e-13: break
        J = np.zeros((2, 2)); f0 = Pmap(x, p); h = 1e-8
        for i in range(2):
            dx = np.zeros(2); dx[i] = h; J[:, i] = (Pmap(x + dx, p) - f0) / h
        return x, float(np.max(np.abs(np.linalg.eigvals(J)))), float(np.max(np.abs(Pmap(x, p) - x)))
    lo, hi = 0.4953, 0.4954
    for _ in range(34):
        m = 0.5 * (lo + hi)
        if x32.run(Pi, np.zeros((1, 4)), m, ncyc=20000)[0, 10] > 0.5: hi = m
        else: lo = m
    print(f"  threshold (naive start): {hi:.10f}")
    for p in (0.4953, 0.49539, 0.495390005, lo):
        x, mu, res = lowfp(p)
        rows.append(dict(kind='multiplier', p=p, H_recall=x[0], M_recall=x[1], leading_multiplier=mu, residual=res))
        print(f"  p {p:.10f}: low orbit H at recall {x[0]:.5f}; leading multiplier {mu:.4f}; residual {res:.1e}")
    hi_start = x32.run(Pi, np.array([[1., 1., 1., 0.]]), 0.4953, ncyc=3000)[0]
    lo_start = x32.run(Pi, np.zeros((1, 4)), 0.4953, ncyc=3000)[0]
    print(f"  bistability at 0.4953: min H last interval {lo_start[10]:.3f} (naive) vs {hi_start[10]:.3f} (inflamed start)")
    rows.append(dict(kind='bistability', p=0.4953, minH_naive=lo_start[10], minH_inflamed=hi_start[10], threshold=hi))
    df = pd.DataFrame(rows); save(df, "E_instant_host.csv"); return df

def part_G():
    print("\n=== 33G sensitivity of 33B to the plaque peak (offset above each site's own threshold) ===")
    MB = pd.read_csv(os.path.join(OUT, "B_post_treatment_mechanism.csv"))
    rows = []
    for eps in (0.003, 0.01, 0.03):
        for m in (0, 1, 3, 6, 12):
            d, P = x32.build(SETS, [(f'eps{eps}', 0., None, eps)], r=1.0, delta=0.001)
            uu = d.u_up.values
            Y, ok, Adis, phi = x32.history_entry(P, uu, m)
            b = MB[(MB.eps == eps) & (MB.months == m)].set_index('set_id').reindex(d.set_id)
            tf = b.thr_100.values * uu; use = ok & np.isfinite(tf)
            for off in (1.001, 1.01, 1.05):
                pk = np.where(use, off * tf, uu)
                o100 = x32.run(P, Y, pk, ncyc=100, stop_conv=False, D0=Y[:, 3])
                st = classify(o100)
                for i in np.where(use)[0]:
                    rows.append(dict(eps=eps, months=m, offset=off, set_id=d.set_id[i], state_100=st[i], D_100=o100[i, 3]))
            g = pd.DataFrame(rows); g = g[(g.eps == eps) & (g.months == m)]
            print(f"  eps {eps} m {m}: recovered after loss " + ", ".join(
                f"{(o - 1) * 100:g}%: {int((g[g.offset == o].state_100 == 'recovered').sum())}/{int((g.offset == o).sum())}" for o in (1.001, 1.01, 1.05)))
    df = pd.DataFrame(rows); save(df, "G_peak_offset_sensitivity.csv"); return df

def part_H():
    print("\n=== 33H finite duration of inflammation before therapy ===")
    rows = []
    hosts = (("instant", 1.0, 0.0), ("eps0.003", 0.0, 0.003), ("eps0.01", 0.0, 0.01))
    for L in (None, 216, 432, 864):
        for name, inst, eps in hosts:
            d, P = x32.build(SETS, [(name, inst, None, eps)], r=1.0, delta=0.001)
            uu = d.u_up.values; N = len(d); P0 = P.copy(); P0[:, 8] = 0.0
            if L is None:
                y, _ = x32.disease_state(P, uu)            # established lesion at its inflamed equilibrium
            else:                                         # naive start, L units at 1.5 u_up, D held at 0
                y = x32.batch_const(P0, np.zeros((N, 4)), 1.5 * uu, np.full(N, float(L)))[:, :4]
            Htx, Atx = y[:, 0].copy(), y[:, 2].copy()
            y = y.copy(); y[:, 1] = 0.0; y[:, 3] = 0.0
            o = x32.batch_const(P0, y, np.zeros(N), np.full(N, x32.WEEK)); ok = o[:, 0] < 0.5
            Y = o[:, :4].copy()
            tf = x32.thr_finite(P, Y, 0.3 * uu, 2.0 * uu, D0=Y[:, 3], ceil=20 * uu)
            for i in range(N):
                rows.append(dict(L=-1 if L is None else L, host=name, set_id=d.set_id[i], ok=bool(ok[i]), H_tx=Htx[i],
                                 A_tx_over_alpha=Atx[i] / d.al.values[i], thr_100=tf[i] / uu[i]))
        g = pd.DataFrame(rows); g = g[g.L == (-1 if L is None else L)]
        w = g.pivot(index="set_id", columns="host", values="thr_100"); okk = g.groupby("set_id").ok.all()
        for e in ("eps0.003", "eps0.01"):
            m = (w[e] / w["instant"])[okk]
            print(f"  L {L}: {e} A/alpha at treatment {g[g.host == e].A_tx_over_alpha.median():.3f}; n {int(okk.sum())}; "
                  f"margin median {m.median():.3f}; below 1 in {(m < 1).sum()}")
    df = pd.DataFrame(rows); save(df, "H_disease_duration.csv"); return df

def cohort_24D():
    """the 200 sets eligible at every entry time (24D, eps = 0.01, D0 = 0, r = 1, T = 60) and their margins"""
    h = rd("e24", "D1_history_all.csv")
    g = h[(h.r == 1) & (h["T"] == 60) & (h.D0_target == 0)]
    sl = g[np.isclose(g.eps, 0.01)]; ins = g[g.host == "instant"]
    mt = sl.pivot_table(index="set_id", columns="months", values="maintained", aggfunc="first").astype(bool).all(axis=1)
    ts = sl.pivot_table(index="set_id", columns="months", values="threshold")
    ti = ins.pivot_table(index="set_id", columns="months", values="threshold")
    coh = mt[mt].index.intersection(ts.dropna().index).intersection(ti.dropna().index)
    return h, sl, ins, coh, ts, ti

def part_I():
    print("\n=== 33I finite comparator (eps 0.01 vs 0.03), lower-fold subgroups, recall-4 loss ===")
    h, sl, ins, coh, ts, ti = cohort_24D()
    rows = []
    naive = {}
    for eps in (0.01, 0.03):
        d, P = x32.build(SETS, [(f'eps{eps}', 0., None, eps)], r=1.0, delta=0.001); uu = d.u_up.values
        naive[eps] = pd.Series(x32.thr_finite(P, np.zeros((len(d), 4)), 0.5 * uu, 2.5 * uu, D0=np.zeros(len(d)),
                                              ceil=20 * uu) / uu, index=d.set_id.values)
    r = (naive[0.01] / naive[0.03]).reindex(coh)
    rows.append(dict(comparison="eps0.01/eps0.03", entry="never inflamed", n=len(r), median=r.median(), slower_higher=int((r > 1).sum())))
    B = pd.read_csv(os.path.join(OUT, "B_post_treatment_mechanism.csv"))
    t = B[B.ok & np.isfinite(B.thr_100)].pivot_table(index="set_id", columns=["eps", "months"], values="thr_100")
    for m in (0, 1, 3, 6, 12):
        q = (t[(0.01, m)] / t[(0.03, m)]).reindex(coh).dropna()
        rows.append(dict(comparison="eps0.01/eps0.03", entry=f"{m} months", n=len(q), median=q.median(), slower_higher=int((q > 1).sum())))
    M = (ts / ti).loc[coh]; fr = h.drop_duplicates("set_id").set_index("set_id").fold_ratio
    for lab, idx in (("u_down > 0", fr.loc[coh] > 0), ("u_down < 0", fr.loc[coh] < 0)):
        m = M[idx.values]
        for mo in (0, 12):
            rows.append(dict(comparison=f"eps0.01/instant, {lab}", entry=f"{mo} months", n=len(m), median=m[mo].median(),
                             slower_higher=int((m[mo] > 1).sum())))
    a = sl.pivot_table(index="set_id", columns="months", values="new_loss_4").loc[coh]
    b = ins.pivot_table(index="set_id", columns="months", values="new_loss_4").loc[coh]
    for mo in (0, 6):
        rows.append(dict(comparison="recall-4 loss, eps0.01 > instant", entry=f"{mo} months", n=len(coh), median=np.nan,
                         slower_higher=int((a[mo] > b[mo]).sum())))
    df = pd.DataFrame(rows); print(df.to_string(index=False))
    print(f"  sets with u_down < 0 among {len(SETS)}: {int((SETS.fold_ratio < 0).sum())}")
    save(df, "I_comparators_and_subgroups.csv"); return df

def part_F():
    print("\n=== 33F panel margins: converged vs flagged ===")
    B = rd("e32", "B_panel_memory_interval.csv")
    print("  columns:", list(B.columns))
    return B

if __name__ == "__main__":
    parts = os.environ.get("X33_PARTS", "EDCABGHIF")
    t0 = time.time()
    for p in parts:
        t1 = time.time(); globals()[f"part_{p}"](); print(f"  part {p}: {time.time() - t1:.0f} s")
    print(f"total {time.time() - t0:.0f} s")
