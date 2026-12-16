"""Re-derive every value of numbers_ledger_x32.csv from the Experiment 32 exports.

Usage:
    python -I scripts/build_ledger_x32.py X32_DIR K_DIR LEDGER_CSV [--check]

X32_DIR  unzipped Experiment_32_Theory_Revision_EXPORT (parts A-G)
K_DIR    unzipped Experiment_32K_EXPORT (part K)
LEDGER   scripts/numbers_ledger_x32.csv

Without --check the script prints each ledger item with the value it re-derives. With --check it compares
each re-derived value, as formatted text, with the `value` column of the ledger and exits with status 1 if
any differs. Margins are a threshold of the slowly adapting host divided by the instantly adapting host's,
set by set; medians and ranges are taken over sets. Recall k ends recall interval k, counted from 1.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def build(x32, kdir):
    rd = lambda f: pd.read_csv(os.path.join(x32, f))
    F = rd("F_recall_audit.csv").set_index("item")["value"]
    E = rd("E_summary.csv")
    A = rd("A_recall_spacing.csv")
    Bp = rd("B_panel_memory_interval.csv")
    Bm = rd("B_margins_sample.csv")
    C = rd("C_memory_duration.csv")
    D = rd("D_averaged_map_criteria.csv")
    Ks = pd.read_csv(os.path.join(kdir, "K_summary.csv"))
    K = pd.read_csv(os.path.join(kdir, "K_power_law_damage.csv"))
    Kb = pd.read_csv(os.path.join(kdir, "K_burden_below_tolerance.csv"))

    i = lambda k: f"{F[k]:.0f}"
    v = []

    # ---- F: recall audit
    v.append(" / ".join(i(f"ref p0.575 first {w}") for w in ("inflamed recall", "damaging recall", "persistent interval")))
    v.append(i("ref p0.575 r1 none first D>0.01"))
    a, b = F["ref p0.575 r1 none first persistent"], F["ref p0.575 r1 debride first persistent"]
    v.append(f"{a:.0f} / {b:.0f} (delay {b - a:.0f})")
    v.append(f"{F['ref p0.575 r1 none D at recall 100']:.2f} / {F['ref p0.575 r1 debride D at recall 100']:.2f}")
    a, b = F["ref p0.62 r0.03 none first D>0.01"], F["ref p0.62 r0.03 debride first D>0.01"]
    v.append(f"{a:.0f} / {b:.0f} (delay {b - a:.0f})")
    v.append(f"{F['ref p0.62 r0.03 none D at recall 150']:.2f} / {F['ref p0.62 r0.03 debride D at recall 150']:.2f}")
    for k in ("23A slow r1 none median first D>0.01", "23A slow r1 none median first persistent",
              "23A slow r1 debride median first persistent", "23A instant r1 debride median first persistent",
              "23A slow r1 debride median first D>0.15", "23A slow r1 none median first D>0.15",
              "23A slow r0.03 debride n with D>0.01 by 300", "23A slow r0.03 debride median first D>0.01",
              "23A r1 debride: median first recall slow D > instant D"):
        v.append(f"{F[k]:.1f}")
    v.append(i("23A r1 debride: sets slow D > instant D at recall 100"))

    # ---- E: 24C with a matched debridement schedule
    e = E.set_index(["r", "rule"])
    g = lambda r_, rule: "/".join(f"{e.loc[(r_, rule), c]:.0f}" for c in ("slow_gt_40", "slow_gt_100", "slow_gt_150"))
    v.append(g(1.0, "inflamed") + (" both" if g(1.0, "inflamed") == g(1.0, "every") else f" / {g(1.0, 'every')}"))
    v.append(f"{g(0.03, 'inflamed')} / {g(0.03, 'every')}")
    v.append(f"{e.loc[(1.0, 'inflamed'), 'med_ndeb_slow']:.0f} / {e.loc[(1.0, 'inflamed'), 'med_ndeb_inst']:.0f}")

    # ---- A: recall spacing at a matched plaque profile (kT = 3), 12-set panel
    a3 = A[A.kT == 3.0].assign(rel=lambda d: d.damage_asym / d.u_up)
    TT = (10.0, 30.0, 60.0, 120.0)
    med = lambda d, h: " / ".join(f"{d[(d.host == h) & (d['T'] == t)].rel.median():.3f}" for t in TT)

    def change(h):
        w = a3[a3.host == h].pivot(index="set_id", columns="T", values="damage_asym")
        c = 100 * (w[120.0] / w[30.0] - 1)
        return f"{c.median():.1f}% ({c.min():.1f} to {c.max():.1f}%)"

    v += [med(a3, "eps0.01"), change("eps0.01"), med(a3, "instant"), change("instant")]

    # ---- B: panel at fixed regrowth rate; sample and grid margins
    bp = Bp.assign(rel=lambda d: d.damage_asym / d.u_up)
    v += [med(bp, "eps0.01"), med(bp, "instant")]
    wa = a3.pivot_table(index=["T", "set_id"], columns="host", values="damage_asym")
    ma = (wa["eps0.01"] / wa["instant"]).groupby(level="T").median()
    v.append(" / ".join(f"{ma[t]:.3f}" for t in TT))
    for src in ("18C", "18D"):
        m = Bm[Bm.source == src].damage_asym
        v.append(f"{m.min():.3f} / {m.median():.3f} / {m.max():.3f}")
    fin = [c for c in Bm.columns if c.startswith("damage_d")]
    v.append(f"{np.abs(Bm[fin].sub(Bm.damage_asym, axis=0)).max().max():.4f}")
    wp = bp.pivot_table(index=["T", "set_id"], columns="host", values="damage_asym")
    eps_hosts = ["eps0.001", "eps0.003", "eps0.01", "eps0.03", "eps0.1", "eps0.3"]
    mp = wp[eps_hosts].div(wp["instant"], axis=0)
    st = mp.stack()
    v.append(f"{int((st < 1).sum())} of {st.size}; min {st.min():.3f}")
    m60 = mp.loc[60.0].median()
    v.append(" / ".join(f"{m60[h]:.3f}" for h in eps_hosts))
    mt = mp.groupby(level="T").median()
    v.append(", ".join(f"T={t:.0f}: {mt.loc[t].idxmax()} ({mt.loc[t].max():.3f})" for t in (10.0, 20.0, 30.0, 40.0)))
    v.append(f"{int(Bp.asym_unconverged.sum())}")

    # ---- D: averaged map
    for eps in ("0.001", "0.003", "0.01", "0.03"):
        # medians over every set with a value (at eps 0.03 the map gives 240, the simulation 214);
        # error and Spearman over the sets with both
        mall, sall = D[f"phi_map_eps{eps}"], D[f"phi_sim_eps{eps}"]
        d = D[[f"phi_map_eps{eps}", f"phi_sim_eps{eps}"]].dropna()
        mp_, ms_ = d.iloc[:, 0], d.iloc[:, 1]
        v.append(f"{mall.median():.3f} vs {sall.median():.3f}; {(mp_ - ms_).median():.3f}; "
                 f"rho {spearmanr(mp_, ms_).statistic:.3f} (n {len(d)})")
    for eps in ("0.003", "0.01", "0.03"):
        v.append(f"{D[f'months_map_eps{eps}'].median():.1f} vs {D[f'months_sim_eps{eps}'].median():.1f}")
    v.append(f"{int((D.A_d < D.A_s).sum())} of {len(D)} sets")
    q = D.phi_damage_limit.quantile([0.25, 0.5, 0.75])
    v.append(f"{q[0.5]:.3f} ({q[0.25]:.3f}-{q[0.75]:.3f})")

    # ---- K: power-law damage
    ks = Ks.set_index("law")
    v.append(" / ".join(f"p{l:g}: {ks.loc[l, 'median']:.4f}" for l in ks.index))
    wk = K.pivot_table(index=["law", "set_id"], columns="host", values="damage_100")
    mk = wk["eps0.01"] / wk["instant"]
    v.append(f"{int((mk < 1).sum())} of {mk.size}; min {mk.min():.5f}")
    kb = Kb[Kb.frac_fold == 0.9].groupby("law").ratio.median()
    v.append(" / ".join(f"{kb[l]:.4f}" for l in (0.5, 1.0, 2.0, 4.0)))
    v.append(f"{int((Kb.ratio > 1).sum())} of {len(Kb)}")

    # ---- C: memory duration as the axis
    def cm(start, r_, h, months=None):
        d = C[(C.start == start) & (C.r == r_)]
        inst = d[(d.host == "instant") & ((d.months == 0) if start == "therapy" else True)].set_index("set_id").damage_asym
        x = d[d.host == h]
        if months is not None:
            x = x[x.months == months]
        return (x.set_index("set_id").damage_asym / inst).dropna()

    ladder = ["eps0.3", "eps0.1", "eps0.03", "eps0.01", "eps0.003", "eps0.001"]
    for r_ in (1.0, 0.03):
        v.append(" / ".join(f"{cm('never', r_, h).median():.3f}" for h in ladder)
                 + f"; alpha0 {cm('never', r_, 'alpha0').median():.3f}")
    MM = (0, 1, 3, 6, 12)
    for h in ("eps0.03", "eps0.01", "eps0.003"):
        v.append(" / ".join(f"{cm('therapy', 1.0, h, m).median():.3f}" for m in MM))
    hi = [{round(cm("therapy", 1.0, h, m).median(), 3) for m in MM} for h in ("eps0.1", "eps0.3")]
    v.append(" and ".join(f"{list(s)[0]:.3f}" for s in hi) + (" (no history cost)" if all(len(s) == 1 for s in hi) else " (varies)"))
    v.append(", ".join(f"{int((x < 1).sum())}/{len(x)}" for x in (cm("therapy", 1.0, "eps0.01", m) for m in MM)))

    def relapse(r_, h, m):   # sets with no resolved post-therapy threshold, out of all sets
        x = C[(C.start == "therapy") & (C.r == r_) & (C.host == h) & (C.months == m)]
        return 100 * x.damage_asym.isna().mean()

    v.append(" / ".join(f"{relapse(1.0, h, 1):.1f}%" for h in ladder[:5]))
    v.append(" / ".join(f"{relapse(0.03, h, 12):.1f}%" for h in ("eps0.01", "eps0.003")))
    v.append(" / ".join(pd.Series({h: cm("therapy", 1.0, h, m).median() for h in ladder[:5]}).idxmax() for m in MM))
    t0 = C[(C.start == "therapy") & (C.r == 1.0) & (C.months == 0)]
    pe = t0.groupby("host").phi_entry.median()
    v.append(" / ".join(f"{pe[h]:.3f}" for h in ladder[:5]) + f"; {pe['instant']:.3f}")
    return v


def main():
    x32, kdir, ledger = sys.argv[1:4]
    led = pd.read_csv(ledger)
    vals = build(x32, kdir)
    if len(vals) != len(led):
        sys.exit(f"built {len(vals)} values for {len(led)} ledger rows")
    bad = 0
    for item, want, got in zip(led["item"], led["value"].astype(str), vals):
        ok = want.strip() == got.strip()
        bad += not ok
        print(f"[{'ok' if ok else 'DIFF'}] {item}: {got}" + ("" if ok else f"   (ledger: {want})"))
    print(f"{len(vals) - bad} of {len(vals)} values match the ledger")
    if "--check" in sys.argv and bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
