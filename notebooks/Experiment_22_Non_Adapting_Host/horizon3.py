"""Horizon x3 check of the 21B cells with damage margin < 1.05 (review item N10).
Usage: python horizon3.py DATA_ROOT OUT.csv CORE.py DAMAGE.py [T]"""
import sys, numpy as np, pandas as pd, glob
import periomemory as pm
from periomemory import Model
D = sys.argv[1]; OUTF = sys.argv[2]  # D = data root (e18s and e21 below it)
exec(open(sys.argv[3]).read().split("def periodic_low")[0])          # as_arrays and helpers from the Exp 18 core
T = 60.0; GAMMA = 0.8; HD = 0.8; DELTA = 0.001; D_TOL = 0.01; CEIL = 20.0
src = open(sys.argv[4]).read()
exec(src[src.index("def damage_threshold"):src.index("def sim_threshold_cut")].replace("ncyc=NCYC_B, iters=ITERS_B", "ncyc=100, iters=26"))
rd = lambda n: pd.read_csv(glob.glob(f"{D}/**/{n}", recursive=True)[0])
B = rd("B1_eps_T_map.csv"); A = rd("A1_unfiltered.csv"); C = rd("C1_sample_thresholds_completed.csv")
P = pd.concat([C[["set_id", "n", "q", "K", "th0", "a"]], A[["set_id", "n", "q", "K", "th0", "a"]]]).drop_duplicates("set_id").set_index("set_id")
low = B[B.damage_margin < 1.05].copy()
if len(sys.argv) > 5:
    low = low[low["T"] == float(sys.argv[5])]
rows = []
for Tb, g in low.groupby("T"):
    ncyc = int(g.ncyc.iloc[0]) * 3
    pr = {k: P.loc[g.set_id, k].values.astype(float) for k in ("n", "q", "K", "th0", "a")}; pr["r"] = np.ones(len(g))
    u = g.u_up.values
    dm = damage_threshold(pr, False, g.eps.values, 0.3 * u, CEIL * u, ncyc=ncyc, T=Tb)
    di = damage_threshold(pr, True, 0.1, 0.3 * u, CEIL * u, ncyc=ncyc, T=Tb)
    rows.append(g.assign(ncyc3=ncyc, damage_mem3=dm, damage_instant3=di, damage_margin3=dm / di))
    rows[-1].to_csv(OUTF.replace(".csv", f"_T{int(Tb)}.csv"), index=False)
    print(f"T = {Tb:g}: done ({len(g)} cells, {ncyc} cycles)", flush=True)
out = pd.concat(rows); out.to_csv(OUTF, index=False)
print(out[["set_id", "eps", "T", "damage_margin", "damage_margin3"]].to_string())
print("min margin at x3 horizon:", out.damage_margin3.min())
