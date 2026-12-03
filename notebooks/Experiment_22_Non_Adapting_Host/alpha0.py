"""Non-adapting host (alpha = 0) under periodic cleaning, on the Experiment 21B panel x recall intervals.
Entrapment threshold (H > 0.5 throughout each of the last 3 of 15 intervals, naive start) and damage-tolerated peak
(D > 0.01 after the 21B horizon, gamma = 0.8, delta = 0.001, h_D = 0.8), compared with the memory host (eps = 0.01) and
the instant host of 21B. Usage: python alpha0.py DATA_ROOT OUT.csv CORE.py DAMAGE.py"""
import sys, glob, numpy as np, pandas as pd
import periomemory as pm
from periomemory import Model
D, OUTF = sys.argv[1], sys.argv[2]
T = 60.0; GAMMA = 0.8; HD = 0.8; DELTA = 0.001; D_TOL = 0.01; CEIL = 20.0
exec(open(sys.argv[3]).read())
src = open(sys.argv[4]).read()
exec(src[src.index("def damage_threshold"):src.index("def rep(")].replace("ncyc=NCYC_B, iters=ITERS_B", "ncyc=100, iters=26"))
rd = lambda n: pd.read_csv(glob.glob(f"{D}/**/{n}", recursive=True)[0])
B = rd("B1_eps_T_map.csv"); A = rd("A1_unfiltered.csv"); C = rd("C1_sample_thresholds_completed.csv")
P = pd.concat([C[["set_id", "n", "q", "K", "th0", "a"]], A[["set_id", "n", "q", "K", "th0", "a"]]]).drop_duplicates("set_id").set_index("set_id")
ref = B[np.isclose(B.eps, 0.01)][["set_id", "fold_ratio", "u_up", "T", "ncyc", "p_fold", "damage_mem", "damage_instant"]]
rows = []
for Tb, g in ref.groupby("T"):
    pr = {k: P.loc[g.set_id, k].values.astype(float) for k in ("n", "q", "K", "th0")}
    pr["a"] = np.zeros(len(g)); pr["r"] = np.ones(len(g)); u = g.u_up.values
    f0 = [pm.folds(dict(n=pr["n"][i], q=pr["q"][i], K=pr["K"][i], th0=pr["th0"][i], r=1.0, a=0.0)) for i in range(len(g))]
    ent = sim_threshold(dict(pr, eps=np.full(len(g), 0.1)), True, Tb, 0.3 * u, CEIL * u, 15, 30)
    dmg = damage_threshold(pr, True, 0.1, 0.3 * u, CEIL * u, ncyc=int(g.ncyc.iloc[0]), T=Tb)
    rows.append(g.assign(u_up_alpha0=[f[1] if f is not None else np.nan for f in f0],
                         u_down_alpha0=[f[3] if f is not None else np.nan for f in f0],
                         entrapment_alpha0=ent, damage_alpha0=dmg))
    print(f"T = {Tb:g} done", flush=True)
out = pd.concat(rows, ignore_index=True)
out["damage_mem_over_alpha0"] = out.damage_mem / out.damage_alpha0
out["damage_instant_over_alpha0"] = out.damage_instant / out.damage_alpha0
out.to_csv(OUTF, index=False)
print(out[["set_id", "T", "u_up", "u_up_alpha0", "entrapment_alpha0", "damage_alpha0", "damage_mem", "damage_instant", "damage_mem_over_alpha0"]].round(4).to_string())
