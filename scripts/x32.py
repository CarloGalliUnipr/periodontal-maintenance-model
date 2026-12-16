"""Experiment 32: Paper B, theory revision (J Theor Biol).

Model (Paper B, Eqs. S1-S5): dH/dt = -H + F(M+u; th0 e^-A); dM/dt = r(-M + G(H) + gamma D);
dA/dt = eps(alpha H - A) (instant host: A = alpha H at all times); dD/dt = delta [H - hD]+ (1 - D).
Plaque regrows as u = umax(1 - exp(-k tau)) within each recall interval and is removed at each recall.
RK4, dt = 0.1, plaque at stage points, removal at step boundaries (as in Experiments 18-25).

Parts (set X32_PARTS, e.g. "FEA"; X32_QUICK=1 runs a small test version):
  F  recall-number audit (reference sequence; 23A on the 35 recurrent sets), one convention: recall k ends interval k, k from 1
  E  matched debridement schedule for 24C (debridement at every recall in both hosts), for the deposit
  A  recall spacing at a matched plaque profile (kT = 3 and 1.5), 12-set panel; entrapment and asymptotic damage thresholds
  B  asymptotic damage threshold against finite-horizon thresholds (delta, horizon); margins on 240 sets + 242 grid; panel x memory
  C  memory duration as the axis: thresholds for eps 0.3-0.003, instant, alpha = 0; never inflamed and after therapy (0-12 months)
  D  basin criterion of the averaged (reduced) map: predicted against simulated crossover (phi*) and its timing
  G  condition for the recurrent pattern: 301 sampled sets (incl. the 61 excluded) x r; entrapment margin at slow recolonization
  K  power-law damage dD/dt = delta_law H^p (1 - D), p 0.5-4, calibrated to the established lesion: sign of the damage margin
Inputs: the Experiment 18S and 20 exports (folders or zips) in IN_DIR.
"""
import numpy as np, pandas as pd, os, io, json, time, zipfile, glob
from numba import njit, prange

QUICK = os.environ.get("X32_QUICK", "0") == "1"
PARTS = os.environ.get("X32_PARTS", "FEABCDGK")
IN_DIR = os.environ.get("X32_IN", ".")
OUT = os.environ.get("X32_OUT", "Experiment_32_Theory_Revision_EXPORT" + ("_QUICK" if QUICK else ""))
os.makedirs(OUT, exist_ok=True)
GAM, HD, DT = 0.8, 0.8, 0.1
DAYS_PER_UNIT = 100 / 60
UNITS_PER_MONTH = 30.44 / DAYS_PER_UNIT
WEEK = 7 / DAYS_PER_UNIT
REF = dict(n=4., q=4., K=.9, th0=.8, al=1.)
CHECKS = []

def check(name, value, target, tol):
    ok = bool(np.isfinite(value) and abs(value - target) <= tol)
    CHECKS.append(dict(check=name, value=value, target=target, tol=tol, ok=ok))
    print(f"  [{'ok' if ok else 'FAIL'}] {name}: {value:.6g} (target {target:.6g} +/- {tol:g})")
    return ok

# ------------------------------------------------------------------ model core
# parameter vector: 0 n, 1 q, 2 lnK, 3 lnth0, 4 alpha, 5 eps, 6 inst, 7 r, 8 delta, 9 law (0 thresholded; p > 0: delta H^p)
@njit(cache=True)
def _rhs(H, M, A, D, u, p):
    Aeff = p[4] * H if p[6] > 0.5 else A
    S = M + u
    if S > 1e-300:
        x = p[0] * (p[3] - Aeff - np.log(S))
        x = min(max(x, -60.0), 60.0)
        F = 1.0 / (1.0 + np.exp(x))
    else:
        F = 0.0
    if H > 1e-300:
        y = p[1] * (p[2] - np.log(H))
        y = min(max(y, -60.0), 60.0)
        G = 1.0 / (1.0 + np.exp(y))
    else:
        G = 0.0
    dA = 0.0 if p[6] > 0.5 else p[5] * (p[4] * H - A)
    if p[9] > 0.0:
        dD = p[8] * max(H, 0.0) ** p[9] * (1.0 - D)
    else:
        dD = p[8] * max(H - HD, 0.0) * (1.0 - D)
    return -H + F, p[7] * (-M + G + GAM * D), dA, dD

@njit(cache=True)
def _step(H, M, A, D, u0, uh, u1, p):
    a1, b1, c1, d1 = _rhs(H, M, A, D, u0, p)
    a2, b2, c2, d2 = _rhs(H + .5*DT*a1, M + .5*DT*b1, A + .5*DT*c1, D + .5*DT*d1, uh, p)
    a3, b3, c3, d3 = _rhs(H + .5*DT*a2, M + .5*DT*b2, A + .5*DT*c2, D + .5*DT*d2, uh, p)
    a4, b4, c4, d4 = _rhs(H + DT*a3, M + DT*b3, A + DT*c3, D + DT*d3, u1, p)
    return (H + DT/6*(a1 + 2*a2 + 2*a3 + a4), M + DT/6*(b1 + 2*b2 + 2*b3 + b4),
            A + DT/6*(c1 + 2*c2 + 2*c3 + c4), D + DT/6*(d1 + 2*d2 + 2*d3 + d4))

NOUT = 24
@njit(cache=True)
def _cycles(p, y0, umax, k, T, ncyc, rule, frac, stop_loss, stop_conv, D0):
    """Periodic regrowth and removal. rule: 0 none, 1 debride (M -> (1-frac)M) when H > 0.5 at recall, 2 every recall.
    Output: 0-3 final H,M,A,D; 4 first recall with D-D0 > 0.01; 5 first inflamed recall (H>0.5 at recall);
    6 first damaging recall (H>hD at recall); 7 first interval with H>0.5 throughout; 8 debridements;
    9 max H last interval; 10 min H last interval; 11 H at last recall; 12 converged (1/0); 13 recalls run;
    14-16 D at recalls 40, 100, 150; 17 first recall with D-D0 > 0.15; 18 mean H last interval;
    19 first recall at which the attractor is reached (conv); 20 D at recall 30; 21 D at recall 4;
    22 integral of [H - hD]+ dt over the last interval. Recalls from 1."""
    out = np.full(NOUT, -1.0)
    H, M, A, D = y0[0], y0[1], y0[2], y0[3]
    nst = int(round(T / DT))
    E = 1.0 - np.exp(-k * T)
    ndeb = 0.0
    pH, pM, pA = H, M, A
    nconv = 0
    maxH = 0.0; minH = 9.0; sumH = 0.0; dint = 0.0
    kc = 0
    for kc in range(ncyc):
        maxH = 0.0; minH = 9.0; sumH = 0.0; dint = 0.0
        for s in range(nst):
            t0 = s * DT
            u0 = umax * (1.0 - np.exp(-k * t0))
            uh = umax * (1.0 - np.exp(-k * (t0 + .5*DT)))
            u1 = umax * (1.0 - np.exp(-k * (t0 + DT)))
            H, M, A, D = _step(H, M, A, D, u0, uh, u1, p)
            if H > maxH: maxH = H
            if H < minH: minH = H
            sumH += H
            if H > HD: dint += (H - HD) * DT
        rec = kc + 1
        if H > 0.5 and out[5] < 0: out[5] = rec
        if H > HD and out[6] < 0: out[6] = rec
        if minH > 0.5 and out[7] < 0: out[7] = rec
        if D - D0 > 0.01 and out[4] < 0: out[4] = rec
        if D - D0 > 0.15 and out[17] < 0: out[17] = rec
        if rec == 4: out[21] = D
        if rec == 30: out[20] = D
        if rec == 40: out[14] = D
        if rec == 100: out[15] = D
        if rec == 150: out[16] = D
        out[11] = H
        if rule == 2 or (rule == 1 and H > 0.5):
            M = (1.0 - frac) * M
            ndeb += 1.0
        if stop_loss and out[4] > 0:
            break
        # convergence of the recall-to-recall map (removal state); D must not be moving
        dif = max(abs(H - pH), abs(M - pM), abs(A - pA))
        if dif < 1e-11 and (p[8] == 0.0 or maxH <= HD):
            nconv += 1
        else:
            nconv = 0
        pH, pM, pA = H, M, A
        if nconv >= 3:
            out[12] = 1.0
            out[19] = rec
            if stop_conv:
                break
    if out[12] < 0: out[12] = 0.0
    out[0], out[1], out[2], out[3] = H, M, A, D
    out[8] = ndeb; out[9] = maxH; out[10] = minH; out[18] = sumH / nst; out[22] = dint
    out[13] = kc + 1
    return out

@njit(parallel=True, cache=True)
def batch_cycles(P, Y0, UMAX, K, TT, NC, RULE, FRAC, stop_loss, stop_conv, D0):
    N = P.shape[0]
    res = np.empty((N, NOUT))
    for i in prange(N):
        res[i] = _cycles(P[i], Y0[i], UMAX[i], K[i], TT[i], NC[i], RULE[i], FRAC[i], stop_loss, stop_conv, D0[i])
    return res

@njit(cache=True)
def _const(p, y0, u, tmax):
    H, M, A, D = y0[0], y0[1], y0[2], y0[3]
    n = int(round(tmax / DT))
    mx = H
    for s in range(n):
        H, M, A, D = _step(H, M, A, D, u, u, u, p)
        if H > mx: mx = H
    return np.array([H, M, A, D, mx])

@njit(parallel=True, cache=True)
def batch_const(P, Y0, U, TMAX):
    N = P.shape[0]
    res = np.empty((N, 5))
    for i in prange(N):
        res[i] = _const(P[i], Y0[i], U[i], TMAX[i])
    return res

# ------------------------------------------------------------------ helpers
def pvec(n, q, K, th0, al, eps, inst, r, delta, law=0.):
    a = [np.atleast_1d(x) for x in np.broadcast_arrays(*[np.asarray(v, float) for v in (n, q, K, th0, al, eps, inst, r, delta, law)])]
    return np.ascontiguousarray(np.stack([a[0], a[1], np.log(a[2]), np.log(a[3]), a[4], a[5], a[6], a[7], a[8], a[9]], axis=1))

def run(P, Y0, peak, T=60., kT=3., ncyc=100, rule=0, frac=1., stop_loss=False, stop_conv=True, D0=None):
    N = P.shape[0]
    T = np.broadcast_to(np.asarray(T, float), (N,)).copy()
    k = np.broadcast_to(np.asarray(kT, float), (N,)) / T
    umax = np.asarray(peak, float) / (1 - np.exp(-k * T))
    NC = np.broadcast_to(np.asarray(ncyc, np.int64), (N,)).copy()
    RU = np.broadcast_to(np.asarray(rule, np.int64), (N,)).copy()
    FR = np.broadcast_to(np.asarray(frac, float), (N,)).copy()
    D0 = np.zeros(N) if D0 is None else np.broadcast_to(np.asarray(D0, float), (N,)).copy()
    return batch_cycles(P, np.ascontiguousarray(Y0, float), umax, np.ascontiguousarray(k), T, NC, RU, FR,
                        stop_loss, stop_conv, D0)

def naive(N):
    return np.zeros((N, 4))

def bisect(fn, lo, hi, iters=16, expand_hi=True, ceil=None):
    """fn(x array) -> bool array 'outcome happens'; monotone in x. Returns the smallest x where it happens.
    lo must not happen; hi must. Points where the bracket fails are returned as nan."""
    lo = np.asarray(lo, float).copy(); hi = np.asarray(hi, float).copy()
    flo = fn(lo)
    if flo.any():
        lo = np.where(flo, lo * 0.5, lo); flo2 = fn(lo); lo = np.where(flo2, np.nan, lo)
    fhi = fn(hi)
    tries = 0
    while expand_hi and (~fhi & np.isfinite(lo)).any() and tries < 6:
        hi = np.where(fhi, hi, hi * 1.6)
        if ceil is not None: hi = np.minimum(hi, ceil)
        fhi = fn(hi); tries += 1
    bad = ~fhi | ~np.isfinite(lo)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        f = fn(np.where(bad, hi, mid))
        hi = np.where(~bad & f, mid, hi)
        lo = np.where(~bad & ~f, mid, lo)
    return np.where(bad, np.nan, hi)

# thresholds -------------------------------------------------------
def thr_finite(P, Y0, lo, hi, T=60., kT=3., ncyc=100, D0=None, iters=16, ceil=None):
    """smallest peak with D - D0 > 0.01 within ncyc recalls (P carries delta)"""
    f = lambda x: run(P, Y0, x, T, kT, ncyc, stop_loss=True, stop_conv=True, D0=D0)[:, 4] > 0
    return bisect(f, lo, hi, iters, ceil=ceil)

def thr_asym(P, Y0, lo, hi, T=60., kT=3., nmax=2000, iters=16, ceil=None, ret_unconv=False):
    """asymptotic damage threshold: smallest peak at which the attractor reached from Y0 (D frozen, delta = 0)
    has H > hD in its last interval."""
    P0 = P.copy(); P0[:, 8] = 0.0
    def f(x):
        o = run(P0, Y0, x, T, kT, nmax, stop_loss=False, stop_conv=True)
        return o[:, 9] > HD
    t = bisect(f, lo, hi, iters, ceil=ceil)
    if not ret_unconv: return t
    # flag thresholds whose sub-threshold run had not settled on an attractor within nmax recalls
    o = run(P0, Y0, np.where(np.isfinite(t), t * 0.999, lo), T, kT, nmax, stop_loss=False, stop_conv=True)
    return t, (o[:, 12] < 0.5) & np.isfinite(t)

def thr_entrap(P, Y0, lo, hi, T=60., kT=3., nmax=2000, iters=16, ceil=None):
    """smallest peak at which the site ends persistently inflamed (H > 0.5 throughout the last interval), delta = 0"""
    P0 = P.copy(); P0[:, 8] = 0.0
    f = lambda x: run(P0, Y0, x, T, kT, nmax, stop_loss=False, stop_conv=True)[:, 10] > 0.5
    return bisect(f, lo, hi, iters, ceil=ceil)

def thr_recall_inflamed(P, Y0, lo, hi, T=60., kT=3., nmax=2000, iters=16, ceil=None):
    """smallest peak at which the attractor is inflamed at recall (H > 0.5 at the last recall), delta = 0"""
    P0 = P.copy(); P0[:, 8] = 0.0
    f = lambda x: run(P0, Y0, x, T, kT, nmax, stop_loss=False, stop_conv=True)[:, 11] > 0.5
    return bisect(f, lo, hi, iters, ceil=ceil)

def static_folds(n, q, K, th0, al):
    """u_up, u_down of u(H) = th0 e^{-al H} (H/(1-H))^{1/n} - G(H) (D = 0)"""
    H = np.linspace(1e-4, 1 - 1e-6, 200001)
    u = th0 * np.exp(-al * H) * (H / (1 - H)) ** (1 / n) - H ** q / (H ** q + K ** q)
    du = np.diff(u)
    sg = np.sign(du)
    idx = np.where(np.diff(sg) != 0)[0]
    if len(idx) < 2: return np.nan, np.nan
    return u[idx[0] + 1], u[idx[1] + 1]

def disease_state(P, uup, tmax=3000.):
    """established lesion at constant plaque 1.5 u_up (delta = 0). Returns state and A_dis = alpha H_dis."""
    P0 = P.copy(); P0[:, 8] = 0.0
    N = P.shape[0]
    Y0 = np.column_stack([np.full(N, .95), np.full(N, .95), P[:, 4] * .95, np.zeros(N)])
    o = batch_const(P0, Y0, 1.5 * np.asarray(uup, float), np.full(N, tmax))
    return o[:, :4], P[:, 4] * o[:, 0]

def history_entry(P, uup, months, D0=0.0):
    """24D protocol: disease at 1.5 u_up, debridement (M = 0), one week plaque-free, recovery at 0.43 u_up for
    `months`. Returns entry state, ok flag (resolved and not relapsed), A_dis, A_entry/A_dis."""
    N = P.shape[0]
    P0 = P.copy(); P0[:, 8] = 0.0
    y, Adis = disease_state(P, uup)
    y[:, 1] = 0.0; y[:, 3] = D0
    o = batch_const(P0, y, np.zeros(N), np.full(N, WEEK))
    ok = o[:, 0] < 0.5
    m = np.broadcast_to(np.asarray(months, float), (N,))
    o2 = batch_const(P0, o[:, :4].copy(), 0.43 * np.asarray(uup, float), m * UNITS_PER_MONTH)
    ok &= (o2[:, 0] < 0.5) & ((o2[:, 4] < 0.5) | (m == 0))
    Y = o2[:, :4].copy()
    inst = P[:, 6] > 0.5
    Aent = np.where(inst, P[:, 4] * Y[:, 0], Y[:, 2])
    return Y, ok, Adis, Aent / np.where(Adis > 0, Adis, 1)

# ------------------------------------------------------------------ inputs
def _reader(name):
    """open an export either as folder or as zip in IN_DIR; returns a function path -> bytes"""
    d = os.path.join(IN_DIR, name)
    if os.path.isdir(d):
        return lambda rel: open(os.path.join(d, rel), 'rb').read()
    zs = sorted(glob.glob(os.path.join(IN_DIR, name + "*.zip")))
    if not zs:
        raise FileNotFoundError(f"{name} (folder or zip) not found in {IN_DIR}")
    zf = zipfile.ZipFile(zs[0])
    def rd(rel):
        for cand in (f"{name}/{rel}", rel):
            if cand in zf.namelist(): return zf.read(cand)
        raise KeyError(rel)
    return rd

def load_inputs():
    r18 = _reader("Experiment_18S_Patch_EXPORT")
    r20 = _reader("Experiment_20_Damage_and_Recolonization_EXPORT")
    c1 = pd.read_csv(io.BytesIO(r18("18S2_completed_tables/C1_sample_thresholds_completed.csv")))
    b1 = pd.read_csv(io.BytesIO(r20("20B_damage_tolerance/B1_damage_tolerance.csv")))
    a2 = pd.read_csv(io.BytesIO(r20("20A_damage_on_orbits/A2_recurrent_sets.csv")))
    return c1, b1, a2

def full_sample():
    """the 300-set Latin hypercube of Experiment 14/18C (seed 20261018), set_id = row + 1, plus the reference (set 0)"""
    from scipy.stats import qmc
    lo = np.array([3, 3, .75, .65, .6]); hi = np.array([5, 5, 1.05, .95, 1.4])
    X = lo + qmc.LatinHypercube(d=5, seed=20261018).random(300) * (hi - lo)
    df = pd.DataFrame(X, columns=['n', 'q', 'K', 'th0', 'a']); df.insert(0, 'set_id', np.arange(1, 301))
    ref = pd.DataFrame([dict(set_id=0, n=4., q=4., K=.9, th0=.8, a=1.)])
    return pd.concat([ref, df], ignore_index=True)

PANEL = [0, 122, 158, 182, 300, 253, 76, 136, 250, 175, 57, 88]   # 12-set panel of Experiments 21B, 22, 25B
EPS_ALL = [0.3, 0.1, 0.03, 0.01, 0.003]

def save(df, name):
    df.to_csv(os.path.join(OUT, name), index=False)
    print(f"  saved {name} ({len(df)} rows)")

def hosts_table(eps_list, inst=True, alpha0=True):
    h = []
    if alpha0: h.append(('alpha0', 1., 0., 0.))
    if inst: h.append(('instant', 1., None, 0.))
    for e in eps_list: h.append((f'eps{e:g}', 0., None, e))
    return h

def build(sets, hosts, r=1.0, delta=0.001):
    """rows = sets x hosts; returns P and a frame describing rows"""
    rows = []
    for _, s in sets.iterrows():
        for name, inst, al, eps in hosts:
            rows.append(dict(set_id=int(s.set_id), host=name, n=s.n, q=s.q, K=s.K, th0=s.th0,
                             al=(s.a if al is None else al), eps=eps, inst=inst, r=r, delta=delta,
                             u_up=s.u_up if 'u_up' in s else np.nan))
    d = pd.DataFrame(rows)
    P = pvec(d.n, d.q, d.K, d.th0, d.al, d.eps, d.inst, d.r, d.delta)
    return d, np.ascontiguousarray(P)

# ================================================================== parts
def part_F(c1, b1, a2):
    print("\n=== 32F recall-number audit ===")
    out = []
    # (a) reference sequence, p = 0.575, eps = 0.01, T = 60
    P = pvec(4, 4, .9, .8, 1., .01, 0, 1., 0.)
    o = run(P, naive(1), [0.575], ncyc=60, stop_conv=False)[0]
    check("F ref first interval persistent (paper 32, 0-based)", o[7], 33, 0)
    out += [dict(item="ref p0.575 first inflamed recall", paper=11, value=o[5]),
            dict(item="ref p0.575 first damaging recall", paper=20, value=o[6]),
            dict(item="ref p0.575 first persistent interval", paper=32, value=o[7])]
    for r, pk, n in ((1., .575, 100), (.03, .62, 150)):
        for rule in (0, 1):
            P = pvec(4, 4, .9, .8, 1., .01, 0, r, .001)
            o = run(P, naive(1), [pk], ncyc=n, rule=rule, stop_conv=False)[0]
            tag = f"ref p{pk} r{r:g} {'debride' if rule else 'none'}"
            out += [dict(item=tag + " first D>0.01", paper=np.nan, value=o[4]),
                    dict(item=tag + " first persistent", paper=np.nan, value=o[7]),
                    dict(item=tag + f" D at recall {n}", paper=np.nan, value=o[15] if n == 100 else o[16])]
    # (b) 23A on the 35 recurrent sets (midpoint peaks of Experiment 20 A2)
    sl = a2[a2.host != 'instant'].drop_duplicates('set_id')
    ids = sl.set_id.values
    par = c1.set_index('set_id').loc[ids]
    pk = sl.peak_recurrent.values
    res = {}
    for host, inst, eps in (('slow', 0, .01), ('instant', 1, 0.)):
        for r in (1., .03):
            for rule in (0, 1):
                P = pvec(par.n.values, par.q.values, par.K.values, par.th0.values, par.a.values, eps, inst, r, .001)
                o = run(P, naive(len(ids)), pk, ncyc=300, rule=rule, stop_conv=False)
                res[(host, r, rule)] = o
    def med(x): x = x[x > 0]; return np.median(x) if len(x) else np.nan
    for (host, r, rule), o in res.items():
        tag = f"23A {host} r{r:g} {'debride' if rule else 'none'}"
        out += [dict(item=tag + " median first D>0.01", paper=np.nan, value=med(o[:, 4])),
                dict(item=tag + " n with D>0.01 by 300", paper=np.nan, value=int((o[:, 4] > 0).sum())),
                dict(item=tag + " n with D>0.01 by 100", paper=np.nan, value=int(((o[:, 4] > 0) & (o[:, 4] <= 100)).sum())),
                dict(item=tag + " median first persistent", paper=np.nan, value=med(o[:, 7])),
                dict(item=tag + " median first D>0.15", paper=np.nan, value=med(o[:, 17])),
                dict(item=tag + " median D100", paper=np.nan, value=np.median(o[:, 15]))]
    check("F 23A slow r1 no debridement: sets losing attachment", sum(res[('slow', 1., 0)][:, 4] > 0), 35, 0)
    check("F 23A slow r0.03 debridement: sets losing attachment by 300", sum(res[('slow', .03, 1)][:, 4] > 0), 11, 0)
    # crossover slow > instant under debridement, r = 1 (per-recall D needed: rerun recording D each recall)
    P_s = pvec(par.n.values, par.q.values, par.K.values, par.th0.values, par.a.values, .01, 0, 1., .001)
    P_i = pvec(par.n.values, par.q.values, par.K.values, par.th0.values, par.a.values, 0., 1, 1., .001)
    Ds, Di = trajectories(P_s, pk, 150, rule=1), trajectories(P_i, pk, 150, rule=1)
    cross = np.array([np.argmax(Ds[:, j] > Di[:, j]) + 1 if (Ds[:, j] > Di[:, j]).any() else -1 for j in range(len(ids))])
    out += [dict(item="23A r1 debride: median first recall slow D > instant D", paper=45, value=med(cross)),
            dict(item="23A r1 debride: sets slow D > instant D at recall 100", paper=31, value=int((Ds[99] > Di[99]).sum()))]
    df = pd.DataFrame(out); save(df, "F_recall_audit.csv"); print(df.to_string())

def trajectories(P, peak, ncyc, rule=0, frac=1., Y0=None, T=60., kT=3.):
    """D at every recall (ncyc x N), by running one recall at a time"""
    N = P.shape[0]
    Y = naive(N) if Y0 is None else Y0.copy()
    Ds = np.zeros((ncyc, N))
    for c in range(ncyc):
        o = run(P, Y, peak, T, kT, 1, rule=rule, frac=frac, stop_conv=False)
        Y = o[:, :4].copy(); Ds[c] = Y[:, 3]
    return Ds

def part_E(c1, b1, a2):
    print("\n=== 32E matched debridement schedule (24C) ===")
    s = b1[b1.source == '18C'].reset_index(drop=True)
    if QUICK: s = s.iloc[:30]
    rows = []
    for r in (1., .03):
        for rule in (0, 1, 2):
            for host, inst, eps in (('slow', 0, .01), ('instant', 1, 0.)):
                P = pvec(s.n, s.q, s.K, s.th0, s.a, eps, inst, r, .001)
                o = run(P, naive(len(s)), 1.1 * s.fold_eps001.values, ncyc=150, rule=rule, stop_conv=False)
                for i in range(len(s)):
                    rows.append(dict(set_id=s.set_id[i], r=r, rule=['none', 'inflamed', 'every'][rule], host=host,
                                     D40=o[i, 14], D100=o[i, 15], D150=o[i, 16], ndeb=o[i, 8]))
    d = pd.DataFrame(rows); save(d, "E_24C_matched_schedule.csv")
    summ = []
    for (r, rule), g in d.groupby(['r', 'rule']):
        a = g[g.host == 'slow'].set_index('set_id'); b = g[g.host == 'instant'].set_index('set_id')
        summ.append(dict(r=r, rule=rule, n=len(a), slow_gt_40=int((a.D40 > b.D40).sum()), slow_gt_100=int((a.D100 > b.D100).sum()),
                         slow_gt_150=int((a.D150 > b.D150).sum()), med_D100_slow=a.D100.median(), med_D100_inst=b.D100.median(),
                         med_ndeb_slow=a.ndeb.median(), med_ndeb_inst=b.ndeb.median()))
    sm = pd.DataFrame(summ); save(sm, "E_summary.csv"); print(sm.to_string())
    if not QUICK:
        x = sm[(sm.r == 1) & (sm.rule == 'inflamed')].iloc[0]
        check("E 24C r1 slow>instant by 100", x.slow_gt_100, 239, 0)
        x = sm[(sm.r == .03) & (sm.rule == 'inflamed')].iloc[0]
        check("E 24C r0.03 slow>instant by 100", x.slow_gt_100, 35, 0)

def part_A(c1, b1, a2):
    print("\n=== 32A recall spacing at a matched plaque profile ===")
    fs = full_sample().set_index('set_id').loc[PANEL].reset_index()
    fs['u_up'] = [static_folds(*fs.loc[i, ['n', 'q', 'K', 'th0', 'a']].values)[0] for i in range(len(fs))]
    Ts = [10., 20., 30., 40., 60., 80., 120.]
    kTs = [3., 1.5]
    if QUICK: Ts = [30., 60.]; fs = fs.iloc[:3]
    hosts = [('instant', 1., None, 0.), ('eps0.01', 0., None, .01), ('eps0.001', 0., None, .001)]
    rows = []
    for kT in kTs:
        for T in Ts:
            d, P = build(fs, hosts)
            Y = naive(len(d)); uu = d.u_up.values
            te = thr_entrap(P, Y, 0.6 * uu, 2.0 * uu, T, kT, nmax=600 if QUICK else 3000, ceil=20 * uu)
            ta, unc = thr_asym(P, Y, 0.6 * uu, 2.0 * uu, T, kT, nmax=600 if QUICK else 3000, ceil=20 * uu, ret_unconv=True)
            tf = thr_finite(P, Y, 0.6 * uu, 2.0 * uu, T, kT, ncyc=max(100, int(np.ceil(6000 / T))), ceil=20 * uu)
            for i in range(len(d)):
                rows.append(dict(kT=kT, T=T, set_id=d.set_id[i], host=d.host[i], u_up=uu[i], entrapment=te[i],
                                 damage_asym=ta[i], damage_6000=tf[i], asym_unconverged=bool(unc[i])))
            print(f"  kT {kT} T {T} done")
    df = pd.DataFrame(rows); save(df, "A_recall_spacing.csv")
    ref = df[(df.set_id == 0) & (df["T"] == 60) & (df.kT == 3)]
    check("A ref T60 eps0.01 entrapment = fold (18S)", ref[ref.host == 'eps0.01'].entrapment.iloc[0], 0.570192, 0.0015)
    check("A ref T60 eps0.01 damage 6000 units (25B)", ref[ref.host == 'eps0.01'].damage_6000.iloc[0] / 0.468239, 1.218, 0.003)
    check("A ref T60 instant damage 6000 units (25B)", ref[ref.host == 'instant'].damage_6000.iloc[0] / 0.468239, 1.052, 0.003)

def part_B(c1, b1, a2):
    print("\n=== 32B asymptotic damage threshold ===")
    s = b1.copy()
    s['n'] = s.n.fillna(4.); s['q'] = s.q.fillna(4.)
    s['set_id'] = np.where(s.source == '18C', s.set_id, -1 - np.arange(len(s)))
    if QUICK: s = pd.concat([s[s.source == '18C'].iloc[:20], s[s.source == '18D'].iloc[:10]])
    s = s.reset_index(drop=True)
    hosts = [('instant', 1., None, 0.), ('eps0.01', 0., None, .01)]
    rows = {}
    d, P = build(s, hosts)
    uu = d.u_up.values; Y = naive(len(d))
    lo, hi = 0.8 * uu, 2.0 * uu
    t_asym, unc = thr_asym(P, Y, lo, hi, nmax=3000, ceil=20 * uu, ret_unconv=True)
    res = dict(damage_asym=t_asym)
    for dl in (0.0003, 0.001, 0.003, 0.01):
        for hz in (100, 300):
            if hz == 300 and dl in (0.0003, 0.003): continue
            Pd = P.copy(); Pd[:, 8] = dl
            res[f"damage_d{dl:g}_h{hz}"] = thr_finite(Pd, Y, lo, hi, ncyc=hz, ceil=20 * uu)
            print(f"  delta {dl} horizon {hz} done")
    out = d[['set_id', 'host', 'u_up']].copy()
    for k_, v in res.items(): out[k_] = v
    out['asym_unconverged'] = unc
    out['source'] = np.repeat(s.source.values, len(hosts)); out['key'] = np.repeat(s.key.values, len(hosts))
    save(out, "B_asymptotic_damage_sample.csv")
    w = out.pivot_table(index=['source', 'key'], columns='host', values=list(res.keys()))
    mar = pd.DataFrame({k_: w[(k_, 'eps0.01')] / w[(k_, 'instant')] for k_ in res})
    mar.reset_index().to_csv(os.path.join(OUT, "B_margins_sample.csv"), index=False)
    print(mar.describe().T[['min', '50%', 'max']])
    ref = out[(out.set_id == 0)]
    if len(ref):
        check("B ref eps0.01 damage d0.001 h100 (20B)", ref[ref.host == 'eps0.01']['damage_d0.001_h100'].iloc[0], 0.570517, 0.0005)
        check("B ref instant damage d0.001 h100 (20B)", ref[ref.host == 'instant']['damage_d0.001_h100'].iloc[0], 0.492649, 0.0005)
    # panel x memory rate x recall interval (asymptotic and 100-recall thresholds)
    fs = full_sample().set_index('set_id').loc[PANEL].reset_index()
    fs['u_up'] = [static_folds(*fs.loc[i, ['n', 'q', 'K', 'th0', 'a']].values)[0] for i in range(len(fs))]
    Ts = [10., 20., 30., 40., 60., 120.]
    eps_l = [0.3, 0.1, 0.03, 0.01, 0.003, 0.001]
    if QUICK: Ts = [60.]; fs = fs.iloc[:2]; eps_l = [0.1, 0.01]
    rows = []
    for T in Ts:
        d, P = build(fs, hosts_table(eps_l, alpha0=False))
        uu = d.u_up.values; Y = naive(len(d))
        ta, unc = thr_asym(P, Y, 0.7 * uu, 2.0 * uu, T, 0.05 * T, nmax=600 if QUICK else 4000, ceil=20 * uu, ret_unconv=True)
        tf = thr_finite(P, Y, 0.7 * uu, 2.0 * uu, T, 0.05 * T, ncyc=max(100, int(np.ceil(5000 / T))), ceil=20 * uu)
        for i in range(len(d)):
            rows.append(dict(T=T, set_id=d.set_id[i], host=d.host[i], u_up=uu[i], damage_asym=ta[i], damage_21B=tf[i],
                             asym_unconverged=bool(unc[i])))
        print(f"  panel T {T} done")
    save(pd.DataFrame(rows), "B_panel_memory_interval.csv")

def part_C(c1, b1, a2):
    print("\n=== 32C memory duration as the axis ===")
    s = c1[['set_id', 'n', 'q', 'K', 'th0', 'a', 'u_up', 'fold_ratio']].copy()
    eps_l = EPS_ALL
    months = [0, 1, 3, 6, 12]
    rs = [1., .03]
    if QUICK: s = s.iloc[:12]; months = [0, 3]; rs = [1.]
    rows = []
    for r in rs:
        # never inflamed: all hosts incl. alpha = 0 and eps = 0.001
        hl = hosts_table(eps_l + [0.001])
        d, P = build(s, hl, r=r)
        uu = d.u_up.values; Y = naive(len(d))
        tf = thr_finite(P, Y, 0.8 * uu, 2.0 * uu, ceil=20 * uu)
        ta, unc = thr_asym(P, Y, 0.8 * uu, 2.0 * uu, nmax=600 if QUICK else 4000, ceil=20 * uu, ret_unconv=True)
        for i in range(len(d)):
            rows.append(dict(r=r, start='never', months=np.nan, set_id=d.set_id[i], host=d.host[i], u_up=uu[i],
                             ok=True, phi_entry=0., damage_100=tf[i], damage_asym=ta[i], asym_unconverged=bool(unc[i])))
        print(f"  r {r} never-inflamed done")
        # after therapy: slow hosts and instant (instant checked at 0 months)
        for m in months:
            hl = hosts_table(eps_l, alpha0=False) if m == 0 else hosts_table(eps_l, inst=False, alpha0=False)
            d, P = build(s, hl, r=r)
            uu = d.u_up.values
            Y, ok, Adis, phi = history_entry(P, uu, m)
            tf = thr_finite(P, Y, 0.4 * uu, 2.0 * uu, D0=Y[:, 3], ceil=20 * uu)
            ta, unc = thr_asym(P, Y, 0.4 * uu, 2.0 * uu, nmax=600 if QUICK else 4000, ceil=20 * uu, ret_unconv=True)
            for i in range(len(d)):
                rows.append(dict(r=r, start='therapy', months=m, set_id=d.set_id[i], host=d.host[i], u_up=uu[i], ok=bool(ok[i]),
                                 phi_entry=phi[i], damage_100=tf[i] if ok[i] else np.nan, damage_asym=ta[i] if ok[i] else np.nan,
                                 asym_unconverged=bool(unc[i])))
            print(f"  r {r} months {m} done")
    df = pd.DataFrame(rows); save(df, "C_memory_duration.csv")
    if 0 in s.set_id.values:
        g = df[(df.set_id == 0) & (df.r == 1)]
        check("C ref never alpha0 (pilot 1.705 u_up)", g[(g.start == 'never') & (g.host == 'alpha0')].damage_100.iloc[0] / .468239, 1.705, 0.004)
        check("C ref never eps0.01 (pilot 1.219)", g[(g.start == 'never') & (g.host == 'eps0.01')].damage_100.iloc[0] / .468239, 1.219, 0.004)
        check("C ref 0 months eps0.01 (pilot 0.821)", g[(g.start == 'therapy') & (g.months == 0) & (g.host == 'eps0.01')].damage_100.iloc[0] / .468239, 0.821, 0.006)
        check("C ref 0 months eps0.01 phi_entry (24D 0.97)", g[(g.start == 'therapy') & (g.months == 0) & (g.host == 'eps0.01')].phi_entry.iloc[0], 0.97, 0.01)

def frozen_cycle(P1, peak, Agrid, ncyc=10, T=60., kT=3.):
    """averaged-map ingredients with A frozen, naive start: Theta(A) = mean H over the last of ncyc intervals,
    Delta(A) = integral of [H - hD]+ over that interval (damage per recall per unit delta)"""
    N = len(Agrid)
    P = np.repeat(P1[None, :], N, axis=0).copy()
    P[:, 5] = 0.0; P[:, 6] = 0.0; P[:, 8] = 0.0      # frozen A
    Y = np.zeros((N, 4)); Y[:, 2] = Agrid
    o = run(P, Y, np.full(N, peak), T, kT, ncyc, stop_conv=False)
    return o[:, 18], o[:, 22]

def map_points(alpha, A, Th, Dl):
    """A_low (stable fixed point), A_s (basin boundary) of A -> alpha Theta(A); A_d: smallest A with a damaging cycle"""
    g = alpha * Th - A
    step = A[1] - A[0]
    i1 = np.where((g[:-1] > 0) & (g[1:] <= 0))[0]
    a_low = A[i1[0]] + step * g[i1[0]] / (g[i1[0]] - g[i1[0] + 1]) if len(i1) else np.nan
    a_s = np.inf
    if len(i1):
        i2 = np.where((g[:-1] <= 0) & (g[1:] > 0) & (np.arange(len(g) - 1) > i1[0]))[0]
        if len(i2): a_s = A[i2[0]] + step * (-g[i2[0]]) / (g[i2[0] + 1] - g[i2[0]])
    idd = np.where(Dl > 0)[0]
    a_d = A[idd[0]] if len(idd) else np.inf
    return a_low, a_s, a_d

def map_loss(A0, alpha, eps, A, Th, Dl, delta=0.001, ncyc=100, T=60.):
    """averaged-map prediction: does a site starting at A0 (array) lose > 0.01 within ncyc recalls?
    A_{k+1} = lam A_k + (1 - lam) alpha Theta(A_k); D accrues delta * Delta(A_k) per recall."""
    lam = np.exp(-eps * T)
    a = np.asarray(A0, float).copy(); Dsum = np.zeros_like(a)
    for _ in range(ncyc):
        Dsum += delta * np.interp(a, A, Dl, right=Dl[-1])
        a = lam * a + (1 - lam) * alpha * np.interp(a, A, Th, right=Th[-1])
    return Dsum > 0.01

def part_D(c1, b1, a2):
    print("\n=== 32D averaged-map criteria for inflammatory history ===")
    s = c1[['set_id', 'n', 'q', 'K', 'th0', 'a', 'u_up', 'fold_ratio']].reset_index(drop=True)
    if QUICK: s = s.iloc[:8]
    N = len(s)
    Pi = pvec(s.n, s.q, s.K, s.th0, s.a, 0., 1, 1., .001)
    uu = s.u_up.values
    p_I = thr_finite(Pi, naive(N), 0.8 * uu, 2.0 * uu, ceil=20 * uu)          # instant host, 100 recalls
    Ps = pvec(s.n, s.q, s.K, s.th0, s.a, .01, 0, 1., .001)
    _, Adis = disease_state(Ps, uu)
    EPS = (0.001, 0.003, 0.01, 0.03)
    rows, maps = [], []
    for i in range(N):
        A = np.arange(0, 1.3 * Adis[i] + 0.002, 0.002)
        Th, Dl = frozen_cycle(Ps[i], p_I[i], A)
        a_low, a_s, a_d = map_points(s.a[i], A, Th, Dl)
        r_ = dict(set_id=s.set_id[i], fold_ratio=s.fold_ratio[i], u_up=uu[i], p_I=p_I[i], A_dis=Adis[i],
                  A_low=a_low, A_s=a_s, A_d=a_d, phi_basin=a_s / Adis[i], phi_damage_limit=min(a_d, a_s) / Adis[i])
        phis = np.arange(0, 1.3 + 1e-9, 0.002)
        for eps in EPS:
            lost = map_loss(phis * Adis[i], s.a[i], eps, A, Th, Dl) | (phis * Adis[i] > a_s)
            r_[f'phi_map_eps{eps:g}'] = phis[np.argmax(lost)] if lost.any() else np.nan
        rows.append(r_)
        maps.append(pd.DataFrame(dict(set_id=s.set_id[i], A=A, Theta=Th, Delta=Dl)))
    d = pd.DataFrame(rows)
    # simulated crossover phi*: smallest phi (start H = M = 0, A = phi A_dis) at which the slow host loses attachment at p_I
    for eps in EPS:
        P = pvec(s.n, s.q, s.K, s.th0, s.a, eps, 0, 1., .001)
        def f(phi):
            Y = np.zeros((N, 4)); Y[:, 2] = phi * Adis
            return run(P, Y, p_I, ncyc=100, stop_loss=True)[:, 4] > 0
        d[f'phi_sim_eps{eps:g}'] = bisect(f, np.zeros(N), np.full(N, 1.3), iters=12, expand_hi=False)
        print(f"  phi* eps {eps} done")
    # months of plaque control after therapy (24D protocol) after which the slow host no longer loses attachment at p_I:
    # simulated (full model) against predicted (entry state from the full model, then the averaged map)
    mp = {sid: g for sid, g in pd.concat(maps).groupby('set_id')}
    for eps in (0.003, 0.01, 0.03):
        P = pvec(s.n, s.q, s.K, s.th0, s.a, eps, 0, 1., .001)
        def lost_sim(m):
            Y, ok, _, _ = history_entry(P, uu, m)
            return (run(P, Y, p_I, ncyc=100, stop_loss=True)[:, 4] > 0) | ~ok
        def lost_map(m):
            Y, ok, _, _ = history_entry(P, uu, m)
            out = np.zeros(N, bool)
            for i in range(N):
                g = mp[s.set_id[i]]
                out[i] = map_loss([Y[i, 2]], s.a[i], eps, g.A.values, g.Theta.values, g.Delta.values)[0] or Y[i, 2] > d.A_s[i]
            return out | ~ok
        _, ok12, _, _ = history_entry(P, uu, 12.)
        for tag, fn in (('sim', lost_sim), ('map', lost_map)):
            f = lambda m: ~fn(m)
            safe0 = f(np.zeros(N))
            t = bisect(f, np.zeros(N), np.full(N, 36.), iters=10, expand_hi=False)
            d[f'months_{tag}_eps{eps:g}'] = np.where(ok12, np.where(safe0, 0.0, t), np.nan)
        print(f"  months eps {eps} done")
    save(d, "D_averaged_map_criteria.csv")
    save(pd.concat(maps), "D_frozen_cycle_maps.csv")
    cols = [c for c in d.columns if c.startswith(('phi_', 'months_'))]
    print(d[cols].median().round(3).to_string())

def part_G(c1, b1, a2):
    print("\n=== 32G condition for the recurrent pattern (301 sets) ===")
    fs = full_sample()
    fs['u_up'], fs['u_down'] = zip(*[static_folds(*fs.loc[i, ['n', 'q', 'K', 'th0', 'a']].values) for i in range(len(fs))])
    fs['fold_ratio'] = fs.u_down / fs.u_up
    fs['analysed'] = fs.set_id.isin(c1.set_id)
    rs = [1., .5, .3, .2, .1, .03]
    if QUICK: fs = fs[fs.set_id.isin([0, 3, 5, 88, 122])].reset_index(drop=True); rs = [1., .03]
    chk = fs.merge(c1[['set_id', 'u_up', 'u_down']], on='set_id', suffixes=('', '_18S'))
    check("G static folds against 18S (max rel. error u_up)", float(np.nanmax(np.abs(chk.u_up / chk.u_up_18S - 1))), 0, 1e-3)
    rows = []
    for r in rs:
        hosts = [('instant', 1., None, 0.), ('eps0.01', 0., None, .01)]
        d, P = build(fs, hosts, r=r, delta=0.)
        uu = d.u_up.values; Y = naive(len(d))
        nm = 600 if QUICK else 3000
        te = thr_entrap(P, Y, 0.5 * uu, 2.0 * uu, nmax=nm, ceil=20 * uu)
        tr = thr_recall_inflamed(P, Y, 0.5 * uu, 2.0 * uu, nmax=nm, ceil=20 * uu)
        for i in range(len(d)):
            rows.append(dict(r=r, set_id=d.set_id[i], host=d.host[i], u_up=uu[i],
                             fold_ratio=fs.fold_ratio.values[i // 2], analysed=bool(fs.analysed.values[i // 2]),
                             entrapment=te[i], recall_inflamed=tr[i]))
        print(f"  r {r} done")
    df = pd.DataFrame(rows)
    df['recurrent_window'] = df.entrapment / df.recall_inflamed - 1
    df['recurrent'] = df.recurrent_window > 2e-3
    save(df, "G_recurrent_condition.csv")
    g = df[df.host == 'eps0.01'].groupby(['r', 'analysed']).recurrent.agg(['sum', 'size'])
    print(g.to_string())
    if not QUICK:
        x = df[(df.host == 'eps0.01') & (df.r == 1) & df.analysed].recurrent.sum()
        check("G recurrent sets at r = 1, eps = 0.01, analysed (18S: 35)", x, 35, 3)

def part_K(c1, b1, a2):
    """Power-law damage, dD/dt = delta_law H^p (1 - D), each law calibrated so that the established lesion
    (constant plaque 1.5 u_up) loses attachment at the rate of the thresholded law: delta_law = delta (H_dis - hD) / H_dis^p.
    Damage threshold: smallest peak with D > 0.01 within 100 recalls from a never-inflamed start (T = 60, r = 1).
    stop_conv is off: under a power law D keeps moving after H, M and A have settled."""
    print("\n=== 32K power-law damage: sign of the damage margin ===")
    s = c1[['set_id', 'n', 'q', 'K', 'th0', 'a', 'u_up', 'fold_ratio', 'fold_eps001']].reset_index(drop=True)
    laws = [0., 0.5, 0.75, 1., 1.25, 1.5, 2., 4.]          # 0 = thresholded law (main analyses)
    if QUICK: s = s.iloc[:12]; laws = [0., 0.5, 1., 2.]
    N = len(s); uu = s.u_up.values
    yd, _ = disease_state(pvec(s.n, s.q, s.K, s.th0, s.a, .01, 0, 1., .001), uu)
    Hdis = yd[:, 0]
    rows = []
    for law in laws:
        dl = np.full(N, 0.001) if law == 0 else 0.001 * np.maximum(Hdis - HD, 0.0) / Hdis ** law
        for host, inst, eps in (('instant', 1, 0.), ('eps0.01', 0, .01)):
            P = pvec(s.n, s.q, s.K, s.th0, s.a, eps, inst, 1., dl, law)
            f = lambda x: run(P, naive(N), x, ncyc=100, stop_loss=True, stop_conv=False)[:, 4] > 0
            t = bisect(f, 1e-3 * uu, 2.0 * uu, iters=20, ceil=20 * uu)
            for i in range(N):
                rows.append(dict(law=law, set_id=s.set_id[i], host=host, u_up=uu[i], fold_ratio=s.fold_ratio[i],
                                 H_dis=Hdis[i], delta_law=dl[i], damage_100=t[i]))
        print(f"  law p = {law:g} done")
    d = pd.DataFrame(rows); save(d, "K_power_law_damage.csv")
    w = d.pivot_table(index=['law', 'set_id'], columns='host', values='damage_100')
    w['margin'] = w['eps0.01'] / w['instant']
    g = w.groupby('law').margin
    sm = pd.DataFrame(dict(n=g.size(), n_finite=g.count(), min=g.min(), median=g.median(), max=g.max(),
                           n_below_1=g.apply(lambda x: int((x < 1).sum()))))
    sm.reset_index().to_csv(os.path.join(OUT, "K_summary.csv"), index=False); print(sm.to_string())
    # burden below the slowly adapting host's tolerance: D at recall 100, slowly over instantly adapting host,
    # at fractions of the eps = 0.01 fold (18S), with delta_law / 100 so that loss barely feeds back (as in 24A)
    rows2 = []
    fold = s.fold_eps001.values if 'fold_eps001' in s else c1.set_index('set_id').loc[s.set_id, 'fold_eps001'].values
    for law in laws:
        dl = 1e-5 * np.ones(N) if law == 0 else 1e-5 * np.maximum(Hdis - HD, 0.0) / Hdis ** law
        for fr in (0.5, 0.9, 0.95):
            Dh = {}
            for host, inst, eps in (('instant', 1, 0.), ('eps0.01', 0, .01)):
                P = pvec(s.n, s.q, s.K, s.th0, s.a, eps, inst, 1., dl, law)
                Dh[host] = run(P, naive(N), fr * fold, ncyc=100, stop_conv=False)[:, 15]
            for i in range(N):
                rows2.append(dict(law=law, frac_fold=fr, set_id=s.set_id[i], D100_slow=Dh['eps0.01'][i], D100_instant=Dh['instant'][i]))
    b = pd.DataFrame(rows2); b['ratio'] = b.D100_slow / b.D100_instant
    save(b, "K_burden_below_tolerance.csv")
    bs = b.groupby(['law', 'frac_fold']).agg(median_ratio=('ratio', 'median'), max_ratio=('ratio', 'max'),
                                              n_slow_more=('ratio', lambda x: int((x > 1).sum())), n=('ratio', 'size'))
    bs.reset_index().to_csv(os.path.join(OUT, "K_burden_summary.csv"), index=False); print(bs.to_string())
    if not QUICK:
        check("K thresholded law median margin (20B/24A 1.155)", float(sm.loc[0., 'median']), 1.155, 0.003)
        check("K linear law median margin (24A 1.005)", float(sm.loc[1., 'median']), 1.005, 0.003)

def main():
    t0 = time.time()
    c1, b1, a2 = load_inputs()
    print(f"QUICK={QUICK} PARTS={PARTS} OUT={OUT}")
    json.dump(dict(QUICK=QUICK, PARTS=PARTS, DT=DT, GAMMA=GAM, HD=HD, numpy=np.__version__), open(os.path.join(OUT, "run_settings.json"), "w"))
    for p in PARTS:
        t1 = time.time()
        {'F': part_F, 'E': part_E, 'A': part_A, 'B': part_B, 'C': part_C, 'D': part_D, 'G': part_G, 'K': part_K}[p](c1, b1, a2)
        print(f"  part {p}: {time.time() - t1:.0f} s")
        pd.DataFrame(CHECKS).to_csv(os.path.join(OUT, f"all_checks_{PARTS}.csv"), index=False)
    print(f"total {time.time() - t0:.0f} s; checks failed: {sum(not c['ok'] for c in CHECKS)} of {len(CHECKS)}")

if __name__ == "__main__":
    main()
