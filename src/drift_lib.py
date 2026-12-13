import os, glob, zipfile, itertools, warnings, time
import numpy as np, pandas as pd, requests
warnings.filterwarnings("ignore")
DATA = "/content/data" if os.path.exists("/content") else "/tmp/data"; os.makedirs(DATA, exist_ok=True)

def fetch(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 10_000: return dest
    r = requests.get(url, stream=True, timeout=180, headers={"User-Agent": "Mozilla/5.0"}); r.raise_for_status()
    with open(dest, "wb") as f:
        for ch in r.iter_content(1 << 20): f.write(ch)
    return dest

def unzip_all(path, out):
    os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(path) as z: z.extractall(out)
    for p in glob.glob(out + "/**/*.zip", recursive=True):
        sub = p[:-4]
        if not os.path.isdir(sub):
            with zipfile.ZipFile(p) as z: z.extractall(sub)

def load_electricity():
    dest = f"{DATA}/electricity.zip"
    try: fetch("https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip", dest)
    except Exception as e:
        print("automatic download failed -> upload the zip manually"); from google.colab import files
        up = files.upload(); os.replace(next(iter(up)), dest)
    unzip_all(dest, f"{DATA}/electricity")
    txt = glob.glob(f"{DATA}/electricity/**/LD2011_2014.txt", recursive=True)[0]
    df = pd.read_csv(txt, sep=";", decimal=",", index_col=0, parse_dates=True).astype("float32")
    return df.resample("1h").mean()

def active_clients(h, years=(2012, 2013, 2014)):
    hh = h[h.index.year.isin(years)]; act = np.ones(hh.shape[1], bool)
    for y in years: act &= ((hh[hh.index.year == y] == 0).mean() < .05).to_numpy()
    return list(hh.columns[act])

LO_Q, HI_Q = 0.40, 0.60                 # reference band (percentiles)
SEASON = {12:"win",1:"win",2:"win",3:"spr",4:"spr",5:"spr",6:"sum",7:"sum",8:"sum",9:"aut",10:"aut",11:"aut"}
SEASONS = ["win","spr","sum","aut"]
K = 100
ATTRS = [f"dp{dp}_{dt}_{s}" for dp in range(4) for dt in ("wd", "we") for s in SEASONS]

def zones(v, lo, hi):
    """Partition: Low v<lo ; High v>hi ; Border lo<=v<=hi ; Missing NaN. (no overlaps, ties go to Border)"""
    miss = np.isnan(v); low = (v < lo) & ~miss; high = (v > hi) & ~miss
    return high, low, ~miss & ~low & ~high, miss

def to_triple(h, l, b, m, n):
    n = np.asarray(n, float); n = np.where(n == 0, 1, n)
    return h / n, (b + m) / n, l / n                     # T, I, F   (T+I+F = 1)

def scores(T, I, F):
    d = np.abs(T - F) * (1.0 - I)              # decisiveness per cell, in [0,1]
    U = 1.0 - d.mean(axis=0)                    # ambiguity of an attribute
    Delta = (T - F).std(axis=0)                 # spread of net support (population std)
    return U, Delta

def reduced_set(contexts, th_U=0.60, th_D=0.30):
    M = contexts[0][0].shape[1]
    keep = np.ones(M, bool)
    for T, I, F in contexts:
        U, D = scores(T, I, F)
        keep &= (U <= th_U) & (D >= th_D)
    return np.where(keep)[0]

def concepts(B, cap=None):
    G, M = B.shape
    obj = [sum(1 << m for m in range(M) if B[g, m]) for g in range(G)]
    ALL = (1 << M) - 1
    def closure(A):
        ext, inter = 0, ALL
        for g in range(G):
            if A & ~obj[g] == 0:
                ext |= 1 << g; inter &= obj[g]
        return ext, inter
    out = []
    ext, A = closure(0)
    while True:
        out.append((ext, A))
        if cap and len(out) > cap: return None
        if A == ALL: break
        for i in range(M - 1, -1, -1):
            if (A >> i) & 1:
                A &= ~(1 << i)
            else:
                e2, B2 = closure((A & ((1 << i) - 1)) | (1 << i))
                if (B2 & ~A) & ((1 << i) - 1) == 0:
                    ext, A = e2, B2; break
    return out

def _J(a, b):
    u = (a | b).bit_count()
    return 1.0 if u == 0 else (a & b).bit_count() / u
def _sim(c, d): return 0.5 * (_J(c[0], d[0]) + _J(c[1], d[1]))

def cdi(C1, C2):
    a = np.mean([max(_sim(c, d) for d in C2) for c in C1])
    b = np.mean([max(_sim(c, d) for c in C1) for d in C2])
    return 1.0 - 0.5 * (a + b)

def _tri(S): return to_triple(S[..., 0], S[..., 1], S[..., 2], S[..., 3], S[..., 4])   # S[...,5] = h,l,b,m,n

def stats_halves(V, idx, lo, hi, which):
    """which=0: even weeks, which=1: odd weeks. Block k pairs week 2k with week 2k+1 (adjacent weeks)."""
    blk = (idx.dayofyear.values - 1) // 7
    keep = (blk < 52) & (blk % 2 == which)
    dt = (idx.dayofweek.values >= 5).astype(int); ss = np.array([SEASONS.index(SEASON[m]) for m in idx.month])
    attr = (idx.hour.values // 6) * 8 + dt * 4 + ss
    cell = ((blk // 2) * 32 + attr)[keep]
    out = np.zeros((26 * 32, V.shape[1], 5))
    for k, arr in enumerate(zones(V, lo, hi)): np.add.at(out[:, :, k], cell, arr[keep].astype(float))
    out[:, :, 4] = np.bincount(cell, minlength=26 * 32)[:, None]
    return out.reshape(26, 32, V.shape[1], 5).transpose(0, 2, 1, 3)

def tri_variant(S, variant):
    if variant == "v1": return _tri(S.sum(axis=0))                      # I = borderline + missing share, normalised by scheduled hours
    t = S.sum(axis=0); valid = t[..., 0] + t[..., 1] + t[..., 2]; ok = valid > 0; v = np.where(ok, valid, 1)
    T = t[..., 0] / v; F = t[..., 1] / v; I = np.where(ok, t[..., 2] / v, 1.0)          # v2: missing excluded, normalised by VALID hours
    return T, I, F

def auc(x, y):                                  # P(x > y) + 0.5 P(x == y)
    x = np.array(x)[:, None]; y = np.array(y)[None, :]
    return float(((x > y) + 0.5 * (x == y)).mean())

def binarize_kind(T, I, F, cols, kind):
    if kind == "neutro":  return (T[:, cols] >= T.mean()) & (I[:, cols] <= I.mean()) & (F[:, cols] <= F.mean())   # the method: all three degrees
    if kind == "crispT":  return T[:, cols] >= T.mean()                                                            # ignore I and F
    if kind == "crispTF": return T[:, cols] > F[:, cols]                                                           # high-share beats low-share

# ===== STEP 15: screening on the real D3 attributes + sensitivity of the reference band and of the screening thresholds =====
def plant_shift(V, S): V2 = V.copy(); V2[:, S] = np.roll(V[:, S], 8, axis=0); return V2                       # 8-hour schedule shift
def plant_missing(V, S, rng, p=0.4):                                                                            # 40% of hours missing, no structural change
    V2 = V.copy(); m = rng.random((V.shape[0], len(S))) < p; sub = V2[:, S]; sub[m] = np.nan; V2[:, S] = sub; return V2

def own_ref_band(V, idx, which, q):                       # which = 0 even weeks, 1 odd weeks, None = all 52 weeks
    blk = (idx.dayofyear.values - 1) // 7; keep = (blk < 52) if which is None else ((blk < 52) & (blk % 2 == which))
    return np.nanquantile(V[keep], list(q), axis=0)

def half_ctx(V, idx, which, q): return tri_variant(stats_halves(V, idx, *own_ref_band(V, idx, which, q), which), "v2")

def stat_full(A, B, cols, kind, cap):
    B1 = binarize_kind(*A, cols, kind); B2 = binarize_kind(*B, cols, kind); ham = float((B1 != B2).mean())
    t0 = time.time(); C1, C2 = concepts(B1, cap), concepts(B2, cap); sec = time.time() - t0
    if C1 is None or C2 is None: return dict(cdi=np.nan, ham=ham, nc=np.nan, capped=True, sec=sec)
    return dict(cdi=cdi(C1, C2), ham=ham, nc=(len(C1) + len(C2)) / 2, capped=False, sec=sec)

def dprime(x, pl): return float((np.mean(x) - np.mean(pl)) / (np.std(pl) + 1e-12))

def planted_contexts(Vs, idx, rng, q, shares=(0.05, 0.20, 0.30)):
    n = Vs.shape[1]; pick = lambda f: rng.choice(n, max(1, int(round(f * n))), replace=False)
    S5, S20, Sm = pick(shares[0]), pick(shares[1]), pick(shares[2])
    V2 = {"placebo": Vs, "shift 5%": plant_shift(Vs, S5), "shift 20%": plant_shift(Vs, S20), "missing only": plant_missing(Vs, Sm, rng)}
    A = half_ctx(Vs, idx, 0, q); return A, {c: half_ctx(v, idx, 1, q) for c, v in V2.items()}

# ---------------- Part 1: screening on the real attributes ----------------
def part1(V, idx, reps=12, n_clients=200, cap=1500, kinds=("neutro", "crispTF"), q=(0.40, 0.60)):
    arms = ["screened", "all 32", "random same size"]; conds = ["placebo", "shift 5%", "shift 20%", "missing only"]
    R = {(k, a, c): [] for k in kinds for a in arms for c in conds}; ksz = []
    for rep in range(reps):
        rng = np.random.default_rng(15000 + rep); cl = rng.choice(V.shape[1], min(n_clients, V.shape[1]), replace=False)
        A, Bs = planted_contexts(V[:, cl], idx, rng, q)
        order = rng.permutation(32)                                  # ONE random order per replicate, shared by all conditions
        for c in conds:
            B = Bs[c]; scr = reduced_set([A, B], 0.60, 0.30)
            if len(scr) < 2: continue
            if c == "placebo": ksz.append(len(scr))
            sets = {"screened": scr, "all 32": np.arange(32), "random same size": np.sort(order[:len(scr)])}
            for a, cols in sets.items():
                for k in kinds: R[(k, a, c)].append(stat_full(A, B, cols, k, cap))
    print(f"\n##### PART 1: screening on the real D3 attributes | window-relative, v2 triples | {reps} replicates of {n_clients} clients | cap {cap} concepts #####")
    print(f"size of the screened set per replicate (placebo contexts): mean {np.mean(ksz):.1f}, min {min(ksz)}, max {max(ksz)}")
    for k in kinds:
        print(f"\n--- rule: {k} ---")
        print(f"{'attributes':17s} | {'placebo Ham':>11s} | {'Ham AUC: 5%':>11s} {'20%':>5s} {'miss':>5s} | {'Ham d-prime 5%':>14s} | {'placebo CDI':>11s} {'CDI AUC 5%':>10s} | {'capped':>7s} {'concepts':>9s} {'sec/run':>8s}")
        for a in arms:
            g = lambda c, key: np.array([r[key] for r in R[(k, a, c)]])
            pl_h = g("placebo", "ham"); au = lambda c: auc(g(c, "ham"), pl_h)
            plc = g("placebo", "cdi"); pc = plc[~np.isnan(plc)]; sc = g("shift 5%", "cdi"); sc = sc[~np.isnan(sc)]
            cdi_auc = f"{auc(sc, pc):10.2f}" if len(pc) >= 5 and len(sc) >= 5 else f"{'n/a':>10s}"
            allr = [r for c in conds for r in R[(k, a, c)]]; cap_share = np.mean([r["capped"] for r in allr]); nc = np.nanmean([r["nc"] for r in allr]) if not np.all(np.isnan([r["nc"] for r in allr])) else np.nan
            print(f"{a:17s} | {pl_h.mean():11.4f} | {au('shift 5%'):11.2f} {au('shift 20%'):5.2f} {au('missing only'):5.2f} | {dprime(g('shift 5%', 'ham'), pl_h):14.1f} | {np.nanmean(plc) if len(pc) else float('nan'):11.4f} {cdi_auc} | {100 * cap_share:6.0f}% {nc:9.0f} {np.mean([r['sec'] for r in allr]):8.2f}")
        print(f"   (CDI AUC uses only runs that finished below the cap; finished runs: placebo {len(pc)}, shift 5% {len(sc)} for the last arm shown)")

# ---------------- Part 2: reference band and screening thresholds ----------------
def full_ctx(V, idx, q): return tri_variant(stats_halves(V, idx, *own_ref_band(V, idx, None, q), 0) + stats_halves(V, idx, *own_ref_band(V, idx, None, q), 1), "v2")

def part2_real(h, clients, years=(2012, 2013, 2014)):
    hh = h[clients].mask(h[clients] <= 0); Y = {y: (hh[hh.index.year == y].to_numpy(float), hh[hh.index.year == y].index) for y in years}
    cache = {}
    def ctxs(q):
        if q not in cache: cache[q] = [full_ctx(Y[y][0], Y[y][1], q) for y in years]
        return cache[q]
    def mset(q, tu, td): return set(reduced_set(ctxs(q), tu, td).tolist())
    base = mset((0.40, 0.60), 0.60, 0.30)
    print("\n##### PART 2a: common reduced set on all clients (exact percentiles, window-relative, 3 years) #####")
    print(f"default setting (band 0.40-0.60, thetaU 0.60, thetaD 0.30): {len(base)} attributes: {[ATTRS[i] for i in sorted(base)]}")
    print(f"{'band':>12s} {'thetaU':>7s} {'thetaD':>7s} | {'|M|':>4s} {'overlap with default (Jaccard)':>32s}")
    rows = [((0.40, 0.60), tu, td) for tu in (0.5, 0.6, 0.7) for td in (0.2, 0.3, 0.4)] + [((0.30, 0.70), 0.6, 0.3), ((0.45, 0.55), 0.6, 0.3)]
    for q, tu, td in rows:
        m = mset(q, tu, td); jac = len(m & base) / max(len(m | base), 1)
        print(f"{str(q):>12s} {tu:7.2f} {td:7.2f} | {len(m):4d} {jac:32.2f}")

def part2_band(h, clients, reps=10, n_clients=200, bands=((0.30, 0.70), (0.40, 0.60), (0.45, 0.55)), years=(2012, 2013, 2014), kinds=("neutro", "crispTF")):
    hh = h[clients].mask(h[clients] <= 0); Y = {y: (hh[hh.index.year == y].to_numpy(float), hh[hh.index.year == y].index) for y in years}
    pairs = [(years[0], years[1]), (years[1], years[2]), (years[0], years[2])]; conds = ["placebo", "shift 5%", "shift 20%"]
    P = {(b, k, c): [] for b in bands for k in kinds for c in conds}; Ksz = {b: [] for b in bands}; YP = {(b, k, p, w): [] for b in bands for k in kinds for p in pairs for w in ("AB", "PL")}
    for rep in range(reps):
        rng0 = np.random.default_rng(16000 + rep); cl = rng0.choice(len(clients), min(n_clients, len(clients)), replace=False)
        for q in bands:
            rng = np.random.default_rng(16000 + rep)                    # same random draws for every band
            rng.choice(len(clients), min(n_clients, len(clients)), replace=False)
            A, Bs = planted_contexts(Y[2013][0][:, cl], Y[2013][1], rng, q)
            for c in conds:
                cols = reduced_set([A, Bs[c]], 0.60, 0.30)
                if c == "placebo": Ksz[q].append(len(cols))
                if len(cols) < 2: continue
                for k in kinds: P[(q, k, c)].append(stat_full(A, Bs[c], cols, k, 5000))
            half = {(y, w): half_ctx(Y[y][0][:, cl], Y[y][1], w, q) for y in years for w in (0, 1)}
            for (a, b) in pairs:
                for tag, (c1, c2) in {"AB": (half[(a, 0)], half[(b, 0)]), "PL_a": (half[(a, 0)], half[(a, 1)]), "PL_b": (half[(b, 0)], half[(b, 1)])}.items():
                    cols = reduced_set([c1, c2], 0.60, 0.30)
                    if len(cols) < 2: continue
                    for k in kinds: YP[(q, k, (a, b), "AB" if tag == "AB" else "PL")].append(stat_full(c1, c2, cols, k, 5000))
    print(f"\n##### PART 2b: reference band | planted changes ({reps} replicates of {n_clients} clients), screened set, window-relative #####")
    for k in kinds:
        print(f"\n--- rule: {k} ---")
        print(f"{'band':>12s} | {'mean |M|':>8s} | {'placebo Ham':>11s} {'Ham AUC 5%':>10s} {'20%':>5s} {'d-prime 5%':>10s} | {'placebo CDI':>11s} {'CDI AUC 5%':>10s}")
        for q in bands:
            g = lambda c, key: np.array([r[key] for r in P[(q, k, c)]]); pl = g("placebo", "ham"); plc = g("placebo", "cdi"); s5c = g("shift 5%", "cdi")
            print(f"{str(q):>12s} | {np.mean(Ksz[q]):8.1f} | {pl.mean():11.4f} {auc(g('shift 5%', 'ham'), pl):10.2f} {auc(g('shift 20%', 'ham'), pl):5.2f} {dprime(g('shift 5%', 'ham'), pl):10.1f} | {np.nanmean(plc):11.4f} {auc(s5c[~np.isnan(s5c)], plc[~np.isnan(plc)]):10.2f}")
    print(f"\n##### PART 2c: reference band | D3 year pairs against the within-year placebo (Hamming: AUC / d-prime) #####")
    for k in kinds:
        print(f"\n--- rule: {k} ---")
        print(f"{'band':>12s} | " + " | ".join(f"{str(p[0]) + '->' + str(p[1]):>16s}" for p in pairs))
        for q in bands:
            cells = []
            for p in pairs:
                ab = np.array([r["ham"] for r in YP[(q, k, p, "AB")]]); pl = np.array([r["ham"] for r in YP[(q, k, p, "PL")]])
                cells.append(f"{auc(ab, pl):6.2f} / {dprime(ab, pl):6.1f}")
            print(f"{str(q):>12s} | " + " | ".join(f"{c:>16s}" for c in cells))

def part2_thresholds(h, clients, reps=10, n_clients=200, kinds=("neutro", "crispTF"), q=(0.40, 0.60)):
    hh = h[clients].mask(h[clients] <= 0); V, idx = hh[hh.index.year == 2013].to_numpy(float), hh[hh.index.year == 2013].index
    grid = [(tu, td) for tu in (0.5, 0.6, 0.7) for td in (0.2, 0.3, 0.4)]
    R = {(g, k, c): [] for g in grid for k in kinds for c in ("placebo", "shift 5%")}; Ksz = {g: [] for g in grid}
    for rep in range(reps):
        rng = np.random.default_rng(17000 + rep); cl = rng.choice(V.shape[1], min(n_clients, V.shape[1]), replace=False)
        A, Bs = planted_contexts(V[:, cl], idx, rng, q)
        for g in grid:
            for c in ("placebo", "shift 5%"):
                cols = reduced_set([A, Bs[c]], g[0], g[1])
                if c == "placebo": Ksz[g].append(len(cols))
                if len(cols) < 2: continue
                for k in kinds: R[(g, k, c)].append(stat_full(A, Bs[c], cols, k, 5000))
    print(f"\n##### PART 2d: screening thresholds | planted shift in 5% of clients ({reps} replicates of {n_clients} clients) #####")
    for k in kinds:
        print(f"\n--- rule: {k} ---")
        print(f"{'thetaU':>7s} {'thetaD':>7s} | {'mean |M|':>8s} {'runs':>5s} | {'placebo Ham':>11s} {'Ham AUC 5%':>10s} {'d-prime':>8s}")
        for g in grid:
            pl = np.array([r["ham"] for r in R[(g, k, "placebo")]]); s5 = np.array([r["ham"] for r in R[(g, k, "shift 5%")]])
            if len(pl) < 3 or len(s5) < 3: print(f"{g[0]:7.2f} {g[1]:7.2f} | {np.mean(Ksz[g]):8.1f} {len(pl):5d} | too few runs with at least 2 attributes"); continue
            print(f"{g[0]:7.2f} {g[1]:7.2f} | {np.mean(Ksz[g]):8.1f} {len(pl):5d} | {pl.mean():11.4f} {auc(s5, pl):10.2f} {dprime(s5, pl):8.1f}")


# ===== PART 3: which screening criterion works best? (the neutrosophic ambiguity score U against simpler criteria) =====
def worst_scores(A, B):
    UA, DA = scores(*A); UB, DB = scores(*B)
    return np.maximum(UA, UB), np.minimum(DA, DB)                 # worst case over the two windows

def entropy_scores(A, B):
    def H(ctx):
        P = np.stack(ctx, axis=-1); P = P / np.maximum(P.sum(-1, keepdims=True), 1e-12)
        return (-(np.where(P > 0, P * np.log(np.where(P > 0, P, 1)), 0)).sum(-1) / np.log(3)).mean(axis=0)   # normalised Shannon entropy of (T, I, F), mean over objects
    return np.maximum(H(A), H(B))

def part3(V, idx, reps=12, n_clients=200, cap=1500, kinds=("neutro", "crispTF"), q=(0.40, 0.60)):
    arms = ["U and Delta thresholds (method)", "top-k by Delta", "top-k by low U", "top-k by low entropy", "random k", "all 32"]
    conds = ["placebo", "shift 5%", "shift 20%", "missing only"]
    R = {(k, a, c): [] for k in kinds for a in arms for c in conds}; JAC = {a: [] for a in arms}; ksz = []
    for rep in range(reps):
        rng = np.random.default_rng(18000 + rep); cl = rng.choice(V.shape[1], min(n_clients, V.shape[1]), replace=False)
        A, Bs = planted_contexts(V[:, cl], idx, rng, q); order = rng.permutation(32)
        for c in conds:
            B = Bs[c]; scr = reduced_set([A, B], 0.60, 0.30)
            if len(scr) < 2: continue
            kk = len(scr); Uw, Dw = worst_scores(A, B); Hw = entropy_scores(A, B)
            sets = {arms[0]: scr, arms[1]: np.sort(np.argsort(-Dw, kind="stable")[:kk]), arms[2]: np.sort(np.argsort(Uw, kind="stable")[:kk]),
                    arms[3]: np.sort(np.argsort(Hw, kind="stable")[:kk]), arms[4]: np.sort(order[:kk]), arms[5]: np.arange(32)}
            if c == "placebo":
                ksz.append(kk)
                for a in arms: JAC[a].append(len(set(sets[a]) & set(scr)) / len(set(sets[a]) | set(scr)))
            for a, cols in sets.items():
                for k in kinds: R[(k, a, c)].append(stat_full(A, B, cols, k, cap))
    print(f"\n##### PART 3: screening criteria | window-relative, v2 triples | {reps} replicates of {n_clients} clients | cap {cap} concepts #####")
    print(f"size of the set chosen by the method per replicate (placebo contexts): mean {np.mean(ksz):.1f}, min {min(ksz)}, max {max(ksz)}; every top-k and random arm uses the same size")
    for k in kinds:
        print(f"\n--- rule: {k} ---")
        print(f"{'attributes':32s} | {'Jaccard':>7s} | {'placebo Ham':>11s} | {'Ham AUC: 5%':>11s} {'20%':>5s} {'miss':>5s} | {'d-prime 5%':>10s} | {'placebo CDI':>11s} {'CDI AUC 5%':>10s} | {'capped':>7s} {'concepts':>9s}")
        for a in arms:
            g = lambda c, key: np.array([r[key] for r in R[(k, a, c)]])
            pl_h = g("placebo", "ham"); au = lambda c: auc(g(c, "ham"), pl_h)
            plc = g("placebo", "cdi"); pc = plc[~np.isnan(plc)]; sc = g("shift 5%", "cdi"); sc = sc[~np.isnan(sc)]
            cdi_auc = f"{auc(sc, pc):10.2f}" if len(pc) >= 5 and len(sc) >= 5 else f"{'n/a':>10s}"
            allr = [r for c in conds for r in R[(k, a, c)]]; cap_share = np.mean([r["capped"] for r in allr]); ncs = [r["nc"] for r in allr]
            nc = np.nanmean(ncs) if not np.all(np.isnan(ncs)) else np.nan
            print(f"{a:32s} | {np.mean(JAC[a]):7.2f} | {pl_h.mean():11.4f} | {au('shift 5%'):11.2f} {au('shift 20%'):5.2f} {au('missing only'):5.2f} | {dprime(g('shift 5%', 'ham'), pl_h):10.1f} | {np.nanmean(plc) if len(pc) else float('nan'):11.4f} {cdi_auc} | {100 * cap_share:6.0f}% {nc:9.0f}")
        print(f"   (CDI AUC uses only runs that finished below the cap)")


# ===== CONCEPT-LEVEL CASE STUDY: which groups of clients and attributes changed between two years? =====
def popcount(x): return int(x).bit_count()

def describe(c, cols, ncl):
    ext, inte = c
    names = [ATTRS[cols[i]] for i in range(len(cols)) if (inte >> i) & 1]
    return popcount(ext), names

def case_study(h, clients, years=(2012, 2013, 2014), kinds=("neutro",), q=(0.40, 0.60), top=4, min_ext=5, min_int=2, cap=5000):
    hh = h[clients].mask(h[clients] <= 0); Y = {y: (hh[hh.index.year == y].to_numpy(float), hh[hh.index.year == y].index) for y in years}
    ctx = {y: full_ctx(Y[y][0], Y[y][1], q) for y in years}                      # all clients, window-relative, v2 triples
    cols = reduced_set([ctx[y] for y in years], 0.60, 0.30)
    print(f"\n##### CONCEPT-LEVEL CASE STUDY | {len(clients)} clients | common reduced set: {len(cols)} attributes | window-relative, v2 triples #####")
    for k in kinds:
        for a, b in [(years[0], years[1]), (years[1], years[2]), (years[0], years[2])]:
            B1 = binarize_kind(*ctx[a], cols, k); B2 = binarize_kind(*ctx[b], cols, k)
            C1, C2 = concepts(B1, cap), concepts(B2, cap)
            if C1 is None or C2 is None: print(f"\n[{k}] {a}->{b}: more than {cap} concepts, skipped"); continue
            S = np.array([[_sim(c, d) for d in C2] for c in C1]); u1 = 1 - S.max(axis=1); u2 = 1 - S.max(axis=0)
            cdi_v = 1 - 0.5 * ((S.max(axis=1)).mean() + (S.max(axis=0)).mean())
            flips = (B1 != B2).mean(axis=0); order = np.argsort(-flips)[:4]
            print(f"\n=== [{k}] {a} -> {b} | concepts {len(C1)} / {len(C2)} | CDI {cdi_v:.4f} | Hamming {float((B1 != B2).mean()):.4f} ===")
            print(f"   concepts with best-match similarity below 0.5: {int((u1 > 0.5).sum())} of {len(C1)} in {a}, {int((u2 > 0.5).sum())} of {len(C2)} in {b}")
            print("   attributes with the largest share of changed cells (cell-level view): " + ", ".join(f"{ATTRS[cols[i]]} ({flips[i]:.3f})" for i in order))
            for tag, CA, CB, u, M, yr, yr2 in (("present in " + str(a) + ", weakest match in " + str(b), C1, C2, u1, S, a, b), ("present in " + str(b) + ", weakest match in " + str(a), C2, C1, u2, S.T, b, a)):
                cand = [(u[i], i) for i in range(len(CA)) if popcount(CA[i][0]) >= min_ext and popcount(CA[i][1]) >= min_int]
                cand.sort(key=lambda t: (-t[0], -popcount(CA[t[1]][0])))
                print(f"   Concepts {tag} (clients >= {min_ext}, attributes >= {min_int}):")
                for rank, (uv, i) in enumerate(cand[:top], 1):
                    n, names = describe(CA[i], cols, len(clients)); j = int(M[i].argmax()); n2, names2 = describe(CB[j], cols, len(clients))
                    print(f"     {rank}. unmatched {uv:.2f} | {n} clients | {', '.join(names)}")
                    print(f"        closest concept in {yr2}: similarity {1 - uv:.2f} | {n2} clients | {', '.join(names2) if names2 else '(no attributes)'}")



# ===== extra planting helpers =====
def plant_scale(V, S, f=0.7): V2 = V.copy(); V2[:, S] = V[:, S] * f; return V2
def plant_roll(V, S, hours): V2 = V.copy(); V2[:, S] = np.roll(V[:, S], hours, axis=0); return V2
def plant_noise(V, S, rng, sigma=0.3): V2 = V.copy(); V2[:, S] = V[:, S] * np.exp(rng.normal(0, sigma, V[:, S].shape)); return V2

# ===== output handling: every printed table is also saved as a text file; tables of the modules are saved as CSV =====
import sys, contextlib
OUT = "outputs"
class _Tee:
    def __init__(self, f): self.f = f; self.o = sys.stdout
    def write(self, s): self.o.write(s); self.f.write(s)
    def flush(self): self.o.flush(); self.f.flush()
def logged(name, fn, *a, **k):
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/{name}.txt", "w") as f, contextlib.redirect_stdout(_Tee(f)): return fn(*a, **k)
def save_csv(name, rows):
    os.makedirs(OUT, exist_ok=True); pd.DataFrame(rows).to_csv(f"{OUT}/{name}.csv", index=False)
def versions():
    import platform
    print("python", platform.python_version(), "| numpy", np.__version__, "| pandas", pd.__version__, "| requests", requests.__version__)

def _year2013(h, clients):
    hh = h[clients].mask(h[clients] <= 0); y = hh[hh.index.year == 2013]; return hh, y.to_numpy(float), y.index

# ---------------- MODULE 1: rescaling invariance and detection of schedule shifts (both reference modes) ----------------
def m_inv(h, clients, reps=30, n_clients=200, seed0=20000, cap=5000):
    hh, V, idx = _year2013(h, clients)
    lo0, hi0 = np.nanquantile(hh[hh.index.year == 2012].to_numpy(float), [LO_Q, HI_Q], axis=0)
    plan = [("shift", 0.0), ("shift", 0.05), ("shift", 0.10), ("shift", 0.20), ("shift", 0.40), ("shift", 0.80), ("scale", 0.30), ("scale", 1.0)]
    rows = []
    print(f"\n##### MODULE 1: rescaling and schedule shifts | v1 triples, neutro rule | {reps} replicates of {n_clients} clients #####")
    for mode in ("baseline", "window-relative"):
        res = {p: [] for p in plan}
        for rep in range(reps):
            for (kind, frac) in plan:
                rng = np.random.default_rng(seed0 + rep); cl = rng.choice(V.shape[1], min(n_clients, V.shape[1]), replace=False); Vs = V[:, cl]
                S = rng.choice(len(cl), int(round(frac * len(cl))), replace=False) if frac > 0 else []
                V2 = Vs.copy()
                if len(S): V2 = plant_shift(Vs, S) if kind == "shift" else plant_scale(Vs, S)
                if mode == "baseline": (loA, hiA), (loB, hiB) = (lo0[cl], hi0[cl]), (lo0[cl], hi0[cl])
                else: (loA, hiA), (loB, hiB) = own_ref_band(Vs, idx, 0, (LO_Q, HI_Q)), own_ref_band(V2, idx, 1, (LO_Q, HI_Q))
                A = _tri(stats_halves(Vs, idx, loA, hiA, 0).sum(axis=0)); B = _tri(stats_halves(V2, idx, loB, hiB, 1).sum(axis=0))
                cols = reduced_set([A, B], 0.60, 0.30)
                if len(cols) < 2: continue
                r = stat_full(A, B, cols, "neutro", cap)
                if not r["capped"]: res[(kind, frac)].append((r["cdi"], r["ham"]))
        pl = np.array(res[("shift", 0.0)])
        print(f"\n--- reference mode: {mode} ---")
        print(f"{'condition':16s} {'n':>3s} {'CDI mean':>9s} {'Ham mean':>9s} {'AUC CDI':>8s} {'AUC Ham':>8s}")
        for p in plan:
            a = np.array(res[p])
            if len(a) == 0: continue
            row = dict(mode=mode, condition=f"{p[0]} {p[1]}", n=len(a), cdi_mean=a[:, 0].mean(), ham_mean=a[:, 1].mean(), auc_cdi=auc(a[:, 0], pl[:, 0]), auc_ham=auc(a[:, 1], pl[:, 1])); rows.append(row)
            print(f"{row['condition']:16s} {row['n']:3d} {row['cdi_mean']:9.4f} {row['ham_mean']:9.4f} {row['auc_cdi']:8.2f} {row['auc_ham']:8.2f}")
    save_csv("module1_rescaling_and_shifts", rows)

# ---------------- MODULE 2: added missing readings, triple versions v1 and v2 ----------------
def m_miss(h, clients, reps=20, n_clients=200, seed0=21000, cap=5000, q=(0.40, 0.60)):
    hh, V, idx = _year2013(h, clients); conds = ["placebo", "missing only", "shift 20%"]; rows = []
    print(f"\n##### MODULE 2: added missing readings | window-relative, neutro rule | {reps} replicates of {n_clients} clients #####")
    print(f"{'variant':8s} {'placebo CDI':>11s} {'placebo Ham':>11s} | {'missing-only: AUC CDI':>21s} {'Ham':>5s} | {'shift 20%: AUC CDI':>18s} {'Ham':>5s}")
    for variant in ("v1", "v2"):
        R = {c: [] for c in conds}
        for rep in range(reps):
            rng = np.random.default_rng(seed0 + rep); cl = rng.choice(V.shape[1], min(n_clients, V.shape[1]), replace=False); Vs = V[:, cl]; n = len(cl)
            Sm = rng.choice(n, int(0.3 * n), replace=False); Ss = rng.choice(n, int(0.2 * n), replace=False)
            for c in conds:
                V2 = Vs if c == "placebo" else (plant_missing(Vs, Sm, rng) if c == "missing only" else plant_shift(Vs, Ss))
                A = tri_variant(stats_halves(Vs, idx, *own_ref_band(Vs, idx, 0, q), 0), variant); B = tri_variant(stats_halves(V2, idx, *own_ref_band(V2, idx, 1, q), 1), variant)
                cols = reduced_set([A, B], 0.60, 0.30)
                if len(cols) < 2: continue
                r = stat_full(A, B, cols, "neutro", cap)
                if not r["capped"]: R[c].append((r["cdi"], r["ham"]))
        pl, ms, sh = (np.array(R[c]) for c in conds)
        row = dict(variant=variant, placebo_cdi=pl[:, 0].mean(), placebo_ham=pl[:, 1].mean(), missing_auc_cdi=auc(ms[:, 0], pl[:, 0]), missing_auc_ham=auc(ms[:, 1], pl[:, 1]),
                   shift20_auc_cdi=auc(sh[:, 0], pl[:, 0]), shift20_auc_ham=auc(sh[:, 1], pl[:, 1]), n=len(pl)); rows.append(row)
        print(f"{variant:8s} {row['placebo_cdi']:11.3f} {row['placebo_ham']:11.3f} | {row['missing_auc_cdi']:21.2f} {row['missing_auc_ham']:5.2f} | {row['shift20_auc_cdi']:18.2f} {row['shift20_auc_ham']:5.2f}")
    save_csv("module2_missing_readings", rows)

# ---------------- MODULE 3: neutrosophic rule against two crisp rules (small effects and nuisances) ----------------
def m_bin(h, clients, reps=30, n_clients=200, seed0=22000, cap=5000, q=(0.40, 0.60)):
    hh, V, idx = _year2013(h, clients)
    conds = ["placebo", "8h 1%", "8h 2%", "8h 5%", "2h 20%", "4h 20%", "noise only", "missing only"]; kinds = ["neutro", "crispT", "crispTF"]
    R = {(k, c): [] for k in kinds for c in conds}
    for rep in range(reps):
        rng = np.random.default_rng(seed0 + rep); cl = rng.choice(V.shape[1], min(n_clients, V.shape[1]), replace=False); Vs = V[:, cl]; n = len(cl)
        pick = lambda f: rng.choice(n, max(1, int(round(f * n))), replace=False)
        S1, S2, S5, S20, S30 = pick(0.01), pick(0.02), pick(0.05), pick(0.20), pick(0.30)
        A = half_ctx(Vs, idx, 0, q)
        for c in conds:
            V2 = (Vs if c == "placebo" else plant_roll(Vs, S1, 8) if c == "8h 1%" else plant_roll(Vs, S2, 8) if c == "8h 2%" else plant_roll(Vs, S5, 8) if c == "8h 5%"
                  else plant_roll(Vs, S20, 2) if c == "2h 20%" else plant_roll(Vs, S20, 4) if c == "4h 20%" else plant_noise(Vs, S30, rng) if c == "noise only" else plant_missing(Vs, S30, rng))
            B = half_ctx(V2, idx, 1, q); cols = reduced_set([A, B], 0.60, 0.30)
            if len(cols) < 2: continue
            for k in kinds:
                r = stat_full(A, B, cols, k, cap)
                if not r["capped"]: R[(k, c)].append((r["cdi"], r["ham"], r["nc"]))
    rows = []
    print(f"\n##### MODULE 3: neutrosophic and crisp binarisation | window-relative, v2 triples | {reps} replicates of {n_clients} clients #####")
    for j, name in ((1, "HAMMING"), (0, "CDI")):
        print(f"\n--- {name}: 'AUC / d-prime' against the placebo (for the last two columns lower is better) ---")
        print(f"{'rule':8s} " + " ".join(f"{c:>12s}" for c in conds[1:]))
        for k in kinds:
            pl = np.array(R[(k, "placebo")])[:, j]; cells = []
            for c in conds[1:]:
                a = np.array(R[(k, c)])[:, j]; cells.append(f"{auc(a, pl):.2f}/{dprime(a, pl):5.1f}")
                rows.append(dict(statistic=name, rule=k, condition=c, n=len(a), auc=auc(a, pl), dprime=dprime(a, pl), placebo_mean=pl.mean(), condition_mean=a.mean()))
            print(f"{k:8s} " + " ".join(f"{x:>12s}" for x in cells))
    for k in kinds:
        print(f"placebo level {k}: Hamming {np.array(R[(k, 'placebo')])[:, 1].mean():.4f}, CDI {np.array(R[(k, 'placebo')])[:, 0].mean():.4f}, mean concepts {np.nanmean([r[2] for c in conds for r in R[(k, c)]]):.0f}")
    save_csv("module3_binarisation_rules", rows)

# ---------------- runners ----------------
def run_phase1(H, clients, reps_inv=30, reps_miss=20, reps_bin=30):
    versions()
    logged("module1_rescaling_and_shifts", m_inv, H, clients, reps=reps_inv)
    logged("module2_missing_readings", m_miss, H, clients, reps=reps_miss)
    logged("module3_binarisation_rules", m_bin, H, clients, reps=reps_bin)

def run_screening(H, clients):
    versions(); hh, V, idx = _year2013(H, clients)
    logged("part1_screening_real_attributes", part1, V, idx, reps=12)
    logged("part2a_reduced_set_settings", part2_real, H, clients)
    logged("part2b_2c_reference_band", part2_band, H, clients, reps=10)
    logged("part2d_screening_thresholds", part2_thresholds, H, clients, reps=10)
    logged("part3_screening_criteria", part3, V, idx, reps=12)

def run_case(H, clients):
    logged("case_study_concepts", case_study, H, clients, kinds=("neutro", "crispTF"))
