"""
DEMG-NFCA v2  --  Dynamic Entropy-Guided Multi-Granular Neutrosophic FCA
Only needs numpy.   Run:  python demg_nfca_v2.py
"""
import numpy as np

# ----------------------------------------------------------------------
# 0. INPUT DATA
#    data[t][attribute] = list of (T, I, F) for objects o1, o2, o3
#    t1 = your Table 2.  t2 = the made-up change used in the hand example
#    (h5-o1 -> (0.2,0.1,0.8) and h6-o3 -> (0.8,0.1,0.2)). Replace with real t2.
# ----------------------------------------------------------------------
G = ["o1", "o2", "o3"]
M = ["h1", "h2", "h3", "h4", "h5", "h6"]

t1 = {
    "h1": [(1.0, 0.2, 0.3), (0.9, 0.1, 0.3), (0.1, 0.7, 0.3)],
    "h2": [(0.9, 0.1, 0.1), (0.9, 0.9, 0.9), (0.1, 0.2, 0.9)],
    "h3": [(0.1, 0.2, 0.9), (0.1, 0.6, 0.2), (0.2, 0.3, 0.8)],
    "h4": [(0.6, 0.0, 0.1), (0.1, 0.1, 0.9), (0.1, 0.3, 0.9)],
    "h5": [(0.9, 0.1, 0.2), (0.1, 0.9, 0.1), (0.1, 0.1, 0.9)],
    "h6": [(0.0, 0.0, 1.0), (0.9, 0.1, 0.1), (0.2, 0.1, 0.9)],
}
t2 = {m: list(v) for m, v in t1.items()}
t2["h5"][0] = (0.2, 0.1, 0.8)
t2["h6"][2] = (0.8, 0.1, 0.2)

contexts = {"t1": t1, "t2": t2}
THETA_U = 0.60      # ambiguity threshold
THETA_D = 0.30      # discrimination threshold
SCOPE = 'all'       # 'all' = thresholds over M (paper); 'reduced' = over M' only


# ----------------------------------------------------------------------
# Lines 1-5 : decisiveness d, ambiguity U, discriminability Delta
# ----------------------------------------------------------------------
def attribute_scores(ctx):
    scores = {}
    for m in M:
        arr = np.array(ctx[m])                      # shape (|G|, 3)
        T, I, F = arr[:, 0], arr[:, 1], arr[:, 2]
        d = np.abs(T - F) * (1 - I)                 # Eq.(1)
        U = 1 - d.mean()                            # Eq.(2)
        S = T - F
        delta = S.std()                             # Eq.(3) population std
        scores[m] = (U, delta, d)
    return scores


# ----------------------------------------------------------------------
# Line 6 : reduction  (attribute must pass at EVERY time point)
# ----------------------------------------------------------------------
def reduce_attributes(all_scores, theta_u, theta_d):
    keep = []
    for m in M:
        ok = all(all_scores[t][m][0] <= theta_u and all_scores[t][m][1] >= theta_d
                 for t in all_scores)
        if ok:
            keep.append(m)
    return keep


# ----------------------------------------------------------------------
# Lines 8-10 : dynamic thresholds, then scaling to 0/1
# scope='all'     : means over all attributes M (global scope, used in the paper)
# scope='reduced' : means over the reduced set M' only (the M'-scope variant)
# ----------------------------------------------------------------------
def scale(ctx, Mp, scope='all'):
    base = list(ctx) if scope == 'all' else Mp
    arr = np.array([ctx[m] for m in base])          # (|M| or |M'|, |G|, 3)
    a, b, c = arr[..., 0].mean(), arr[..., 1].mean(), arr[..., 2].mean()  # Eq.(5)
    binary = np.zeros((len(G), len(Mp)), dtype=int)
    for j, m in enumerate(Mp):
        for i in range(len(G)):
            T, I, F = ctx[m][i]
            binary[i, j] = int(T >= a and I <= b and F <= c)
    return binary, (a, b, c)


# ----------------------------------------------------------------------
# Line 12 : all formal concepts via NextClosure (Ganter)
# ----------------------------------------------------------------------
def concepts(binary, Mp):
    n_obj, n_att = binary.shape

    def intent_of(objs):                            # A'
        if not objs:
            return frozenset(range(n_att))
        return frozenset(j for j in range(n_att)
                         if all(binary[i, j] for i in objs))

    def extent_of(atts):                            # B'
        return frozenset(i for i in range(n_obj)
                         if all(binary[i, j] for j in atts))

    def closure(atts):                              # B''
        return intent_of(extent_of(atts))

    result = []
    A = closure(frozenset())
    result.append(A)
    while True:                                     # NextClosure loop
        found = False
        for i in range(n_att - 1, -1, -1):
            if i in A:
                continue
            base = frozenset(x for x in A if x < i) | {i}
            B = closure(base)
            if all((x in A) for x in B if x < i):   # lectic condition
                A = B
                result.append(A)
                found = True
                break
        if not found or len(A) == n_att:
            break
    out = []
    for B in result:
        E = extent_of(B)
        out.append((frozenset(G[i] for i in E), frozenset(Mp[j] for j in B)))
    return out


# ----------------------------------------------------------------------
# Line 14 : CDI
# ----------------------------------------------------------------------
def jaccard(a, b):
    return 1.0 if not (a | b) else len(a & b) / len(a | b)


def sim(c, d):
    return 0.5 * (jaccard(c[0], d[0]) + jaccard(c[1], d[1]))       # Eq.(6)


def cdi(C1, C2):
    fwd = np.mean([max(sim(c, d) for d in C2) for c in C1])
    bwd = np.mean([max(sim(c, d) for c in C1) for d in C2])
    return 1 - 0.5 * (fwd + bwd), fwd, bwd


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def fmt(c):
    return "({%s}, {%s})" % (",".join(sorted(c[0])), ",".join(sorted(c[1])))


if __name__ == "__main__":
    all_scores = {t: attribute_scores(c) for t, c in contexts.items()}

    for t, sc in all_scores.items():
        print(f"\n[{t}] attribute scores")
        print(f"{'attr':5}{'U':>9}{'Delta':>9}   d(o1,o2,o3)")
        for m, (U, dl, d) in sc.items():
            print(f"{m:5}{U:9.4f}{dl:9.4f}   {np.round(d, 3)}")

    Mp = reduce_attributes(all_scores, THETA_U, THETA_D)
    print(f"\nReduced attribute set M' (theta_U={THETA_U}, theta_D={THETA_D}): {Mp}")

    C = {}
    for t, ctx in contexts.items():
        binary, (a, b, c) = scale(ctx, Mp, SCOPE)
        print(f"\n[{t}] thresholds: alpha*={a:.4f}  beta*={b:.4f}  gamma*={c:.4f}")
        print("binary context K*:")
        print("     " + "  ".join(Mp))
        for i, g in enumerate(G):
            print(f"{g}   " + "   ".join(str(x) for x in binary[i]))
        C[t] = concepts(binary, Mp)
        print(f"concepts C({t}) [{len(C[t])}]:")
        for c_ in sorted(C[t], key=lambda x: (len(x[0]), sorted(x[1]))):
            print("  ", fmt(c_))

    value, f, b = cdi(C["t1"], C["t2"])
    print(f"\nforward mean = {f:.4f}, backward mean = {b:.4f}")
    print(f"CDI = {value:.4f}")
