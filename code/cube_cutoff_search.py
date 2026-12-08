"""Search for separators at ranks m = 9..18 (floating point; the certificate is checked
separately by cube_cutoff_check.py).  For a profile u in R^m_{>=0} with B(u) = 12,
f(u) = (1, A, A^2, A^3, A^4, C, AC, D) with A, B, C, D the sums of H_2, H_4, H_6, H_8 at
y_i = sqrt(u_i).  We look for c in R^7 with sum_{j>=2} c_j (f_j(u) - b_j) >= g > 0 on all
profiles with at most two distinct positive values.  Cutting-plane LP; the result is
rounded to integers and written to data/cube_cutoff.json."""
import json, os, sys
import numpy as np
from scipy.optimize import linprog, minimize_scalar

def bvec(m):
    return np.array([1, 0, 2*(m+6), 8*(m+6), 12*(m+4)*(m+6), -96, 0, 792], float)

def fvec_profile(m, h, j, a, b):
    S = lambda k: j * a**k + (h - j) * b**k
    S1, S2, S3, S4 = S(1), S(2), S(3), S(4)
    A = S1 - m
    C = S3 - 15*S2 + 45*S1 - 15*m
    D = S4 - 28*S3 + 210*S2 - 420*S1 + 105*m
    return np.array([np.ones_like(A), A, A**2, A**3, A**4, C, A*C, D])

def arcs(m):
    """(h, j, rho1, rho2) for two-value arcs and (h, a) one-value points, at level 12."""
    out2, out1 = [], []
    for h in range(1, m + 1):
        e = 9*h - 3*m + 12
        if e < 0: continue
        if e == 0:
            out1.append((h, 3.0)); continue
        for s in (1, -1):
            a = 3 + s*np.sqrt(e/h)
            if a >= 0: out1.append((h, a))
        for j in range(1, h//2 + 1):
            if j == h: continue
            out2.append((h, j, np.sqrt(e/j), np.sqrt(e/(h-j))))
    return out2, out1

def sample(m, n=2000):
    out2, out1 = arcs(m)
    th = np.linspace(0, 2*np.pi, n, endpoint=False)
    F, tags = [], []
    for (h, j, r1, r2) in out2:
        a, b = 3 + r1*np.cos(th), 3 + r2*np.sin(th)
        ok = (a >= 0) & (b >= 0)
        F.append(fvec_profile(m, h, j, a[ok], b[ok]).T)
    for (h, a) in out1:
        F.append(fvec_profile(m, h, h, np.array([a]), np.array([0.0])).T)
    return np.vstack(F)

def solve(m, F, scale):
    b = bvec(m)
    G = (F - b)[:, 1:] / scale        # rows: profiles, cols: 7 features
    n = G.shape[1]
    # variables c (n), g ; maximize g s.t. G c >= g, -1 <= c <= 1
    cost = np.zeros(n + 1); cost[-1] = -1
    A_ub = np.hstack([-G, np.ones((G.shape[0], 1))])
    res = linprog(cost, A_ub=A_ub, b_ub=np.zeros(G.shape[0]),
                  bounds=[(-1, 1)]*n + [(None, None)], method="highs")
    return res.x[:n], res.x[-1]

def minP(m, c, scale, n=20000):
    """Dense evaluation of P = G c on the arcs (floating point)."""
    b = bvec(m)
    out2, out1 = arcs(m)
    th = np.linspace(0, 2*np.pi, n, endpoint=False)
    best = np.inf
    for (h, j, r1, r2) in out2:
        a, bb = 3 + r1*np.cos(th), 3 + r2*np.sin(th)
        ok = (a >= 0) & (bb >= 0)
        if not ok.any(): continue
        G = ((fvec_profile(m, h, j, a[ok], bb[ok]).T - b)[:, 1:] / scale) @ c
        best = min(best, G.min())
    for (h, a) in out1:
        G = ((fvec_profile(m, h, h, np.array([a]), np.array([0.0])).T - b)[:, 1:] / scale) @ c
        best = min(best, G.min())
    return best

if __name__ == "__main__":
    ms = [int(a) for a in sys.argv[1:]] or list(range(9, 19))
    np.seterr(all='ignore')
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "cube_cutoff.json")
    data = json.load(open(path)) if os.path.exists(path) else {}
    for m in ms:
        F = sample(m, 3000)
        scale = np.abs(F - bvec(m))[:, 1:].max(axis=0)
        c, g = solve(m, F, scale)
        md = minP(m, c, scale)
        # integer separator: c_int = round(c * Q / scale)
        Q = 10**12
        cint = [int(round(x)) for x in (c / scale * Q)]
        print(m, "LP margin", g, "dense min", md, flush=True)
        g_int = int(Q * min(g, md) / 2)
        data[str(m)] = {"c": cint, "g": g_int,
                        "note": "P_m = sum_{j=2..8} c[j-2] (f_j - b_j) - g; f = (1,A,A^2,A^3,A^4,C,AC,D)"}
    json.dump(data, open(path, "w"), indent=1)
