"""Certificate that the cube bound 6/(m+6) is attained for every m >= 19 (k = 8, 9).

(a) For m = 19..37: finitely many profiles u in R^m_{>=0} with B(u) = 12 and at most two
    distinct positive values, with positive weights solving  sum_i w_i f(u_i) = b_m.
    Profiles: h positive entries, j equal to a, h-j equal to b,
        a = 3 + sqrt(e/j) (1-t^2)/(1+t^2),  b = 3 + sqrt(e/(h-j)) 2t/(1+t^2),  e = 9h-3m+12,
    with rational t; one-value profiles a = 3 +- sqrt(e/h).  Points are chosen by an LP in
    floating point; the weights are then the solution of the square linear system on the
    chosen columns, enclosed with Arb (acb/arb matrices) and certified positive.
(b) A block of length l = 19 at level B = 0 with E f = (1, 0, 2l, 8l, 12l^2-24l, 0, 0, 0),
    certified the same way.  Cumulants of A add under independent concatenation, which
    gives every m >= 19 from m = 19..37.
Output: data/cube_sharp.json (exact point descriptions and weight enclosures), data/cube_sharp.tsv"""
import json, os, sys
import numpy as np
from fractions import Fraction as Fr
from scipy.optimize import linprog
from flint import arb, arb_mat, fmpq, ctx
ctx.prec = 256
np.seterr(all='ignore')

def target(m, block):
    if block:
        l = m
        return [1, 0, 2*l, 8*l, 12*l*l - 24*l, 0, 0, 0]
    return [1, 0, 2*(m+6), 8*(m+6), 12*(m+4)*(m+6), -96, 0, 792]

def fvals(m, h, j, a, b, num):
    S = lambda k: j * a**k + (h - j) * b**k
    S1, S2, S3, S4 = S(1), S(2), S(3), S(4)
    A = S1 - m
    C = S3 - 15*S2 + 45*S1 - 15*m
    D = S4 - 28*S3 + 210*S2 - 420*S1 + 105*m
    one = 1.0 if num else arb(1)
    return [one, A, A**2, A**3, A**4, C, A*C, D]

def level_e(m, h, L):
    return 9*h - 3*m + L          # j(a-3)^2 + (h-j)(b-3)^2 = e

def candidates(m, L, tgrid):
    """list of point descriptors (h, j, t) with t a Fraction, or (h, h, sign) one-value."""
    out = []
    for h in range(1, m + 1):
        e = level_e(m, h, L)
        if e < 0: continue
        if e == 0:
            out.append(("pt", h, 0)); continue
        for s in (1, -1):
            if 3 + s*np.sqrt(e/h) >= 0: out.append(("pt", h, s))
        for j in range(1, h // 2 + 1):
            if j == h: continue
            for t in tgrid:
                tf = float(t)
                a = 3 + np.sqrt(e/j) * (1 - tf*tf) / (1 + tf*tf)
                b = 3 + np.sqrt(e/(h-j)) * 2*tf / (1 + tf*tf)
                if a >= 0 and b >= 0:
                    out.append(("arc", h, j, t))
    return out

def ab(m, L, d, num):
    if d[0] == "pt":
        _, h, s = d
        e = level_e(m, h, L)
        a = (3 + s*np.sqrt(e/h)) if num else 3 + s * (arb(e)/h).sqrt()
        return h, h, a, (0.0 if num else arb(0))
    _, h, j, t = d
    e = level_e(m, h, L)
    if num:
        tf = float(t)
        return h, j, 3 + np.sqrt(e/j)*(1-tf*tf)/(1+tf*tf), 3 + np.sqrt(e/(h-j))*2*tf/(1+tf*tf)
    tq = fmpq(t.numerator, t.denominator)
    c, s = arb((1 - tq*tq) / (1 + tq*tq)), arb(2*tq / (1 + tq*tq))
    return h, j, 3 + (arb(e)/j).sqrt()*c, 3 + (arb(e)/(h-j)).sqrt()*s

def certify(m, L, block):
    tgrid = sorted(set(Fr(i, 16) for i in range(-160, 161)) | set(Fr(1, i) for i in range(1, 40)) | set(Fr(-1, i) for i in range(1, 40)))
    cands = candidates(m, L, tgrid)
    F = np.array([fvals(m, *ab(m, L, d, True), True) for d in cands]).T    # 8 x n
    bt = np.array(target(m, block), float)
    sc = np.abs(F).max(axis=1); sc[sc == 0] = 1
    res = linprog(np.zeros(F.shape[1]), A_eq=F / sc[:, None], b_eq=bt / sc, bounds=(0, None), method="highs-ds")
    if res.status != 0:
        return None
    sup = [i for i in np.argsort(-res.x) if res.x[i] > 1e-13][:8]
    if len(sup) < 8:
        raise RuntimeError("degenerate basis; adjust grid")
    pts = [cands[i] for i in sup]
    M = arb_mat(8, 8)
    for col, d in enumerate(pts):
        hh, jj, aa, bb = ab(m, L, d, False)
        assert aa >= 0 and (bb >= 0 or hh == jj), (m, d)     # entries of the profile are >= 0
        fv = fvals(m, hh, jj, aa, bb, False)
        for r in range(8):
            M[r, col] = fv[r]
    rhs = arb_mat(8, 1, [arb(v) for v in target(m, block)])
    w = M.solve(rhs)
    ws = [w[i, 0] for i in range(8)]
    ok = all(x > 0 for x in ws)
    return pts, ws, ok

if __name__ == "__main__":
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    out, rows = {}, ["case\tall_weights_certified_positive\tmin_weight_lower_bound"]
    jobs = [("block19", 19, 0, True)] + [(f"m{m}", m, 12, False) for m in range(19, 38)]
    for name, m, L, block in jobs:
        r = certify(m, L, block)
        if r is None:
            rows.append(f"{name}\tLP infeasible"); print(rows[-1]); continue
        pts, ws, ok = r
        out[name] = {"points": [[str(x) for x in d] for d in pts], "weights": [x.str(25) for x in ws]}
        mn = min(x.lower() for x in ws)
        rows.append(f"{name}\t{ok}\t{mn.str(4, radius=False)}"); print(rows[-1], flush=True)
    json.dump(out, open(os.path.join(base, "cube_sharp.json"), "w"), indent=1)
    open(os.path.join(base, "cube_sharp.tsv"), "w").write("\n".join(rows) + "\n")
