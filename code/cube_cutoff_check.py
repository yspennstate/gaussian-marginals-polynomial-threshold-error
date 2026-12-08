"""Interval certificate for strictness of the cube bound 6/(m+6) at ranks m = 9..18 (k = 8, 9).

Reads the integer separators c_m (7 entries, for f_2..f_8) from data/cube_cutoff.json and
the integer g_m, and proves with Arb ball arithmetic that
    P_m(u) = sum_{j=2}^{8} c_{m,j} (f_j(u) - b_{m,j}) - g_m > 0
at every u in R^m_{>=0} with B(u) = 12 and at most two distinct positive values.
Such a profile has h positive entries, j equal to a and h-j equal to b, with
    j (a-3)^2 + (h-j)(b-3)^2 = e := 9h - 3m + 12.
Two-value profiles: a = 3 + sqrt(e/j) cos(t), b = 3 + sqrt(e/(h-j)) sin(t), 1 <= j <= h/2,
t in [0, 2 pi]; intervals on which a or b is certified negative are discarded, the rest are
bisected until P_m is certified positive by the mean-value form
    P(t) in P(t0) + P'(T) (T - t0)
with P' computed by forward differentiation in ball arithmetic.  One-value profiles
a = 3 +- sqrt(e/h) (and a = 3 if e = 0) are evaluated directly.
Output: data/cube_cutoff.tsv.  Its last column is the smallest lower endpoint of the certified
enclosures of P_m, divided by g_m; it is not the minimum of P_m/g_m over the level set."""
import json, os, sys
from flint import arb, fmpq, ctx
ctx.prec = 160

def bvec(m):
    return [1, 0, 2*(m+6), 8*(m+6), 12*(m+4)*(m+6), -96, 0, 792]

def Pval(m, c, g, h, j, a, da, b, db):
    """value and derivative of P on a profile (a, b with derivatives da, db)."""
    nb = h - j
    S, dS = [None]*5, [None]*5
    for k in range(1, 5):
        S[k] = j * a**k + nb * b**k
        dS[k] = j * k * a**(k-1) * da + nb * k * b**(k-1) * db
    A, dA = S[1] - m, dS[1]
    C = S[3] - 15*S[2] + 45*S[1] - 15*m
    dC = dS[3] - 15*dS[2] + 45*dS[1]
    D = S[4] - 28*S[3] + 210*S[2] - 420*S[1] + 105*m
    dD = dS[4] - 28*dS[3] + 210*dS[2] - 420*dS[1]
    f = [A, A**2, A**3, A**4, C, A*C, D]
    df = [dA, 2*A*dA, 3*A**2*dA, 4*A**3*dA, dC, dA*C + A*dC, dD]
    bm = bvec(m)
    P = -arb(g)
    dP = arb(0)
    for i in range(7):
        P += c[i] * (f[i] - bm[i+1])
        dP += c[i] * df[i]
    return P, dP

def check(m, c, g):
    stats = {"arcs": 0, "intervals": 0, "discarded": 0, "points": 0, "min_lower": None}
    def note(v):
        lo = v.lower()
        if stats["min_lower"] is None or lo < stats["min_lower"]:
            stats["min_lower"] = lo
    twopi = 2 * arb.pi()
    for h in range(1, m + 1):
        e = 9*h - 3*m + 12
        if e < 0:
            continue
        if e == 0:
            P, _ = Pval(m, c, g, h, h, arb(3), arb(0), arb(0), arb(0))
            assert P > 0, (m, h, "e=0"); note(P); stats["points"] += 1
            continue
        for s in (1, -1):
            a = 3 + s * (arb(e) / h).sqrt()
            if a < 0:
                continue
            assert a > 0
            P, _ = Pval(m, c, g, h, h, a, arb(0), arb(0), arb(0))
            assert P > 0, (m, h, "one-value"); note(P); stats["points"] += 1
        for j in range(1, h // 2 + 1):
            if j == h:
                continue
            stats["arcs"] += 1
            r1, r2 = (arb(e) / j).sqrt(), (arb(e) / (h - j)).sqrt()
            n0 = 256
            stack = [(fmpq(i, n0), fmpq(i + 1, n0)) for i in range(n0)]   # fractions of 2 pi
            while stack:
                lo, hi = stack.pop()
                T = arb.union(twopi * arb(lo), twopi * arb(hi))
                a, b = 3 + r1 * T.cos(), 3 + r2 * T.sin()
                if a < 0 or b < 0:
                    stats["discarded"] += 1
                    continue
                t0 = twopi * arb((lo + hi) / 2)
                P0, _ = Pval(m, c, g, h, j, 3 + r1 * t0.cos(), arb(0), 3 + r2 * t0.sin(), arb(0))
                _, dP = Pval(m, c, g, h, j, a, -r1 * T.sin(), b, r2 * T.cos())
                rad = twopi * arb((hi - lo) / 2)
                Pint = P0 + dP * arb(0, rad.upper())
                if Pint > 0:
                    stats["intervals"] += 1; note(Pint)
                    continue
                if hi - lo < fmpq(1, 2**40):
                    raise RuntimeError(f"not certified: m={m} h={h} j={j} t in [{lo},{hi}]*2pi")
                mid = (lo + hi) / 2
                stack += [(lo, mid), (mid, hi)]
    return stats

if __name__ == "__main__":
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    data = json.load(open(os.path.join(base, "cube_cutoff.json")))
    rows = ["m\tg_m\tarcs\tcertified_intervals\tdiscarded_infeasible\tpoints\tmin_lower_endpoint_of_certified_enclosures_over_g"]
    for m in range(9, 19):
        c, g = data[str(m)]["c"], data[str(m)]["g"]
        st = check(m, c, g)
        rows.append(f"{m}\t{g}\t{st['arcs']}\t{st['intervals']}\t{st['discarded']}\t{st['points']}\t{(st['min_lower']/g).str(4, radius=False)}")
        print(rows[-1], flush=True)
    open(os.path.join(base, "cube_cutoff.tsv"), "w").write("\n".join(rows) + "\n")
