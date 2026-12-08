"""Certificate for the projected-ball theorem at k = 4, 5 (ranks 1..511).

For rank m and squared radius t > 0 the two signed errors are bounded sharply by
  e1(t) = U_m(t) + F_m(t) - 1,   e2(t) = 1 - F_m(t) - L_m(t),
F_m the chi^2_m distribution function, U_m = min(1, m/t, 2m/(2m+(t-m)^2)),
L_m = (m-t)^2/(2m+(m-t)^2) for t < m and 0 for t >= m.  U_m, L_m are nonincreasing, F_m
is increasing, so on [a,b]:  e1 <= U(a)+F(b)-1,  e2 <= 1-F(a)-L(b).  Beyond T = 4m+8:
e1 <= U(T), e2 <= 1-F(T).  For m = 1, 2 the first error on [0, 5m/4] is handled in the
paper (it is <= F_m(m)); the program certifies e1 on [5m/4, oo) and e2 on (0, oo).
Thresholds: 0.68 (m=1), 0.63 (m=2), 0.62 (3 <= m <= 511).
F_m(t) = P(m/2, t/2) is the regularized lower incomplete gamma function in Arb.
Output: data/radial.tsv (one row per rank: intervals used, certified max of each bound).
"""
import sys, os
from flint import arb, fmpq, ctx
ctx.prec = 256

def F(m, t):
    # raise the working precision until the ball is narrow (Arb balls are rigorous
    # at every precision; low precision only makes them wide)
    old = ctx.prec
    for p in (128, 256, 512, 1024, 2048, 4096):
        ctx.prec = p
        v = (arb(t) / 2).gamma_lower(arb(m) / 2, regularized=1)
        if v.rad() < arb(10) ** -30:
            break
    ctx.prec = old
    return v

def U(m, t):            # t: fmpq, exact
    t = fmpq(t)
    if t <= m:
        return arb(1)
    v = min(fmpq(m) / t, fmpq(2 * m) / (2 * m + (t - m) ** 2))
    return arb(v)

def L(m, t):
    t = fmpq(t)
    if t >= m:
        return arb(0)
    return arb((m - t) ** 2 / (2 * m + (m - t) ** 2))

def certify(m):
    thr = arb(fmpq(68, 100)) if m == 1 else arb(fmpq(63, 100)) if m == 2 else arb(fmpq(62, 100))
    T = fmpq(4 * m + 8)
    skip1 = fmpq(5 * m, 4) if m <= 2 else fmpq(0)
    n0 = 32
    pts = sorted(set([T * fmpq(i, n0) for i in range(n0 + 1)] + ([skip1] if m <= 2 else [])))
    stack = list(zip(pts[:-1], pts[1:]))
    Fc = {}
    def Fv(t):
        if t not in Fc:
            Fc[t] = F(m, t)
        return Fc[t]
    n_int, max1, max2 = 0, arb(0), arb(0)
    while stack:
        a, b = stack.pop()
        need1 = not (m <= 2 and b <= skip1)
        b1 = (U(m, a) + Fv(b) - 1) if need1 else arb(-1)
        b2 = 1 - Fv(a) - L(m, b)
        if (b1 < thr) and (b2 < thr):
            n_int += 1
            if need1:
                max1 = max(max1, b1.upper())
            max2 = max(max2, b2.upper())
            continue
        if b - a < fmpq(1, 2**30):
            raise RuntimeError(f"no certificate at m={m}, [{a},{b}]")
        c = (a + b) / 2
        stack += [(a, c), (c, b)]
    e1T, e2T = U(m, T), 1 - Fv(T)
    assert e1T < thr and e2T < thr
    return n_int, max1, max2, max(e1T, e2T).upper(), thr

if __name__ == "__main__":
    mmax = int(sys.argv[1]) if len(sys.argv) > 1 else 511
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "radial.tsv")
    rows = ["rank\tthreshold\tintervals\tmax_bound_e1\tmax_bound_e2\ttail_bound"]
    for m in range(1, mmax + 1):
        n, a1, a2, tl, thr = certify(m)
        rows.append(f"{m}\t{thr.mid().str(3, radius=False)}\t{n}\t{a1.str(6, radius=False)}\t{a2.str(6, radius=False)}\t{tl.str(4, radius=False)}")
        if m <= 5 or m % 50 == 0:
            print(rows[-1], flush=True)
    rows.append(f"# F_1(1) = {F(1, 1).str(15)} ; F_2(2) = {F(2, 2).str(15)}")
    open(out, "w").write("\n".join(rows) + "\n")
    print(rows[-1])
