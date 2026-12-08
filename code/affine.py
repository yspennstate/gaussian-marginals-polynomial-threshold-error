"""Certified enclosure of E_{2m}(1) = sup_t [U_m(t) - P(G >= t)] (Theorem on affine halfspaces).

U_m(t) is the total weight, on nodes >= t, of the quadrature rule with nodes at the
roots of H_m(t) H_{m+1}(x) - H_{m+1}(t) H_m(x); the weight of a node x is 1/K_m(x,x),
K_m(x,x) = sum_{j<=m} H_j(x)^2/j!.  t is always rational with H_m(t) != 0, so the node
polynomial has rational coefficients; its roots are isolated rigorously by Arb
(python-flint fmpz_poly.complex_roots), weights and the normal tail are Arb balls.

Branch and bound on [-8, 8]: on [a, b] the excess is at most U(a) - Pbar(b), since U and
Pbar are nonincreasing.  For t <= -8 the excess is at most P(G < -8)... (1 - Pbar(-8)),
for t >= 8 at most U(8).  Point evaluations give lower bounds.
Usage: python3 affine.py [mmax] [gap]   (defaults 10, 1e-7). Output: data/affine.tsv
"""
import sys, heapq, os
from flint import arb, fmpq, fmpq_poly, fmpz_poly, ctx, fmpz

ctx.prec = 128

def hermite_polys(M):
    x = fmpq_poly([0, 1])
    H = [fmpq_poly([1]), x]
    for j in range(1, M + 1):
        H.append(x * H[j] - j * H[j - 1])
    return H

def evalq(p, t):          # exact rational evaluation
    r = fmpq(0)
    for c in reversed(p.coeffs()):
        r = r * t + c
    return r

class Rule:
    def __init__(self, m):
        self.m = m
        self.H = hermite_polys(m + 1)
        self.fact = [1]
        for j in range(1, m + 2):
            self.fact.append(self.fact[-1] * j)

    def K(self, x):       # x an arb
        s = arb(0)
        for j in range(self.m + 1):
            v = self.H[j](x) if False else self._ev(self.H[j], x)
            s += v * v / self.fact[j]
        return s

    @staticmethod
    def _ev(p, x):
        r = arb(0)
        for c in reversed(p.coeffs()):
            r = r * x + arb(c)
        return r

    def U(self, t):
        """t: fmpq with H_m(t) != 0. Returns arb ball containing U_m(t)."""
        m, H = self.m, self.H
        hm, hm1 = evalq(H[m], t), evalq(H[m + 1], t)
        assert hm != 0
        p = hm * H[m + 1] - hm1 * H[m]
        den = p.denom()
        cs = [c * den for c in p.coeffs()]
        assert all(c.q == 1 for c in cs)
        pz = fmpz_poly([c.p for c in cs])
        # coefficients of p*den are integers
        roots = pz.complex_roots()
        assert len(roots) == m + 1 and all(mult == 1 for _, mult in roots)
        tarb = arb(t)
        tot = 1 / self.K(tarb)      # the node t itself (exact rational)
        found_t = 0
        for z, _ in roots:
            assert z.imag.contains(0)
            xr = z.real
            if xr.overlaps(tarb):
                found_t += 1
                continue
            if xr > tarb:
                tot += 1 / self.K(xr)
            else:
                assert xr < tarb, (str(t), str(xr), str(tarb), str(pz))
        assert found_t == 1
        return tot

def pbar(t):
    return arb(t).__truediv__(arb(2).sqrt()).erfc() / 2

def generic(rule, t):
    return evalq(rule.H[rule.m], t) != 0

def enclose(m, gap):
    R = Rule(m)
    lo_t, hi_t = fmpq(-8), fmpq(8)
    # shift endpoints off the (finitely many) rational roots of H_m
    def ok(t):
        return generic(R, t)
    cache = {}
    def Ut(t):
        if t not in cache:
            cache[t] = R.U(t)
        return cache[t]
    def ub(a, b):
        return (Ut(a) - pbar(b)).upper()
    best_lo, best_t = arb(-1).lower(), None
    def point(t):
        nonlocal best_lo, best_t
        v = (Ut(t) - pbar(t)).lower()
        if v > best_lo:
            best_lo, best_t = v, t
    n0 = 64
    pts = [lo_t + (hi_t - lo_t) * fmpq(i, n0) for i in range(n0 + 1)]
    pts = [p if ok(p) else p + fmpq(1, 2**24) for p in pts]
    for p in pts:
        point(p)
    heap = []
    for a, b in zip(pts[:-1], pts[1:]):
        heapq.heappush(heap, (-float(ub(a, b)), a, b))
    ext_left = (1 - pbar(lo_t)).upper()          # t <= -8
    ext_right = Ut(hi_t).upper()                 # t >= 8 (U nonincreasing)
    evals = 0
    while True:
        u, a, b = heap[0]
        glob_up = max(-u, float(ext_left), float(ext_right))
        if glob_up - float(best_lo) <= gap:
            break
        heapq.heappop(heap)
        c = (a + b) / 2
        if not ok(c):
            c = c + (b - a) / 1024
        point(c); evals += 1
        for x, y in ((a, c), (c, b)):
            heapq.heappush(heap, (-float(ub(x, y)), x, y))
    up = max(-heap[0][0], float(ext_left), float(ext_right))
    # recompute the top interval bound in arb to be safe (floats only order the heap)
    top = max(ub(a, b) for _, a, b in heap)
    up_arb = max(top, ext_left, ext_right)
    return best_lo, up_arb, best_t, evals, len(heap)

if __name__ == "__main__":
    mmax = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    gap = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-7
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "affine.tsv")
    rows = ["k\tlower\tupper\tlower_attained_at_t\tbisections\tintervals"]
    for m in range(1, mmax + 1):
        lo, up, t, ev, nint = enclose(m, gap)
        lo_s, up_s = lo.str(12, radius=False), up.str(12, radius=False)
        row = f"{2*m},{2*m+1}\t{lo_s}\t{up_s}\t{float(t):.9f}\t{ev}\t{nint}"
        print(row, flush=True)
        rows.append(row)
    open(out, "w").write("\n".join(rows) + "\n")
