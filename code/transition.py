"""Lower bounds for E_{2d}(d) from quadrature masses: with Q_m the m-point Gauss-Hermite rule
(m = d), E_{2d}(d) >= max(W_m(floor(d/2)), W_m(d)/2), W_m(s) = sum of the s largest weights.
Weights 1/K_{m-1}(x,x) at the roots of H_m, roots isolated by Arb.  Also prints the
analytic bounds e^{-2d}/5 and 2exp(-pi^2 floor(d/2)^2/(8(d+1/2))).  Output: data/transition.tsv"""
import os, math
from flint import arb, fmpz_poly, ctx
ctx.prec = 200
def herm(m):
    H = [fmpz_poly([1]), fmpz_poly([0, 1])]
    for j in range(1, m):
        H.append(fmpz_poly([0, 1]) * H[j] - j * H[j - 1])
    return H
rows = ["d\tlower_bound_E_2d(d)\tupper_bound_on_gap_1-E\tanalytic_gap_lower e^{-2d}/5\tanalytic_gap_upper"]
for d in (2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 40):
    m = d
    H = herm(m + 1)
    roots = [z.real for z, _ in H[m].complex_roots()]
    fact = [math.factorial(j) for j in range(m + 1)]
    def K(x):
        return sum(((H[j](x)) ** 2) / fact[j] for j in range(m))
    w = sorted([1 / K(x) for x in roots], key=lambda v: -float(v.mid()))
    tot = sum(w)
    assert abs(float((tot - 1).mid())) < 1e-30
    W = lambda s: sum(w[:min(s, m)], arb(0))
    lb = max(W(d // 2), W(d) / 2, key=lambda v: float(v.lower()))
    gap_up = 1 - lb
    an_lo = math.exp(-2 * d) / 5
    an_up = 2 * math.exp(-math.pi ** 2 * (d // 2) ** 2 / (8 * (d + 0.5)))
    rows.append(f"{d}\t{lb.lower().str(8, radius=False)}\t{gap_up.upper().str(4, radius=False)}\t{an_lo:.3e}\t{an_up:.4g}")
    print(rows[-1])
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "transition.tsv"), "w").write("\n".join(rows) + "\n")
