"""E_2(1) = max_s H(s), H(s) = 1/(1+s^2) + Phi(s) - 1, and the first-order coefficient
sqrt(2)(1-s*^2)phi(s*)/3 of the high-rank projected-ball error.  s* is the unique root in
(0,1) of phi(s) = 2s/(1+s^2)^2; it is isolated by interval bisection on the sign of
g(s) = phi(s)(1+s^2)^2 - 2s (decreasing ratio argument in the paper).  Arb balls.
Output: data/e2.tsv"""
import os
from flint import arb, ctx
ctx.prec = 200
pi = arb.pi()
phi = lambda s: (-(s * s) / 2).exp() / (2 * pi).sqrt()
Phi = lambda s: 1 - (s / arb(2).sqrt()).erfc() / 2
g = lambda s: phi(s) * (1 + s * s) ** 2 - 2 * s
a, b = arb(0.2), arb(0.22)
assert g(a) > 0 and g(b) < 0
for _ in range(150):
    c = (a + b) / 2
    gc = g(c)
    if gc > 0: a = c
    elif gc < 0: b = c
    else: break
s = arb.union(a, b)
H = 1 / (1 + s * s) + Phi(s) - 1
coef = arb(2).sqrt() * (1 - s * s) * phi(s) / 3
lines = [f"s_star\t{s.str(30)}", f"E_2(1)\t{H.str(30)}", f"first_order_coefficient\t{coef.str(30)}",
         f"H(0.2)\t{(1/(1+arb(0.04))+Phi(arb(0.2))-1).str(10)}", f"2*phi(1)\t{(2*phi(arb(1))).str(10)}"]
print("\n".join(lines))
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "e2.tsv"), "w").write("\n".join(lines) + "\n")
