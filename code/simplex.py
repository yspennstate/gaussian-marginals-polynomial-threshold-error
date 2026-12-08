"""Regular-simplex vertex neighborhoods at k = 4, 5.
(1) Criterion (B_N >= 2/N^2 iff the squares bound 2/N is sharp): exact rational counts.
(2) Symbolic checks: the factorization for N = (j+1)^2+1 and the leading term
    2 j^6 (8x^2 - 8x + 1) for N = j^2 + 2 + (4j+4)x.
(3) The five-vertex law: Sturm count of the sextic root, the 20-atom law, all 126 moments
    of degree <= 4 against Wick's formula (covariance 1 on the diagonal, -1/4 off it), the
    certificate F, its values on the three orbits and E F / F(v_1) = p.  mpmath, 80 digits.
Output: data/simplex.tsv"""
import os, itertools, math
from fractions import Fraction as Fr
from math import isqrt
import sympy as sp
import mpmath as mp

out = []
def allowed_pair(N):
    # nearest squares a <= N-2 <= b of nonnegative integers with the parity of N
    r = isqrt(N - 2)
    cand = [j for j in range(max(r - 3, 0), r + 4) if j % 2 == N % 2]
    sq = [j * j for j in cand]
    a = max(s for s in sq if s <= N - 2); b = min(s for s in sq if s >= N - 2)
    return a, b
def BN(N):
    a, b = allowed_pair(N); K = N * N
    return Fr(3 * N * N - 2 * N - N * (a + b) + a * b, (K - a) * (K - b))
def strict(N):
    return BN(N) < Fr(2, N * N)
assert not strict(4) and strict(5)
for M in (10**3, 10**4, 10**5, 10**6):
    c = sum(1 for N in range(4, M + 1) if strict(N))
    out.append(f"strict_count_N_4_to_{M}\t{c}\t{c/M:.6f}\t1/sqrt2={1/math.sqrt(2):.6f}")
    print(out[-1], flush=True)
# j^2 + 2 never strict, j < 300
assert all(not strict(j * j + 2) for j in range(2, 300))
out.append("N=j^2+2 (2<=j<300): no strict case")
j, x = sp.symbols('j x')
N = (j + 1) ** 2 + 1; K = N ** 2; a = j ** 2; b = (j + 2) ** 2
num = sp.expand(K * (3 * N ** 2 - 2 * N - N * (a + b) + a * b) - 2 * (K - a) * (K - b))
fac = sp.factor(num)
out.append(f"factor_N=(j+1)^2+1\t{fac}"); print(out[-1])
assert sp.expand(fac + 2 * j * (j + 1) ** 2 * (j + 2) * (j ** 2 + 2 * j + 4)) == 0
N = j ** 2 + 2 + (4 * j + 4) * x; K = N ** 2
num = sp.expand(K * (3 * N ** 2 - 2 * N - N * (a + b) + a * b) - 2 * (K - a) * (K - b))
lead = sp.Poly(num, j).all_coeffs()[0]; deg = sp.Poly(num, j).degree()
out.append(f"leading_term_in_j\tdeg {deg}, coefficient {sp.factor(lead)}"); print(out[-1])

# (3) five vertices
mp.mp.dps = 80
W = sp.symbols('w')
sext = 3645*W**6 + 1458*W**5 - 1944*W**4 - 324*W**3 + 288*W**2 + 12*W - 10
nroots = sp.Poly(sext, W).count_roots(sp.Rational(227, 1000), sp.Rational(228, 1000))
assert nroots == 1
out.append("sextic roots in (0.227,0.228) by Sturm: 1")
w = mp.findroot(lambda t: sum(c * t**k for k, c in enumerate([-10, 12, 288, -324, -1944, 1458, 3645])), mp.mpf('0.2273'))
u = (5 - 27 * w**2 - 3 * w) / (3 * (1 - w)); v = mp.sqrt(6) * w
p = 3 * (u + w) / (5 * (1 + u)); q1 = (mp.mpf(3) / 5 - p) * u**4; q2 = mp.mpf(9) / 10 * v**4
def vj(jj, t):
    return [t * mp.sqrt(mp.mpf(5 - jj) / jj)] * jj + [-t * mp.sqrt(mp.mpf(jj) / (5 - jj))] * (5 - jj)
def orbit(vec):
    return sorted(set(itertools.permutations([mp.nstr(c, 70) for c in vec])))
atoms = []
for jj, t, mass in ((1, mp.mpf(1), p), (1, -1 / u, q1), (2, -1 / v, q2)):
    pts = set(itertools.permutations(range(5)))
    base = vj(jj, t)
    perms = {tuple(base[i] for i in perm) for perm in itertools.permutations(range(5))}
    perms = list({tuple(mp.nstr(c, 60) for c in P): P for P in perms}.values())
    for P in perms:
        atoms.append((mass / len(perms), P))
assert len(atoms) == 20
out.append(f"w\t{mp.nstr(w, 40)}"); out.append(f"p=P5*\t{mp.nstr(p, 40)}")
out.append(f"masses p,q1,q2\t{mp.nstr(p, 20)}\t{mp.nstr(q1, 20)}\t{mp.nstr(q2, 20)}\tsum={mp.nstr(p+q1+q2, 30)}")
Sig = [[1 if i == k else mp.mpf(-1) / 4 for k in range(5)] for i in range(5)]
def wick(idx):
    if len(idx) == 0: return mp.mpf(1)
    if len(idx) % 2: return mp.mpf(0)
    f, rest = idx[0], idx[1:]
    return sum(Sig[f][rest[i]] * wick(rest[:i] + rest[i + 1:]) for i in range(len(rest)))
maxerr = mp.mpf(0); count = 0
for e in itertools.product(range(5), repeat=5):
    if sum(e) > 4: continue
    idx = [i for i in range(5) for _ in range(e[i])]
    lhs = sum(m_ * mp.fprod(P[i] ** e[i] for i in range(5)) for m_, P in atoms)
    maxerr = max(maxerr, abs(lhs - wick(idx))); count += 1
out.append(f"moments_checked\t{count}\tmax_abs_error\t{mp.nstr(maxerr, 5)}"); print(out[-1])
b1, b2 = mp.mpf(3) / 2, 1 / mp.sqrt(6)
a1, a2 = u / b1, v / b2
B = 2 * (a2 * v**2 - a1 * u**2) / (a1 - a2); C = 2 * a1 * (B + 2 * u**2)
assert abs(C - 2 * a2 * (B + 2 * v**2)) < mp.mpf(10) ** -60
Mx = mp.matrix([[1, 1 + b1**2], [1, 1 + b2**2]]); rhs = mp.matrix([u**2 * (B + 3 * u**2), v**2 * (B + 3 * v**2)])
D, E = mp.lu_solve(Mx, rhs)
def Fv(y):
    M = lambda i: sum(c**i for c in y) / 5
    return 1 + B * M(2) + C * M(3) + D * M(2)**2 + E * M(4)
F1 = Fv(vj(1, 1)); F2 = Fv(vj(1, -1 / u)); F3 = Fv(vj(2, -1 / v))
EF = 1 + B + D * mp.mpf(3) / 2 + 3 * E
out.append(f"B\t{mp.nstr(B, 20)}\tC\t{mp.nstr(C, 20)}\tD\t{mp.nstr(D, 20)}\tE\t{mp.nstr(E, 20)}")
out.append(f"F(v1)\t{mp.nstr(F1, 20)}\tF on other orbits\t{mp.nstr(F2, 5)}\t{mp.nstr(F3, 5)}")
out.append(f"E_gauss F / F(v1)\t{mp.nstr(EF / F1, 40)}\tminus p\t{mp.nstr(EF / F1 - p, 5)}")
# factorization on two-value orbits, symbolic in t with numeric coefficients
for jj, h, bb in ((1, u, b1), (2, v, b2)):
    for tt in [mp.mpf(k) / 7 for k in range(-30, 31)]:
        lhs = 1 + B * tt**2 + C * bb * tt**3 + (D + E * (1 + bb**2)) * tt**4
        rhs_ = (1 + h * tt)**2 * ((1 - h * tt)**2 + (B + 2 * h**2) * tt**2)
        assert abs(lhs - rhs_) < mp.mpf(10) ** -50
        assert abs(lhs - Fv(vj(jj, tt))) < mp.mpf(10) ** -50
out.append("factorization of F on both two-value orbit types: verified at 61 points each to 1e-50")
for line in out[-6:]: print(line)
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "simplex.tsv"), "w").write("\n".join(out) + "\n")
