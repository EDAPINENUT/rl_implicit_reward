#!/usr/bin/env python3
"""Agent C -- Section 4.3 of blog.md (partial pooling).

Checks, independently re-derived (exact Fraction arithmetic, finite
probability spaces so that every expectation is an exact sum):
  (a) linearity g(W_gamma) = g(I) + gamma Delta g, and that W_gamma is a
      valid weight matrix (nonnegative, unit row sums);
  (b) the quadratic (29);
  (c) gamma* = clip(-cross / E||Delta g||^2, 0, 1) is the minimiser on [0,1];
  (d) "increasing gamma from 0 lowers the MSE iff the cross term is negative",
      in both directions, plus the degenerate case Delta g = 0 a.s.;
  (e) the pseudocode row (1-gamma) A_i (x_i - xi_i) + gamma C_bar equals
      sum_j (W_gamma)_ij A_j (x_j - xi_i) when the advantages are centered,
      and fails when they are not;
  (f) Remark 2: after RMS normalisation the mixed direction is not affine
      in gamma.

Standard library only.  Run:  python3 C_partial_pooling.py
"""

import random
import sys
from fractions import Fraction as F

random.seed(7717)
FAILED = 0


def check(name, ok):
    global FAILED
    print(("PASS  " if ok else "FAIL  ") + name)
    if not ok:
        FAILED += 1


def tr(A):
    return [list(c) for c in zip(*A)]


def mv(A, x):
    return [sum(a * b for a, b in zip(row, x)) for row in A]


def vadd(a, b):
    return [p + q for p, q in zip(a, b)]


def vsub(a, b):
    return [p - q for p, q in zip(a, b)]


def smul(s, a):
    return [s * p for p in a]


def dot(a, b):
    return sum(p * q for p, q in zip(a, b))


def veq(a, b):
    return all(p == q for p, q in zip(a, b))


def zeros(n):
    return [F(0)] * n


def rnd():
    return F(random.randint(-9, 9), random.randint(1, 5))


def rmat(n, m):
    return [[rnd() for _ in range(m)] for _ in range(n)]


def rvec(n):
    return [rnd() for _ in range(n)]


P, D, K = 3, 2, 4


def ident(n):
    return [[F(1) if i == j else F(0) for j in range(n)] for i in range(n)]


def uniform(n):
    return [[F(1, n)] * n for _ in range(n)]


def W_gamma(gam, n=K):
    return [[(1 - gam) * (F(1) if i == j else F(0)) + gam * F(1, n) for j in range(n)]
            for i in range(n)]


def g_of(W, B, A, Y, xi):
    """(27) with n = K and B_i = J_i^T T_i."""
    out = zeros(len(B[0]))
    for i in range(K):
        s = zeros(D)
        for j in range(K):
            s = vadd(s, smul(W[i][j] * A[j], vsub(Y[j], xi[i])))
        out = vadd(out, mv(B[i], s))
    return smul(F(1, K), out)


print("=" * 72)
print("Section 4.3 -- partial pooling")
print("=" * 72)

# (a) ---------------------------------------------------------------------------
B = [rmat(P, D) for _ in range(K)]
r = rvec(K)
A = [ri - sum(r) / K for ri in r]
Y = [rvec(D) for _ in range(K)]
xi = [rvec(D) for _ in range(K)]
gI = g_of(ident(K), B, A, Y, xi)
gP = g_of(uniform(K), B, A, Y, xi)
dg = vsub(gP, gI)
ok_lin = True
ok_valid = True
for num in range(0, 11):
    gam = F(num, 10)
    Wg = W_gamma(gam)
    ok_lin = ok_lin and veq(g_of(Wg, B, A, Y, xi), vadd(gI, smul(gam, dg)))
    ok_valid = ok_valid and all(e >= 0 for row in Wg for e in row) and \
        all(sum(row) == 1 for row in Wg)
check("(4.3) linearity: g(W_gamma) = g(I) + gamma (g(P)-g(I)) for gamma in {0,0.1,...,1}", ok_lin)
check("(4.3) W_gamma is a valid weight matrix (w_ij >= 0, unit row sums)", ok_valid)


# (b)-(d) -----------------------------------------------------------------------
def ensemble(nscen, target_scale=F(1)):
    """A finite, equiprobable ensemble of groups; returns (g0_list, dg_list, gstar)."""
    g0s, dgs = [], []
    for _ in range(nscen):
        Bq = [rmat(P, D) for _ in range(K)]
        rq = rvec(K)
        Aq = [v - sum(rq) / K for v in rq]
        Yq = [rvec(D) for _ in range(K)]
        xq = [rvec(D) for _ in range(K)]
        a = g_of(ident(K), Bq, Aq, Yq, xq)
        b = g_of(uniform(K), Bq, Aq, Yq, xq)
        g0s.append(a)
        dgs.append(vsub(b, a))
    gstar = smul(target_scale * F(1, nscen), [sum(c) for c in zip(*g0s)])
    return g0s, dgs, gstar


def E_of(g0s, dgs, gstar, gam):
    n = len(g0s)
    tot = F(0)
    for a, d in zip(g0s, dgs):
        v = vsub(vadd(a, smul(gam, d)), gstar)
        tot += dot(v, v)
    return tot / n


def pieces(g0s, dgs, gstar):
    n = len(g0s)
    cross = sum(dot(vsub(a, gstar), d) for a, d in zip(g0s, dgs)) / n
    quad = sum(dot(d, d) for d in dgs) / n
    return cross, quad


for label, scale in (("ensemble A", F(3)), ("ensemble B", F(-2))):
    g0s, dgs, gstar = ensemble(6, scale)
    cross, quad = pieces(g0s, dgs, gstar)
    label = "%s, cross %s 0" % (label, "<" if cross < 0 else ">")
    E0 = E_of(g0s, dgs, gstar, F(0))
    ok_quad = all(E_of(g0s, dgs, gstar, F(n, 8)) == E0 + 2 * F(n, 8) * cross + F(n, 8) ** 2 * quad
                  for n in range(0, 9))
    check("(29) expansion E(gamma) = E(0) + 2 gamma cross + gamma^2 E||dg||^2  [%s]" % label,
          ok_quad)
    raw = -cross / quad
    gstar_clip = F(0) if raw < 0 else (F(1) if raw > 1 else raw)
    grid = [F(n, 400) for n in range(401)]
    best = min(grid, key=lambda gm: E_of(g0s, dgs, gstar, gm))
    ok_min = all(E_of(g0s, dgs, gstar, gstar_clip) <= E_of(g0s, dgs, gstar, gm) for gm in grid)
    check("gamma* = clip(-cross/E||dg||^2,0,1) minimises E on [0,1]  [%s] (grid argmin %s, gamma* %s)"
          % (label, float(best), float(gstar_clip)), ok_min)
    small = F(1, 1000)
    lowers = E_of(g0s, dgs, gstar, small) < E0
    check("'increasing gamma from 0 lowers the MSE iff cross < 0' holds here  [%s] (cross=%s)"
          % (label, float(cross)), lowers == (cross < 0))

# degenerate case: Delta g = 0 almost surely -> cross = 0, E constant, gamma* undefined (0/0)
g0s = [rvec(P) for _ in range(4)]
dgs = [zeros(P) for _ in range(4)]
gstar = rvec(P)
cross, quad = pieces(g0s, dgs, gstar)
constE = all(E_of(g0s, dgs, gstar, F(n, 10)) == E_of(g0s, dgs, gstar, F(0)) for n in range(11))
check("degenerate case E||Delta g||^2 = 0: E(gamma) constant, cross = 0, gamma* formula is 0/0",
      quad == 0 and cross == 0 and constE)

# (e) ---------------------------------------------------------------------------
gam = F(2, 5)
xbar = smul(F(1, K), [sum(Y[j][c] for j in range(K)) for c in range(D)])
C_bar = zeros(D)
for j in range(K):
    C_bar = vadd(C_bar, smul(F(1, K) * A[j], vsub(Y[j], xbar)))
ok_code = True
for i in range(K):
    full = zeros(D)
    for j in range(K):
        full = vadd(full, smul(W_gamma(gam)[i][j] * A[j], vsub(Y[j], xi[i])))
    code = vadd(smul((1 - gam) * A[i], vsub(Y[i], xi[i])), smul(gam, C_bar))
    ok_code = ok_code and veq(full, code)
check("(4.3) pseudocode row: (1-g) A_i (x_i - ref_i) + g C_bar == sum_j (W_g)_ij A_j (x_j - ref_i)",
      ok_code)
check("(4.3) pseudocode: C_bar = mean_j A_j (x_j - xbar) equals mean_j A_j x_j (centered A)",
      veq(C_bar, smul(F(1, K), [sum(A[j] * Y[j][c] for j in range(K)) for c in range(D)])))
# with non-centered advantages the stated cancellation fails
A_nc = rvec(K)
bad = False
for i in range(K):
    full = zeros(D)
    for j in range(K):
        full = vadd(full, smul(W_gamma(gam)[i][j] * A_nc[j], vsub(Y[j], xi[i])))
    Cnc = zeros(D)
    for j in range(K):
        Cnc = vadd(Cnc, smul(F(1, K) * A_nc[j], vsub(Y[j], xbar)))
    code = vadd(smul((1 - gam) * A_nc[i], vsub(Y[i], xi[i])), smul(gam, Cnc))
    bad = bad or not veq(full, code)
check("(4.3) the stated cancellation really needs sum_j A_j = 0 (fails for non-centered A)",
      sum(A_nc) != 0 and bad)

# (f) ---------------------------------------------------------------------------
# Remark 2: RMS-normalising the mixed direction destroys the affine dependence.
def rms_normalise(v):
    nrm = sum(float(c) ** 2 for c in v) ** 0.5
    return [float(c) / (nrm / (D ** 0.5)) for c in v]


d0 = [float(c) for c in vadd(smul(A[0], vsub(Y[0], xi[0])), zeros(D))]
mix = {}
for gm in (0.0, 0.5, 1.0):
    gmF = F(int(gm * 2), 2)
    v = vadd(smul((1 - gmF) * A[0], vsub(Y[0], xi[0])), smul(gmF, C_bar))
    mix[gm] = rms_normalise(v)
lin_pred = [0.5 * (a + b) for a, b in zip(mix[0.0], mix[1.0])]
check("Remark 2: after RMS normalisation the direction at gamma=1/2 is not the midpoint",
      max(abs(a - b) for a, b in zip(mix[0.5], lin_pred)) > 1e-6)
check("Remark 2: before normalisation it IS the midpoint (affine in gamma)",
      max(abs(float(a) - float(b)) for a, b in zip(
          vadd(smul(F(1, 2) * A[0], vsub(Y[0], xi[0])), smul(F(1, 2), C_bar)),
          smul(F(1, 2), vadd(smul(A[0], vsub(Y[0], xi[0])), C_bar)))) < 1e-18)


# ---------------------------------------------------------------------------
# deep-thinking.md, section 1.2: in the i.i.d. Gaussian model of Section 4.2 of blog.md
# the minimizer of (28) is close to 1/(1 + rho^2 (K-2)) and passes through 1/2
# exactly where U and I tie, rho^2 (K-2) = 1.
# ---------------------------------------------------------------------------
import math
import random


def gamma_star_mc(K, rho, mJ=1.0, md=1.0, vJ=1.0, vd=1.0, reps=60000, seed=11):
    rng = random.Random(seed)
    sJ, sd = math.sqrt(vJ), math.sqrt(vd)
    target = mJ * md + rho * sJ * sd
    num = den = 0.0
    for _ in range(reps):
        J, d = [], []
        for _ in range(K):
            z1, z2 = rng.gauss(0, 1), rng.gauss(0, 1)
            J.append(mJ + sJ * z1)
            d.append(md + sd * (rho * z1 + math.sqrt(1 - rho * rho) * z2))
        gI = sum(a * b for a, b in zip(J, d)) / K
        gU = (sum(J) / K) * (sum(d) / K)
        delta = gU - gI
        num += -(gI - target) * delta
        den += delta * delta
    return max(0.0, min(1.0, num / den))


worst = 0.0
for K in (4, 8, 16):
    for rho in (0.2, 0.3, 0.45, 0.6):
        approx = 1 / (1 + rho ** 2 * (K - 2))
        worst = max(worst, abs(gamma_star_mc(K, rho) - approx))
check(f"deep-thinking.md 1.2: gamma* is approximated by 1/(1+rho^2(K-2)) (max abs. error {worst:.3f})", worst < 0.09)

tie = max(abs(gamma_star_mc(K, 1 / math.sqrt(K - 2)) - 0.5) for K in (4, 8, 16))
check(f"deep-thinking.md 1.2: gamma* = 1/2 at the I-U tie rho^2(K-2) = 1 (max abs. error {tie:.3f})", tie < 0.06)

mono = all(gamma_star_mc(K, 0.5) > gamma_star_mc(K2, 0.5) for K, K2 in ((4, 8), (8, 16)))
check("deep-thinking.md 1.2: at fixed correlation, gamma* decreases when K grows", mono)

scale_free = abs(gamma_star_mc(8, 0.4, md=1.0, vd=1.0) - gamma_star_mc(8, 0.4, md=5.0, vd=25.0)) < 0.03
check("deep-thinking.md 1.2: gamma* is invariant to rescaling the directions", scale_free)

print()
print("failed checks:", FAILED)
sys.exit(1 if FAILED else 0)
