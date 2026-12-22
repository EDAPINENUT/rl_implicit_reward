#!/usr/bin/env python3
"""Agent C -- Section 4.2 of blog.md.

Checks, independently re-derived (exact Fraction arithmetic):
  (a) the two orders of summation (29);
  (b) the proposition: g(W) = g(I) for all u  <=>  sum_i w_ij B_i = B_j;
      sufficiency with non-trivial W, necessity via the proof's construction;
  (c) the corollary for equal B_i (unit column sums), incl. a counter-case;
  (d) the exact pooling error (31);
  (e) the one-dimensional counterexample (g(I) = 1, g(P) = 0);
  (f) the extra term for different reference points;
  (g) the FDFO / ART instantiation at one time step, including the sign:
      g(I) - g(P) = (31) + term, i.e. the group-wise update minus the
      sample-wise update is MINUS that quantity.

Standard library only.  Run:  python3 C_pooling.py
"""

import random
import sys
from fractions import Fraction as F

random.seed(4202)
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


def madd(A, B):
    return [[p + q for p, q in zip(r1, r2)] for r1, r2 in zip(A, B)]


def mscale(s, A):
    return [[s * p for p in row] for row in A]


def meq(A, B):
    return all(p == q for r1, r2 in zip(A, B) for p, q in zip(r1, r2))


def veq(a, b):
    return all(p == q for p, q in zip(a, b))


def rnd():
    return F(random.randint(-9, 9), random.randint(1, 5))


def rmat(n, m):
    return [[rnd() for _ in range(m)] for _ in range(n)]


def rvec(n):
    return [rnd() for _ in range(n)]


def zeros(n):
    return [F(0)] * n


def zmat(n, m):
    return [[F(0)] * m for _ in range(n)]


P, D, K = 3, 2, 4


def ident(n):
    return [[F(1) if i == j else F(0) for j in range(n)] for i in range(n)]


def uniform(n):
    return [[F(1, n)] * n for _ in range(n)]


def g_rows(W, B, u):
    """(1/K) sum_i B_i sum_j w_ij u_j  -- left side of (29)."""
    Kk = len(B)
    out = zeros(len(B[0]))
    for i in range(Kk):
        s = zeros(len(u[0]))
        for j in range(Kk):
            s = vadd(s, smul(W[i][j], u[j]))
        out = vadd(out, mv(B[i], s))
    return smul(F(1, Kk), out)


def g_cols(W, B, u):
    """(1/K) sum_j (sum_i w_ij B_i) u_j  -- right side of (29)."""
    Kk = len(B)
    out = zeros(len(B[0]))
    for j in range(Kk):
        Mj = zmat(len(B[0]), len(B[0][0]))
        for i in range(Kk):
            Mj = madd(Mj, mscale(W[i][j], B[i]))
        out = vadd(out, mv(Mj, u[j]))
    return smul(F(1, Kk), out)


def random_row_stochastic(n):
    W = []
    for _ in range(n):
        w = [F(random.randint(0, 6)) for _ in range(n)]
        if sum(w) == 0:
            w[0] = F(1)
        s = sum(w)
        W.append([e / s for e in w])
    return W


print("=" * 72)
print("Section 4.2 -- when combining samples leaves the update unchanged")
print("=" * 72)

B = [rmat(P, D) for _ in range(K)]         # B_i = J_i^T T_i  (P x D)
u = [rvec(D) for _ in range(K)]
W = random_row_stochastic(K)

# (a) ---------------------------------------------------------------------------
check("(29): both orders of summation agree (random W, B, u)",
      veq(g_rows(W, B, u), g_cols(W, B, u)))


# (b) ---------------------------------------------------------------------------
def condition(W, B):
    Kk = len(B)
    for j in range(Kk):
        Mj = zmat(len(B[0]), len(B[0][0]))
        for i in range(Kk):
            Mj = madd(Mj, mscale(W[i][j], B[i]))
        if not meq(Mj, B[j]):
            return False
    return True


# sufficiency, example 1: scalar B = (1, 2), W = [[1/2,1/2],[1/4,3/4]] solves W^T B = B
Bs = [[[F(1)]], [[F(2)]]]
Ws = [[F(1, 2), F(1, 2)], [F(1, 4), F(3, 4)]]
ok = condition(Ws, Bs)
for _ in range(20):
    uu = [[rnd()], [rnd()]]
    ok = ok and veq(g_rows(Ws, Bs, uu), g_rows(ident(2), Bs, uu))
check("Proposition, sufficiency: non-trivial W, unequal B_i (scalar case) -> g(W)=g(I) for all u", ok)

# sufficiency, example 2: B_1 = B_2 != B_3, W pools only samples 1 and 2
B12 = rmat(P, D)
B3 = rmat(P, D)
Bm = [B12, B12, B3]
Wm = [[F(1, 2), F(1, 2), F(0)], [F(1, 2), F(1, 2), F(0)], [F(0), F(0), F(1)]]
ok = condition(Wm, Bm)
for _ in range(20):
    uu = [rvec(D) for _ in range(3)]
    ok = ok and veq(g_rows(Wm, Bm, uu), g_rows(ident(3), Bm, uu))
check("Proposition, sufficiency: pooling only among outputs with equal B_i (matrix case)", ok)

# necessity: W = P with unequal B_i violates the condition; the proof's choice
# u_l = 0 (l != j), u_j = e_c exposes a difference
Wp = uniform(K)
viol = not condition(Wp, B)
found = False
for j in range(K):
    for c in range(D):
        uu = [zeros(D) for _ in range(K)]
        uu[j] = [F(1) if q == c else F(0) for q in range(D)]
        if not veq(g_rows(Wp, B, uu), g_rows(ident(K), B, uu)):
            found = True
check("Proposition, necessity: condition fails -> the proof's u (one basis vector) gives g(W) != g(I)",
      viol and found)

# (c) ---------------------------------------------------------------------------
B0 = rmat(P, D)
Beq = [B0] * K
perm = [[F(1) if j == (i + 1) % K else F(0) for j in range(K)] for i in range(K)]
dstoch = [[F(1, 3) * a + F(2, 3) * b for a, b in zip(r1, r2)] for r1, r2 in zip(Wp, perm)]
ok = True
for Wt in (Wp, perm, dstoch):
    for _ in range(10):
        uu = [rvec(D) for _ in range(K)]
        ok = ok and veq(g_rows(Wt, Beq, uu), g_rows(ident(K), Beq, uu))
check("Corollary: equal nonzero B_i -> P, a permutation and a doubly stochastic mix preserve g", ok)
# a row-stochastic W whose column sums are not all 1 does not preserve the update
Wbad = [[F(1)] + [F(0)] * (K - 1) for _ in range(K)]   # every row puts weight 1 on sample 1
colsum = [sum(Wbad[i][j] for i in range(K)) for j in range(K)]
uu = [rvec(D) for _ in range(K)]
check("Corollary counter-case: equal B_i but column sums != 1 -> g(W) != g(I) (generic u)",
      colsum != [F(1)] * K and not veq(g_rows(Wbad, Beq, uu), g_rows(ident(K), Beq, uu)))

# (c') --------------------------------------------------------------------------
# Equal Jacobians are not enough: B_i = J_i^T T_i must agree, so the scaling
# matrices T_i must agree too (relevant for the Summary and checklist item 6).
J0 = rmat(D, P)
Tsc_i = [F(1), F(2), F(3), F(5)]
B_sameJ = [mscale(Tsc_i[i], tr(J0)) for i in range(K)]
uu = [rvec(D) for _ in range(K)]
check("equal Jacobians but unequal T_i: B_i differ, so uniform pooling changes the update",
      all(meq(B_sameJ[0], B_sameJ[0]) for _ in [0]) and
      not meq(B_sameJ[0], B_sameJ[1]) and
      not veq(g_rows(Wp, B_sameJ, uu), g_rows(ident(K), B_sameJ, uu)))
check("equal Jacobians AND equal T_i: uniform pooling preserves the update",
      veq(g_rows(Wp, [mscale(F(2), tr(J0))] * K, uu),
          g_rows(ident(K), [mscale(F(2), tr(J0))] * K, uu)))

# (d) ---------------------------------------------------------------------------
Bbar = mscale(F(1, K), [[sum(B[i][a][b] for i in range(K)) for b in range(D)] for a in range(P)])
ubar = smul(F(1, K), [sum(u[i][c] for i in range(K)) for c in range(D)])
rhs34 = zeros(P)
for i in range(K):
    rhs34 = vadd(rhs34, mv(madd(B[i], mscale(F(-1), Bbar)), vsub(u[i], ubar)))
rhs34 = smul(F(1, K), rhs34)
check("(31): g(I) - g(P) == (1/K) sum_i (B_i - Bbar)(u_i - ubar)",
      veq(vsub(g_rows(ident(K), B, u), g_rows(Wp, B, u)), rhs34))
check("(31): g(P) == Bbar ubar", veq(g_rows(Wp, B, u), mv(Bbar, ubar)))

# (e) ---------------------------------------------------------------------------
B1d = [[[F(1)]], [[F(-1)]]]
u1d = [[F(1)], [F(-1)]]
gI = g_rows(ident(2), B1d, u1d)
gP = g_rows(uniform(2), B1d, u1d)
check("1-D counterexample: g(I) = 1 and g(P) = 0", gI == [F(1)] and gP == [F(0)])
# realisable with positive T_i and a common reference point: J = (1,-1), T = 1,
# A = (1,-1), y_1 = y_2 = xi + 1  ->  u = (1,-1)
A1d, xi0 = [F(1), F(-1)], F(0)
y1d = [xi0 + 1, xi0 + 1]
check("1-D counterexample is realisable: u_j = A_j (y_j - xi) with centered A, T_i = 1 > 0",
      [[A1d[j] * (y1d[j] - xi0)] for j in range(2)] == u1d)


# (f) ---------------------------------------------------------------------------
def g_general(W, B, A, Y, xi):
    """(27) with n = K, B_i = J_i^T T_i, distinct reference points xi_i."""
    Kk = len(B)
    out = zeros(len(B[0]))
    for i in range(Kk):
        s = zeros(len(Y[0]))
        for j in range(Kk):
            s = vadd(s, smul(W[i][j] * A[j], vsub(Y[j], xi[i])))
        out = vadd(out, mv(B[i], s))
    return smul(F(1, Kk), out)


r = rvec(K)
rbar = sum(r) / K
A = [ri - rbar for ri in r]                          # centered advantages
Y = [rvec(D) for _ in range(K)]
xi = [rvec(D) for _ in range(K)]                     # distinct reference points
ybar = smul(F(1, K), [sum(Y[j][c] for j in range(K)) for c in range(D)])
uc = [smul(A[i], vsub(Y[i], ybar)) for i in range(K)]
ucbar = smul(F(1, K), [sum(uc[i][c] for i in range(K)) for c in range(D)])
term34 = zeros(P)
extra = zeros(P)
for i in range(K):
    term34 = vadd(term34, mv(madd(B[i], mscale(F(-1), Bbar)), vsub(uc[i], ucbar)))
    extra = vadd(extra, mv(B[i], smul(A[i], vsub(ybar, xi[i]))))
term34 = smul(F(1, K), term34)
extra = smul(F(1, K), extra)
gIg = g_general(ident(K), B, A, Y, xi)
gPg = g_general(Wp, B, A, Y, xi)
check("reference-point term: g(I)-g(P) == (31) with u_i=A_i(y_i-ybar) + (1/K) sum_i B_i A_i (ybar-xi_i)",
      veq(vsub(gIg, gPg), vadd(term34, extra)))
check("reference-point term: with centered A, g(P) does not depend on the reference points",
      veq(gPg, g_general(Wp, B, A, Y, [rvec(D) for _ in range(K)])))
check("reference-point term is generally nonzero (distinct xi_i)", not veq(extra, zeros(P)))
# the term does not vanish just because the Jacobians are equal
extra_eq = smul(F(1, K), [sum(c) for c in zip(*[mv(B0, smul(A[i], vsub(ybar, xi[i])))
                                              for i in range(K)])])
check("with equal B_i the extra term is still nonzero (= -B0 (1/K) sum_i A_i xi_i)",
      not veq(extra_eq, zeros(P)) and
      veq(vsub(g_general(ident(K), Beq, A, Y, xi), g_general(Wp, Beq, A, Y, xi)), extra_eq))

# (g) ---------------------------------------------------------------------------
# ART at one time step: f_i = xhat(x_{i,t}) with Jacobians J_i (D x P), common
# T = 2/(D RMS(C_bar)) (a positive scalar; take any positive rational), W = P,
# A = r - rbar, y_j = x_j (endpoints), xi_i = sg(xhat(x_{i,t})).
Tsc = F(5, 3)
Js = [rmat(D, P) for _ in range(K)]
Bart = [mscale(Tsc, tr(J)) for J in Js]
xend = [rvec(D) for _ in range(K)]
xhat = [rvec(D) for _ in range(K)]
g_art = g_general(Wp, Bart, A, xend, xhat)            # ART's per-step update
g_sw = g_general(ident(K), Bart, A, xend, xhat)       # sample-wise, W = I, xhat as output
xb = smul(F(1, K), [sum(xend[j][c] for j in range(K)) for c in range(D)])
ua = [smul(A[i], vsub(xend[i], xb)) for i in range(K)]
uab = smul(F(1, K), [sum(ua[i][c] for i in range(K)) for c in range(D)])
Bab = mscale(F(1, K), [[sum(Bart[i][a][b] for i in range(K)) for b in range(D)] for a in range(P)])
t34 = smul(F(1, K), [sum(c) for c in zip(*[mv(madd(Bart[i], mscale(F(-1), Bab)), vsub(ua[i], uab))
                                          for i in range(K)])])
tex = smul(F(1, K), [sum(c) for c in zip(*[mv(Bart[i], smul(A[i], vsub(xb, xhat[i])))
                                          for i in range(K)])])
check("ART, one time step: g_sample-wise(W=I) - g_ART == (31) + reference-point term",
      veq(vsub(g_sw, g_art), vadd(t34, tex)))
check("ART, one time step: g_ART - g_sample-wise == -[(31) + term]  (sign of 'their difference')",
      veq(vsub(g_art, g_sw), smul(F(-1), vadd(t34, tex))) and not veq(vadd(t34, tex), zeros(P)))

# FDFO pair at one time step: K = 2, W = 1/2 everywhere, A = +-dr/2, common T
rp, rm = F(7, 3), F(-1, 2)
Ap = [rp - (rp + rm) / 2, rm - (rp + rm) / 2]
Jf = [rmat(D, P) for _ in range(2)]
Tf = F(9, 4)
Bf = [mscale(Tf, tr(J)) for J in Jf]
xe = [rvec(D) for _ in range(2)]
xh = [rvec(D) for _ in range(2)]
g_fd = g_general(uniform(2), Bf, Ap, xe, xh)
g_sw2 = g_general(ident(2), Bf, Ap, xe, xh)
xb2 = smul(F(1, 2), vadd(xe[0], xe[1]))
u2 = [smul(Ap[i], vsub(xe[i], xb2)) for i in range(2)]
u2b = smul(F(1, 2), vadd(u2[0], u2[1]))
Bf_b = mscale(F(1, 2), madd(Bf[0], Bf[1]))
t34f = smul(F(1, 2), vadd(*[mv(madd(Bf[i], mscale(F(-1), Bf_b)), vsub(u2[i], u2b)) for i in range(2)]))
texf = smul(F(1, 2), vadd(*[mv(Bf[i], smul(Ap[i], vsub(xb2, xh[i]))) for i in range(2)]))
check("FDFO pair, one time step: g_sample-wise(W=I) - g_FDFO == (31) + reference-point term",
      veq(vsub(g_sw2, g_fd), vadd(t34f, texf)))


# ---------------------------------------------------------------------------
# Section 4.2, <details>: closed form of the I-vs-U trade-off for i.i.d.
# Gaussian (Jacobian, direction) pairs in D = 1.
#   MSE(I) - MSE(U) = ((K-1)/K^2) (vJ vd - c^2 (K-2)),  so U wins iff rho^2 (K-2) < 1.
# Checked against Monte Carlo, and the stated thresholds are checked exactly.
# ---------------------------------------------------------------------------
import math
import random


def closed_form(K, mJ, md, vJ, vd, c):
    mse_I = (mJ ** 2 * vd + md ** 2 * vJ + 2 * mJ * md * c + vJ * vd + c ** 2) / K
    mse_U = ((mJ ** 2 * vd + md ** 2 * vJ + 2 * mJ * md * c) / K
             + (vJ * vd + c ** 2) / K ** 2 + c ** 2 * (K - 1) ** 2 / K ** 2)
    return mse_I, mse_U


def monte_carlo(K, mJ, md, vJ, vd, rho, reps=200000, seed=3):
    rng = random.Random(seed)
    sJ, sd = math.sqrt(vJ), math.sqrt(vd)
    target = mJ * md + rho * sJ * sd
    accI = accU = 0.0
    for _ in range(reps):
        J, d = [], []
        for _ in range(K):
            z1, z2 = rng.gauss(0, 1), rng.gauss(0, 1)
            J.append(mJ + sJ * z1)
            d.append(md + sd * (rho * z1 + math.sqrt(1 - rho * rho) * z2))
        gI = sum(a * b for a, b in zip(J, d)) / K
        gU = (sum(J) / K) * (sum(d) / K)
        accI += (gI - target) ** 2
        accU += (gU - target) ** 2
    return accI / reps, accU / reps


worst = 0.0
for K, rho in ((2, 0.0), (4, 0.5), (8, 0.3), (8, 0.7)):
    mJ, md, vJ, vd = 1.0, 1.0, 1.0, 1.0
    c = rho * math.sqrt(vJ * vd)
    cf_I, cf_U = closed_form(K, mJ, md, vJ, vd, c)
    mc_I, mc_U = monte_carlo(K, mJ, md, vJ, vd, rho, reps=60000)
    worst = max(worst, abs(cf_I - mc_I) / mc_I, abs(cf_U - mc_U) / mc_U)
check(f"4.2 box: closed-form MSE of g(I) and g(U) matches Monte Carlo (max rel. error {worst:.3f})", worst < 0.04)

diff_ok = True
for K in (2, 3, 4, 8, 16):
    for rho in (0.0, 0.2, 0.5, 0.9):
        c = rho
        cf_I, cf_U = closed_form(K, 1.0, 1.0, 1.0, 1.0, c)
        if abs((cf_I - cf_U) - (K - 1) / K ** 2 * (1.0 - c * c * (K - 2))) > 1e-12:
            diff_ok = False
check("4.2 box: MSE(I) - MSE(U) = ((K-1)/K^2)(vJ vd - c^2 (K-2))", diff_ok)

sign_ok = all((closed_form(K, 1.0, 1.0, 1.0, 1.0, rho)[0]
               > closed_form(K, 1.0, 1.0, 1.0, 1.0, rho)[1]) == (rho ** 2 * (K - 2) < 1)
              for K in (2, 3, 4, 8, 16) for rho in (0.0, 0.2, 0.4, 0.6, 0.8, 0.95))
check("4.2 box: U has the smaller MSE exactly when rho^2 (K-2) < 1", sign_ok)

thresholds_ok = (abs(1 / math.sqrt(8 - 2) - 0.4082) < 5e-4 and abs(1 / math.sqrt(16 - 2) - 0.2673) < 5e-4
                 and 1 ** 2 * (2 - 2) < 1 and 1 ** 2 * (3 - 2) <= 1)
check("4.2 box: quoted thresholds 0.41 (K=8), 0.27 (K=16), and always at K = 2, 3", thresholds_ok)

print()
print("failed checks:", FAILED)
sys.exit(1 if FAILED else 0)
