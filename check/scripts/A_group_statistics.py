#!/usr/bin/env python3
"""
A_group_statistics.py -- Agent A, scope: Section 2.4 of blog.md, the collapsible
box "Example and leave-one-out (LOO) statistics", and the paragraph
"Toward group-wise updates" with identity (18).

Independent verification of

  (15)  A_i = (r_i - rbar)/std(r),  std with divisor K
  (17)  ghat = (1/K) sum_i A_i phi_i
  Remark 1: E[(r_i - rbar) phi_i] = ((K-1)/K) grad R   (the mean only rescales)
            the standardized update is NOT parallel to grad R
  Example (softmax over three outcomes, theta=0, rewards 0,1,3):
            grad R        = (-4,-1,5)/9
            group mean    = (-4,-1,5)/18
            standardized  = (-2, 0,2)/9
            LOO baseline  = (-4,-1,5)/9
            A_1 = sign(r_1-r_2), A_2 = -A_1 as the stabiliser tends to 0
  LOO:      E[(r_i-b_{-i}) phi_i] = grad R
            E[(r_i-b_{-i})/S_{-i} phi_i] = E[1/S_{-i}] grad R    (K >= 3)
            r_i - b_{-i} = K/(K-1) (r_i - rbar),  sum_i (r_i-b_{-i}) = 0
            S_{-i} = 0 identically at K = 2
            LOO baseline + full-group std = (K/(K-1)) * (17): only a rescale
  (18)  (1/K) sum_i (r_i-b_{-i}) phi_i = 1/(K(K-1)) sum_{i<j} (r_i-r_j)(phi_i-phi_j)

Exact rational arithmetic is used wherever possible.  Standard library only.
"""

import math
import random
import itertools
from fractions import Fraction as F

FAILURES = []


def check(name, ok, extra=""):
    print(("PASS  " if ok else "FAIL  ") + name + (("   | " + extra) if extra else ""))
    if not ok:
        FAILURES.append(name)


def vadd(u, v):
    return [a + b for a, b in zip(u, v)]


def vsub(u, v):
    return [a - b for a, b in zip(u, v)]


def vscale(c, u):
    return [c * a for a in u]


def closev(u, v, tol=1e-9):
    return all(abs(a - b) <= tol * max(1.0, abs(a), abs(b)) for a, b in zip(u, v))


def parallel(u, v, tol=1e-9):
    """True if u is a scalar multiple of v (v != 0)."""
    k = None
    for a, b in zip(u, v):
        if abs(b) > 1e-12:
            kk = a / b
            if k is None:
                k = kk
            elif abs(kk - k) > tol * max(1.0, abs(k)):
                return False
        elif abs(a) > 1e-12:
            return False
    return True


print("=" * 72)
print("A_group_statistics.py : Section 2.4, the LOO box, and identity (18)")
print("=" * 72)
random.seed(777)

# =====================================================================
# The example of the blog: three outcomes, softmax(theta) at theta = 0,
# rewards 0, 1, 3.  phi_j = e_j - (1/3)1.   Exact rational arithmetic.
# =====================================================================
N = 3
REW = [F(0), F(1), F(3)]
PROB = [F(1, 3)] * N
PHI = [[(F(1) if k == j else F(0)) - F(1, 3) for k in range(N)] for j in range(N)]

grad_R = [F(0)] * N
for j in range(N):
    grad_R = vadd(grad_R, vscale(PROB[j] * REW[j], PHI[j]))
check("example: phi_j = e_j - 1/3 and grad R = (-4,-1,5)/9",
      grad_R == [F(-4, 9), F(-1, 9), F(5, 9)],
      "grad R = %s" % [str(v) for v in grad_R])

# cross-check against a finite-difference gradient of the softmax expected reward
def R_float(th):
    m = max(th)
    e = [math.exp(t - m) for t in th]
    s = sum(e)
    return sum(e[j] / s * float(REW[j]) for j in range(N))


h = 1e-6
fd = []
for k in range(N):
    a = [0.0] * N; a[k] += h
    b = [0.0] * N; b[k] -= h
    fd.append((R_float(a) - R_float(b)) / (2 * h))
check("example: finite-difference grad R agrees with (-4,-1,5)/9",
      closev(fd, [float(v) for v in grad_R], 1e-6),
      "fd = %s" % [round(v, 8) for v in fd])

mean_reward = sum(PROB[j] * REW[j] for j in range(N))
check("example: mean reward is 4/3 and the outcome with reward 1 is below it",
      mean_reward == F(4, 3) and REW[1] < mean_reward and grad_R[1] < 0,
      "mean reward = %s, grad R component 2 = %s" % (mean_reward, grad_R[1]))


# ------------------------------- exact enumeration helpers (K-tuples)
def enumerate_update(K, advantage_fn, exact=True):
    """Average of (1/K) sum_i A_i phi_i over all N^K equally likely tuples."""
    zero = F(0) if exact else 0.0
    acc = [zero] * N
    for tup in itertools.product(range(N), repeat=K):
        rs = [REW[j] for j in tup] if exact else [float(REW[j]) for j in tup]
        A = advantage_fn(rs)
        g = [zero] * N
        for i, j in enumerate(tup):
            ph = PHI[j] if exact else [float(c) for c in PHI[j]]
            g = vadd(g, vscale(A[i] / K, ph))
        w = F(1, N ** K) if exact else 1.0 / N ** K
        acc = vadd(acc, vscale(w, g))
    return acc


def adv_mean_only(rs):
    K = len(rs)
    rb = sum(rs) / K
    return [r - rb for r in rs]


def adv_loo(rs):
    K = len(rs)
    return [r - (sum(rs) - r) / (K - 1) for r in rs]


# ------------------------------- Remark 1: the mean only rescales by (K-1)/K
ok = True
msg = []
for K in (2, 3, 4, 5):
    got = enumerate_update(K, adv_mean_only)
    want = vscale(F(K - 1, K), grad_R)
    ok = ok and got == want
    if K == 2:
        msg.append("K=2 -> %s" % [str(v) for v in got])
check("Remark 1: E[(1/K) sum_i (r_i - rbar) phi_i] = ((K-1)/K) grad R exactly",
      ok, "; ".join(msg))
check("example: the group mean alone gives (-4,-1,5)/18",
      enumerate_update(2, adv_mean_only) == [F(-4, 18), F(-1, 18), F(5, 18)])

# ------------------------------- full standardization (15) at K = 2
def adv_std_limit(rs):
    """exact limit of (15) as the stabiliser tends to 0, for K = 2."""
    d = rs[0] - rs[1]
    s = F(0) if d == 0 else (F(1) if d > 0 else F(-1))
    return [s, -s]


got_std = enumerate_update(2, adv_std_limit)
check("example: full standardization (15) at K=2 gives (-2,0,2)/9",
      got_std == [F(-2, 9), F(0), F(2, 9)],
      "got %s" % [str(v) for v in got_std])
check("example: (-2,0,2)/9 is NOT parallel to grad R = (-4,-1,5)/9",
      not parallel([float(v) for v in got_std], [float(v) for v in grad_R]))
check("example: after standardization the outcome with reward 1 gets zero "
      "gradient, while the true gradient lowers its probability",
      got_std[1] == 0 and grad_R[1] < 0)

# the same with the actual formula (15) and a tiny stabiliser, in floats
def adv_std_eps(eps):
    def f(rs):
        K = len(rs)
        rb = sum(rs) / K
        sd = math.sqrt(sum((r - rb) ** 2 for r in rs) / K) + eps
        return [(r - rb) / sd for r in rs]
    return f


got_eps = enumerate_update(2, adv_std_eps(1e-12), exact=False)
check("example: (15) with a 1e-12 stabiliser reproduces (-2,0,2)/9 numerically",
      closev(got_eps, [float(v) for v in got_std], 1e-8),
      "got %s" % [round(v, 10) for v in got_eps])

# A_1 = sign(r_1-r_2), A_2 = -A_1
ok_sign = True
for r1, r2 in itertools.product([float(x) for x in REW], repeat=2):
    A = adv_std_eps(1e-12)([r1, r2])
    s = 0.0 if r1 == r2 else (1.0 if r1 > r2 else -1.0)
    ok_sign = ok_sign and abs(A[0] - s) < 1e-6 and abs(A[1] + A[0]) < 1e-12
check("example: at K=2 the standardized advantages are A_1=sign(r_1-r_2), A_2=-A_1",
      ok_sign)

# the direction change is not an artefact of K = 2
got_std3 = enumerate_update(3, adv_std_eps(1e-12), exact=False)
check("the standardized update is not parallel to grad R at K=3 either",
      not parallel(got_std3, [float(v) for v in grad_R], 1e-6),
      "K=3 standardized -> %s" % [round(v, 6) for v in got_std3])

# ------------------------------- LOO statistics
check("LOO: r_i - b_{-i} = K/(K-1) (r_i - rbar) and sum_i (r_i-b_{-i}) = 0",
      all(adv_loo([F(x) for x in rs]) ==
          vscale(F(len(rs), len(rs) - 1), adv_mean_only([F(x) for x in rs]))
          and sum(adv_loo([F(x) for x in rs])) == 0
          for rs in [(0, 1, 3), (2, 2, 5, 1), (-1, 4), (3, 3, 3, 3, 7)]))

ok_loo = True
for K in (2, 3, 4, 5):
    ok_loo = ok_loo and enumerate_update(K, adv_loo) == grad_R
check("LOO baseline: E[(1/K) sum_i (r_i-b_{-i}) phi_i] = grad R exactly (K=2..5)",
      ok_loo)
check("example with LOO at K=2 gives exactly (-4,-1,5)/9 = grad R",
      enumerate_update(2, adv_loo) == grad_R,
      "got %s" % [str(v) for v in enumerate_update(2, adv_loo)])
check("example with LOO at K=2: A_1 = r_1-r_2 and A_2 = r_2-r_1",
      all(adv_loo([F(a), F(b)]) == [F(a) - F(b), F(b) - F(a)]
          for a, b in itertools.product([0, 1, 3], repeat=2)))


# LOO scale: K = 2 gives S_{-i} = 0 identically
def S_loo(rs, i, eps=0.0):
    K = len(rs)
    others = [rs[j] for j in range(K) if j != i]
    m = sum(others) / len(others)
    return math.sqrt(sum((o - m) ** 2 for o in others) / (K - 1)) + eps


check("LOO scale at K=2 is identically zero (only the stabiliser remains)",
      all(abs(S_loo([float(a), float(b)], i)) < 1e-15
          for a, b in itertools.product([0, 1, 3], repeat=2) for i in (0, 1)))

# LOO scale at K >= 3 preserves the direction: E[A phi] = E[1/S] grad R
for K in (3, 4):
    eps = 0.1
    acc = [0.0] * N
    acc_inv = 0.0
    for tup in itertools.product(range(N), repeat=K):
        rs = [float(REW[j]) for j in tup]
        w = 1.0 / N ** K
        g = [0.0] * N
        for i, j in enumerate(tup):
            b = (sum(rs) - rs[i]) / (K - 1)
            A = (rs[i] - b) / S_loo(rs, i, eps)
            g = vadd(g, vscale(A / K, [float(c) for c in PHI[j]]))
        acc = vadd(acc, vscale(w, g))
        acc_inv += w * sum(1.0 / S_loo(rs, i, eps) for i in range(K)) / K
    want = vscale(acc_inv, [float(v) for v in grad_R])
    check("LOO scale at K=%d: E[(r_i-b_{-i})/S_{-i} phi_i] = E[1/S_{-i}] grad R"
          % K, closev(acc, want, 1e-9),
          "E[1/S] = %.6f" % acc_inv)

# LOO baseline + full-group std is only a rescale of (17) by K/(K-1)
for K in (2, 3, 4):
    eps = 0.1

    def adv_loo_fullstd(rs, eps=eps):
        KK = len(rs)
        rb = sum(rs) / KK
        sd = math.sqrt(sum((r - rb) ** 2 for r in rs) / KK) + eps
        return [(r - (sum(rs) - r) / (KK - 1)) / sd for r in rs]

    a = enumerate_update(K, adv_loo_fullstd, exact=False)
    b = enumerate_update(K, adv_std_eps(eps), exact=False)
    check("LOO baseline with the full-group std = (K/(K-1)) x (17) at K=%d" % K,
          closev(a, vscale(K / (K - 1.0), b), 1e-9))
    if K == 3:
        check("...and it keeps the covariance term: still not parallel to grad R",
              not parallel(a, [float(v) for v in grad_R], 1e-6))

# ------------------------------- identity (18), arbitrary vectors phi_i
ok18 = True
for K in range(2, 7):
    for _ in range(200):
        Dv = 4
        rs = [random.uniform(-3, 3) for _ in range(K)]
        ph = [[random.uniform(-2, 2) for _ in range(Dv)] for _ in range(K)]
        lhs = [0.0] * Dv
        for i in range(K):
            b = (sum(rs) - rs[i]) / (K - 1)
            lhs = vadd(lhs, vscale((rs[i] - b) / K, ph[i]))
        rhs = [0.0] * Dv
        for i in range(K):
            for j in range(i + 1, K):
                rhs = vadd(rhs, vscale((rs[i] - rs[j]) / (K * (K - 1)),
                                       vsub(ph[i], ph[j])))
        ok18 = ok18 and closev(lhs, rhs, 1e-9)
check("LOO form of (18) holds for arbitrary vectors phi_i, K = 2..6 (1000 random cases)", ok18)

# (18) with equal scores vanishes
eq = [1.0, -2.0, 0.5, 3.0]
K = 5
rs = [random.uniform(-3, 3) for _ in range(K)]
lhs = [0.0] * 4
for i in range(K):
    b = (sum(rs) - rs[i]) / (K - 1)
    lhs = vadd(lhs, vscale((rs[i] - b) / K, eq))
check("LOO form of (18): identical parameter scores give a zero update", closev(lhs, [0.0] * 4))

# (18) does NOT need sum_i (r_i-b_{-i}) = 0 as a separate input: the pairwise
# identity r_i-b_{-i} = 1/(K-1) sum_{j!=i}(r_i-r_j) already implies it.
ok_imp = True
for _ in range(500):
    K = random.randrange(2, 7)
    rs = [random.uniform(-3, 3) for _ in range(K)]
    c = [sum(rs[i] - rs[j] for j in range(K) if j != i) / (K - 1) for i in range(K)]
    ok_imp = ok_imp and abs(sum(c)) < 1e-9
check("the pairwise identity alone implies sum_i (r_i - b_{-i}) = 0", ok_imp)

# ------------------------------- (15): std divisor is K, matching main.tex
rs = [1.0, 2.0, 6.0]            # deviations -2,-1,3 ; sum of squares 14
rb = sum(rs) / 3
std_K = math.sqrt(sum((r - rb) ** 2 for r in rs) / 3)       # blog (15), divisor K
std_Km1 = math.sqrt(sum((r - rb) ** 2 for r in rs) / 2)     # divisor K-1
check("(15) std(r) uses the divisor K (population std), as in main.tex eq.(flowadv)",
      abs(std_K - math.sqrt(14.0 / 3.0)) < 1e-12 and abs(std_K - std_Km1) > 1e-3,
      "divisor K: %.6f   divisor K-1: %.6f" % (std_K, std_Km1))

# S_{-i} divides the K-1 held-out deviations by K-1, i.e. it is the population
# std of the held-out rewards (blog and main.tex eq.(loo) agree).
rs = [1.0, 2.0, 6.0, -1.0]
i = 0
others = rs[1:]
m = sum(others) / 3
check("S_{-i} = sqrt( (1/(K-1)) sum_{j!=i} (r_j-b_{-i})^2 ) is the population "
      "std of the K-1 held-out rewards",
      abs(S_loo(rs, i) - math.sqrt(sum((o - m) ** 2 for o in others) / 3)) < 1e-12,
      "S_{-1} = %.6f" % S_loo(rs, i))

print("-" * 72)
if FAILURES:
    print("FAILED checks: %d" % len(FAILURES))
    for f in FAILURES:
        print("   - " + f)
    raise SystemExit(1)
print("all checks passed")
raise SystemExit(0)
