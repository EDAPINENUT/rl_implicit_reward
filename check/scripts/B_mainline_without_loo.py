"""Main line of Sections 2.4 and 3.2 without leave-one-out statistics.

1. (18): (1/K) sum_i (r_i - rbar) phi_i = (1/K^2) sum_{i<j} (r_i - r_j)(phi_i - phi_j) for arbitrary vectors,
   and (17) with the standardized advantages (15) is this divided by std(r).
2. (21): E[C_hat] = Cov(x, r) exactly (enumeration over i.i.d. groups from a discrete law), while the
   divisor K would give (K-1)/K Cov(x, r).
3. (22): pair form of C_hat.
4. (22): with group-mean advantages, -(1/K) sum_i A_i log N(x_i; mu_theta, Sigma) = const - <mu_theta, d> for
   every theta, d = Sigma^{-1} (1/K) sum_i A_i (x_i - xbar) = Sigma^{-1} (1/K) sum_i d_i = (K-1)/K Sigma^{-1} C_hat,
   and the sample-wise update J^T d is (K-1)/K times g_hat of (21).
5. Remark 2 of 3.2: standardized advantages give d = (K-1)/(K S) Sigma^{-1} C_hat.
6. Section 4.1 table: Gaussian row with A = r - rbar, outputs mu_theta, times K/((K-1) sigma^2) equals g_hat.
"""
import itertools
import math
import random
import sys
from fractions import Fraction as F

rng = random.Random(3)
failures = 0


def check(name, ok, detail=""):
    global failures
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""))
    if not ok:
        failures += 1


def mean(v):
    return sum(v) / len(v)


# 1. (18)
worst = 0.0
for K in range(2, 7):
    for _ in range(200):
        r = [rng.gauss(0, 1) for _ in range(K)]
        phi = [[rng.gauss(0, 1) for _ in range(4)] for _ in range(K)]
        rbar = mean(r)
        lhs = [sum((r[i] - rbar) * phi[i][d] for i in range(K)) / K for d in range(4)]
        rhs = [sum((r[i] - r[j]) * (phi[i][d] - phi[j][d]) for i in range(K) for j in range(i + 1, K)) / K ** 2
               for d in range(4)]
        diff_form = max(abs((r[i] - rbar) - mean([r[i] - r[j] for j in range(K)])) for i in range(K))
        worst = max(worst, max(abs(a - b) for a, b in zip(lhs, rhs)), diff_form)
check("(18) group-mean form holds for arbitrary vectors, K = 2..6", worst < 1e-12, f"max error {worst:.1e}")
K = 4
r = [rng.gauss(0, 1) for _ in range(K)]
phi = [[rng.gauss(0, 1) for _ in range(3)] for _ in range(K)]
rbar = mean(r)
std = math.sqrt(sum((x - rbar) ** 2 for x in r) / K)
g17 = [sum((r[i] - rbar) / std * phi[i][d] for i in range(K)) / K for d in range(3)]
g18 = [sum((r[i] - r[j]) * (phi[i][d] - phi[j][d]) for i in range(K) for j in range(i + 1, K)) / K ** 2 / std
       for d in range(3)]
check("(17) with standardized advantages = (18) divided by std(r)", max(abs(a - b) for a, b in zip(g17, g18)) < 1e-12)

# 2. (21) unbiasedness and 3. (22), exact enumeration with fractions
support = [((F(0), F(1)), F(2)), ((F(1), F(-1)), F(0)), ((F(3), F(2)), F(5)), ((F(-2), F(0)), F(1))]
probs = [F(1, 10), F(2, 10), F(3, 10), F(4, 10)]
Ex = [sum(p * s[0][d] for p, s in zip(probs, support)) for d in range(2)]
Er = sum(p * s[1] for p, s in zip(probs, support))
cov = [sum(p * (s[0][d] - Ex[d]) * (s[1] - Er) for p, s in zip(probs, support)) for d in range(2)]
for K in (2, 3):
    E_hat, E_biased = [F(0), F(0)], [F(0), F(0)]
    pair_ok = True
    for idx in itertools.product(range(len(support)), repeat=K):
        p = math.prod(probs[i] for i in idx)
        xs = [support[i][0] for i in idx]
        rs = [support[i][1] for i in idx]
        xbar = [sum(x[d] for x in xs) / K for d in range(2)]
        rb = sum(rs) / K
        C = [sum((rs[i] - rb) * (xs[i][d] - xbar[d]) for i in range(K)) / (K - 1) for d in range(2)]
        Cp = [sum((rs[i] - rs[j]) * (xs[i][d] - xs[j][d]) for i in range(K) for j in range(i + 1, K)) / (K * (K - 1))
              for d in range(2)]
        pair_ok = pair_ok and C == Cp
        for d in range(2):
            E_hat[d] += p * C[d]
            E_biased[d] += p * C[d] * F(K - 1, K)
    check(f"(21) E[C_hat] = Cov(x, r) exactly, K = {K}", E_hat == cov, f"E {E_hat}, Cov {cov}")
    check(f"(21) the divisor K instead of K-1 gives (K-1)/K Cov(x, r), K = {K}",
          E_biased == [F(K - 1, K) * c for c in cov])
    check(f"(22) pair form equals C_hat for every group, K = {K}", pair_ok)

# 4.-6. Gaussian model with a nonlinear mean mu_theta = tanh(M theta + c)
P, D, K = 3, 2, 5
M = [[rng.gauss(0, 1) for _ in range(P)] for _ in range(D)]
c = [rng.gauss(0, 1) for _ in range(D)]


def mu(th):
    return [math.tanh(sum(M[d][p] * th[p] for p in range(P)) + c[d]) for d in range(D)]


L = [[1.2, 0.0], [0.5, 0.7]]
Sigma = [[sum(L[a][k] * L[b][k] for k in range(2)) for b in range(2)] for a in range(2)]
det = Sigma[0][0] * Sigma[1][1] - Sigma[0][1] * Sigma[1][0]
Sinv = [[Sigma[1][1] / det, -Sigma[0][1] / det], [-Sigma[1][0] / det, Sigma[0][0] / det]]


def mv(A, v):
    return [sum(A[i][j] * v[j] for j in range(len(v))) for i in range(len(A))]


theta0 = [rng.gauss(0, 1) for _ in range(P)]
mu0 = mu(theta0)
x = [[mu0[d] + sum(L[d][k] * rng.gauss(0, 1) for k in range(2)) for d in range(D)] for _ in range(K)]
r = [rng.gauss(0, 1) for _ in range(K)]
rbar, xbar = mean(r), [mean([xi[d] for xi in x]) for d in range(D)]
C_hat = [sum((r[i] - rbar) * (x[i][d] - xbar[d]) for i in range(K)) / (K - 1) for d in range(D)]
A = [ri - rbar for ri in r]
d_vec = mv(Sinv, [sum(A[i] * (x[i][dd] - xbar[dd]) for i in range(K)) / K for dd in range(D)])
d_ind = mv(Sinv, [sum(A[i] * (x[i][dd] - mu0[dd]) for i in range(K)) / K for dd in range(D)])
err = max(max(abs(a - b) for a, b in zip(d_vec, d_ind)),
          max(abs(a - (K - 1) / K * b) for a, b in zip(d_vec, mv(Sinv, C_hat))))
check("(22): d = Sigma^{-1} mean(d_i) = (K-1)/K Sigma^{-1} C_hat for group-mean advantages", err < 1e-12,
      f"max error {err:.1e}")


def loss_logp(th):
    m = mu(th)
    total = 0.0
    for i in range(K):
        e = [x[i][dd] - m[dd] for dd in range(D)]
        total += A[i] * -0.5 * sum(e[a] * mv(Sinv, e)[a] for a in range(D))
    return -total / K


thetas = [theta0] + [[rng.gauss(0, 1) for _ in range(P)] for _ in range(4)]
consts = [loss_logp(th) + sum(a * b for a, b in zip(mu(th), d_vec)) for th in thetas]
check("(22): the sample-wise loss is const - <mu_theta, d> for every theta", max(consts) - min(consts) < 1e-12,
      f"spread {max(consts) - min(consts):.1e}")

h = 1e-6
J = [[0.0] * P for _ in range(D)]
grad = []
for p in range(P):
    tp, tm = list(theta0), list(theta0)
    tp[p] += h
    tm[p] -= h
    grad.append(-(loss_logp(tp) - loss_logp(tm)) / (2 * h))
    for dd in range(D):
        J[dd][p] = (mu(tp)[dd] - mu(tm)[dd]) / (2 * h)
g_hat = [sum(J[dd][p] * mv(Sinv, C_hat)[dd] for dd in range(D)) for p in range(P)]
err = max(abs(gp - (K - 1) / K * gh) for gp, gh in zip(grad, g_hat))
check("(22): the sample-wise update equals (K-1)/K times g_hat of (21)", err < 1e-6, f"max error {err:.1e}")

S = math.sqrt(sum(a * a for a in A) / K) + 1e-6
d_std = mv(Sinv, [sum(A[i] / S * (x[i][dd] - xbar[dd]) for i in range(K)) / K for dd in range(D)])
err = max(abs(a - (K - 1) / (K * S) * b) for a, b in zip(d_std, mv(Sinv, C_hat)))
check("Remark 2 (3.2): standardized advantages give d = (K-1)/(K S) Sigma^{-1} C_hat", err < 1e-12,
      f"max error {err:.1e}")

sigma = 0.8
g_P = [sum(J[dd][p] * sum(A[j] * (x[j][dd] - mu0[dd]) for j in range(K)) / K for dd in range(D)) for p in range(P)]
g_hat_iso = [sum(J[dd][p] * C_hat[dd] for dd in range(D)) / sigma ** 2 for p in range(P)]
err = max(abs(K / ((K - 1) * sigma ** 2) * a - b) for a, b in zip(g_P, g_hat_iso))
check("4.1 table: Gaussian row (A = r - rbar, W = P) times K/((K-1) sigma^2) equals g_hat with Sigma = sigma^2 I",
      err < 1e-12, f"max error {err:.1e}")

print(f"\nfailed checks: {failures}")
sys.exit(1 if failures else 0)
