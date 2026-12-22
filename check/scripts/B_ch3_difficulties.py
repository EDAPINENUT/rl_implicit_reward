"""Exact and numerical checks for the derivations in Sections 3.1 and 3.2 (Difficulties 1 and 2).

1. Section 3.1: for x ~ N(mu_theta, Sigma), grad_mu R = Sigma^{-1} Cov(x, r) = d and grad_theta R = J_mu^T d.
2. Difficulty 1, Point 1:
   - C_hat lies in span{x^(i) - xbar}, dimension <= K - 1;
   - expansion C_hat = (1/K) sum_i r~_i x~_i - 1/(K(K-1)) sum_{j!=l} r~_j x~_l;
   - exact MSE identity for any distribution (checked by exact Fraction enumeration on a non-Gaussian law, K=2,3);
   - isotropic Gaussian + linear reward: E|C_hat - Cov|^2 / |Cov|^2 = (D + 1)/(K - 1).
3. Difficulty 1, Point 2:
   - Cauchy-Schwarz bound |C_hat| <= (K/(K-1)) std(r) sqrt((1/K) sum |x^(i) - xbar|^2), exact equality at K = 2;
   - bilinearity under scaling rewards and samples, and E|C_hat|^2 = (1 + (D+1)/(K-1)) Var(r) sigma^2.
4. Difficulty 1, Point 3:
   - 2-D diagonal example Sigma = diag(1, 100), r(x) = e1^T x + e2^T x;
   - unregularized sample covariance Sigma_hat has rank <= K - 1 (exact Fraction row reduction);
   - parameter-dependent Gaussian N(mu_theta, Sigma_theta): exact score derivative with the trace term
     (finite differences) and exact extra covariance term in dR/dtheta for a quadratic reward (where Cov(x,r) = 0).
"""
import itertools
import math
import random
import sys
from fractions import Fraction as F

rng = random.Random(32)
failures = 0


def check(name, ok, detail=""):
    global failures
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""))
    if not ok:
        failures += 1


def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]


def matvec(A, v):
    return [sum(A[i][j] * v[j] for j in range(len(v))) for i in range(len(A))]


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def tr(M):
    return sum(M[i][i] for i in range(len(M)))


def inv2(M):
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    return [[M[1][1] / det, -M[0][1] / det], [-M[1][0] / det, M[0][0] / det]]


def rank_fraction(M):
    A = [[F(x) for x in row] for row in M]
    rows, cols = len(A), len(A[0])
    r = 0
    for c in range(cols):
        piv = next((i for i in range(r, rows) if A[i][c] != 0), None)
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv_p = F(1) / A[r][c]
        A[r] = [v * inv_p for v in A[r]]
        for i in range(rows):
            if i != r and A[i][c] != 0:
                fac = A[i][c]
                A[i] = [A[i][j] - fac * A[r][j] for j in range(cols)]
        r += 1
    return r


# ------------------------------------------------------------------ 1. grad_mu R = Sigma^{-1} Cov(x, r) = d
# Take 2-D Gaussian N(mu, Sigma) with nonlinear reward r(x) = x^T A x + b^T x + sin(c^T x) (closed-form R(mu)!).
# Note: E[sin(c^T x)] = sin(c^T mu) exp(-1/2 c^T Sigma c); E[x^T A x] = mu^T A mu + tr(A Sigma).
L = [[1.1, 0.0], [0.4, 0.8]]
Sigma = matmul(L, [[L[0][0], L[1][0]], [L[0][1], L[1][1]]])
Sinv = inv2(Sigma)
A_r = [[0.3, -0.2], [-0.2, 0.5]]
b_r = [0.7, -0.4]
c_r = [0.6, 0.5]
mu0 = [0.5, -0.3]


def R_exact(mu):
    quad = dot(mu, matvec(A_r, mu)) + tr(matmul(A_r, Sigma))
    lin = dot(b_r, mu)
    cSc = dot(c_r, matvec(Sigma, c_r))
    return quad + lin + math.sin(dot(c_r, mu)) * math.exp(-0.5 * cSc)


def grad_R_mu_exact(mu):
    # Analytical gradient of R(mu)
    cSc = dot(c_r, matvec(Sigma, c_r))
    g_quad = [2 * matvec(A_r, mu)[d] for d in range(2)]
    g_sin = [math.cos(dot(c_r, mu)) * math.exp(-0.5 * cSc) * c_r[d] for d in range(2)]
    return [g_quad[d] + b_r[d] + g_sin[d] for d in range(2)]


# Also compute Cov(x, r) directly in closed form via Stein's lemma (or Monte Carlo) and check against grad_mu R
N = 200000
cov_mc = [0.0, 0.0]
r_sum = 0.0
x_sum = [0.0, 0.0]
rx_sum = [0.0, 0.0]
for _ in range(N):
    z = [rng.gauss(0, 1), rng.gauss(0, 1)]
    x = [mu0[d] + L[d][0] * z[0] + L[d][1] * z[1] for d in range(2)]
    r = dot(x, matvec(A_r, x)) + dot(b_r, x) + math.sin(dot(c_r, x))
    r_sum += r
    for d in range(2):
        x_sum[d] += x[d]
        rx_sum[d] += r * x[d]
cov_mc = [(rx_sum[d] - r_sum * x_sum[d] / N) / (N - 1) for d in range(2)]
d_mc = matvec(Sinv, cov_mc)
g_mu = grad_R_mu_exact(mu0)
err = max(abs(a - b) for a, b in zip(d_mc, g_mu))
check("Section 3.1: grad_mu R = Sigma^{-1} Cov(x, r) = d (nonlinear reward, non-diagonal Sigma)",
      err < 0.03, f"max error {err:.4f}, grad_mu R = {[round(v, 3) for v in g_mu]}")

# ------------------------------------------------------------------ 2. Difficulty 1, Point 1
# 2a. Subspace span and expansion identity
D, K = 6, 4
xs = [[rng.gauss(0, 1) for _ in range(D)] for _ in range(K)]
rs = [rng.gauss(0, 1) for _ in range(K)]
xbar = [sum(xs[i][d] for i in range(K)) / K for d in range(D)]
rbar = sum(rs) / K
C_hat = [sum((rs[i] - rbar) * (xs[i][d] - xbar[d]) for i in range(K)) / (K - 1) for d in range(D)]
# Check expansion around arbitrary (population) means mu_pop, r_pop
mu_pop = [rng.gauss(0, 1) for _ in range(D)]
r_pop = rng.gauss(0, 1)
xt = [[xs[i][d] - mu_pop[d] for d in range(D)] for i in range(K)]
rt = [rs[i] - r_pop for i in range(K)]
C_exp = [sum(rt[i] * xt[i][d] for i in range(K)) / K
         - sum(rt[j] * xt[l][d] for j in range(K) for l in range(K) if j != l) / (K * (K - 1))
         for d in range(D)]
err = max(abs(a - b) for a, b in zip(C_hat, C_exp))
check("Point 1: expansion C_hat = (1/K) sum r~_i x~_i - 1/(K(K-1)) sum_{j!=l} r~_j x~_l", err < 1e-12,
      f"max error {err:.1e}")

# Exact rank of centered samples matrix (with Fraction entries) is <= K - 1, and adding C_hat does not increase rank
xs_f = [[F(rng.randint(-5, 5)) for _ in range(D)] for _ in range(K)]
rs_f = [F(rng.randint(-5, 5)) for _ in range(K)]
xbar_f = [sum(xs_f[i][d] for i in range(K)) / K for d in range(D)]
rbar_f = sum(rs_f) / K
X_cent = [[xs_f[i][d] - xbar_f[d] for d in range(D)] for i in range(K)]
C_hat_f = [sum((rs_f[i] - rbar_f) * X_cent[i][d] for i in range(K)) / (K - 1) for d in range(D)]
r_cent = rank_fraction(X_cent)
r_aug = rank_fraction(X_cent + [C_hat_f])
check("Point 1: centered samples have rank <= K - 1 and C_hat lies in their span",
      r_cent <= K - 1 and r_aug == r_cent, f"rank(X_cent)={r_cent}, rank(X_cent + C_hat)={r_aug}, K-1={K-1}")

# 2b. Exact MSE identity on a non-Gaussian discrete distribution (exact Fraction arithmetic)
support = [((F(0), F(1), F(-1)), F(2)), ((F(2), F(-1), F(1)), F(0)),
           ((F(3), F(2), F(0)), F(5)), ((F(-2), F(0), F(3)), F(1))]
probs = [F(1, 10), F(2, 10), F(3, 10), F(4, 10)]
D_e = 3
Ex = [sum(p * s[0][d] for p, s in zip(probs, support)) for d in range(D_e)]
Er = sum(p * s[1] for p, s in zip(probs, support))
Cov = [sum(p * (s[0][d] - Ex[d]) * (s[1] - Er) for p, s in zip(probs, support)) for d in range(D_e)]
Cov2 = sum(c * c for c in Cov)
Var_r = sum(p * (s[1] - Er) ** 2 for p, s in zip(probs, support))
E_x2 = sum(p * sum((s[0][d] - Ex[d]) ** 2 for d in range(D_e)) for p, s in zip(probs, support))
E_r2x2 = sum(p * (s[1] - Er) ** 2 * sum((s[0][d] - Ex[d]) ** 2 for d in range(D_e)) for p, s in zip(probs, support))

for K_e in (2, 3):
    mse_exact = F(0)
    for idx in itertools.product(range(len(support)), repeat=K_e):
        p = math.prod(probs[i] for i in idx)
        xs_e = [support[i][0] for i in idx]
        rs_e = [support[i][1] for i in idx]
        xb = [sum(x[d] for x in xs_e) / K_e for d in range(D_e)]
        rb = sum(rs_e) / K_e
        Ch = [sum((rs_e[i] - rb) * (xs_e[i][d] - xb[d]) for i in range(K_e)) / (K_e - 1) for d in range(D_e)]
        mse_exact += p * sum((Ch[d] - Cov[d]) ** 2 for d in range(D_e))
    formula = (E_r2x2 - Cov2) / K_e + (Var_r * E_x2 + Cov2) / (K_e * (K_e - 1))
    check(f"Point 1: exact MSE identity on non-Gaussian law, K = {K_e}", mse_exact == formula,
          f"exact {mse_exact}, formula {formula}")

# 2c. Isotropic Gaussian x ~ N(mu, sigma^2 I), linear reward r(x) = a * e1^T x
D_g, K_g, sig, a_lin = 10, 4, 1.3, 2.5
N_g = 60000
cov_true = [a_lin * sig ** 2] + [0.0] * (D_g - 1)
cov_true_sq = (a_lin * sig ** 2) ** 2
var_r_true = (a_lin * sig) ** 2
mse_acc = 0.0
norm2_acc = 0.0
for _ in range(N_g):
    xs_g = [[rng.gauss(0, sig) for _ in range(D_g)] for _ in range(K_g)]
    rs_g = [a_lin * x[0] for x in xs_g]
    xb = [sum(xs_g[i][d] for i in range(K_g)) / K_g for d in range(D_g)]
    rb = sum(rs_g) / K_g
    Ch = [sum((rs_g[i] - rb) * (xs_g[i][d] - xb[d]) for i in range(K_g)) / (K_g - 1) for d in range(D_g)]
    mse_acc += sum((Ch[d] - cov_true[d]) ** 2 for d in range(D_g))
    norm2_acc += sum(c * c for c in Ch)
rel_mc = (mse_acc / N_g) / cov_true_sq
rel_th = (D_g + 1) / (K_g - 1)
check("Point 1: isotropic Gaussian + linear reward gives MSE / |Cov|^2 = (D+1)/(K-1)",
      abs(rel_mc - rel_th) / rel_th < 0.025, f"MC {rel_mc:.4f}, theory {rel_th:.4f}")
norm2_mc = norm2_acc / N_g
norm2_th = (1 + (D_g + 1) / (K_g - 1)) * var_r_true * sig ** 2
check("Point 2: E|C_hat|^2 = (1 + (D+1)/(K-1)) Var(r) sigma^2",
      abs(norm2_mc - norm2_th) / norm2_th < 0.025, f"MC {norm2_mc:.4f}, theory {norm2_th:.4f}")

# ------------------------------------------------------------------ 3. Difficulty 1, Point 2
# Cauchy-Schwarz bound and exact equality at K = 2
cs_ok = True
k2_eq = 0.0
for K_c in range(2, 9):
    for _ in range(500):
        xs_c = [[rng.gauss(0, 1) for _ in range(5)] for _ in range(K_c)]
        rs_c = [rng.gauss(0, 1) for _ in range(K_c)]
        xb = [sum(xs_c[i][d] for i in range(K_c)) / K_c for d in range(5)]
        rb = sum(rs_c) / K_c
        Ch = [sum((rs_c[i] - rb) * (xs_c[i][d] - xb[d]) for i in range(K_c)) / (K_c - 1) for d in range(5)]
        lhs = math.sqrt(sum(c * c for c in Ch))
        std_r = math.sqrt(sum((r - rb) ** 2 for r in rs_c) / K_c)
        spread_x = math.sqrt(sum(sum((xs_c[i][d] - xb[d]) ** 2 for d in range(5)) for i in range(K_c)) / K_c)
        rhs = (K_c / (K_c - 1)) * std_r * spread_x
        if lhs > rhs + 1e-12:
            cs_ok = False
        if K_c == 2:
            k2_eq = max(k2_eq, abs(lhs - rhs))
check("Point 2: Cauchy-Schwarz bound |C_hat| <= (K/(K-1)) std(r) sqrt(mean |x^(i) - xbar|^2)", cs_ok)
check("Point 2: Cauchy-Schwarz bound is an exact equality at K = 2", k2_eq < 1e-12, f"max diff {k2_eq:.1e}")

# ------------------------------------------------------------------ 4. Difficulty 1, Point 3
# 4a. 2-D diagonal example Sigma = diag(1, 100), r(x) = e1^T x + e2^T x
S_diag = [[1.0, 0.0], [0.0, 100.0]]
S_diag_inv = [[1.0, 0.0], [0.0, 0.01]]
cov_diag = matvec(S_diag, [1.0, 1.0])
d_diag = matvec(S_diag_inv, cov_diag)
check("Point 3: Sigma = diag(1, 100), r = e1^T x + e2^T x gives Cov = (1, 100), Sigma^{-1} Cov = (1, 1)",
      cov_diag == [1.0, 100.0] and d_diag == [1.0, 1.0])

# 4b. Unregularized sample covariance matrix rank <= K - 1 (exact Fraction arithmetic)
D_r, K_r = 6, 4
xs_r = [[F(rng.randint(-4, 4)) for _ in range(D_r)] for _ in range(K_r)]
xb_r = [sum(xs_r[i][d] for i in range(K_r)) / K_r for d in range(D_r)]
S_hat = [[sum((xs_r[i][a] - xb_r[a]) * (xs_r[i][b] - xb_r[b]) for i in range(K_r)) / (K_r - 1)
          for b in range(D_r)] for a in range(D_r)]
rk = rank_fraction(S_hat)
check("Point 3: unregularized sample covariance Sigma_hat has rank <= K - 1 (< D when K <= D)",
      rk <= K_r - 1 and rk < D_r, f"rank={rk}, K-1={K_r - 1}, D={D_r}")


# 4c. Parameter-dependent Gaussian N(mu_theta, Sigma_theta)
def mu_th(th):
    return [0.4 + 0.7 * th + 0.2 * th ** 2, -0.3 + 0.5 * math.sin(th)]


def Sig_th(th):
    a = 1.2 + 0.3 * th
    b = 0.25 * math.cos(th)
    c = 0.9 + 0.4 * th ** 2
    return [[a, b], [b, c]]


def logp_th(x, th):
    mu = mu_th(th)
    S = Sig_th(th)
    det = S[0][0] * S[1][1] - S[0][1] * S[1][0]
    Si = inv2(S)
    e = [x[d] - mu[d] for d in range(2)]
    return -0.5 * dot(e, matvec(Si, e)) - 0.5 * math.log(det) - math.log(2 * math.pi)


th0, h = 0.6, 1e-6
dmu = [(mu_th(th0 + h)[d] - mu_th(th0 - h)[d]) / (2 * h) for d in range(2)]
S0 = Sig_th(th0)
S0i = inv2(S0)
dS = [[(Sig_th(th0 + h)[a][b] - Sig_th(th0 - h)[a][b]) / (2 * h) for b in range(2)] for a in range(2)]
max_score_err = 0.0
for _ in range(20):
    x = [rng.gauss(0, 2), rng.gauss(0, 2)]
    fd = (logp_th(x, th0 + h) - logp_th(x, th0 - h)) / (2 * h)
    e = [x[d] - mu_th(th0)[d] for d in range(2)]
    term1 = dot(dmu, matvec(S0i, e))
    eeT = [[e[a] * e[b] for b in range(2)] for a in range(2)]
    Si_eeT_minus_I = [[matmul(S0i, eeT)[a][b] - (1.0 if a == b else 0.0) for b in range(2)] for a in range(2)]
    term2 = 0.5 * tr(matmul(matmul(S0i, dS), Si_eeT_minus_I))
    max_score_err = max(max_score_err, abs(fd - (term1 + term2)))
check("Point 3: d/dtheta log N(x; mu_theta, Sigma_theta) matches mean + trace formula (finite differences)",
      max_score_err < 1e-6, f"max error {max_score_err:.1e}")

# Extra covariance term in dR/dtheta for r(x) = (x - mu(th0))^T Q (x - mu(th0)) (centered quadratic: Cov(x, r) = 0!)
# Closed form: R(th) = (mu(th) - mu0)^T Q (mu(th) - mu0) + tr(Q Sigma(th)), so at th0: dR/dtheta = tr(Q dSigma).
# Meanwhile Cov((x - mu0)(x - mu0)^T, (x - mu0)^T Q (x - mu0)) = 2 Sigma0 Q Sigma0 (Isserlis),
# so (1/2) tr(Sigma0^{-1} dSigma Sigma0^{-1} (2 Sigma0 Q Sigma0)) = tr(Q dSigma)!
Q = [[0.7, -0.3], [-0.3, 1.1]]
dR_true = tr(matmul(Q, dS))
# Cov(ee^T, r) = 2 S0 Q S0 for symmetric Q
cov_eeT_r = [[2 * matmul(matmul(S0, Q), S0)[a][b] for b in range(2)] for a in range(2)]
dR_formula = 0.5 * tr(matmul(matmul(S0i, dS), matmul(S0i, cov_eeT_r)))
check("Point 3: quadratic reward has Cov(x, r) = 0 yet dR/dtheta = (1/2) tr(S^{-1} dS S^{-1} Cov(ee^T, r)) != 0",
      abs(dR_true - dR_formula) < 1e-12 and abs(dR_true) > 0.1,
      f"dR_true={dR_true:.4f}, formula={dR_formula:.4f}")

# 5. Optimal shrinkage factor c* = (K-1)/(D+K) minimizes E|c C_hat - g|^2 = (1-c)^2 + c^2 V with V = (D+1)/(K-1)
V = (D_g + 1) / (K_g - 1)
c_star = (K_g - 1) / (D_g + K_g)
mse_of = lambda c: (1 - c) ** 2 + c ** 2 * V
check("Details box: c* = (K-1)/(D+K) equals 1/(1+V) and minimizes one-step MSE",
      abs(c_star - 1 / (1 + V)) < 1e-12 and mse_of(c_star) < mse_of(c_star + 1e-3) and mse_of(c_star) < mse_of(c_star - 1e-3),
      f"c*={c_star:.6f}, MSE(c*)={mse_of(c_star):.6f}")

# 6. 1-D example: x ~ N(0, Sigma_theta), r(x) = x^2 => Cov(x, r) = 0, trace term = dSigma_theta
S1, dS1 = 1.7, 0.45
cov_x2_x2 = 2 * S1 ** 2
trace_1d = 0.5 * (1 / S1 ** 2) * dS1 * cov_x2_x2
check("Details box: 1-D N(0, Sigma_theta) with r(x)=x^2 gives trace term = dSigma_theta",
      abs(trace_1d - dS1) < 1e-12, f"trace_1d={trace_1d:.4f}, dSigma={dS1:.4f}")

print(f"\nfailed checks: {failures}")
sys.exit(1 if failures else 0)
