"""Notation of Section 2.2 and the explicit losses of Section 4.1 (no scaling matrix).

Nonlinear toy outputs f_i(theta) = tanh(M_i theta + c_i), gradients by finite differences.
1. Section 2.2: A_i phi_{i,t} = (1/sigma^2) J_i^T d_i with d_i = A_i (y_i - f_i).
2. Section 4.1: the sample-wise log-density loss has the gradient of (1/sigma^2) L_sample at sampling
   time, and only there.
3. L_sample and L_group are L_W of (27) with W = I and W = P for every theta, and -grad L_W = g(W)
   at sampling time.
4. Section 3.2 (general Sigma, group-mean advantages): (1/K) sum_i d_i = (K-1)/K C_hat, and the sample-wise
   update is (K-1)/K J^T Sigma^{-1} C_hat. Section 4.1 (Sigma = sigma^2 I): L_sample = L_group =
   -<mu_theta, (1/K) sum_j A_j (x_j - xbar)> for every theta, and (22) equals (1/sigma^2) L_group plus a constant.
5. ART: with A_j = r_j - rbar the inner average of L_group is C_bar for every reference point, and the
   dropped factor 2/(D RMS(C_bar)) turns it into (2/D) G, the sampling-time direction of (26).
"""
import math
import random
import sys

rng = random.Random(41)
failures = 0


def check(name, ok, detail=""):
    global failures
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""))
    if not ok:
        failures += 1


P_DIM, D, K = 3, 2, 4


def matvec(M, v):
    return [sum(a * b for a, b in zip(row, v)) for row in M]


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def add(u, v):
    return [a + b for a, b in zip(u, v)]


def sub(u, v):
    return [a - b for a, b in zip(u, v)]


def scale(c, v):
    return [c * a for a in v]


def mean_vec(vs):
    return [sum(v[d] for v in vs) / len(vs) for d in range(len(vs[0]))]


def rand_mat(rows, cols):
    return [[rng.gauss(0, 1) for _ in range(cols)] for _ in range(rows)]


def rand_vec(n):
    return [rng.gauss(0, 1) for _ in range(n)]


def grad(fun, theta, h=1e-6):
    g = []
    for k in range(len(theta)):
        tp, tm = list(theta), list(theta)
        tp[k] += h
        tm[k] -= h
        g.append((fun(tp) - fun(tm)) / (2 * h))
    return g


def jacobian(f, theta, h=1e-6):
    cols = []
    for k in range(len(theta)):
        tp, tm = list(theta), list(theta)
        tp[k] += h
        tm[k] -= h
        cols.append(scale(1 / (2 * h), sub(f(tp), f(tm))))
    return [[cols[k][d] for k in range(len(theta))] for d in range(len(cols[0]))]


def jt(J, v):
    return [sum(J[d][k] * v[d] for d in range(len(v))) for k in range(len(J[0]))]


def maxerr(u, v):
    return max(abs(a - b) for a, b in zip(u, v))


Ms = [rand_mat(D, P_DIM) for _ in range(K)]
cs = [rand_vec(D) for _ in range(K)]


def f(i, theta):
    return [math.tanh(z) for z in add(matvec(Ms[i], theta), cs[i])]


theta0 = rand_vec(P_DIM)
sigma = 0.7
y = [rand_vec(D) for _ in range(K)]
r = [rng.gauss(0, 1) for _ in range(K)]
rbar = sum(r) / K
A = [ri - rbar for ri in r]

# 1. Section 2.2
for i in range(K):
    logp = lambda th, i=i: -sum(v * v for v in sub(y[i], f(i, th))) / (2 * sigma ** 2)
    J = jacobian(lambda th, i=i: f(i, th), theta0)
    d_i = scale(A[i], sub(y[i], f(i, theta0)))
    err = maxerr(scale(A[i], grad(logp, theta0)), scale(1 / sigma ** 2, jt(J, d_i)))
    check(f"Section 2.2: A_i phi_(i,t) = (1/sigma_t^2) J_i^T d_i with d_i = A_i (y_i - f_i), i = {i}", err < 1e-6,
          f"max error {err:.1e}")

# 2. and 3. Section 4.1, general outputs
ref0 = [f(i, theta0) for i in range(K)]
I_K = [[1.0 if i == j else 0.0 for j in range(K)] for i in range(K)]
P_K = [[1.0 / K] * K for _ in range(K)]


def d_W(W):
    return [[sum(W[i][j] * A[j] * (y[j][d] - ref0[i][d]) for j in range(K)) for d in range(D)] for i in range(K)]


def L_W(theta, W):
    ds = d_W(W)
    return -sum(dot(f(i, theta), ds[i]) for i in range(K)) / K


def L_logp(theta):
    return -sum(A[i] * -sum(v * v for v in sub(y[i], f(i, theta))) / (2 * sigma ** 2) for i in range(K)) / K


def L_sample(theta):
    return -sum(dot(f(i, theta), scale(A[i], sub(y[i], ref0[i]))) for i in range(K)) / K


def L_group(theta):
    return -sum(dot(f(i, theta), mean_vec([scale(A[j], sub(y[j], ref0[i])) for j in range(K)])) for i in range(K)) / K


err = maxerr(grad(L_logp, theta0), scale(1 / sigma ** 2, grad(L_sample, theta0)))
check("Section 4.1: log-density loss has the gradient of (1/sigma_t^2) L_sample at sampling time", err < 1e-6,
      f"max error {err:.1e}")
theta1 = rand_vec(P_DIM)
diff = abs(grad(L_logp, theta1)[0] - grad(L_sample, theta1)[0] / sigma ** 2)
check("Section 4.1: away from sampling time the two gradients differ (only sampling time is claimed)",
      diff > 1e-4, f"difference {diff:.2e}")
for name, W, Lfun in (("I", I_K, L_sample), ("P", P_K, L_group)):
    errs = [abs(L_W(th, W) - Lfun(th)) for th in (theta0, theta1, rand_vec(P_DIM))]
    check(f"(27): L_W with W = {name} equals {'L_sample' if name == 'I' else 'L_group'} for every theta",
          max(errs) < 1e-12, f"max error {max(errs):.1e}")
    ds = d_W(W)
    g = [sum(jt(jacobian(lambda th, i=i: f(i, th), theta0), ds[i])[k] for i in range(K)) / K for k in range(P_DIM)]
    err = maxerr(scale(-1, grad(lambda th: L_W(th, W), theta0)), g)
    check(f"(27): -grad L_W = g(W) at sampling time, W = {name}", err < 1e-6, f"max error {err:.1e}")

# 4. Gaussian model: one shared output mu_theta, group-mean advantages
Mg, cg = rand_mat(D, P_DIM), rand_vec(D)


def mu(theta):
    return [math.tanh(z) for z in add(matvec(Mg, theta), cg)]


mu0 = mu(theta0)
A_gm = [r[i] - rbar for i in range(K)]
Jg = jacobian(mu, theta0)

# Section 3.2, general Sigma
L = [[1.3, 0.0], [0.4, 0.8]]
Sigma = [[sum(L[a][k] * L[b][k] for k in range(2)) for b in range(2)] for a in range(2)]
det = Sigma[0][0] * Sigma[1][1] - Sigma[0][1] * Sigma[1][0]
Sinv = [[Sigma[1][1] / det, -Sigma[0][1] / det], [-Sigma[1][0] / det, Sigma[0][0] / det]]
x = [add(mu0, matvec(L, rand_vec(D))) for _ in range(K)]
xbar = mean_vec(x)
C_hat = [sum((r[i] - rbar) * (x[i][d] - xbar[d]) for i in range(K)) / (K - 1) for d in range(D)]
d_ind = [scale(A_gm[i], sub(x[i], mu0)) for i in range(K)]
err = maxerr(mean_vec(d_ind), scale((K - 1) / K, C_hat))
check("Section 3.2: (1/K) sum_i d_i = (K-1)/K C_hat for group-mean advantages", err < 1e-12,
      f"max error {err:.1e}")


def logp_gauss(theta, xi, Sinv_):
    e = sub(xi, mu(theta))
    return -0.5 * dot(e, matvec(Sinv_, e))


g_sample = scale(1 / K, [sum(v) for v in zip(*[scale(A_gm[i], grad(lambda th, i=i: logp_gauss(th, x[i], Sinv), theta0))
                                                for i in range(K)])])
err = maxerr(g_sample, scale((K - 1) / K, jt(Jg, matvec(Sinv, C_hat))))
check("Section 3.2: sample-wise update (1/K) sum_i A_i phi_i = (K-1)/K J^T Sigma^{-1} C_hat", err < 1e-6,
      f"max error {err:.1e}")

# Section 4.1, Sigma = sigma^2 I
sig_g = 0.9
Sinv_iso = [[1 / sig_g ** 2, 0.0], [0.0, 1 / sig_g ** 2]]
x = [add(mu0, scale(sig_g, rand_vec(D))) for _ in range(K)]
xbar = mean_vec(x)
C_hat = [sum((r[i] - rbar) * (x[i][d] - xbar[d]) for i in range(K)) / (K - 1) for d in range(D)]


centered = mean_vec([scale(A_gm[j], sub(x[j], xbar)) for j in range(K)])


def Lg_sample(theta):
    return -sum(dot(mu(theta), scale(A_gm[i], sub(x[i], mu0))) for i in range(K)) / K


def Lg_group(theta):
    inner = mean_vec([scale(A_gm[j], sub(x[j], mu0)) for j in range(K)])
    return -sum(dot(mu(theta), inner) for _ in range(K)) / K


def Lg_logp(theta):
    return -sum(A_gm[i] * logp_gauss(theta, x[i], Sinv_iso) for i in range(K)) / K


thetas = [theta0, theta1, rand_vec(P_DIM), rand_vec(P_DIM)]
errs = [max(abs(Lg_sample(th) - Lg_group(th)), abs(Lg_group(th) + dot(mu(th), centered))) for th in thetas]
check("Section 4.1: Gaussian model, L_sample = L_group = -<mu_theta, mean_j A_j (x_j - xbar)> for every theta",
      max(errs) < 1e-12, f"max error {max(errs):.1e}")
consts = [Lg_logp(th) - Lg_group(th) / sig_g ** 2 for th in thetas]
check("(22): the log-density loss equals (1/sigma^2) L_group plus a constant", max(consts) - min(consts) < 1e-12,
      f"spread {max(consts) - min(consts):.1e}")
for name, Lfun in (("I", Lg_sample), ("P", Lg_group)):
    err = maxerr(scale(-1, grad(Lfun, theta0)), scale((K - 1) / K, jt(Jg, C_hat)))
    check(f"Gaussian model: g({name}) = (K-1)/K J^T C_hat", err < 1e-6, f"max error {err:.1e}")

# 5. ART: reference points cancel, and the dropped factor gives (2/D) G
refs = [rand_vec(D) for _ in range(K)]
C_bar = [sum((r[j] - rbar) * (x[j][d] - xbar[d]) for j in range(K)) / K for d in range(D)]
rms = math.sqrt(sum(c * c for c in C_bar) / D)
G = scale(1 / rms, C_bar)
worst = 0.0
for i in range(K):
    inner = mean_vec([scale(r[j] - rbar, sub(x[j], refs[i])) for j in range(K)])
    worst = max(worst, maxerr(inner, C_bar), maxerr(scale(2 / (D * rms), inner), scale(2 / D, G)))
check("ART: inner average is C_bar for every reference point, and 2/(D RMS(C_bar)) times it is (2/D) G",
      worst < 1e-12, f"max error {worst:.1e}")

print(f"\nfailed checks: {failures}")
sys.exit(1 if failures else 0)
