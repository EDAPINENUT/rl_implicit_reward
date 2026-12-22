"""Claims of Section 3.2 (Difficulties 1 and 2) and the 'why this estimate' paragraphs of 3.3.

1. FDFO: for close branches with an isotropic difference, H = dr dx / (|dx|^2 / D) satisfies E[H] ~ grad r
   (finite-difference estimate of the reward gradient), and H ~ D (grad r . u) u with u = dx/|dx|.
2. E[D u u^T] = I for u uniform on the unit sphere.
3. H does not depend on the scale of the branch noise (to first order).
4. Section 3.2, Difficulty 2: for the exact velocity, x_hat(x_1) = E[x_0] (the same for every state at t = 1),
   and x_hat(x_0) = x_0.
5. (25) with f = x_hat and h = t equals (t/2) |v - (sg(v) - d)|^2: a regression of the velocity onto sg(v) - d.
"""
import math
import random
import sys

rng = random.Random(11)
failures = 0


def check(name, ok, detail=""):
    global failures
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""))
    if not ok:
        failures += 1


D = 5
w = [rng.gauss(0, 1) for _ in range(D)]
Q = [[rng.gauss(0, 0.3) for _ in range(D)] for _ in range(D)]


def reward(x):
    lin = sum(wi * xi for wi, xi in zip(w, x))
    quad = sum(x[a] * Q[a][b] * x[b] for a in range(D) for b in range(D))
    return math.sin(lin) + 0.5 * quad


def grad_reward(x):
    lin = sum(wi * xi for wi, xi in zip(w, x))
    return [math.cos(lin) * w[d] + 0.5 * sum((Q[d][b] + Q[b][d]) * x[b] for b in range(D)) for d in range(D)]


m = [rng.gauss(0, 1) for _ in range(D)]
g_true = grad_reward(m)
for scale in (1e-3, 1e-2):
    N = 200000
    acc = [0.0] * D
    for _ in range(N):
        xp = [mi + scale * rng.gauss(0, 1) for mi in m]
        xm = [mi + scale * rng.gauss(0, 1) for mi in m]
        dx = [a - b for a, b in zip(xp, xm)]
        dr = reward(xp) - reward(xm)
        z = sum(v * v for v in dx) / D
        for d in range(D):
            acc[d] += dr * dx[d] / z
    est = [a / N for a in acc]
    err = max(abs(a - b) for a, b in zip(est, g_true))
    scale_g = max(abs(b) for b in g_true)
    check(f"FDFO: E[H] = grad r for close isotropic branches (branch noise {scale:g})", err < 0.05 * max(1.0, scale_g),
          f"max error {err:.3f}, |grad| max {scale_g:.3f}")

dx = [rng.gauss(0, 1) * 1e-4 for _ in range(D)]
xp = [mi + v / 2 for mi, v in zip(m, dx)]
xm = [mi - v / 2 for mi, v in zip(m, dx)]
norm = math.sqrt(sum(v * v for v in dx))
u = [v / norm for v in dx]
H = [(reward(xp) - reward(xm)) * v / (norm ** 2 / D) for v in dx]
approx = [D * sum(gi * ui for gi, ui in zip(g_true, u)) * ui for ui in u]
err = max(abs(a - b) for a, b in zip(H, approx))
check("FDFO: H = D (grad r . u) u to first order", err < 1e-6, f"max error {err:.1e}")

N = 100000
M = [[0.0] * D for _ in range(D)]
for _ in range(N):
    v = [rng.gauss(0, 1) for _ in range(D)]
    n = math.sqrt(sum(a * a for a in v))
    uu = [a / n for a in v]
    for a in range(D):
        for b in range(D):
            M[a][b] += D * uu[a] * uu[b] / N
err = max(abs(M[a][b] - (1.0 if a == b else 0.0)) for a in range(D) for b in range(D))
check("E[D u u^T] = I for u uniform on the sphere", err < 0.03, f"max error {err:.3f}")

dx1 = [rng.gauss(0, 1) * 1e-4 for _ in range(D)]
dx2 = [5 * v for v in dx1]
H1 = [(reward([mi + v / 2 for mi, v in zip(m, dx1)]) - reward([mi - v / 2 for mi, v in zip(m, dx1)])) * v
      / (sum(a * a for a in dx1) / D) for v in dx1]
H2 = [(reward([mi + v / 2 for mi, v in zip(m, dx2)]) - reward([mi - v / 2 for mi, v in zip(m, dx2)])) * v
      / (sum(a * a for a in dx2) / D) for v in dx2]
err = max(abs(a - b) for a, b in zip(H1, H2))
check("FDFO: H is unchanged when the branch difference is scaled (first order)", err < 1e-5, f"max error {err:.1e}")

# 4. x_hat at t = 1 and t = 0 for the exact velocity, Gaussian data x_0 ~ N(mu0, s0^2) per coordinate
mu0, s0 = 0.7, 1.3


def xhat_exact(z, t):
    var_t = (1 - t) ** 2 * s0 ** 2 + t ** 2
    e_x0 = mu0 + (1 - t) * s0 ** 2 / var_t * (z - (1 - t) * mu0)
    e_eps = t / var_t * (z - (1 - t) * mu0)
    v = e_eps - e_x0
    return z - t * v


vals = [xhat_exact(rng.gauss(0, 1), 1.0) for _ in range(50)]
check("Difficulty 2: x_hat(x_1) = E[x_0] for every state at t = 1", max(abs(v - mu0) for v in vals) < 1e-12)
check("Difficulty 2: x_hat(x_0) = x_0 at t = 0", all(abs(xhat_exact(z, 0.0) - z) < 1e-12 for z in (-1.0, 0.3, 2.5)))

# 5. (25) with f = x_hat, h = t is a velocity regression onto sg(v) - d
worst = 0.0
for _ in range(1000):
    t = rng.uniform(0.05, 1.0)
    x_t, v, v0, d = (rng.gauss(0, 1) for _ in range(4))
    xh, xh0 = x_t - t * v, x_t - t * v0
    lhs = (xh - (xh0 + t * d)) ** 2 / (2 * t)
    rhs = t / 2 * (v - (v0 - d)) ** 2
    worst = max(worst, abs(lhs - rhs))
check("(25) with f = x_hat, h = t equals (t/2)|v - (sg(v) - d)|^2", worst < 1e-12, f"max error {worst:.1e}")

# 6. Section 3.2 Difficulty 2: law of total expectation over grid times and product-rule derivative J_mu
# 1-D Gaussian endpoint x_0 ~ N(mu(th), s0(th)^2) => x_t = (1-t) x_0 + t eps ~ N((1-t) mu(th), var_t(th)),
# with exact conditional mean xhat_th(z, t) = mu(th) + ((1-t) s0(th)^2 / var_t(th)) (z - (1-t) mu(th)).
def mu_p(th):
    return 0.4 + 0.8 * th + 0.15 * th ** 2


def s0_p(th):
    return 1.1 + 0.25 * math.sin(th)


def var_t_p(th, t):
    return (1 - t) ** 2 * s0_p(th) ** 2 + t ** 2


def xhat_p(z, th, t):
    return mu_p(th) + (1 - t) * s0_p(th) ** 2 / var_t_p(th, t) * (z - (1 - t) * mu_p(th))


def log_pt(z, th, t):
    v = var_t_p(th, t)
    m = (1 - t) * mu_p(th)
    return -0.5 * (z - m) ** 2 / v - 0.5 * math.log(2 * math.pi * v)


th0, h = 0.7, 1e-6
dmu_true = (mu_p(th0 + h) - mu_p(th0 - h)) / (2 * h)
grid = [0.2, 0.4, 0.6, 0.8, 1.0]
# Numerical quadrature over z ~ N((1-t) mu(th0), var_t(th0)) via Gauss-Hermite-like uniform grid on [-9, 9] stds
N_q = 4000
lo, hi = -9.0, 9.0
du = (hi - lo) / N_q
avg_mean = 0.0
avg_term1 = 0.0
avg_term2 = 0.0
t1_term2 = 0.0
for t in grid:
    sd = math.sqrt(var_t_p(th0, t))
    m = (1 - t) * mu_p(th0)
    e_xh = t1 = t2 = 0.0
    for idx in range(N_q):
        u = lo + (idx + 0.5) * du
        w_q = math.exp(-0.5 * u * u) / math.sqrt(2 * math.pi) * du
        z = m + sd * u
        xh = xhat_p(z, th0, t)
        dxh = (xhat_p(z, th0 + h, t) - xhat_p(z, th0 - h, t)) / (2 * h)
        dlp = (log_pt(z, th0 + h, t) - log_pt(z, th0 - h, t)) / (2 * h)
        e_xh += w_q * xh
        t1 += w_q * dxh
        t2 += w_q * xh * dlp
    avg_mean += e_xh / len(grid)
    avg_term1 += t1 / len(grid)
    avg_term2 += t2 / len(grid)
    if t == 1.0:
        t1_term2 = t2
check("Difficulty 2: (1/T) sum_k E[x_hat(x_{t_k})] == mu_theta (law of total expectation)",
      abs(avg_mean - mu_p(th0)) < 1e-10, f"err {abs(avg_mean - mu_p(th0)):.1e}")
check("Difficulty 2: J_mu == (1/T) sum_k (E[d x_hat / d theta] + E[x_hat d log p_{t_k} / d theta])",
      abs((avg_term1 + avg_term2) - dmu_true) < 1e-6,
      f"term1={avg_term1:.4f}, term2={avg_term2:.4f}, sum={avg_term1+avg_term2:.4f}, true={dmu_true:.4f}")
check("Difficulty 2: at t = 1 the state-distribution derivative term vanishes identically",
      abs(t1_term2) < 1e-10, f"t=1 term2={t1_term2:.1e}")

print(f"\nfailed checks: {failures}")
sys.exit(1 if failures else 0)
