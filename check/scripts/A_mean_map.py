"""Numerical verification of the mean map introduced in the Introduction:
  (1)  mu_0(x_t) = x_t - t v(x_t),  mu_1(x_t) = x_t + (1-t) v(x_t),  score = -mu_1/t
  (4)  mu_s(x_t) = alpha_{t,s} x_t - beta_{t,s} v_theta(x_t),  J_s = -beta_{t,s} J_v
    table rows: noiseless/forward (alpha=1, beta=t-s), DDIM, Flow-GRPO SDE,
              with the noise budget (t alpha - beta)^2 + sigma^2 = s^2.
"""

import math
import random

failures = []


def check(name, passed, detail=""):
    print(f"{'PASS' if passed else 'FAIL'} {name}" + (f": {detail}" if detail else ""))
    if not passed:
        failures.append(name)


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol


# ---------------------------------------------------------------------------
# A discrete clean-sample law makes every conditional expectation exact.
#   x_0 in ATOMS with probabilities W, x_t = (1-t) x_0 + t eps, eps ~ N(0, I_D)
# ---------------------------------------------------------------------------
ATOMS = [(-1.3, 0.4), (0.7, -2.1), (2.2, 1.5)]
W = [0.2, 0.5, 0.3]
D = 2


def posterior(x_t, t):
    logs = []
    for (a0, a1) in ATOMS:
        d2 = (x_t[0] - (1 - t) * a0) ** 2 + (x_t[1] - (1 - t) * a1) ** 2
        logs.append(-d2 / (2 * t * t))
    m = max(logs)
    w = [wi * math.exp(l - m) for wi, l in zip(W, logs)]
    z = sum(w)
    return [wi / z for wi in w]


def cond_mean_x0(x_t, t):
    w = posterior(x_t, t)
    return [sum(w[i] * ATOMS[i][d] for i in range(len(ATOMS))) for d in range(D)]


def velocity(x_t, t):
    # v = E[eps - x_0 | x_t]; eps = (x_t - (1-t) x_0)/t, so v = (x_t - x0hat)/t
    x0 = cond_mean_x0(x_t, t)
    return [(x_t[d] - x0[d]) / t for d in range(D)]


def cond_mean_xs(x_t, t, s):
    # x_s = (1-s) x_0 + s eps, both affine in (x_0, eps) given x_t
    x0 = cond_mean_x0(x_t, t)
    eps = [(x_t[d] - (1 - t) * x0[d]) / t for d in range(D)]
    return [(1 - s) * x0[d] + s * eps[d] for d in range(D)]


random.seed(7)
STATES = [([random.uniform(-2, 2), random.uniform(-2, 2)], random.uniform(0.15, 0.95)) for _ in range(40)]

# (1) and the first table row: E[x_s | x_t] = x_t - (t-s) v(x_t) exactly, for every s
worst = 0.0
for x_t, t in STATES:
    v = velocity(x_t, t)
    for s in (0.0, 0.25, 0.5, 1.0, max(0.0, t - 0.05)):
        exact = cond_mean_xs(x_t, t, s)
        affine = [x_t[d] - (t - s) * v[d] for d in range(D)]
        worst = max(worst, max(abs(a - b) for a, b in zip(exact, affine)))
check("(1)/table first row: E[x_s | x_t] = x_t - (t-s) v(x_t) exactly, for s in {0, .25, .5, 1, t-}",
      worst < 1e-9, f"max error {worst:.2e}")

worst0 = worst1 = 0.0
for x_t, t in STATES:
    v = velocity(x_t, t)
    mu0 = [x_t[d] - t * v[d] for d in range(D)]
    mu1 = [x_t[d] + (1 - t) * v[d] for d in range(D)]
    worst0 = max(worst0, max(abs(a - b) for a, b in zip(mu0, cond_mean_xs(x_t, t, 0.0))))
    worst1 = max(worst1, max(abs(a - b) for a, b in zip(mu1, cond_mean_xs(x_t, t, 1.0))))
check("(1): mu_0 is the s=0 case and equals E[x_0 | x_t]", worst0 < 1e-9, f"max error {worst0:.2e}")
check("(1): mu_1 is the s=1 case and equals E[eps | x_t] (since x_1 = eps)", worst1 < 1e-9, f"max error {worst1:.2e}")

# (1): score of the marginal, by central finite differences of log p_t
def log_pt(x_t, t):
    tot = 0.0
    for wi, (a0, a1) in zip(W, ATOMS):
        d2 = (x_t[0] - (1 - t) * a0) ** 2 + (x_t[1] - (1 - t) * a1) ** 2
        tot += wi * math.exp(-d2 / (2 * t * t)) / (2 * math.pi * t * t)
    return math.log(tot)


worst = 0.0
for x_t, t in STATES[:10]:
    v = velocity(x_t, t)
    for d in range(D):
        h = 1e-5
        xp = list(x_t); xp[d] += h
        xm = list(x_t); xm[d] -= h
        fd = (log_pt(xp, t) - log_pt(xm, t)) / (2 * h)
        worst = max(worst, abs(fd - (-(x_t[d] + (1 - t) * v[d]) / t)))
check("(1): grad_x log p_t(x_t) = -mu_1(x_t)/t", worst < 1e-6, f"max error {worst:.2e}")

# (1) at t -> 1: x_1 is independent of x_0, so mu_0(x_1) is the marginal mean (Section 3.1)
marginal = [sum(W[i] * ATOMS[i][d] for i in range(len(ATOMS))) for d in range(D)]
worst = 0.0
for _ in range(200):
    x1 = [random.gauss(0, 1), random.gauss(0, 1)]
    worst = max(worst, max(abs(a - b) for a, b in zip(cond_mean_x0(x1, 1.0), marginal)))
check("Section 3.1: at t = 1 the state is pure noise, so mu_0(x_1) = E[x_0] for every x_1",
      worst < 1e-12, f"max error {worst:.2e}")


# ---------------------------------------------------------------------------
# Coefficient rows of the table, and the invariant (1-t) alpha + beta = 1-s
# ---------------------------------------------------------------------------
def ddim_coeffs(t, dt, eta):
    s = t - dt
    sigma2 = eta ** 2 * (s ** 2 / t ** 2) * (t ** 2 - ((1 - t) * s / (1 - s)) ** 2)
    c = math.sqrt(max(s ** 2 - sigma2, 0.0))
    return s, 1 - s + c, t * (1 - s) - (1 - t) * c, sigma2


def sde_coeffs(t, dt, eta_f):
    s = t - dt
    sigma2 = eta_f ** 2 * t * dt / (1 - t)
    return s, 1 - sigma2 / (2 * t), dt + (1 - t) * sigma2 / (2 * t), sigma2


grids = [(0.8, 0.05, 0.6), (0.5, 0.02, 1.0), (0.35, 0.01, 0.3), (0.9, 0.1, 1.0)]
inv_err = budget_err = coef_err = 0.0
for t, dt, eta in grids:
    s, a, b, sig2 = ddim_coeffs(t, dt, eta)
    inv_err = max(inv_err, abs((1 - t) * a + b - (1 - s)))
    budget_err = max(budget_err, abs((t * a - b) ** 2 + sig2 - s ** 2))
    coef_err = max(coef_err, abs((t * a - b) - math.sqrt(s ** 2 - sig2)))
check("Appendix A: signal weight on mu_0 is 1-s, i.e. (1-t) alpha + beta = 1-s", inv_err < 1e-12, f"max error {inv_err:.2e}")
check("Appendix A: noise weight on mu_1 is sqrt(s^2 - sigma^2)", coef_err < 1e-12,
      f"max error {coef_err:.2e}")
check("Appendix A: exact noise split (s^2 - sigma^2) + sigma^2 = s^2", budget_err < 1e-12,
      f"max error {budget_err:.2e}")

inv_err = 0.0
ratios = []
for t, dt, eta in [(0.8, 0.05, 0.6), (0.5, 0.02, 1.0), (0.35, 0.01, 0.3)]:
    s, a, b, sig2 = sde_coeffs(t, dt, eta)
    inv_err = max(inv_err, abs((1 - t) * a + b - (1 - s)))
    ratios.append(abs((t * a - b) ** 2 + sig2 - s ** 2) / dt ** 2)
check("Appendix B: signal weight on mu_0 is 1-s, i.e. (1-t) alpha + beta = 1-s", inv_err < 1e-12, f"max error {inv_err:.2e}")

t0, eta0 = 0.6, 0.8
errs = []
for dt in (0.02, 0.01, 0.005):
    s, a, b, sig2 = sde_coeffs(t0, dt, eta0)
    errs.append(abs((t0 * a - b) ** 2 + sig2 - s ** 2))
rates = [math.log(errs[i] / errs[i + 1]) / math.log(2) for i in range(len(errs) - 1)]
check("Appendix B: the noise split holds only to O(dt^2) (observed order ~2)",
      all(1.8 < r < 2.2 for r in rates), "orders " + ", ".join(f"{r:.2f}" for r in rates))

# Both stochastic rows predict less noise than the noiseless one, with equality iff sigma = 0
ok = True
for t, dt, eta in grids:
    s, a, b, sig2 = ddim_coeffs(t, dt, eta)
    ok = ok and 0 <= t * a - b < s
    s0, a0, b0, sig0 = ddim_coeffs(t, dt, 0.0)
    ok = ok and close(sig0, 0.0) and close(a0, 1.0) and close(b0, t - s0) and close(t * a0 - b0, s0)
check("Table: the stochastic rows collapse to (alpha, beta) = (1, t-s) at sigma = 0", ok)


# ---------------------------------------------------------------------------
# (4): the Jacobian of every mean is -beta_{t,s} J_v, by finite differences
# ---------------------------------------------------------------------------
def v_net(theta, x_t, t):
    p, q, u = theta
    return [math.tanh(p * x_t[0] + q * t) + 0.3 * u * x_t[1],
            math.sin(q * x_t[1] - u) + 0.2 * p * t]


def jac(fn, theta, h=1e-6):
    rows = [[0.0] * len(theta) for _ in range(D)]
    for j in range(len(theta)):
        tp = list(theta); tp[j] += h
        tm = list(theta); tm[j] -= h
        fp, fm = fn(tp), fn(tm)
        for d in range(D):
            rows[d][j] = (fp[d] - fm[d]) / (2 * h)
    return rows


theta0 = [0.4, -0.7, 0.9]
x_state, t_state = [0.6, -1.1], 0.7
J_v = jac(lambda th: v_net(th, x_state, t_state), theta0)
worst = 0.0
for s, a, b, _ in [ddim_coeffs(t_state, 0.05, 0.6), sde_coeffs(t_state, 0.05, 0.8),
                   (0.0, 1.0, t_state, 0.0), (1.0, 1.0, t_state - 1.0, 0.0)]:
    J_s = jac(lambda th: [a * x_state[d] - b * v_net(th, x_state, t_state)[d] for d in range(D)], theta0)
    for d in range(D):
        for j in range(len(theta0)):
            worst = max(worst, abs(J_s[d][j] - (-b * J_v[d][j])))
check("(4): J_s = -beta_{t,s} J_v for the DDIM, SDE, mu_0 and mu_1 coefficients", worst < 1e-7,
      f"max error {worst:.2e}")

raise SystemExit(bool(failures))
