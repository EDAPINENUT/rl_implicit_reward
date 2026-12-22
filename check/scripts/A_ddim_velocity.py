"""Velocity convention of the introduction, Appendix A (DDIM with a velocity network), (13), (16), Remark 4 of 2.3.

1. Introduction: with a Gaussian data law (all conditional expectations in closed form),
   E[x_0 | x_t] = x_t - t v(x_t), E[eps | x_t] = x_t + (1-t) v(x_t), grad log p_t = -(x_t + (1-t) v)/t.
2. Appendix A: the DDIM mean (1-s) x_hat + sqrt(s^2 - sigma^2) eps_hat equals a_t x_t - k_t v_theta;
   k_t >= dt; eta = 0 gives the Euler step; sigma_t = 0 at s = 0; with eta = 1 the step is the DDPM
   posterior of the Markov chain with the marginals of the introduction (mean and variance).
3. Appendix A, last paragraph: a DDIM step on the DDPM schedule, divided by sqrt(abar) + sqrt(1 - abar),
   is the step of Appendix A between the mapped times (mean and standard deviation).
4. (13): phi_t = J_mu^T (y - mu)/sigma^2 = -(k_t/sigma^2) J_v^T (y - mu) for mu = a x - k v_theta.
5. (16): the closed forms equal Appendix B with zeta_t = eta_F sqrt(t/(1-t)).
6. Remark 4 of 2.3: for a velocity network, (16) = D k_t^2/(2 sigma_t^2) * MSE(v_theta, v_ref).
"""
import math
import random
import sys

rng = random.Random(7)
failures = 0


def check(name, ok, detail=""):
    global failures
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""))
    if not ok:
        failures += 1


# 1. Introduction, 1-D Gaussian data x_0 ~ N(m, s0^2)
m, s0 = 0.7, 1.3
worst = 0.0
for _ in range(200):
    t = rng.uniform(0.05, 0.95)
    z = rng.gauss(0, 2)
    var_t = (1 - t) ** 2 * s0 ** 2 + t ** 2
    mean_t = (1 - t) * m
    cov_x0_xt = (1 - t) * s0 ** 2
    e_x0 = m + cov_x0_xt / var_t * (z - mean_t)
    e_eps = t / var_t * (z - mean_t)
    v = e_eps - e_x0
    score = -(z - mean_t) / var_t
    worst = max(worst, abs(e_x0 - (z - t * v)), abs(e_eps - (z + (1 - t) * v)),
                abs(score + (z + (1 - t) * v) / t))
check("introduction: x_hat = x_t - t v, eps_hat = x_t + (1-t) v, score = -(x_t + (1-t) v)/t", worst < 1e-12,
      f"max error {worst:.1e}")


# 2. Appendix A
def ddim_lin(t, s, eta):
    sigma2 = eta ** 2 * (s ** 2 / t ** 2) * (t ** 2 - (1 - t) ** 2 * s ** 2 / (1 - s) ** 2)
    c = math.sqrt(max(s ** 2 - sigma2, 0.0))
    return 1 - s + c, t * (1 - s) - c * (1 - t), math.sqrt(max(sigma2, 0.0)), c


worst_mean, worst_rad, min_margin = 0.0, math.inf, math.inf
worst_post = 0.0
for _ in range(20000):
    t = rng.uniform(0.02, 0.999)
    s = rng.uniform(0.0, t - 1e-4)
    eta = rng.uniform(0.0, 1.0)
    x_t, v = rng.gauss(0, 2), rng.gauss(0, 2)
    a, k, sigma, c = ddim_lin(t, s, eta)
    x_hat, eps_hat = x_t - t * v, x_t + (1 - t) * v
    worst_mean = max(worst_mean, abs((1 - s) * x_hat + c * eps_hat - (a * x_t - k * v)))
    sigma2 = eta ** 2 * (s ** 2 / t ** 2) * (t ** 2 - (1 - t) ** 2 * s ** 2 / (1 - s) ** 2)
    worst_rad = min(worst_rad, s ** 2 - sigma2)
    min_margin = min(min_margin, k - (t - s))
    # eta = 1: DDPM posterior of the Markov chain x_t | x_s ~ N(alpha_ts x_s, s_ts^2), alpha_t = 1-t, s_t = t
    a1, k1, sig1, c1 = ddim_lin(t, s, 1.0)
    alpha_ts = (1 - t) / (1 - s)
    s2_ts = t ** 2 - alpha_ts ** 2 * s ** 2
    post_var = s2_ts * s ** 2 / t ** 2
    post_mean = (1 - s) * s2_ts / t ** 2 * x_hat + alpha_ts * s ** 2 / t ** 2 * x_t
    worst_post = max(worst_post, abs(sig1 ** 2 - post_var), abs((a1 * x_t - k1 * v) - post_mean))
check("Appendix A: (1-s) x_hat + sqrt(s^2 - sigma^2) eps_hat = a_t x_t - k_t v", worst_mean < 1e-9,
      f"max error {worst_mean:.1e}")
check("Appendix A: s^2 - sigma_t^2 >= 0 for eta in [0,1]", worst_rad > -1e-12, f"min {worst_rad:.2e}")
check("Appendix A: k_t >= dt > 0", min_margin > -1e-12, f"min k_t - dt {min_margin:.2e}")
check("Appendix A: eta = 1 gives the DDPM posterior mean and variance of the chain", worst_post < 1e-9,
      f"max error {worst_post:.1e}")
a0, k0, sig0, _ = ddim_lin(0.6, 0.55, 0.0)
check("Appendix A: eta = 0 gives sigma = 0, a_t = 1, k_t = dt (Euler step)",
      sig0 == 0.0 and abs(a0 - 1) < 1e-12 and abs(k0 - 0.05) < 1e-12, f"a {a0}, k {k0}")
_, _, sig_last, _ = ddim_lin(0.05, 0.0, 1.0)
check("Appendix A: sigma_t = 0 at the last step s = 0 for every eta", sig_last == 0.0)

# 3. Appendix A, last paragraph: DDPM schedule -> process of the introduction
worst = 0.0
for _ in range(20000):
    ab = rng.uniform(0.01, 0.98)
    abp = rng.uniform(ab + 1e-3, 0.999)
    eta = rng.uniform(0.0, 1.0)
    x_hat, eps_hat = rng.gauss(0, 2), rng.gauss(0, 2)
    sig_vp = eta * math.sqrt((1 - abp) / (1 - ab) * (1 - ab / abp))
    mean_vp = math.sqrt(abp) * x_hat + math.sqrt(1 - abp - sig_vp ** 2) * eps_hat
    c_t, c_s = math.sqrt(ab) + math.sqrt(1 - ab), math.sqrt(abp) + math.sqrt(1 - abp)
    t, s = math.sqrt(1 - ab) / c_t, math.sqrt(1 - abp) / c_s
    x_lin = (math.sqrt(ab) * x_hat + math.sqrt(1 - ab) * eps_hat) / c_t
    v = (eps_hat - x_hat)
    a, k, sigma, c = ddim_lin(t, s, eta)
    worst = max(worst, abs(x_lin - ((1 - t) * x_hat + t * eps_hat)), abs(mean_vp / c_s - (a * x_lin - k * v)),
                abs(sig_vp / c_s - sigma))
check("Appendix A: DDIM on the DDPM schedule, rescaled, equals the step of Appendix A (mean and std)",
      worst < 1e-9, f"max error {worst:.1e}")

# 4. (13): finite differences with a nonlinear toy velocity v_theta(x) = tanh(W theta + b x)
P, D = 3, 2
W = [[rng.gauss(0, 1) for _ in range(P)] for _ in range(D)]
bcoef = [rng.gauss(0, 1) for _ in range(D)]
x_t = [rng.gauss(0, 1) for _ in range(D)]
y = [rng.gauss(0, 1) for _ in range(D)]
theta = [rng.gauss(0, 1) for _ in range(P)]
a, k, sigma, _ = ddim_lin(0.7, 0.62, 0.8)


def vel(th):
    return [math.tanh(sum(W[d][p] * th[p] for p in range(P)) + bcoef[d] * x_t[d]) for d in range(D)]


def mu(th):
    return [a * x_t[d] - k * vel(th)[d] for d in range(D)]


def logp(th):
    return -sum((y[d] - mu(th)[d]) ** 2 for d in range(D)) / (2 * sigma ** 2)


h = 1e-6
fd = []
J_v = [[0.0] * P for _ in range(D)]
for p in range(P):
    tp, tm = list(theta), list(theta)
    tp[p] += h
    tm[p] -= h
    fd.append((logp(tp) - logp(tm)) / (2 * h))
    for d in range(D):
        J_v[d][p] = (vel(tp)[d] - vel(tm)[d]) / (2 * h)
res = [y[d] - mu(theta)[d] for d in range(D)]
phi_v = [-(k / sigma ** 2) * sum(J_v[d][p] * res[d] for d in range(D)) for p in range(P)]
phi_mu = [sum(-k * J_v[d][p] * res[d] for d in range(D)) / sigma ** 2 for p in range(P)]
err = max(max(abs(u - w) for u, w in zip(fd, phi_v)), max(abs(u - w) for u, w in zip(phi_mu, phi_v)))
check("(13): grad log p = J_mu^T (y - mu)/sigma^2 = -(k_t/sigma_t^2) J_v^T (y - mu)", err < 1e-6,
      f"max error {err:.1e}")

# 5. (16): closed forms vs Appendix B
worst = 0.0
for _ in range(5000):
    t = rng.uniform(0.05, 0.95)
    dt = rng.uniform(1e-3, 0.04)
    eta_f = rng.uniform(0.1, 1.5)
    z2 = eta_f ** 2 * t / (1 - t)
    a_b, k_b, s2_b = 1 - z2 * dt / (2 * t), dt * (1 + z2 * (1 - t) / (2 * t)), z2 * dt
    a_c, k_c, s2_c = 1 - eta_f ** 2 * dt / (2 * (1 - t)), (1 + eta_f ** 2 / 2) * dt, eta_f ** 2 * t * dt / (1 - t)
    w_c = (2 + eta_f ** 2) * (1 - t) / (2 * eta_f ** 2 * t)
    worst = max(worst, abs(a_b - a_c), abs(k_b - k_c), abs(s2_b - s2_c), abs(k_b / s2_b - w_c))
check("(16): closed forms of a_t, k_t, sigma_t^2 and k_t/sigma_t^2 equal Appendix B", worst < 1e-9,
      f"max error {worst:.1e}")

# 6. Remark 4 of Section 2.3: KL factor for a velocity network
D6 = 5
a, k, sigma, _ = ddim_lin(0.5, 0.45, 0.9)
x6 = [rng.gauss(0, 1) for _ in range(D6)]
v_cur = [rng.gauss(0, 1) for _ in range(D6)]
v_ref = [rng.gauss(0, 1) for _ in range(D6)]
mu_cur = [a * x6[d] - k * v_cur[d] for d in range(D6)]
mu_ref = [a * x6[d] - k * v_ref[d] for d in range(D6)]
kl = sum((mu_cur[d] - mu_ref[d]) ** 2 for d in range(D6)) / (2 * sigma ** 2)
mse = sum((v_cur[d] - v_ref[d]) ** 2 for d in range(D6)) / D6
check("Remark 4 (2.3): (16) = D k_t^2/(2 sigma_t^2) * MSE(v_theta, v_ref)", abs(kl - D6 * k ** 2 / (2 * sigma ** 2) * mse) < 1e-12)

print(f"\nfailed checks: {failures}")
sys.exit(1 if failures else 0)
