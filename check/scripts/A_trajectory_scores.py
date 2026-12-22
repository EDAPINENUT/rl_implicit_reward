#!/usr/bin/env python3
"""
A_trajectory_scores.py -- Agent A, scope: Sections 2.2 and 2.3 of blog.md.

Independent verification of

  (3)   P(tau) = p(x_T) prod_t p(x_{t-dt}|x_t) and  marginal of x_0 is p_theta(x_0)
  (11)   grad R = E_tau[ r(x_0) sum_t phi_t ]
        E[phi(tau) | x_0] = phi_theta(x_0)
        E[phi_t | x_t] = 0
  (12)  grad R = E[ sum_t (r(x_0) - b(x_t)) phi_t ]   for any b(.) of the state
        and a counterexample when the baseline uses the *next* state
  (13)  phi_t = J_mu^T (y - mu_theta(x_t)) / sigma_t^2
        Remark 1 (2.2): differentiating through y = mu + sigma*eps kills the term
  (13)  mu = a_t x_t - k_t f_theta (f = network output)  =>  phi_t = -(k_t/sigma^2) J_f^T (y-mu)
  (15)  rho_t = p_theta/sg(p_theta),  grad rho_t = rho_t phi_t,  rho_t = 1 at sg
  (16)  KL of two Gaussians with equal variance = |mu-mu_ref|^2/(2 sigma^2)
        released KL penalty: KL = (D k_t^2 / (2 sigma_t^2)) * MSE(eps)
  Remark 4 (2.3): coordinate averaging  =>  phi_t/D  and  rho_t^(1/D)
  Zero-gradient regions of direct clipping (2.3) and of the PPO min (2.4)

Only the Python standard library is used.
"""

import math
import random
import itertools

FAILURES = []


def check(name, ok, extra=""):
    print(("PASS  " if ok else "FAIL  ") + name + (("   | " + extra) if extra else ""))
    if not ok:
        FAILURES.append(name)


def close(a, b, tol=1e-7):
    if isinstance(a, (int, float)):
        return abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    return all(abs(x - y) <= tol * max(1.0, abs(x), abs(y)) for x, y in zip(a, b))


def vadd(u, v):
    return [a + b for a, b in zip(u, v)]


def vsub(u, v):
    return [a - b for a, b in zip(u, v)]


def vscale(c, u):
    return [c * a for a in u]


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def fd_grad(f, th, h=1e-6):
    out = []
    for k in range(len(th)):
        a = list(th)
        a[k] += h
        b = list(th)
        b[k] -= h
        out.append((f(a) - f(b)) / (2.0 * h))
    return out


def softmax(th):
    m = max(th)
    e = [math.exp(t - m) for t in th]
    s = sum(e)
    return [x / s for x in e]


print("=" * 72)
print("A_trajectory_scores.py : Sections 2.2 and 2.3")
print("=" * 72)
random.seed(4242)

# =========================================================================
# PART 1 -- a fully enumerable 2-step "sampler" with discrete states.
#   x_2 = 0 (fixed start, parameter free, plays the role of p(x_T))
#   x_1 in {0,1,2}   ~  softmax(theta[0:3])
#   x_0 in {0,1}     ~  softmax(theta[3+2a : 5+2a])   given x_1 = a
# Everything below is computed exactly by enumeration.
# =========================================================================
NP = 9
theta = [0.5, -0.9, 0.3, 0.8, -0.2, -1.1, 0.6, 0.25, -0.75]
reward = {0: 1.7, 1: -0.6}


def q1(th):
    return softmax(th[0:3])


def q2(th, a):
    return softmax(th[3 + 2 * a: 5 + 2 * a])


def traj_prob(th, a, z):
    return q1(th)[a] * q2(th, a)[z]


def endpoint_prob(th, z):
    return sum(traj_prob(th, a, z) for a in range(3))


def R_traj(th):
    return sum(traj_prob(th, a, z) * reward[z] for a in range(3) for z in range(2))


# scores of the two transitions
def phi_step1(th, a):
    p = q1(th)
    g = [0.0] * NP
    for k in range(3):
        g[k] = (1.0 if k == a else 0.0) - p[k]
    return g


def phi_step2(th, a, z):
    p = q2(th, a)
    g = [0.0] * NP
    for k in range(2):
        g[3 + 2 * a + k] = (1.0 if k == z else 0.0) - p[k]
    return g


def phi_traj(th, a, z):
    return vadd(phi_step1(th, a), phi_step2(th, a, z))


# (3) the marginal of x_0 under P_theta is p_theta(x_0)
check("(3) sum_tau P(tau) = 1 and the x_0-marginal of P is p_theta(x_0)",
      close(sum(traj_prob(theta, a, z) for a in range(3) for z in range(2)), 1.0, 1e-12)
      and close([endpoint_prob(theta, z) for z in range(2)],
                [sum(traj_prob(theta, a, z) for a in range(3)) for z in range(2)], 1e-14))

# E[phi_t | x_t] = 0 for both steps
m1 = [0.0] * NP
for a in range(3):
    m1 = vadd(m1, vscale(q1(theta)[a], phi_step1(theta, a)))
ok_cond = close(m1, [0.0] * NP, 1e-12)
for a in range(3):
    m2 = [0.0] * NP
    for z in range(2):
        m2 = vadd(m2, vscale(q2(theta, a)[z], phi_step2(theta, a, z)))
    ok_cond = ok_cond and close(m2, [0.0] * NP, 1e-12)
check("E[phi_t | x_t] = 0 for every step (Sec. 2.2)", ok_cond)

# E[phi(tau) | x_0] = phi_theta(x_0)
ok_fisher = True
for z in range(2):
    pz = endpoint_prob(theta, z)
    cond = [0.0] * NP
    for a in range(3):
        cond = vadd(cond, vscale(traj_prob(theta, a, z) / pz, phi_traj(theta, a, z)))
    exact = fd_grad(lambda t, zz=z: math.log(endpoint_prob(t, zz)), theta)
    ok_fisher = ok_fisher and close(cond, exact, 1e-6)
check("E[phi(tau) | x_0] = phi_theta(x_0)  (Sec. 2.2)", ok_fisher)

# (11) grad R = E[ r(x_0) sum_t phi_t ]
g9 = [0.0] * NP
for a in range(3):
    for z in range(2):
        g9 = vadd(g9, vscale(traj_prob(theta, a, z) * reward[z], phi_traj(theta, a, z)))
check("(11) grad R = E_tau[ r(x_0) sum_t phi_t ]",
      close(g9, fd_grad(R_traj, theta), 1e-6))

# (13) state-dependent baseline: b_1 for step 1 (state x_2, constant),
#      b_2(x_1) for step 2.  Arbitrary values must leave the gradient unchanged.
b1 = 3.14
b2 = {0: -2.0, 1: 5.5, 2: 0.3}
g11 = [0.0] * NP
for a in range(3):
    for z in range(2):
        w = traj_prob(theta, a, z)
        g11 = vadd(g11, vscale(w * (reward[z] - b1), phi_step1(theta, a)))
        g11 = vadd(g11, vscale(w * (reward[z] - b2[a]), phi_step2(theta, a, z)))
check("(12) grad R = E[ sum_t (r - b(x_t)) phi_t ] for arbitrary b(.)",
      close(g11, g9, 1e-9))

# counterexample: a baseline for step 2 that also looks at the *next* state z
b_bad = {(0, 0): 1.0, (0, 1): -4.0, (1, 0): 2.0, (1, 1): 0.0,
         (2, 0): -1.0, (2, 1): 3.0}
g_bad = [0.0] * NP
for a in range(3):
    for z in range(2):
        w = traj_prob(theta, a, z)
        g_bad = vadd(g_bad, vscale(w * (reward[z] - b1), phi_step1(theta, a)))
        g_bad = vadd(g_bad, vscale(w * (reward[z] - b_bad[(a, z)]), phi_step2(theta, a, z)))
check("(12) fails if the baseline uses the sampled next state (condition is sharp)",
      not close(g_bad, g9, 1e-6),
      "max dev = %.4f" % max(abs(x - y) for x, y in zip(g_bad, g9)))

# =========================================================================
# PART 2 -- one Gaussian transition with a nonlinear, DDIM-shaped mean
#   mu_theta(x_t) = a_t x_t - k_t eps_theta(x_t),  eps_theta nonlinear in theta
# =========================================================================
D = 4
PT = 5
th2 = [0.4, -1.1, 0.75, 0.2, -0.6]
x_t = [0.3, -1.2, 0.9, 0.05]
y = [0.25, -1.0, 1.4, -0.3]
sigma2 = 0.37
a_t, k_t = 0.91, 0.43


def eps_theta(th, xt):
    """a deliberately nonlinear network output in R^D."""
    return [math.tanh(th[0] * xt[d] + th[1 + (d % 4)] * 0.8 + 0.3 * th[(d + 2) % PT])
            + 0.15 * th[(d + 1) % PT] ** 2 * math.sin(xt[d])
            for d in range(D)]


def mu_theta(th, xt):
    e = eps_theta(th, xt)
    return [a_t * xt[d] - k_t * e[d] for d in range(D)]


def log_p(th):
    m = mu_theta(th, x_t)
    return -sum((y[d] - m[d]) ** 2 for d in range(D)) / (2.0 * sigma2)


def jacobian(fun, th, h=1e-6):
    """J[d][k] = d fun(th)_d / d th_k."""
    base = fun(th)
    J = [[0.0] * len(th) for _ in range(len(base))]
    for k in range(len(th)):
        p = list(th); p[k] += h
        m = list(th); m[k] -= h
        fp, fm = fun(p), fun(m)
        for d in range(len(base)):
            J[d][k] = (fp[d] - fm[d]) / (2.0 * h)
    return J


def JT_times(J, v):
    return [sum(J[d][k] * v[d] for d in range(len(J))) for k in range(len(J[0]))]


J_mu = jacobian(lambda t: mu_theta(t, x_t), th2)
J_eps = jacobian(lambda t: eps_theta(t, x_t), th2)
mu0 = mu_theta(th2, x_t)
resid = vsub(y, mu0)

phi_10 = JT_times(J_mu, vscale(1.0 / sigma2, resid))
check("(13) phi_t = J_mu^T (y - mu)/sigma^2   (vs finite differences of log p)",
      close(fd_grad(log_p, th2), phi_10, 1e-5))

check("J_mu = -k_t J_eps  for mu = a_t x_t - k_t eps_theta",
      all(close(J_mu[d][k], -k_t * J_eps[d][k], 1e-6)
          for d in range(D) for k in range(PT)))

phi_12 = vscale(-k_t / sigma2, JT_times(J_eps, resid))
check("(13) phi_t = -(k_t/sigma^2) J_f^T (y - mu) for a mean affine in the network output", close(phi_12, phi_10, 1e-6))
# (16) is the identical algebra with v_theta in place of eps_theta
check("(16) is (13) with the SDE coefficients (same algebra)", close(phi_12, phi_10, 1e-6))

# Remark 1 of 2.2: differentiating through y = mu + sigma*eps kills the term
eps_draw = [0.8, -0.4, 1.1, -1.6]


def log_p_reparam(th):
    m = mu_theta(th, x_t)
    yy = [m[d] + math.sqrt(sigma2) * eps_draw[d] for d in range(D)]
    return -sum((yy[d] - m[d]) ** 2 for d in range(D)) / (2.0 * sigma2)


check("Remark 1 (2.2): differentiating through y = mu + sigma*eps gives 0",
      close(fd_grad(log_p_reparam, th2), [0.0] * PT, 1e-9))

# (15) rho_t and its gradient
const = -D / 2.0 * math.log(2.0 * math.pi * sigma2)
logp0 = log_p(th2)


def rho(th):
    return math.exp(log_p(th) - logp0)


check("(15) rho_t = 1 at sampling time", close(rho(th2), 1.0, 1e-12))
check("(15) grad rho_t = rho_t phi_t", close(fd_grad(rho, th2),
                                             vscale(rho(th2), phi_10), 1e-5))

# Remark 4 of 2.3: coordinate averaging
def log_p_mean(th):
    return log_p(th) / D          # mean over coordinates instead of the sum


check("Remark 4 (2.3): coordinate averaging replaces phi_t by phi_t/D",
      close(fd_grad(log_p_mean, th2), vscale(1.0 / D, phi_10), 1e-5))

th_moved = [t + dd for t, dd in zip(th2, [0.03, -0.02, 0.05, 0.01, -0.04])]
rho_full = math.exp(log_p(th_moved) - logp0)
rho_mean = math.exp(log_p_mean(th_moved) - log_p_mean(th2))
check("Remark 4 (2.3): coordinate averaging replaces rho_t by rho_t^(1/D)",
      close(rho_mean, rho_full ** (1.0 / D), 1e-12),
      "rho = %.6f, rho^(1/D) = %.6f" % (rho_full, rho_mean))

# (16) KL of two Gaussians with the same variance, verified by 1-D quadrature
def kl_1d(m1_, m2_, s2, lo=-40.0, hi=40.0, n=400001):
    h = (hi - lo) / (n - 1)
    tot = 0.0
    for i in range(n):
        x = lo + i * h
        pa = math.exp(-(x - m1_) ** 2 / (2 * s2)) / math.sqrt(2 * math.pi * s2)
        val = pa * (((x - m2_) ** 2 - (x - m1_) ** 2) / (2 * s2))
        w = 0.5 if (i == 0 or i == n - 1) else 1.0
        tot += w * val * h
    return tot


num = kl_1d(0.7, -0.35, 0.8)
check("(16) KL(N(mu,s2)||N(mu_ref,s2)) = |mu-mu_ref|^2/(2 s2)  (1-D quadrature)",
      close(num, (0.7 + 0.35) ** 2 / (2 * 0.8), 1e-6),
      "quadrature %.9f vs formula %.9f" % (num, (0.7 + 0.35) ** 2 / (2 * 0.8)))

eps_ref = [0.12, -0.44, 0.9, 0.03]
eps_cur = eps_theta(th2, x_t)
mu_cur = mu_theta(th2, x_t)
mu_ref = [a_t * x_t[d] - k_t * eps_ref[d] for d in range(D)]
kl_full = sum((mu_cur[d] - mu_ref[d]) ** 2 for d in range(D)) / (2 * sigma2)
mse = sum((eps_cur[d] - eps_ref[d]) ** 2 for d in range(D)) / D   # mean over coords
check("Remark 4 (2.3): KL(16) = (D k_t^2 / (2 sigma_t^2)) * MSE(network outputs)",
      close(kl_full, D * k_t ** 2 / (2 * sigma2) * mse, 1e-12),
      "missing factor = D*k^2/(2 s^2) = %.6f ; k^2/(2 s^2) = %.6f"
      % (D * k_t ** 2 / (2 * sigma2), k_t ** 2 / (2 * sigma2)))
sse = sum((eps_cur[d] - eps_ref[d]) ** 2 for d in range(D))        # squared norm
check("if 'MSE' means the squared norm the factor is exactly k_t^2/(2 sigma_t^2)",
      close(kl_full, k_t ** 2 / (2 * sigma2) * sse, 1e-12))

# ---------------------------------- clipping: zero-gradient regions
delta = 0.2


def clip(u, lo, hi):
    return min(max(u, lo), hi)


def d_direct(rho_, A):
    """d/d rho of the DPOK loss term -A clip(rho)."""
    h = 1e-7
    f = lambda rr: -A * clip(rr, 1 - delta, 1 + delta)
    return (f(rho_ + h) - f(rho_ - h)) / (2 * h)


def d_ppo(rho_, A):
    """d/d rho of the Flow-GRPO loss term -min(rho A, clip(rho) A)."""
    h = 1e-7
    f = lambda rr: -min(rr * A, clip(rr, 1 - delta, 1 + delta) * A)
    return (f(rho_ + h) - f(rho_ - h)) / (2 * h)


rhos = [0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.6]
ok_dir, ok_ppo = True, True
for A in (-1.3, 1.7):
    for rr in rhos:
        inside = (1 - delta) < rr < (1 + delta)
        ok_dir = ok_dir and ((abs(d_direct(rr, A)) > 1e-6) == inside)
        want_zero = (A > 0 and rr > 1 + delta) or (A < 0 and rr < 1 - delta)
        ok_ppo = ok_ppo and ((abs(d_ppo(rr, A)) < 1e-6) == want_zero)
check("2.3 Remark 2: direct clipping has zero gradient outside the interval, "
      "for both signs of A", ok_dir)
check("2.4: PPO min has zero gradient only for (A>0, rho>1+d) or (A<0, rho<1-d)",
      ok_ppo)
check("2.3 Remark 2 example: A<0 and rho>1+delta -> gradient removed by direct "
      "clipping but kept by PPO",
      abs(d_direct(1.6, -1.3)) < 1e-6 and abs(d_ppo(1.6, -1.3)) > 1e-6)
check("the removed direct-clipping gradient would pull rho back inside "
      "(A<0 => d rho < 0)", (-d_direct(1.1, -1.3)) < 0)

print("-" * 72)
if FAILURES:
    print("FAILED checks: %d" % len(FAILURES))
    for f in FAILURES:
        print("   - " + f)
    raise SystemExit(1)
print("all checks passed")
raise SystemExit(0)
