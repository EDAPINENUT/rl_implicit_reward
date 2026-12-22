"""Numerical verification of Section 2.3 (Reusing samples, Eq. 14 and product-rule box)
and Section 4.1 (simplified Step 1 chain-rule identity and Step 2 zero-sum advantages).
"""

import math
from itertools import product

failures = []


def check(name, passed, detail=""):
    print(f"{'PASS' if passed else 'FAIL'} {name}" + (f": {detail}" if detail else ""))
    if not passed:
        failures.append(name)


def softmax(logits):
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    s = sum(exps)
    return [e / s for e in exps]


def grad_fd(fn, theta, eps=1e-6):
    g = []
    for idx in range(len(theta)):
        tp = list(theta); tp[idx] += eps
        tm = list(theta); tm[idx] -= eps
        g.append((fn(tp) - fn(tm)) / (2 * eps))
    return g


def max_abs_diff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


# ---------------------------------------------------------------------------
# 1. Exact discrete 3-step Markov trajectory (T = 3, states in {0, 1, 2})
#    Trajectory order: x_{t_3} -> x_{t_2} -> x_{t_1} -> x_{t_0}
#    Step k goes from x_{t_k} to x_{t_{k-1}} for k = 3, 2, 1.
# ---------------------------------------------------------------------------
STATES = (0, 1, 2)
P_INIT = (0.25, 0.45, 0.30)  # p(x_{t_3}), independent of theta
REWARD = (0.4, -1.2, 2.3)    # r(x_0)
# Arbitrary state- and time-dependent baselines b_k(x_{t_k})
BASE = {
    1: (0.7, -0.3, 1.1),
    2: (-0.5, 0.9, 0.2),
    3: (0.4, 0.4, -0.8),
}


def trans_prob(theta, k, x_cur, x_next):
    # Parameterize step k transition p_theta(x_{t_{k-1}} | x_{t_k}) using theta (len 6)
    a, b, c, d, e, f = theta
    logits = [
        (a * k + b * (x_cur + 1)) * (s - 1)
        + (c * (x_cur - 1) + d * k) * (s == 2)
        + (e * (x_cur == 1) + f * (k == 2)) * (s == 0)
        for s in STATES
    ]
    return softmax(logits)[x_next]


def traj_prob(theta, traj):
    # traj = (x3, x2, x1, x0)
    x3, x2, x1, x0 = traj
    return (
        P_INIT[x3]
        * trans_prob(theta, 3, x3, x2)
        * trans_prob(theta, 2, x2, x1)
        * trans_prob(theta, 1, x1, x0)
    )


ALL_TRAJS = list(product(STATES, repeat=4))
THETA_OLD = [0.2, -0.15, 0.35, -0.1, 0.25, -0.3]
THETA_NEW = [0.55, 0.1, -0.05, 0.25, -0.1, 0.15]


def expected_reward(theta):
    return sum(traj_prob(theta, tr) * REWARD[tr[3]] for tr in ALL_TRAJS)


# (a) Exact trajectory ratio equals product of per-step ratios
max_ratio_err = 0.0
for tr in ALL_TRAJS:
    x3, x2, x1, x0 = tr
    exact_ratio = traj_prob(THETA_NEW, tr) / traj_prob(THETA_OLD, tr)
    prod_ratio = (
        (trans_prob(THETA_NEW, 3, x3, x2) / trans_prob(THETA_OLD, 3, x3, x2))
        * (trans_prob(THETA_NEW, 2, x2, x1) / trans_prob(THETA_OLD, 2, x2, x1))
        * (trans_prob(THETA_NEW, 1, x1, x0) / trans_prob(THETA_OLD, 1, x1, x0))
    )
    max_ratio_err = max(max_ratio_err, abs(exact_ratio - prod_ratio))
check("Trajectory factorization (3): P_theta/P_old == prod_{k=1}^T rho_{t_k}",
      max_ratio_err < 1e-13, f"max_err={max_ratio_err:.2e}")


def step_rho(theta, theta_old, k, tr):
    # tr = (x3, x2, x1, x0); step k goes from x_{t_k} = tr[3-k] to x_{t_{k-1}} = tr[4-k]
    x_cur, x_next = tr[3 - k], tr[4 - k]
    return trans_prob(theta, k, x_cur, x_next) / trans_prob(theta_old, k, x_cur, x_next)


def step_adv(k, tr, use_baseline=True):
    x_cur = tr[3 - k]
    b = BASE[k][x_cur] if use_baseline else 0.0
    return REWARD[tr[3]] - b


def eq14_rhs(theta, theta_old, use_baseline=True):
    total = 0.0
    for tr in ALL_TRAJS:
        p_old = traj_prob(theta_old, tr)
        s = sum(step_adv(k, tr, use_baseline) * step_rho(theta, theta_old, k, tr) for k in (1, 2, 3))
        total += p_old * s
    return total


def eq14_lhs_nested(theta, theta_old, use_baseline=True):
    # Explicitly compute LHS of (16):
    # sum_{k=1}^T E_{x_k ~ p_old}[ E_{x_{k-1} ~ p_old(.|x_k)}[ rho_{t_k} E_{P_old}[A_{t_k} | x_k, x_{k-1}] ] ]
    total = 0.0
    for k in (1, 2, 3):
        # Marginal p_old(x_k) and conditional E_{P_old}[A_{t_k} | x_k, x_{k-1}]
        for x_cur in STATES:
            p_xcur = sum(traj_prob(theta_old, tr) for tr in ALL_TRAJS if tr[3 - k] == x_cur)
            inner = 0.0
            for x_next in STATES:
                p_pair = sum(
                    traj_prob(theta_old, tr)
                    for tr in ALL_TRAJS
                    if tr[3 - k] == x_cur and tr[4 - k] == x_next
                )
                cond_adv = sum(
                    traj_prob(theta_old, tr) * step_adv(k, tr, use_baseline)
                    for tr in ALL_TRAJS
                    if tr[3 - k] == x_cur and tr[4 - k] == x_next
                ) / p_pair
                rho = trans_prob(theta, k, x_cur, x_next) / trans_prob(theta_old, k, x_cur, x_next)
                inner += trans_prob(theta_old, k, x_cur, x_next) * rho * cond_adv
            total += p_xcur * inner
    return total


# (b) LHS == RHS of Eq. (16) both on-policy and off-policy
err_14_on = abs(eq14_lhs_nested(THETA_OLD, THETA_OLD) - eq14_rhs(THETA_OLD, THETA_OLD))
err_14_off = abs(eq14_lhs_nested(THETA_NEW, THETA_OLD) - eq14_rhs(THETA_NEW, THETA_OLD))
check("Eq. (16) tower identity LHS == RHS at sampling time", err_14_on < 1e-13, f"err={err_14_on:.2e}")
check("Eq. (16) tower identity LHS == RHS off-policy", err_14_off < 1e-13, f"err={err_14_off:.2e}")

# (c) Gradient of Eq. (16) at sampling time == exact grad R(theta_old)
g_exact_old = grad_fd(expected_reward, THETA_OLD)
g_14_old = grad_fd(lambda th: eq14_rhs(th, THETA_OLD, True), THETA_OLD)
check("Eq. (16) gradient at sampling time equals exact grad R(theta)",
      max_abs_diff(g_exact_old, g_14_old) < 1e-8,
      f"max_diff={max_abs_diff(g_exact_old, g_14_old):.2e}")

# (d) Off-policy baseline invariance: grad_theta E_{P_old}[sum_k b(x_{t_k}) rho_{t_k}] == 0 for theta != theta_old
def baseline_only_obj(theta):
    total = 0.0
    for tr in ALL_TRAJS:
        p_old = traj_prob(THETA_OLD, tr)
        total += p_old * sum(BASE[k][tr[3 - k]] * step_rho(theta, THETA_OLD, k, tr) for k in (1, 2, 3))
    return total


g_base_off = grad_fd(baseline_only_obj, THETA_NEW)
check("Eq. (16) step-dependent baseline contributes zero gradient even off-policy (before clipping)",
      max(abs(v) for v in g_base_off) < 1e-8, f"max_grad={max(abs(v) for v in g_base_off):.2e}")

# (e) Exact product-rule check in Section 2.3 <details> box at theta = THETA_NEW != THETA_OLD
b_const = 0.65
g_exact_new = grad_fd(expected_reward, THETA_NEW)
g_prod_rule = [0.0] * len(THETA_NEW)
for tr in ALL_TRAJS:
    p_old = traj_prob(THETA_OLD, tr)
    rhos = {k: step_rho(THETA_NEW, THETA_OLD, k, tr) for k in (1, 2, 3)}
    for k in (1, 2, 3):
        visited_ratio = 1.0
        for m in range(k + 1, 4):
            visited_ratio *= rhos[m]
        future_ratio = 1.0
        for m in range(1, k):
            future_ratio *= rhos[m]
        g_rho_k = grad_fd(lambda th, kk=k, ttr=tr: step_rho(th, THETA_OLD, kk, ttr), THETA_NEW)
        w = p_old * visited_ratio * future_ratio * (REWARD[tr[3]] - b_const)
        for idx in range(len(THETA_NEW)):
            g_prod_rule[idx] += w * g_rho_k[idx]

check("Section 2.3 <details> exact product-rule gradient equals grad R(theta) off-policy",
      max_abs_diff(g_exact_new, g_prod_rule) < 1e-8,
      f"max_diff={max_abs_diff(g_exact_new, g_prod_rule):.2e}")

g_14_new = grad_fd(lambda th: eq14_rhs(th, THETA_OLD, True), THETA_NEW)
check("Off-policy: Eq. (16) differs from exact grad R(theta) due to dropped cross-step ratios",
      max_abs_diff(g_exact_new, g_14_new) > 1e-3,
      f"max_diff={max_abs_diff(g_exact_new, g_14_new):.4f}")


# ---------------------------------------------------------------------------
# 2. Section 4.1 Step 1: simplified chain-rule linearization identity
#    grad_theta (1/2 ||X - Y_theta||^2) == grad_theta (-<Y_theta, sg(X - Y_theta)>) at sampling time
# ---------------------------------------------------------------------------
X_FIXED = [1.3, -0.7, 0.5, 2.1]


def y_model(theta):
    t0, t1, t2 = theta
    return [
        math.tanh(1.2 * t0 - 0.5 * t1 + 0.3),
        math.sin(t1 + 0.8 * t2) + 0.4 * t0,
        t0 * t2 - 0.7 * t1 ** 2,
        math.cos(0.6 * t0 - t2) + 0.2 * t1,
    ]


TH0 = [0.4, -0.3, 0.7]
TH1 = [0.7, -0.1, 0.5]
Y_OLD = y_model(TH0)
SG_DIFF = [x - y for x, y in zip(X_FIXED, Y_OLD)]

g_sq_at_old = grad_fd(lambda th: 0.5 * sum((x - y) ** 2 for x, y in zip(X_FIXED, y_model(th))), TH0)
g_lin_at_old = grad_fd(lambda th: -sum(y * d for y, d in zip(y_model(th), SG_DIFF)), TH0)
check("Section 4.1 Step 1: grad(1/2 ||X - Y_theta||^2) == grad(-<Y_theta, sg(X - Y_theta)>) at sampling time",
      max_abs_diff(g_sq_at_old, g_lin_at_old) < 1e-8,
      f"max_diff={max_abs_diff(g_sq_at_old, g_lin_at_old):.2e}")

g_sq_at_new = grad_fd(lambda th: 0.5 * sum((x - y) ** 2 for x, y in zip(X_FIXED, y_model(th))), TH1)
g_lin_at_new = grad_fd(lambda th: -sum(y * d for y, d in zip(y_model(th), SG_DIFF)), TH1)
check("Section 4.1 Step 1: gradients diverge away from sampling time (confirming sampling-time qualifier)",
      max_abs_diff(g_sq_at_new, g_lin_at_new) > 1e-2,
      f"max_diff={max_abs_diff(g_sq_at_new, g_lin_at_new):.4f}")


# ---------------------------------------------------------------------------
# 3. Section 4.1 Step 2: zero-sum advantage A^(j) = r^(j) - r_bar for FDFO (K=2) & ART
# ---------------------------------------------------------------------------
x_plus, x_minus = [1.5, -0.4, 0.8], [-0.3, 1.1, 0.2]
r_plus, r_minus = 2.4, 0.6
dx = [a - b for a, b in zip(x_plus, x_minus)]
dr = r_plus - r_minus
D = len(dx)
Z = sum(v * v for v in dx) / D + 4e-6
H_direct = [dr * v / Z for v in dx]

xs = [x_plus, x_minus]
rs = [r_plus, r_minus]
r_bar = sum(rs) / 2
x_bar = [sum(xs[j][c] for j in range(2)) / 2 for c in range(D)]
A_fdfo = [r - r_bar for r in rs]
H_from_A = [(4.0 / Z) * 0.5 * sum(A_fdfo[j] * (xs[j][c] - x_bar[c]) for j in range(2)) for c in range(D)]
check("Section 4.1 Step 2: FDFO H == (4/Z) * (1/2) sum_j A^(j) (x^(j) - x_bar) with A^(1,2) = +-dr/2",
      max_abs_diff(H_direct, H_from_A) < 1e-13 and abs(sum(A_fdfo)) < 1e-15,
      f"max_diff={max_abs_diff(H_direct, H_from_A):.2e}")

ref_vec = [9.1, -4.7, 3.3]
H_from_ref = [(4.0 / Z) * 0.5 * sum(A_fdfo[j] * (xs[j][c] - ref_vec[c]) for j in range(2)) for c in range(D)]
check("Section 4.1 Step 2: reference-point replacement x_bar -> sg(xhat) leaves covariance unchanged",
      max_abs_diff(H_direct, H_from_ref) < 1e-13,
      f"max_diff={max_abs_diff(H_direct, H_from_ref):.2e}")

raise SystemExit(bool(failures))
