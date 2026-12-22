"""Numerical audit of REINFORCE, trajectory scores, clipping, and LOO."""

from fractions import Fraction as F
from itertools import product
from math import exp, isclose, log, pi, sqrt


failures = []


def check(name, passed, detail=""):
    print(f"{'PASS' if passed else 'FAIL'} {name}" + (f": {detail}" if detail else ""))
    if not passed:
        failures.append(name)


def derivative(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)


def near(x, y, tol=2e-8):
    return isclose(x, y, rel_tol=tol, abs_tol=tol)


def gaussian_logp(x, mean, var):
    return -0.5 * (log(2 * pi * var) + (x - mean) ** 2 / var)


def simpson(f, lo, hi, n=1000):
    h = (hi - lo) / n
    return h / 3 * (
        f(lo) + f(hi) + sum((4 if i % 2 else 2) * f(lo + h * i) for i in range(1, n))
    )


def check_reinforce():
    p = lambda th: 1 / (1 + exp(-th))
    th = 0.4
    weights = (1 - p(th), p(th))
    scores = tuple(derivative(lambda t: log((1 - p(t), p(t))[i]), th) for i in range(2))
    rewards = (-2, 1.5)
    target = derivative(lambda t: -2 + 3.5 * p(t), th)
    eg = lambda b, s: sum(w * (r - b) * v / s for w, r, v in zip(weights, rewards, scores))
    zero = sum(w * v for w, v in zip(weights, scores))
    check("Eq 1-4: score, zero mean, offset, fixed or independent scale",
          near(zero, 0) and near(eg(0, 1), target) and near(eg(7, 3), target / 3)
          and near((eg(4, 2) + eg(-7, 3)) / 2, F(5, 12) * target))

    radius = 2.0
    score_estimate = simpson(lambda x: x * (-1 / radius) / radius, 0, radius)
    moving_derivative = derivative(lambda t: t / 2, radius)
    check("Eq 1-2 counterexample: Uniform(0, theta) has a boundary derivative",
          near(score_estimate, -0.5) and near(moving_derivative, 0.5),
          f"score expression={score_estimate:.3g}, true={moving_derivative:.3g}")

    def bern_variance(b):
        a = tuple((F(x) - b) * (F(x) - F(1, 2)) for x in (0, 1))
        mean = sum(a) / 2
        return sum((v - mean) ** 2 for v in a) / 2

    weighted_best = sum(F(x) * F(1, 4) for x in (0, 1)) / F(1, 2)
    check("Constant baseline can increase variance",
          weighted_best == F(1, 2)
          and (bern_variance(0), bern_variance(2), bern_variance(weighted_best))
          == (F(1, 16), F(9, 16), 0),
          "Var(b=0)=1/16, Var(b=2)=9/16, Var(b*=1/2)=0")

    points = (-1, 0, 1)
    baseline_score = sum(F(x**3, 3) for x in points)
    with_baseline = sum(F((2 * x - x**2) * x, 3) for x in points)
    without_baseline = sum(F(2 * x * x, 3) for x in points)
    check("Eq 3 counterexample to necessity of independence",
          baseline_score == 0 and with_baseline == without_baseline == F(4, 3),
          "b(x)=x^2, score=x at theta=0 in a symmetric exponential family")

    def sample_loss(t):
        return -(log(p(t)) + 3 * log(1 - p(t))) / 2

    batch = (1 * 0.5 + 3 * -0.5) / 2
    own = derivative(lambda eta: log(p(0.5 * eta)), 0)
    joint = derivative(lambda eta: log(p(batch * eta)), 0)
    check("Eq 5-6: stopped loss is negative ascent, batch can reverse own term",
          near(-derivative(sample_loss, 0), batch) and near(own, 0.25)
          and near(joint, -0.25))


def check_paths():
    # x2~N(0,1), x1=d*x2+a*theta+s1*z1, x0=c*x1+b*theta+s0*z0.
    d, a, c, b, s1, s0, th = 0.4, 1.3, -0.6, 0.9, 0.7, 1.1, 0.25
    v1 = d * d + s1 * s1
    v0 = c * c * v1 + s0 * s0
    mean_jac = c * a + b
    mean0 = mean_jac * th
    reward = lambda x: x * x + 0.5 * x
    exact_r = lambda t: (mean_jac * t) ** 2 + v0 + 0.5 * mean_jac * t
    exact_grad = derivative(exact_r, th)

    # Normal quadrature exact through degree seven in each noise coordinate.
    q = sqrt(6)
    noise = [(-sqrt(3 + q), (3 - q) / 12), (sqrt(3 + q), (3 - q) / 12),
             (-sqrt(3 - q), (3 + q) / 12), (sqrt(3 - q), (3 + q) / 12)]
    raw = adjusted = endpoint = path_second = endpoint_second = 0.0
    for (x2, w2), (z1, w1), (z0, w0) in product(noise, repeat=3):
        w = w2 * w1 * w0
        x1 = d * x2 + a * th + s1 * z1
        x0 = c * x1 + b * th + s0 * z0
        r = reward(x0)
        p1, p0 = a * z1 / s1, b * z0 / s0
        phi_end = mean_jac * (x0 - mean0) / v0
        raw += w * r * (p1 + p0)
        adjusted += w * ((r - (1 + x2**2)) * p1 + (r - x1) * p0)
        endpoint += w * r * phi_end
        path_second += w * (r * (p1 + p0)) ** 2
        endpoint_second += w * (r * phi_end) ** 2

    check("Eq 7-11: endpoint, path, and state-baseline gradients",
          all(near(v, exact_grad) for v in (raw, adjusted, endpoint))
          and path_second - raw**2 > endpoint_second - endpoint**2,
          f"true={exact_grad:.6f}, path={raw:.6f}, state baseline={adjusted:.6f}")

    def joint_x1_x0(x1, x0):
        return exp(gaussian_logp(x1, a * th, v1)
                   + gaussian_logp(x0, c * x1 + b * th, s0**2))

    def mean_path_score_at(x0):
        lo, hi = a * th - 11 * sqrt(v1), a * th + 11 * sqrt(v1)

        def weighted_score(x1):
            ex2 = d * (x1 - a * th) / v1
            score = a * (x1 - d * ex2 - a * th) / s1**2 + b * (x0 - c * x1 - b * th) / s0**2
            return score * joint_x1_x0(x1, x0)

        marginal = simpson(lambda x1: joint_x1_x0(x1, x0), lo, hi)
        return marginal, simpson(weighted_score, lo, hi) / marginal

    matches = []
    for x0 in (-2.0, 0.3, 2.4):
        marginal, conditional_score = mean_path_score_at(x0)
        numerical_endpoint = derivative(lambda t: gaussian_logp(x0, mean_jac * t, v0), th)
        matches.append(near(marginal, exp(gaussian_logp(x0, mean0, v0)))
                       and near(conditional_score, numerical_endpoint))
    check("Eq 8-9: Gaussian marginal and E[path score | endpoint] via quadrature", all(matches))

    x2, y = 0.3, 0.8
    mean = lambda t: d * x2 + a * t
    fixed_score = derivative(lambda t: gaussian_logp(y, mean(t), s1**2), th)
    through_sample = derivative(lambda t: gaussian_logp(mean(t) + s1 * 0.2, mean(t), s1**2), th)
    check("Eq 10: fixed action score vs derivative through the sampled action",
          near(fixed_score, a * (y - mean(th)) / s1**2) and near(through_sample, 0))


def check_policy_surrogates():
    mu, ref, var, y = 0.4, -0.3, 0.75, 1.1
    ratio = lambda m: exp(gaussian_logp(y, m, var) - gaussian_logp(y, mu, var))
    ratio_d = derivative(ratio, mu + 0.2)
    check("Eq 13: positive ratio and frozen denominator derivative",
          ratio(mu) == 1 and near(ratio_d, ratio(mu + 0.2) * (y - (mu + 0.2)) / var))

    delta = 0.2
    lo, hi = 1 - delta, 1 + delta
    clamp = lambda q: min(max(q, lo), hi)
    correct = []
    for a, rho in product((-2, 0, 2), (0.6, 1, 1.4)):
        dr = -derivative(lambda th: -a * clamp(rho * exp(th)), 0)
        pr = -derivative(lambda th: -min(a * rho * exp(th), a * clamp(rho * exp(th))), 0)
        correct.append(near(dr, a * rho * (lo < rho < hi))
                       and near(pr, a * rho * ((a > 0 and rho < hi) or (a < 0 and rho > lo))))
    check("DPOK vs PPO clipping: both signs and zero advantage, away from kinks", all(correct))

    d = 8
    joint_interval = (lo**d, hi**d)
    check("Coordinate averaging: 1/D on score and power on ratio",
          near(log(ratio(mu + 0.2) ** (1 / d)), log(ratio(mu + 0.2)) / d)
          and near(derivative(lambda m: ratio(m) ** (1 / d), mu), (y - mu) / (var * d)),
          f"D=8, joint interval=[{joint_interval[0]:.5f},{joint_interval[1]:.5f}]")

    sd = sqrt(var)
    kl_num = simpson(lambda x: exp(gaussian_logp(x, mu, var))
                    * (gaussian_logp(x, mu, var) - gaussian_logp(x, ref, var)),
                    mu - 11 * sd, mu + 11 * sd)
    k, noise_diffs = 1.7, (0.3, -0.7, 0.9)
    mse = sum(e**2 for e in noise_diffs) / len(noise_diffs)
    kl_main = sum((k * e)**2 for e in noise_diffs) / (2 * var)
    check("Eq 14: Gaussian KL and mean-vs-sum noise MSE factor",
          near(kl_num, (mu - ref) ** 2 / (2 * var))
          and near(kl_main, len(noise_diffs) * k**2 / (2 * var) * mse))


def check_ddim_and_flow():
    a, ap, eta, xt, y, th = 0.24, 0.65, 1.0, 0.7, -0.2, 0.3
    sigma2 = lambda u, v: eta**2 * (1 - v) / (1 - u) * (1 - u / v)
    var = sigma2(a, ap)
    e_theta = lambda t: 0.4 + 0.8 * t
    clean = lambda t: (xt - sqrt(1 - a) * e_theta(t)) / sqrt(a)
    mu_original = lambda t: sqrt(ap) * clean(t) + sqrt(1 - ap - var) * e_theta(t)
    k = sqrt(ap * (1 - a) / a) - sqrt(1 - ap - var)
    mu = sqrt(ap / a) * xt - k * e_theta(th)
    k_ddpm = (1 - a / ap) / sqrt((a / ap) * (1 - a))
    score = derivative(lambda p: gaussian_logp(y, mu_original(p), var), th)
    check("Eq 12 / App A: DDIM score, posterior variance DDPM, final zero variance",
          k > 0 and near(mu_original(th), mu) and near(k, k_ddpm)
          and near(score, -0.8 * k * (y - mu) / var) and sigma2(a, 1) == 0)

    t, dt, eta_flow = 0.65, 0.1, 0.8
    zeta2 = eta_flow**2 * t / (1 - t)
    v = lambda th_: -0.31 + 1.4 * th_
    spatial = lambda th_: -(xt + (1 - t) * v(th_)) / t
    em_mean = lambda th_: xt - dt * (v(th_) - zeta2 / 2 * spatial(th_))
    a_t = 1 - zeta2 * dt / (2 * t)
    k_t = dt * (1 + zeta2 * (1 - t) / (2 * t))
    var_t = zeta2 * dt
    em_score = derivative(lambda p: gaussian_logp(y, em_mean(p), var_t), th)
    check("Eq 16 / App B: reverse EM coefficients and velocity score",
          near(em_mean(th), a_t * xt - k_t * v(th))
          and near(em_score, -1.4 * k_t * (y - em_mean(th)) / var_t))

    v_data = 2.0
    pvar = lambda t_: (1 - t_) ** 2 * v_data + t_**2
    vf_coeff = (t - (1 - t) * v_data) / pvar(t)
    cov_eps = t
    check("App B: probability-flow spatial score",
          near(-cov_eps / (t * pvar(t)), -(1 + (1 - t) * vf_coeff) / t))

    def fp_extra(density_var):
        q0 = exp(gaussian_logp(0, 0, density_var))
        return zeta2 / 2 * q0 * (1 / pvar(t) - 1 / density_var)

    em_var = (a_t - k_t * vf_coeff) ** 2 * pvar(t) + var_t
    check("App B counterexamples: same marginals do not imply same PDE or exact EM",
          near(fp_extra(pvar(t)), 0) and not near(fp_extra(2 * pvar(t)), 0)
          and not near(em_var, pvar(t - dt)),
          f"EM variance={em_var:.6f}, exact variance={pvar(t - dt):.6f}")


def check_group_advantages():
    rewards = (0, 1, 3)
    scores = [tuple(F(int(i == k)) - F(1, 3) for k in range(3)) for i in range(3)]
    true = tuple(sum(F(r, 3) * s[k] for r, s in zip(rewards, scores)) for k in range(3))

    def avg(K, mode, eps=F(1, 10)):
        totals = [F(0)] * 3
        for outcomes in product(range(3), repeat=K):
            r = tuple(rewards[j] for j in outcomes)
            for i, ri in enumerate(r):
                others = r[:i] + r[i + 1:]
                if mode == "center":
                    A = ri - F(sum(r), K)
                elif mode == "rank":
                    diff = ri - F(sum(others), K - 1)
                    A = (diff > 0) - (diff < 0)
                else:
                    A = ri - F(sum(others), K - 1)
                    if mode == "scaled_loo":
                        A /= eps if K == 2 else F(abs(others[0] - others[1]), 2) + eps
                for k, s in enumerate(scores[outcomes[i]]):
                    totals[k] += F(A) * s / (K * 3**K)
        return tuple(totals)

    group = avg(2, "center")
    rank = avg(2, "rank")
    check("Eq 15,17: exhaustive softmax example with nine ordered pairs",
          true == (F(-4, 9), F(-1, 9), F(5, 9))
          and group == tuple(x / 2 for x in true) and rank == (F(-2, 9), 0, F(2, 9))
          and true[0] * rank[1] != true[1] * rank[0],
          f"true={tuple(map(str, true))}, standardized limit={tuple(map(str, rank))}")

    eps = F(1, 10)
    e_inv_scale = sum(1 / (F(abs(r - s), 2) + eps) / 9 for r, s in product(rewards, repeat=2))
    check("LOO expectations: K=2 and K=3 with positive stabilizer",
          avg(2, "loo") == avg(3, "loo") == true
          and avg(2, "scaled_loo") == tuple(x / eps for x in true)
          and avg(3, "scaled_loo") == tuple(e_inv_scale * x for x in true),
          f"E[1/S_-i] for K=3 is {e_inv_scale}")

    def expected_inv_scale(p, hi):
        return (p * p + (1 - p)**2) / F(1, 100) + 2 * p * (1 - p) / (F(hi, 2) + F(1, 100))

    p_hi, p_lo = F(1, 100), F(1, 2)
    w_hi, w_lo = expected_inv_scale(p_hi, 100), expected_inv_scale(p_lo, 1)
    check("LOO prompt reweighting need not rank by population reward variance",
          p_hi * (1 - p_hi) * 100**2 > p_lo * (1 - p_lo) and w_hi > w_lo,
          f"weight at variance 99={float(w_hi):.5f}, at variance 1/4={float(w_lo):.5f}")


if __name__ == "__main__":
    check_reinforce()
    check_paths()
    check_policy_surrogates()
    check_ddim_and_flow()
    check_group_advantages()
    raise SystemExit(bool(failures))
