"""Audit Gaussian pooling, paired FDFO, and covariance/ART losses."""

from fractions import Fraction as F
from itertools import combinations, product
from math import exp, isclose, log, sqrt


failures = []


def check(name, passed, detail=""):
    print(f"{'PASS' if passed else 'FAIL'} {name}" + (f": {detail}" if detail else ""))
    if not passed:
        failures.append(name)


def add(x, y):
    return tuple(a + b for a, b in zip(x, y))


def sub(x, y):
    return tuple(a - b for a, b in zip(x, y))


def mul(s, x):
    return tuple(s * a for a in x)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def vsum(xs):
    return tuple(map(sum, zip(*xs)))


def mat_vec(matrix, x):
    return tuple(dot(row, x) for row in matrix)


def norm2(x):
    return dot(x, x)


def rms(x):
    return sqrt(norm2(x) / len(x))


def near(x, y):
    return isclose(x, y, rel_tol=3e-8, abs_tol=3e-8)


def vec_near(x, y):
    return len(x) == len(y) and all(near(a, b) for a, b in zip(x, y))


def diff(fun, th, h=1e-5):
    return (fun(th + h) - fun(th - h)) / (2 * h)


def covariance(xs, r, divisor):
    mean_x = mul(F(1, len(xs)), vsum(xs))
    mean_r = sum(r) / F(len(r))
    return mul(F(1, divisor), vsum(mul(ri - mean_r, sub(xi, mean_x)) for xi, ri in zip(xs, r)))


def check_gaussian_location():
    mu = lambda th: (F(2) * th + F(2, 5), F(3, 10) - th**2)
    mu_jac = lambda th: (2, -2 * th)
    th0 = F(3, 5)
    precision = ((1, -1), (-1, 2))  # inverse of covariance ((2, 1), (1, 1))

    def logp(x, th):
        diff_x = sub(x, mu(th))
        return -dot(diff_x, mat_vec(precision, diff_x)) / 2

    xs = ((-1, 4), (0, -3), (2, 1), (3, 5))
    rewards = (3, -1, 2, 7)
    r_bar = F(sum(rewards), len(rewards))
    r_population = lambda th: mu(th)[0] ** 2 + 2 + 2 * mu(th)[1]
    cross_cov = add(mul(2 * mu(th0)[0], (2, 1)), (2, 2))
    analytic_population = dot(mu_jac(th0), mat_vec(precision, cross_cov))
    score = dot(mu_jac(th0), mat_vec(precision, sub(xs[0], mu(th0))))
    check("Eq 19-20: location score and population covariance gradient",
          near(diff(lambda th: logp(xs[0], th), th0), score)
          and near(diff(r_population, th0), analytic_population))

    finite_groups = []
    for k in (2, 4):
        x, r = xs[:k], rewards[:k]
        a = tuple(ri - F(sum(r) - ri, k - 1) for ri in r)
        cx = covariance(x, r, k - 1)
        pair = mul(F(1, k * (k - 1)),
                   vsum(mul(r[i] - r[j], sub(x[i], x[j])) for i, j in combinations(range(k), 2)))
        sufficient = mul(F(1, k - 1),
                         sub(vsum(mul(ri, xi) for xi, ri in zip(x, r)),
                             mul(F(sum(r), k), vsum(x))))
        x_residual = mul(F(1, k), vsum(mul(ai, sub(xi, mu(th0))) for xi, ai in zip(x, a)))
        arbitrary_scores = (F(-3), F(2), F(5), F(-1))[:k]
        lhs = sum(ai * si for ai, si in zip(a, arbitrary_scores)) / k
        rhs = sum((r[i] - r[j]) * (arbitrary_scores[i] - arbitrary_scores[j])
                  for i, j in combinations(range(k), 2)) / (k * (k - 1))
        finite_groups.append(sum(a) == 0 and lhs == rhs and cx == pair == sufficient == x_residual)
    check("Eq 18,21-22: centered, pairwise, and three-sum forms for K=2 and K=4",
          all(finite_groups))

    possible_x, possible_r = ((-2, 3), (0, -1), (1, 4)), (2, -1, 7)
    expected_c = covariance(possible_x, possible_r, 3)
    realized_c = [covariance(tuple(possible_x[i] for i in order),
                             tuple(possible_r[i] for i in order), 2)
                  for order in product(range(3), repeat=3)]
    check("Eq 21: exact unbiasedness by finite enumeration",
          mul(F(1, 27), vsum(realized_c)) == expected_c)

    a = tuple(F(len(xs), len(xs) - 1) * (ri - r_bar) for ri in rewards)
    calculate_loss = lambda th: -sum(ai * logp(xi, th) for ai, xi in zip(a, xs)) / len(xs)
    direction = mat_vec(precision, covariance(xs, rewards, len(xs) - 1))
    linear = lambda th: -dot(mu(th), direction)
    h = F(3, 5)
    target = add(mu(th0), mul(h, direction))
    reg = lambda th: norm2(sub(mu(th), target)) / (2 * h)
    g = dot(mu_jac(th0), direction)
    th = F(4, 5)
    expanded_reg = lambda th_: linear(th_) + norm2(sub(mu(th_), mu(th0))) / (2 * h)
    restored_direction = sub(direction, mul(1 / h, sub(mu(th), mu(th0))))
    check("Eq 23-24: frozen linear loss, exact proximal expansion, and sampling gradient",
          calculate_loss(th) - linear(th) == calculate_loss(th0) - linear(th0)
          and reg(th) - expanded_reg(th) == reg(th0) - expanded_reg(th0)
          and near(-diff(calculate_loss, th0), g) and near(-diff(reg, th0), g)
          and near(-diff(reg, th), dot(mu_jac(th), restored_direction)))

    x0, eps, time, velocity = (0.3, -0.5), (1, 2), 0.4, (0.1, 0.8)
    xt = add(mul(1 - time, x0), mul(time, eps))
    displacement = (0.2, -0.3)
    xhat = lambda v: sub(xt, mul(time, v))
    check("Eq 25: clean endpoint and fixed-state velocity-to-clean displacement",
          vec_near(xhat(sub(eps, x0)), x0)
          and vec_near(sub(xhat(sub(velocity, mul(1 / time, displacement))), xhat(velocity)), displacement))


def check_fdfo():
    all_samples = tuple(10 * seed + 2 * shock for seed, shock in product((-1, 1), repeat=2))
    total = sum(F(x * x, 4) for x in all_samples)
    within = sum(F((2 * u - 2 * v)**2, 8) for u, v in product((-1, 1), repeat=2))
    check("FDFO raw pair direction: within-seed covariance plus missing between-seed term",
          (total, within, total - within) == (104, 4, 100),
          "total=104, within=4, between=100")

    endpoints, rewards = ((0, 0), (1, 0), (0, 2)), (0, 1, 1)
    directions = []
    for i, j in product(range(3), repeat=2):
        dx = sub(endpoints[i], endpoints[j])
        directions.append(mul((rewards[i] - rewards[j]) / (F(norm2(dx), 2) + F(4, 10**6)), dx))
    normalized_mean = mul(F(1, 9), vsum(directions))
    raw_mean = covariance(endpoints, rewards, 3)
    check("Eq 26 counterexample: distance normalization can even rotate the mean",
          raw_mean == (F(1, 9), F(2, 9))
          and normalized_mean[0] * raw_mean[1] != normalized_mean[1] * raw_mean[0],
          f"raw={tuple(map(str, raw_mean))}, normalized={tuple(round(float(v), 6) for v in normalized_mean)}")

    dx, dr, t, d = (0.001, -0.001), 0.7, 0.4, 2
    eta, penalty = 1e-6, 0.03
    jac = (0.42, -0.81)
    stable_q = norm2(dx) / d + 4 * eta
    H = mul(dr / stable_q, dx)
    expected_initial = 2 * dot(jac, H) / (d * t)

    outcomes = []
    probe_errors = []
    for q in (-1, 1):
        advantage = q * dr / 2
        half = mul(F(q, 2), dx)
        psi = mul(1 / (norm2(half) / d + eta), half)
        h = mul(t, psi)

        def velocity_log_ratio(th):
            change_v = mul(-th / t, jac)
            # Expand coordinate MSEs to avoid subtracting nearly equal large squares.
            return (-2 * dot(change_v, psi) - norm2(change_v)) / d

        def loss(th):
            ratio = exp(velocity_log_ratio(th))
            return -advantage * ratio + abs(advantage) / (2 * penalty) * (ratio - 1)**2

        probe = 0.0001
        residual = sub(h, mul(probe, jac))
        clean_log_ratio = (norm2(h) - norm2(residual)) / (d * t**2)
        rho = exp(clean_log_ratio)
        grad = 2 * rho / (d * t**2) * dot(jac, residual) * (advantage - abs(advantage) * (rho - 1) / penalty)
        initial_diff = -diff(loss, 0, 1e-8)
        probe_diff = -diff(loss, probe, 1e-8)
        probe_errors.extend((abs(initial_diff - expected_initial), abs(probe_diff - grad)))
        outcomes.append(vec_near(mul(advantage, psi), H)
                        and near(velocity_log_ratio(probe), clean_log_ratio)
                        and near(initial_diff, expected_initial) and near(probe_diff, grad))
    check("Eq 27 / App C: both signs cancel, initial and noninitial loss gradients",
          all(outcomes), f"max finite-difference error={max(probe_errors):.2e}")

    G = mul(1 / rms(dx), dx)
    actual_prop = abs(dr) * rms(dx) / stable_q
    printed_prop = abs(dr) / rms(dx)
    tilts = (0.25, 0.75)
    art_sum, fdfo_sum = (1, 1), tuple(1 / time for time in tilts)
    check("FDFO/ART pair: epsilon affects exact ratio; 1/t can rotate the trajectory update",
          vec_near(H, mul(actual_prop, G)) and not vec_near(H, mul(printed_prop, G))
          and fdfo_sum[0] * art_sum[1] != fdfo_sum[1] * art_sum[0],
          f"exact H/G scale={actual_prop:.3f}, unstabilized={printed_prop:.3f}")


def check_tilt_and_art():
    probs, rewards, xs = (0.2, 0.3, 0.5), (-1, 2, 3), ((-1, 4), (0, -3), (2, 1))

    def tilt(beta):
        unnormalized = [p * exp(beta * r) for p, r in zip(probs, rewards)]
        z = sum(unnormalized)
        return tuple(v / z for v in unnormalized)

    means = lambda beta: vsum(mul(p, x) for p, x in zip(tilt(beta), xs))
    mean_r = dot(probs, rewards)
    cov = vsum(mul(p * (r - mean_r), x) for p, r, x in zip(probs, rewards, xs))
    beta = 0.3
    qtilt = tilt(beta)
    alternative = (0.25, 0.25, 0.5)
    kl = lambda q, p: sum(qi * log(qi / pi) for qi, pi in zip(q, p))
    obj = lambda q: dot(q, rewards) - kl(q, probs) / beta
    check("Eq 28: finite tilted-mean derivative and Gibbs variational identity",
          vec_near(tuple(diff(lambda b: means(b)[k], 0) for k in range(2)), cov)
          and near(obj(qtilt) - obj(alternative), kl(alternative, qtilt) / beta))

    # X=e^n, r=n, p(n) proportional to e^-n/n^2; analytically cancel factors.
    truncated_mean = lambda N, tilt_: sum(exp(tilt_ * n) / n**2 for n in range(1, N + 1))
    reward_mgf = lambda N, tilt_: sum(exp((tilt_ - 1) * n) / n**2 for n in range(1, N + 1))
    check("Eq 28 counterexample: finite reward MGF does not control tilted X",
          reward_mgf(200, 0.1) < 1 and truncated_mean(600, 0) < 2
          and truncated_mean(600, 0.1) > 1e19)

    # Independent X1~N(theta,1), X2 equal mixture of N(-1,1) and N(1,1).
    # The second coordinate has fourth moment 10, vs 12 for N(0,2).
    mixture_log = lambda th: log(0.5 * (exp(-0.5 * (0.5 - 1)**2) + exp(-0.5 * (0.5 + 1)**2))) \
        - 0.5 * (1.3 - th)**2
    check("Covariance-to-gradient map can be exact for a non-Gaussian endpoint",
          1 + 6 + 3 != 3 * 2**2 and near(diff(mixture_log, 0.2), dot((1, 0), (1.3 - 0.2, 0.5 / 2))))

    c_k = covariance(xs, rewards, len(xs))
    c_u = covariance(xs, rewards, len(xs) - 1)
    G = mul(1 / rms(c_k), c_k)
    check("Eq 29: RMS normalization and divisor invariance on nonzero signal",
          near(rms(G), 1) and vec_near(G, mul(1 / rms(c_u), c_u)))

    d, t = len(G), 0.37
    v0, j_v = (-0.3, 0.7), (0.8, -1.7)
    j_clean = mul(-t, j_v)
    drift = lambda th: mul(th, j_clean)
    v = lambda th: add(v0, mul(th, j_v))
    losses_match = all(near(t / d * norm2(add(sub(v(th), v0), G)),
                            1 / (d * t) * norm2(sub(drift(th), mul(t, G))))
                       for th in (0, 0.2, -0.4))
    loss = lambda th: t / d * norm2(add(sub(v(th), v0), G))
    check("Eq 30: velocity/clean loss identity and detached-mask descent",
          losses_match and near(-diff(loss, 0), 2 / d * dot(j_clean, G))
          and near(-diff(loss, 0.2), 2 / d * dot(j_clean, sub(G, mul(1 / t, drift(0.2))))))

    def keep(kl_proxy, e, direction):
        return int(not (kl_proxy >= 1e-5 and dot(e, direction) > 0))

    displacement = (1.0, 0.0)
    outward, inward, tangent = (0.5, 0.0), (-0.5, 0.0), (0.0, 1.0)
    check("ART App D: threshold equality, directions, and first-order outward test",
          (keep(0, displacement, outward), keep(1e-5, displacement, outward),
           keep(2e-5, displacement, inward), keep(2e-5, displacement, tangent))
          == (1, 0, 1, 1)
          and near(diff(lambda h: norm2(add(displacement, mul(h, tangent))), 0), 0)
          and norm2(add(displacement, mul(0.1, tangent))) > norm2(displacement))


if __name__ == "__main__":
    check_gaussian_location()
    check_fdfo()
    check_tilt_and_art()
    raise SystemExit(bool(failures))
