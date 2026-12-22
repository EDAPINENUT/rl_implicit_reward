"""Second round of independent recomputation. PASS means the identity or the stated counterexample reproduces,
not that the whole text is correct."""

from fractions import Fraction as F
from itertools import product
from math import erf, exp, expm1, isclose, pi, sqrt


failed = []


def check(label, ok):
    print("PASS" if ok else "FAIL", label)
    if not ok:
        failed.append(label)


def mean(xs):
    xs = tuple(xs)
    return sum(xs, F(0)) / len(xs)


def derivative(f, h=1e-6):
    return (f(h) - f(-h)) / (2 * h)


def check_scores():
    p = F(9, 10)

    def expectation(f):
        return (1 - p) * f(0) + p * f(1)

    info = expectation(lambda x: (x - p) ** 2)
    optimal = expectation(lambda x: x * (x - p) ** 2) / info

    def variance(b):
        def estimator(x):
            return (x - b) * (x - p)

        return expectation(lambda x: estimator(x) ** 2) - expectation(estimator) ** 2

    check("Section 2.2 Bernoulli: b* = 1/10, and taking the mean 9/10 raises the variance to 64 times the baseline-free one",
          optimal == F(1, 10) and variance(optimal) == 0
          and variance(p) == 64 * variance(0) == F(576, 10000))
    # P(S = 2^-n) = 2^-n for n >= 1; every partial sum uses positive independent scales only.
    check("Section 1.2 the reciprocal moment of a positive scale can diverge: the first N terms sum to exactly N",
          all(sum(F(1, 2**n) / F(1, 2**n) for n in range(1, m + 1)) == m
              for m in (8, 32, 128)))
    # p_theta(x) is proportional to exp(theta x) on x in {-1, 0, 1}; A = 1 at x = 0.
    score = derivative(lambda h: 1 / (exp(-h) + 1 + exp(h))) / (1 / 3)
    check("Section 2.1 positive advantage with a zero score: the first-order change in log-density vanishes", score == 0)

    def ratio_loss(theta, divisor):
        # y = (1, 0), mu = (theta, 0), sigma = 1, A = 1; rho(0) = 1 lies inside the clip.
        return -exp((theta - theta * theta / 2) / divisor)

    check("One time step: the negative gradient of the joint density is 1, and of the per-coordinate mean 1/2",
          all(isclose(-derivative(lambda h: ratio_loss(h, d)), 1 / d) for d in (1, 2)))

    a, prev = F(1, 2), F(1)
    sigma2 = (1 - prev) / (1 - a) * (1 - a / prev)
    slope = derivative(lambda theta: (0.7 - sqrt(1 - a) * theta) / sqrt(a))
    check("Appendix A last step: eta = 1 with a previous retention of 1 gives zero variance, yet the endpoint still has derivative -1",
          sigma2 == 0 and isclose(slope, -1))

    # Z = |X| + N from two independent standard Gaussians; the integral is compared with the closed form.
    def convolution(z):
        h = 0.001
        return h / pi * sum(exp(-0.5 * (x*x + (z-x)**2))
                            for x in ((k + 0.5) * h for k in range(10000)))

    def density(z):
        return exp(-z*z / 4) * (1 + erf(z / 2)) / (2 * sqrt(pi))

    check("Section 2.2 a nonlinear ReLU mean can still have a closed-form density: the convolution integrated at three points",
          all(isclose(convolution(z), density(z), abs_tol=2e-8) for z in (-1, 0, 2)))

    # The Gaussian interpolation X_t has target variance b = (1-t)^2 + t^2; several common starting variances are tested.
    t = F(1, 2)
    b = (1 - t) ** 2 + t**2

    def variance_rate(initial, noise):
        drift_slope = (2 * t - 1) / b - noise**2 / (2 * b)
        return 2 * drift_slope * initial + noise**2

    check("Appendix B at t = 1/2: the correct initial value makes both variance derivatives 0, a wrong common one gives 0 and -1",
          variance_rate(b, 0) == variance_rate(b, 1) == 0
          and (variance_rate(1, 0), variance_rate(1, 1)) == (0, -1))

    rewards = (0, 1, 3)
    pairs = tuple(product(range(3), repeat=2))
    bare = [F(abs(rewards[i] - rewards[j]), 2) for i, j in pairs]
    eps = F(1, 100)
    loo = [mean(F((rewards[i] - rewards[j]) * ((i == k) - (j == k)), 2) / eps
                for i, j in pairs) for k in range(3)]
    check("Section 2.4 three of the nine pairs have zero bare standard deviation; the stabilized LOO at K = 2 still divides, by 100",
          bare.count(0) == 3 and all(s + eps > 0 for s in bare)
          and loo == [100 * F(v, 9) for v in (-4, -1, 5)])


def check_pair():
    # The stabilizer exceeds the bare mean square; a negative reward difference and both branch signs are tested.
    dx, dr = (F(1, 1000), F(-1, 1000)), F(-2, 1000)
    d, t, eps = len(dx), F(1, 2), F(1, 10**6)
    ms = mean(x*x for x in dx)
    pair = ms + 4 * eps
    h = tuple(dr * x / pair for x in dx)
    c = tuple(dr * x / 4 for x in dx)
    check("(26) and Section 4.1: L_pair = 5e-6, and the factor 8/(D t L_pair) recovers both coordinates",
          pair == F(5, 10**6) and h == (F(-2, 5), F(2, 5))
          and all(8 * u / (d*t*pair) == 2 * v / (d*t) for u, v in zip(c, h)))

    def branch(q):
        a = q * dr / 2
        psi = tuple(q * x / 2 / (ms / 4 + eps) for x in dx)

        def loss(e):
            # Only the first coordinate is perturbed, and the error difference is expanded to avoid subtracting two large numbers.
            diff = expm1((2 * t * psi[0] * e - e*e) / (d*t*t))
            return -a * (1 + diff) + abs(a) * diff**2 / 0.06

        return (tuple(a * u for u in psi) == h
                and isclose(-derivative(loss, 1e-9), 2 * h[0] / (d*t), abs_tol=1e-8))

    check("Appendix C the two-branch loss difference: the negative gradient of the first coordinate is -4/5 on both",
          all(branch(q) for q in (-1, 1)))
    rms = sqrt(mean(x*x for x in c))
    g = tuple(u / rms for u in c)
    check("Section 3.4 the pair: G = (-1, 1) and H = |dr| RMS(dx) G / L_pair",
          g == (-1, 1) and all(isclose(v, abs(dr)*sqrt(ms)*u/pair)
                               for v, u in zip(h, g)))

    def art(cov, mask):
        norm = sqrt(mean(u*u for u in cov))
        scale = 2 * mask / (d * norm) if norm else 0
        return tuple(scale * u for u in cov)

    check("Section 4.1 ART: the three branches of a nonzero direction, a zero signal, and a mask",
          art(c, 1) == g and art((0, 0), 1) == art(c, 0) == (0, 0))


def check_pooling():
    def gap(b, a, y, xi):
        own = mean(m * u * (x - z) for m, u, x, z in zip(b, a, y, xi))
        pool = mean(m * mean(u * (x - z) for u, x in zip(a, y)) for m, z in zip(b, xi))
        centered = [u * (x - mean(y)) for u, x in zip(a, y)]
        cov = mean((m - mean(b)) * (v - mean(centered)) for m, v in zip(b, centered))

        def correction(offset):
            return mean(m * (u - offset) * (mean(y) - z) for m, u, z in zip(b, a, xi))

        return own - pool, cov + correction(0), cov + correction(mean(a))

    check("Without centering: the actual difference is 0, the centered correction carried over gives -1, the general one 0",
          gap((1, 1), (1, 1), (0, 2), (0, 4)) == (0, -1, 0))
    check("(31) with the (A_i - mean) correction: 256 cases, exhaustively",
          all(actual == general for args in product(tuple(product((-1, 1), repeat=2)), repeat=4)
              for actual, _, general in (gap(*args),)))
    check("Section 4.2 even with identical B, the reference point alone can make the difference arbitrarily large",
          all(gap((1, 1), (1, -1), (0, 1), (m, -m))[0] == -m for m in (1, 1000)))
    check("With the sample mean as the common reference point, pairwise centering preserves the group for any B",
          all(gap((1, 3), (1, -1), (x, y), (F(x+y, 2),)*2)[0] == 0
              for x, y in product(range(-2, 3), repeat=2)))

    # B = (1, 3) and u = (3 + 2s, -1) give g(I) = s and dg = 2 + s; the target is 0.
    rows = []
    for s, h in product((-1, 1), repeat=2):
        u = (3 + 2*s, -1)
        own = mean((u[0], 3*u[1]))
        pooled = mean((1, 3)) * mean(u)
        rows.append((own, pooled - own, 1 + h))
    true = mean(g * delta for g, delta, e in rows)
    proxy = mean((g - e) * delta for g, delta, e in rows)
    cov = mean((e - 1) * (delta - 2) for g, delta, e in rows)
    den = mean(delta**2 for g, delta, e in rows)
    check("Section 4.3 an independent biased error: zero covariance, and the cross term turns from +1 to -1",
          (cov, true, proxy) == (0, 1, -1))
    check("Section 4.3 the wrong substitute moves the optimal gamma from 0 to 1/5, raising the true MSE from 1 to 8/5",
          den == 5 and max(0, -true/den) == 0 and -proxy/den == F(1, 5)
          and mean((g - proxy/den*delta)**2 for g, delta, e in rows) == F(8, 5))
    raw = (1, 0)  # x=((2,0),(0,0)), A=(1,-1), gamma=1
    direction = tuple(sum(t*u for t, u in zip(row, raw)) for row in ((2, 1), (1, 2)))
    check("Section 4.3 before scaling (1, 0), after a positive definite T_i it is (2, 1), not parallel",
          direction == (2, 1) and direction != raw)


if __name__ == "__main__":
    check_scores()
    check_pair()
    check_pooling()
    raise SystemExit(bool(failed))
