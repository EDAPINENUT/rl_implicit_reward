"""Chapter 3.1–3.2: fixed covariance, finite groups, and frozen losses."""

from fractions import Fraction as F
from itertools import product
from math import exp, isclose, sqrt


failures = []


def check(label, ok):
    print(("PASS " if ok else "FAIL ") + label)
    if not ok:
        failures.append(label)


def close(a, b):
    if isinstance(a, tuple):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    return isclose(a, b, rel_tol=1e-8, abs_tol=1e-8)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def sub(x, y):
    return tuple(a - b for a, b in zip(x, y))


def mv(matrix, x):
    return tuple(dot(row, x) for row in matrix)


def grad(f, p, h=1e-5):
    a, b = p
    return ((f((a + h, b)) - f((a - h, b))) / (2 * h),
            (f((a, b + h)) - f((a, b - h))) / (2 * h))


def mu(p):
    a, b = p
    return a + b**2 / 4, a * b - b


def jt(p, v):
    a, b = p
    return v[0] + b * v[1], b * v[0] / 2 + (a - 1) * v[1]


sigma = ((2, 0.5), (0.5, 1))
precision = ((4 / 7, -2 / 7), (-2 / 7, 8 / 7))
p0, p1 = (0.4, -0.2), (0.9, 0.35)


def logp(p, x):
    e = sub(x, mu(p))
    return -dot(e, mv(precision, e)) / 2  # constant dropped


def reward(x):
    a, b = x
    return a**2 + a * b / 2 - b + b**3


# Four-node standard-normal quadrature integrates polynomials up to degree 7.
nodes = [(s * sqrt(3 + k * sqrt(6)), (3 - k * sqrt(6)) / 12)
         for k, s in product((-1, 1), repeat=2)]


def normal(p):
    a, b = mu(p)
    for (z, w), (u, v) in product(nodes, repeat=2):
        yield (a + sqrt(2) * z, b + z / sqrt(8) + sqrt(7 / 8) * u), w * v


def expected_reward(p):
    return sum(w * reward(x) for x, w in normal(p))


x = (1.3, -0.8)
check("(19) dense Gaussian score vs finite differences",
      all(close(grad(lambda q: logp(q, x), p), jt(p, mv(precision, sub(x, mu(p)))))
          for p in (p0, p1)))
check("3.1 isotropic, diagonal and dense precision actions",
      close(mv(sigma, mv(precision, x)), x) and mv(precision, (1, 0))[1] != 0
      and mv(((0.5, 0), (0, 0.5)), (2, 4)) == (1, 2)
      and mv(((0.5, 0), (0, 0.25)), (2, 4)) == (1, 1))
g0 = grad(expected_reward, p0)
for baseline in (0, expected_reward(p0), -13):
    c = tuple(sum(w * (xi[j] - mu(p0)[j]) * (reward(xi) - baseline)
                  for xi, w in normal(p0)) for j in range(2))
    check(f"(20) quadrature vs reward derivative, baseline={baseline:.4g}",
          close(jt(p0, mv(precision, c)), g0))


# Exact enumeration over i.i.d. draws from a finite law, including ties.
points = ((-2, 3), (1, 4), (3, -2))
rewards = (3, -2, 4)
pop = tuple(F(sum(x[j] * r for x, r in zip(points, rewards)), 3)
            - F(sum(x[j] for x in points) * sum(rewards), 9) for j in range(2))
loo_ok = pairs_ok = sums_ok = std_ok = unbiased_ok = True
for k in (2, 3, 4):
    total = [F(0), F(0)]
    for indices in product(range(3), repeat=k):
        r = [rewards[i] for i in indices]
        rbar = F(sum(r), k)
        adv = [ri - F(sum(r) - ri, k - 1) for ri in r]
        denom = sqrt(sum((ri - rbar)**2 for ri in r) / k) + 1e-6
        for j in range(2):
            y = [points[i][j] for i in indices]
            ybar = F(sum(y), k)
            c = sum((yi - ybar) * (ri - rbar) for yi, ri in zip(y, r)) / (k - 1)
            total[j] += c
            loo_ok &= sum(adv) == 0 and all(
                sum(ai * (yi - ref) for ai, yi in zip(adv, y)) / k == c
                for ref in (F(37, 5), ybar))
            pair = [(r[i] - r[l]) * (y[i] - y[l])
                    for i in range(k) for l in range(i + 1, k)]
            pairs_ok &= c == F(sum(pair), 2 * len(pair))
            sums_ok &= c == (dot(y, r) - F(sum(y) * sum(r), k)) / (k - 1)
            std_ok &= close(sum((ri - rbar) * yi / denom for ri, yi in zip(r, y)) / k,
                            (k - 1) * c / (k * denom))
    unbiased_ok &= tuple(t / 3**k for t in total) == pop
check("(22) centering and anchor replacement for centered (here LOO) advantages, K=2,3,4", loo_ok)
check("(21) E[C_hat] = Cov(x, r): exact iid expectation over 117 ordered groups", unbiased_ok)
check("(22) half the unordered-pair average", pairs_ok)
check("3.2 three-sum covariance", sums_ok)
check("3.1 standardization including epsilon and all ties", std_ok)


# Hold the data, advantages, direction, and regression target fixed.
adv = tuple(1.5 * (r - sum(rewards) / 3) for r in rewards)
c = tuple(dot(adv, col) / 3 for col in zip(*points))
d = mv(precision, c)
h = 0.7
target = tuple(m + h * u for m, u in zip(mu(p0), d))


def nll(p):
    return -sum(a * logp(p, y) for a, y in zip(adv, points)) / 3


def regression(p):
    e = sub(mu(p), target)
    return dot(e, e) / (2 * h)


linear_c = sum(a * dot(y, mv(precision, y)) for a, y in zip(adv, points)) / 6
quad_c = dot(mu(p0), d) + h * dot(d, d) / 2
params = (p0, p1, (-2.2, 1.7))
check("(22) frozen NLL = constant - mean dot direction for multiple parameters",
      all(close(nll(p), linear_c - dot(mu(p), d))
          and close(grad(lambda q: -nll(q), p), jt(p, d)) for p in params))
check("(25) exact linear + proximal expansion",
      all(close(regression(p), quad_c - dot(mu(p), d)
                + dot(sub(mu(p), mu(p0)), sub(mu(p), mu(p0))) / (2 * h))
          for p in params))
check("(25) initial negative gradient equals J^T d",
      close(grad(lambda p: -regression(p), p0), jt(p0, d)))
check("(25) after reuse the restoring gradient is nonzero",
      close(grad(lambda p: -regression(p), p1),
            jt(p1, sub(d, tuple(u / h for u in sub(mu(p1), mu(p0))))))
      and not close(grad(regression, p1), grad(nll, p1)))


def determinant_about(center):
    rows = [sub(v, center) for v in ((1, 0), (0, 1))]
    a, b = zip(*rows)
    return dot(a, a) * dot(b, b) - dot(a, b)**2


check("3.2 rank caveat: sample-mean scatter singular; known-mean scatter full rank",
      determinant_about((0.5, 0.5)) == 0 and determinant_about((0, 0)) == 1)


def logp_variance(s):
    return -(s + 4 * exp(-s)) / 2  # centered N(0, exp(s)), evaluated at 2


check("3.2 learned variance contributes its own score",
      close((logp_variance(1e-5) - logp_variance(-1e-5)) / 2e-5, 1.5))
if failures:
    raise SystemExit(1)
