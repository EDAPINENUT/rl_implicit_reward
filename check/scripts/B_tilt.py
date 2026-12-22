"""Sections 3.2 and 3.4: Gaussian transitions, reward tilting and its domain."""

from itertools import product
from math import exp, isclose, log, sqrt


failures = []


def check(label, ok):
    print(("PASS " if ok else "FAIL ") + label)
    if not ok:
        failures.append(label)


def close(a, b):
    return isclose(a, b, rel_tol=1e-8, abs_tol=1e-8)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def derivative(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)


# Exact for the polynomials used below (degree <= 7 in each independent normal).
nodes = [(s * sqrt(3 + k * sqrt(6)), (3 - k * sqrt(6)) / 12)
         for k, s in product((-1, 1), repeat=2)]
theta = 0.7
gaussian = [(theta + 2 * z + e, w * v) for (z, w), (e, v) in product(nodes, repeat=2)]
check("3.2 affine Gaussian transition: endpoint variance 5 and fourth central moment 75",
      close(sum(w * (x - theta)**2 for x, w in gaussian), 5)
      and close(sum(w * (x - theta)**4 for x, w in gaussian), 75))


def endpoints(a):
    for (z, wz), (u, wu), (v, wv) in product(nodes, repeat=3):
        yield a + u, z**2 - 1 + v, wz * wu * wv


def reward(x, y):
    return x**2 + 2 * x + y  # exponential moments exist near 0


def expected_reward(a):
    return sum(w * reward(x, y) for x, y, w in endpoints(a))


moments = [sum(w * y**j for _, y, w in endpoints(theta)) for j in (1, 2, 3)]
check("3.2 nonlinear Gaussian transition: endpoint coordinate has third moment 8",
      all(close(x, y) for x, y in zip(moments, (0, 3, 8))))
er = expected_reward(theta)
cov1 = sum(w * (x - theta) * (reward(x, y) - er) for x, y, w in endpoints(theta))
cov2 = sum(w * y * (reward(x, y) - er) for x, y, w in endpoints(theta))
check("3.4 non-Gaussian location counterexample: gradient = projected covariance = 3.4",
      close(derivative(expected_reward, theta), cov1) and close(cov1, 3.4))
check("3.4 exact tilted-mean derivative for this non-Gaussian law = (3.4, 3)",
      close(derivative(lambda a: (theta + 2 * a) / (1 - 2 * a), 0), cov1)
      and close(derivative(lambda a: 1 / (1 - 2 * a) - 1 + a, 0), cov2)
      and close(cov2, 3))


# Finite law with nonuniform masses and a vector endpoint.
p = (0.15, 0.25, 0.6)
points = ((-2, 1), (1, 3), (4, -3))
r = (-0.5, 2, 0.4)


def normalizer(lam):
    return sum(pi * exp(lam * ri) for pi, ri in zip(p, r))


def tilt(lam):
    z = normalizer(lam)
    return tuple(pi * exp(lam * ri) / z for pi, ri in zip(p, r))


def kl(q, ref):
    return sum(a * log(a / b) for a, b in zip(q, ref) if a)


def objective(q, lam):
    return dot(q, r) - kl(q, p) / lam


def tilt_derivative_matches(column):
    cov = sum(pi * (xi - dot(column, p)) * (ri - dot(r, p))
              for pi, xi, ri in zip(p, column, r))
    return close(derivative(lambda a: dot(tilt(a), column), 0), cov)


check("(23) tilted mean derivative equals both covariance coordinates",
      all(tilt_derivative_matches(col) for col in zip(*points)))
gibbs_ok = True
for lam in (0.01, 0.5, 1.2):
    opt = tilt(lam)
    for i in range(11):
        for j in range(11 - i):
            q = (i / 10, j / 10, (10 - i - j) / 10)
            gap = objective(opt, lam) - objective(q, lam)
            gibbs_ok &= gap >= -1e-12 and close(gap, kl(q, opt) / lam)
    gibbs_ok &= close(objective(opt, lam), log(normalizer(lam)) / lam)
check("3.4 Gibbs variational identity on 198 simplex points", gibbs_ok)

# At lambda=1/2, p=N(0,1), r=x^2 and q=N(0,s^2), the objective is unbounded.
variances = (1, 4, 100, 1e6)  # avoid catastrophic cancellation in v - (v - ...)
values = [v - (v - 1 - log(v)) / (2 * 0.5) for v in variances]
check("3.4 finite MGF near zero does not cover all positive tilts",
      all(close(value, 1 + log(v)) for value, v in zip(values, variances))
      and all(a < b for a, b in zip(values, values[1:])))

# With density proportional to x^-2 log(x)^-3 for x>=e and r=log x,
# use u=log x. On [n,n+1] these bound the contributions to Z and E[X exp(lam r)].
lam = 0.1


def upper_z(n):
    return exp(-(1 - lam) * n) / n**3


def lower_m(n):
    return exp(lam * n) / (n + 1)**3


check("3.4 mixed-moment counterexample: Z tail decays, weighted-mean tail grows",
      upper_z(100) < upper_z(50) and lower_m(400) > lower_m(100) > lower_m(50))
if failures:
    raise SystemExit(1)
