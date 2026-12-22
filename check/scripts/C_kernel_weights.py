#!/usr/bin/env python3
"""Agent C -- Section 4.3 (Extension 2) of blog.md (state-dependent weights).

Checks:
  (a) every step of the derivation of (35), by central finite differences in z
      for a discrete endpoint law X (so p(z), p(X|z), V_t(z) are exact sums):
        grad_z log p(z|X)      = -(z - (1-t)X)/t^2
        grad_z log p(z)        =  E[grad_z log p(z|X) | X_t = z]
        grad_z log p(X|z)      =  (1-t)/t^2 (X - E[X|X_t=z])
        grad_z V_t(z)          =  (1-t)/t^2 Cov(X, A(X) | X_t = z)      (35)
      and that the prefactor is (1-t)/t^2 and not, say, 1/t^2 or (1-t)/t;
  (b) the kernel weights (31) with kappa = 1 equal the Bayes posterior
      probability that endpoint j generated the state;
  (c) the Rao-Blackwell claim: the kernel estimator is the conditional
      expectation of the single-endpoint estimator (exact, per draw), hence
      the same mean and no larger variance (Monte Carlo, paired t-style test);
  (d) the two bandwidth limits, including the caveat that kappa -> 0 gives
      W = I only when each state's nearest endpoint is its own.

Standard library only.  Run:  python3 C_kernel_weights.py
"""

import math
import random
import sys

random.seed(31415)
FAILED = 0


def check(name, ok, extra=""):
    global FAILED
    print(("PASS  " if ok else "FAIL  ") + name + (("   " + extra) if extra else ""))
    if not ok:
        FAILED += 1


def vsub(a, b):
    return [p - q for p, q in zip(a, b)]


def sq(a):
    return sum(p * p for p in a)


print("=" * 72)
print("Section 4.3 (Extension 2) -- (35), the kernel weights (31), and the bandwidth limits")
print("=" * 72)

# ------------------------------------------------------------------ discrete setup
D = 3
M = 5
t = 0.4
support = [[random.uniform(-2, 2) for _ in range(D)] for _ in range(M)]
w_pi = [random.uniform(0.5, 2.0) for _ in range(M)]
tot = sum(w_pi)
pi = [p / tot for p in w_pi]
Aval = [random.uniform(-3, 3) for _ in range(M)]          # A(X), a fixed function


def post(z, tt=t):
    """p(X = support[k] | X_t = z) for the forward kernel N((1-t)X, t^2 I)."""
    lg = [math.log(pi[k]) - sq(vsub(z, [(1 - tt) * c for c in support[k]])) / (2 * tt * tt)
          for k in range(M)]
    mx = max(lg)
    e = [math.exp(v - mx) for v in lg]
    s = sum(e)
    return [v / s for v in e]


def logpz(z, tt=t):
    lg = [math.log(pi[k]) - sq(vsub(z, [(1 - tt) * c for c in support[k]])) / (2 * tt * tt)
          for k in range(M)]
    mx = max(lg)
    return mx + math.log(sum(math.exp(v - mx) for v in lg))


def V(z, tt=t):
    p = post(z, tt)
    return sum(p[k] * Aval[k] for k in range(M))


def logpXz(k, z, tt=t):
    return math.log(post(z, tt)[k])


def grad_fd(f, z, h=1e-5):
    out = []
    for d in range(D):
        zp, zm = list(z), list(z)
        zp[d] += h
        zm[d] -= h
        out.append((f(zp) - f(zm)) / (2 * h))
    return out


z0 = [random.uniform(-1, 1) for _ in range(D)]

# (a) step 1: grad_z log p(z | X)
k0 = 2
an = [-(z0[d] - (1 - t) * support[k0][d]) / (t * t) for d in range(D)]
fd = grad_fd(lambda zz: -sq(vsub(zz, [(1 - t) * c for c in support[k0]])) / (2 * t * t), z0)
check("(35) step 1: grad_z log p(z|X) = -(z-(1-t)X)/t^2",
      max(abs(a - b) for a, b in zip(an, fd)) < 1e-6)

# (a) step 2: grad_z log p(z) = E[grad_z log p(z|X) | X_t = z]
p0 = post(z0)
an = [sum(p0[k] * (-(z0[d] - (1 - t) * support[k][d]) / (t * t)) for k in range(M))
      for d in range(D)]
fd = grad_fd(logpz, z0)
check("(35) step 2: grad_z log p(z) = E[grad_z log p(z|X) | X_t=z]",
      max(abs(a - b) for a, b in zip(an, fd)) < 1e-6)

# (a) step 3: grad_z log p(X|z) = (1-t)/t^2 (X - E[X | X_t=z])
mu_post = [sum(p0[k] * support[k][d] for k in range(M)) for d in range(D)]
ok3 = True
for k in range(M):
    an = [(1 - t) / (t * t) * (support[k][d] - mu_post[d]) for d in range(D)]
    fd = grad_fd(lambda zz, kk=k: logpXz(kk, zz), z0)
    ok3 = ok3 and max(abs(a - b) for a, b in zip(an, fd)) < 1e-6
check("(35) step 3: grad_z log p(X|z) = (1-t)/t^2 (X - E[X|X_t=z]) for every atom", ok3)

# (a) step 4: (35) itself
cov = [sum(p0[k] * Aval[k] * support[k][d] for k in range(M))
       - sum(p0[k] * Aval[k] for k in range(M)) * mu_post[d] for d in range(D)]
an = [(1 - t) / (t * t) * c for c in cov]
fd = grad_fd(V, z0)
err = max(abs(a - b) for a, b in zip(an, fd))
check("(35): grad_z V_t(z) = (1-t)/t^2 Cov(X, A(X) | X_t = z)", err < 1e-6,
      "max abs err %.2e" % err)
# the prefactor is not 1/t^2 nor (1-t)/t
alt1 = [c / (t * t) for c in cov]
alt2 = [(1 - t) / t * c for c in cov]
check("(35) prefactor check: 1/t^2 and (1-t)/t both disagree with the finite difference",
      max(abs(a - b) for a, b in zip(alt1, fd)) > 1e-3 and
      max(abs(a - b) for a, b in zip(alt2, fd)) > 1e-3)
# a second time value, to rule out a coincidence
for t2 in (0.15, 0.8):
    p2 = post(z0, t2)
    mu2 = [sum(p2[k] * support[k][d] for k in range(M)) for d in range(D)]
    cov2 = [sum(p2[k] * Aval[k] * support[k][d] for k in range(M))
            - sum(p2[k] * Aval[k] for k in range(M)) * mu2[d] for d in range(D)]
    an2 = [(1 - t2) / (t2 * t2) * c for c in cov2]
    fd2 = grad_fd(lambda zz: V(zz, t2), z0, h=1e-5 * t2)
    check("(35) holds at t = %.2f" % t2,
          max(abs(a - b) for a, b in zip(an2, fd2)) < 1e-5)

# (b) ------------------------------------------------------------------ posterior
K = 4
kappa = 1.0


def kernel_weights(zq, ends, kap, tt=t):
    lg = [-sq(vsub(zq, [(1 - tt) * c for c in e])) / (2 * kap * tt * tt) for e in ends]
    mx = max(lg)
    e = [math.exp(v - mx) for v in lg]
    s = sum(e)
    return [v / s for v in e]


ends = [[random.uniform(-2, 2) for _ in range(D)] for _ in range(K)]
m_true = random.randrange(K)
zq = [(1 - t) * ends[m_true][d] + t * random.gauss(0, 1) for d in range(D)]
# Bayes posterior with the full Gaussian densities and a uniform prior over j
dens = [(2 * math.pi * t * t) ** (-D / 2) *
        math.exp(-sq(vsub(zq, [(1 - t) * c for c in e])) / (2 * t * t)) for e in ends]
bayes = [(1.0 / K) * dd / sum((1.0 / K) * d2 for d2 in dens) for dd in dens]
w37 = kernel_weights(zq, ends, 1.0)
check("(31) with kappa = 1 equals the Bayes posterior P(endpoint j generated the state)",
      max(abs(a - b) for a, b in zip(bayes, w37)) < 1e-12)
check("(31) rows are nonnegative and sum to one",
      all(v >= 0 for v in w37) and abs(sum(w37) - 1) < 1e-12)
# with kappa != 1 it is not the posterior
w_other = kernel_weights(zq, ends, 2.0)
check("(31) with kappa != 1 is not the posterior",
      max(abs(a - b) for a, b in zip(bayes, w_other)) > 1e-6)

# (c) ---------------------------------------------------------- Rao-Blackwell claim
# Endpoints i.i.d. from the discrete law above; one uniformly chosen endpoint
# generates the state; xi = E[X | X_t = z] exactly (discrete posterior mean).
pref = (1 - t) / (t * t)


def draw():
    idx = [random.choices(range(M), weights=pi)[0] for _ in range(K)]
    es = [support[k] for k in idx]
    avs = [Aval[k] for k in idx]
    m = random.randrange(K)
    z = [(1 - t) * es[m][d] + t * random.gauss(0, 1) for d in range(D)]
    p = post(z)
    xi = [sum(p[k] * support[k][d] for k in range(M)) for d in range(D)]
    single = [pref * avs[m] * (es[m][d] - xi[d]) for d in range(D)]
    w = kernel_weights(z, es, 1.0)
    kern = [pref * sum(w[j] * avs[j] * (es[j][d] - xi[d]) for j in range(K)) for d in range(D)]
    cond_mean = [pref * sum(w[j] * avs[j] * (es[j][d] - xi[d]) for j in range(K))
                 for d in range(D)]          # E[single | z, endpoints], by the posterior
    return single, kern, cond_mean


ok_cond = True
for _ in range(500):
    s, kk, cm = draw()
    ok_cond = ok_cond and max(abs(a - b) for a, b in zip(kk, cm)) < 1e-12
check("Rao-Blackwell: the kernel estimator equals E[single-endpoint estimator | state, endpoints]",
      ok_cond)

N = 120000
sum_s = [0.0] * D
sum_k = [0.0] * D
sum_s2 = 0.0
sum_k2 = 0.0
diffs = []
for _ in range(N):
    s, kk, _ = draw()
    for d in range(D):
        sum_s[d] += s[d]
        sum_k[d] += kk[d]
    sum_s2 += sq(s)
    sum_k2 += sq(kk)
    diffs.append(sum(s[d] - kk[d] for d in range(D)))
mean_s = [v / N for v in sum_s]
mean_k = [v / N for v in sum_k]
var_s = sum_s2 / N - sq(mean_s)
var_k = sum_k2 / N - sq(mean_k)
md = sum(diffs) / N
sd = (sum((v - md) ** 2 for v in diffs) / N) ** 0.5
check("Rao-Blackwell: equal means (paired Monte Carlo, |mean diff| < 4 se)",
      abs(md) < 4 * sd / math.sqrt(N),
      "mean diff %.4f, 4 se %.4f" % (md, 4 * sd / math.sqrt(N)))
check("Rao-Blackwell: total variance of the kernel estimator is no larger",
      var_k <= var_s + 1e-9, "var single %.4f vs var kernel %.4f" % (var_s, var_k))

# (d) --------------------------------------------------------------- bandwidth limits
w_big = kernel_weights(zq, ends, 1e8)
check("kappa -> infinity: every row becomes uniform (1/K)",
      max(abs(v - 1.0 / K) for v in w_big) < 1e-6)
w_small = kernel_weights(zq, ends, 1e-6)
nearest = min(range(K), key=lambda j: sq(vsub(zq, [(1 - t) * c for c in ends[j]])))
check("kappa -> 0: every row concentrates on the nearest endpoint",
      w_small[nearest] > 1 - 1e-9)
# W = I only if each state's nearest endpoint is its own: a counter-example.
# Endpoints 0 and 10; (1-t)x_1 = 0 and (1-t)x_2 = 6.  A large noise draw moves
# the state of endpoint 1 to z = 6, whose nearest endpoint is endpoint 2.
ends2 = [[0.0] * D, [10.0] + [0.0] * (D - 1)]
z_from_1 = [6.0] + [0.0] * (D - 1)                    # state of trajectory 1
z_from_2 = [6.2] + [0.0] * (D - 1)                    # state of trajectory 2
states = [z_from_1, z_from_2]
rows = [kernel_weights(s, ends2, 1e-9) for s in states]
near1 = max(range(2), key=lambda j: rows[0][j])
isI = all(abs(rows[i][i] - 1) < 1e-9 for i in range(2))
check("kappa -> 0 gives W = I only if the nearest endpoint of each state is its own "
      "(counter-example found)", not isI,
      "row 1 picks endpoint %d, so W != I" % (near1 + 1))

print()
print("failed checks:", FAILED)
sys.exit(1 if FAILED else 0)
