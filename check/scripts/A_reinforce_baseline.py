#!/usr/bin/env python3
"""
A_reinforce_baseline.py -- Agent A, scope: Introduction and Chapter 1 of blog.md.

Independent re-derivation / numerical verification of

  (5)  grad R = E[r phi]                      score-function identity
  (6)  E[phi] = 0                             zero-mean parameter score
  (7)  grad R = E[(r-b) phi]                  constant baseline
  (8)  A=(r-b)/s,  E[A phi] = grad R / s      advantage with scale s
  (9)  ghat = (1/K) sum_i A_i phi(x_i),  E[ghat] = grad R / s
  (10)  L = -(1/K) sum_i sg(A_i) log p(x_i),  -grad L = ghat
       total variance  = E[(r-b)^2 |phi|^2] - |grad R|^2
       b* = E[r |phi|^2] / E[|phi|^2]         optimal constant baseline
       b* - E[r] = Cov(r,|phi|^2)/E[|phi|^2]  (so b*=E[r] iff uncorrelated)
       Remark (condition) 1.2: (b,s) independent of x  =>
            E[(r-b) phi / s] = E[1/s] grad R
       first-order change of log p along one term and along the batch step

Model: a categorical model with softmax(theta) over n outcomes, for which every
expectation can be enumerated exactly.  Only the Python standard library is used.
"""

import math
import itertools
import random

FAILURES = []


def check(name, ok, extra=""):
    print(("PASS  " if ok else "FAIL  ") + name + (("   | " + extra) if extra else ""))
    if not ok:
        FAILURES.append(name)


def close(a, b, tol=1e-7):
    if isinstance(a, (int, float)):
        return abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    return all(abs(x - y) <= tol * max(1.0, abs(x), abs(y)) for x, y in zip(a, b))


# ----------------------------------------------------------------- the model
def softmax(th):
    m = max(th)
    e = [math.exp(t - m) for t in th]
    s = sum(e)
    return [x / s for x in e]


def phi(th, j):
    """phi_theta(x=j) = grad_theta log p_theta(j) = e_j - p."""
    p = softmax(th)
    return [(1.0 if k == j else 0.0) - p[k] for k in range(len(th))]


def logp(th, j):
    p = softmax(th)
    return math.log(p[j])


def R(th, r):
    p = softmax(th)
    return sum(p[j] * r[j] for j in range(len(th)))


def fd_grad(f, th, h=1e-6):
    out = []
    for k in range(len(th)):
        a = list(th)
        a[k] += h
        b = list(th)
        b[k] -= h
        out.append((f(a) - f(b)) / (2.0 * h))
    return out


def vadd(u, v):
    return [a + b for a, b in zip(u, v)]


def vscale(c, u):
    return [c * a for a in u]


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


print("=" * 72)
print("A_reinforce_baseline.py : Introduction + Chapter 1")
print("=" * 72)

random.seed(20261214)
N = 5
theta = [0.7, -1.3, 0.2, 1.1, -0.4]
rew = [1.5, -0.8, 0.3, 2.2, -1.9]
p = softmax(theta)

# ------------------------------------------------------- (5) and (6) and (7)
grad_R_fd = fd_grad(lambda t: R(t, rew), theta)
grad_R_sf = [0.0] * N
for j in range(N):
    grad_R_sf = vadd(grad_R_sf, vscale(p[j] * rew[j], phi(theta, j)))
check("(5) grad R = E[r phi]  (vs finite differences of R)",
      close(grad_R_fd, grad_R_sf), "grad R = %s" % [round(v, 9) for v in grad_R_sf])

mean_phi = [0.0] * N
for j in range(N):
    mean_phi = vadd(mean_phi, vscale(p[j], phi(theta, j)))
check("(6) E[phi] = 0", close(mean_phi, [0.0] * N, 1e-12),
      "max|E phi| = %.3e" % max(abs(v) for v in mean_phi))

ok3 = True
for b in (-3.0, 0.0, 0.5, 7.25):
    g = [0.0] * N
    for j in range(N):
        g = vadd(g, vscale(p[j] * (rew[j] - b), phi(theta, j)))
    ok3 = ok3 and close(g, grad_R_sf)
check("(7) grad R = E[(r-b) phi] for every constant b", ok3)

# ------------------------------------------------------------------ (8)
ok4 = True
for b, s in ((0.4, 2.0), (-1.0, 0.25), (3.0, 10.0)):
    g = [0.0] * N
    for j in range(N):
        g = vadd(g, vscale(p[j] * (rew[j] - b) / s, phi(theta, j)))
    ok4 = ok4 and close(g, vscale(1.0 / s, grad_R_sf))
check("(8) E[A phi] = grad R / s  with A=(r-b)/s", ok4)

# ------------------------------------------------------------- (9) and (10)
K, b5, s5 = 3, 0.4, 2.0
acc = [0.0] * N
for tup in itertools.product(range(N), repeat=K):
    w = 1.0
    for j in tup:
        w *= p[j]
    g = [0.0] * N
    for j in tup:
        g = vadd(g, vscale((rew[j] - b5) / s5 / K, phi(theta, j)))
    acc = vadd(acc, vscale(w, g))
check("(9) E[ghat] = grad R / s  (exact enumeration of all K-tuples, K=3)",
      close(acc, vscale(1.0 / s5, grad_R_sf)))

sample = (0, 3, 1)
A = [(rew[j] - b5) / s5 for j in sample]


def loss(th):
    return -sum(A[i] * logp(th, sample[i]) for i in range(K)) / K


ghat = [0.0] * N
for i, j in enumerate(sample):
    ghat = vadd(ghat, vscale(A[i] / K, phi(theta, j)))
check("(10) -grad L = ghat  (finite differences of the loss)",
      close(vscale(-1.0, fd_grad(loss, theta)), ghat))

# --------------------------------------------------- total variance, b-star
def tot_var(b):
    """trace of Cov of the single-sample estimate (r-b) phi, s=1."""
    mean = [0.0] * N
    for j in range(N):
        mean = vadd(mean, vscale(p[j] * (rew[j] - b), phi(theta, j)))
    second = 0.0
    for j in range(N):
        v = vscale(rew[j] - b, phi(theta, j))
        second += p[j] * dot(v, v)
    return second - dot(mean, mean)


def closed_form(b):
    e2 = sum(p[j] * (rew[j] - b) ** 2 * dot(phi(theta, j), phi(theta, j))
             for j in range(N))
    return e2 - dot(grad_R_sf, grad_R_sf)


check("variance formula tr Cov = E[(r-b)^2 |phi|^2] - |grad R|^2",
      all(close(tot_var(b), closed_form(b)) for b in (-2.0, 0.0, 1.3, 4.0)))

Ephi2 = sum(p[j] * dot(phi(theta, j), phi(theta, j)) for j in range(N))
Erphi2 = sum(p[j] * rew[j] * dot(phi(theta, j), phi(theta, j)) for j in range(N))
b_star = Erphi2 / Ephi2

# numerical minimisation of tot_var over b (ternary search on a bracket)
lo, hi = -10.0, 10.0
for _ in range(400):
    m1 = lo + (hi - lo) / 3.0
    m2 = hi - (hi - lo) / 3.0
    if tot_var(m1) < tot_var(m2):
        hi = m2
    else:
        lo = m1
b_num = 0.5 * (lo + hi)
check("b* = E[r |phi|^2]/E[|phi|^2] minimises the total variance",
      close(b_star, b_num, 1e-6),
      "b* = %.10f   numerical argmin = %.10f" % (b_star, b_num))

Er = sum(p[j] * rew[j] for j in range(N))
cov_r_phi2 = Erphi2 - Er * Ephi2
check("b* - E[r] = Cov(r,|phi|^2)/E[|phi|^2]",
      close(b_star - Er, cov_r_phi2 / Ephi2, 1e-9),
      "b* - E[r] = %.6f" % (b_star - Er))

# a reward that is exactly uncorrelated with |phi|^2  =>  b* = E[r] exactly
norms = [dot(phi(theta, j), phi(theta, j)) for j in range(N)]
nbar = sum(p[j] * norms[j] for j in range(N))
base = [0.9, -1.4, 2.1, 0.0, -0.3]
cb = sum(p[j] * base[j] * (norms[j] - nbar) for j in range(N))
cn = sum(p[j] * (norms[j] - nbar) ** 2 for j in range(N))
r_unc = [base[j] - cb / cn * (norms[j] - nbar) for j in range(N)]  # Cov(r,|phi|^2)=0
Er_u = sum(p[j] * r_unc[j] for j in range(N))
b_star_u = (sum(p[j] * r_unc[j] * norms[j] for j in range(N))) / Ephi2
check("r uncorrelated with |phi|^2  =>  b* = E[r] exactly",
      close(b_star_u, Er_u, 1e-9),
      "b* = %.10f  E[r] = %.10f" % (b_star_u, Er_u))
check("b* differs from E[r] when they are correlated (so '~' is needed)",
      abs(b_star - Er) > 1e-3, "|b*-E[r]| = %.4f" % abs(b_star - Er))

# the total variance is an exact parabola in b, centred at b*:
#    trCov(b) = trCov(b*) + (b - b*)^2 E[|phi|^2]
check("tr Cov(b) = tr Cov(b*) + (b-b*)^2 E[|phi|^2]  (exact parabola in b)",
      all(close(tot_var(b), tot_var(b_star) + (b - b_star) ** 2 * Ephi2)
          for b in (-5.0, -1.0, 0.0, 1.0, 3.0, 9.0)))
check("a badly chosen constant baseline INCREASES the total variance "
      "(so 'the baseline reduces variance' needs 'well chosen')",
      tot_var(2.5 * b_star) > tot_var(0.0) and tot_var(-1.5) > tot_var(0.0),
      "trCov(b=0) = %.5f, trCov(b=2.5b*) = %.5f, trCov(b=-1.5) = %.5f"
      % (tot_var(0.0), tot_var(2.5 * b_star), tot_var(-1.5)))

# ------------------------------------------- Remark (condition) of 1.2
# (b,s) drawn independently of x; expectation over x taken first.
bs_values = [(-1.0, 0.5), (0.0, 1.0), (2.0, 3.0), (0.7, 0.25)]
bs_probs = [0.1, 0.4, 0.3, 0.2]
lhs = [0.0] * N
for (bb, ss), q in zip(bs_values, bs_probs):
    for j in range(N):
        lhs = vadd(lhs, vscale(q * p[j] * (rew[j] - bb) / ss, phi(theta, j)))
E_inv_s = sum(q / ss for (bb, ss), q in zip(bs_values, bs_probs))
check("Remark 1.2: (b,s) independent of x => E[(r-b)phi/s] = E[1/s] grad R",
      close(lhs, vscale(E_inv_s, grad_R_sf)),
      "E[1/s] = %.6f" % E_inv_s)

# counterexample: b that uses x itself
lhs_bad = [0.0] * N
for j in range(N):
    lhs_bad = vadd(lhs_bad, vscale(p[j] * (rew[j] - rew[j]), phi(theta, j)))
check("Remark 1.2: b depending on x itself breaks (7)  (here b=r(x) gives 0)",
      close(lhs_bad, [0.0] * N, 1e-12) and not close(grad_R_sf, [0.0] * N, 1e-6))

# ----------------------------------- first-order change of log p (Sec. 2.1)
i0 = 1
A_i = -0.73
phi_i = phi(theta, sample[i0])
ok_lin = True
prev = None
for eta in (1e-3, 1e-4, 1e-5):
    th2 = vadd(theta, vscale(eta * A_i, phi_i))
    actual = logp(th2, sample[i0]) - logp(theta, sample[i0])
    pred = eta * A_i * dot(phi_i, phi_i)
    err = abs(actual - pred) / eta
    if prev is not None:
        ok_lin = ok_lin and err < prev * 0.2  # first-order error shrinks with eta
    prev = err
check("one term: d log p(x_i) = eta A_i |phi(x_i)|^2 + o(eta)", ok_lin,
      "residual/eta at eta=1e-5 : %.3e" % prev)

ok_batch = True
prev = None
for eta in (1e-3, 1e-4, 1e-5):
    th2 = vadd(theta, vscale(eta, ghat))
    actual = logp(th2, sample[i0]) - logp(theta, sample[i0])
    pred = eta / K * sum(A[j] * dot(phi_i, phi(theta, sample[j])) for j in range(K))
    err = abs(actual - pred) / eta
    if prev is not None:
        ok_batch = ok_batch and err < prev * 0.2
    prev = err
check("batch step: d log p(x_i) = (eta/K) sum_j A_j <phi_i,phi_j> + o(eta)",
      ok_batch, "residual/eta at eta=1e-5 : %.3e" % prev)

# cross terms really can flip the sign of the per-sample change
flips = 0
for _ in range(4000):
    th = [random.uniform(-2, 2) for _ in range(N)]
    pp = softmax(th)
    tup = [random.randrange(N) for _ in range(K)]
    Aa = [random.uniform(-2, 2) for _ in range(K)]
    g = [0.0] * N
    for i, j in enumerate(tup):
        g = vadd(g, vscale(Aa[i] / K, phi(th, j)))
    for i, j in enumerate(tup):
        d = dot(phi(th, j), g)
        if Aa[i] * d < 0:
            flips += 1
            break
check("cross terms can flip the sign of the per-sample change (Sec. 2.1)",
      flips > 0, "%d of 4000 random batches show a flip" % flips)

print("-" * 72)
if FAILURES:
    print("FAILED checks: %d" % len(FAILURES))
    for f in FAILURES:
        print("   - " + f)
    raise SystemExit(1)
print("all checks passed")
raise SystemExit(0)
