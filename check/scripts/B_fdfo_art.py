"""Equations (1), (24)–(26), appendices C/D and pair comparisons."""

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
    return isclose(a, b, abs_tol=2e-8, rel_tol=2e-8)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def sub(x, y):
    return tuple(a - b for a, b in zip(x, y))


def scale(a, x):
    return tuple(a * b for b in x)


def sq(x):
    return dot(x, x)


def rms(x):
    return sqrt(sq(x) / len(x))


def unit(x):
    return scale(1 / rms(x), x) if sq(x) else x


def mean(rows):
    return tuple(sum(col) / len(col) for col in zip(*rows))


def reward(x):
    return x[0] / 2 + 2 * x[1]


def covariance(samples):
    center = mean(samples)
    rbar = sum(map(reward, samples)) / len(samples)
    return mean(scale(reward(x) - rbar, sub(x, center)) for x in samples)


# Forward posterior at fixed noisy states, with a discrete clean prior.
def posterior_matches(t, z):
    xs = (-1, 0, 2)
    eps = [(z - (1 - t) * x) / t for x in xs]
    w = [exp(-e**2 / 2) for e in eps]
    velocity = dot(w, sub(eps, xs)) / sum(w)
    return close(z - t * velocity, dot(w, xs) / sum(w))


check("(24) forward conditional mean from optimal velocity",
      all(posterior_matches(t, z) for t, z in product((0.3, 0.7, 1), (-1, 0.5, 2))))

# Even after conditioning on a seed, random normalization can rotate the mean.
groups = [[(z, 0), (z + 2, 0), (z, 1)] for z in (0, 4)]
delta = 1e-6
raw_ok = normalized_ok = True
for group in groups:
    raw, fdfo, art = [], [], []
    for x, y in product(group, repeat=2):
        dx = sub(x, y)
        dr = reward(x) - reward(y)
        raw.append(scale(dr / 2, dx))
        fdfo.append(scale(dr / (rms(dx)**2 + 4 * delta), dx))
        art.append(unit(covariance([x, y])))
    raw_ok &= close(mean(raw), covariance(group)) and close(mean(raw), (0, 1 / 3))
    normalized_ok &= mean(fdfo)[0] > 0 and mean(art)[0] > 0
check("3.3 conditional iid pair: E[half-product | seed] = (0, 1/3)", raw_ok)
check("3.3 total covariance: within (0, 1/3) + between (2, 0)",
      close(covariance([mean(g) for g in groups]), (2, 0))
      and close(covariance(groups[0] + groups[1]), (2, 1 / 3)))
check("3.3/3.4 normalized H and G both acquire a positive first coordinate",
      normalized_ok)
check("(1) RMS=1, divisor cancellation, zero-signal convention",
      close(rms(unit(covariance(groups[0]))), 1)
      and close(unit(covariance(groups[0])), unit(scale(1.5, covariance(groups[0]))))
      and unit((0, 0)) == (0, 0))

# Nonlinear model with three output coordinates and two parameters.
def velocity(p):
    a, b = p
    return a + b**2, a * b, a**2 - b / 3


def clean(p, t):
    return sub((0.2, -0.8, 1.3), scale(t, velocity(p)))


def jt_clean(p, t, v):
    a, b = p
    return scale(-t, (dot((1, b, 2 * a), v), dot((2 * b, a, -1 / 3), v)))


def descent(loss, p, h=1e-6):
    a, b = p
    return ((loss((a - h, b)) - loss((a + h, b))) / (2 * h),
            (loss((a, b - h)) - loss((a, b + h))) / (2 * h))


p0, p1 = (0.2, -0.4), (0.25, -0.39)
dx, dr = (0.6, -1.1, 0.4), -1.7
dim, s = len(dx), rms(dx)
g = unit(scale(dr / 4, dx))
h0 = scale(dr / s**2, dx)
h_pair = scale(dr / (s**2 + 4 * delta), dx)
check("3.4 pair G and idealized H/G",
      close(g, scale(-sqrt(dim / sq(dx)), dx)) and close(h0, scale(abs(dr) / s, g)))
check("C stabilized H/G; s=|dr|=0.002 gives H=0.5 instead of 1",
      close(h_pair, scale(abs(dr) * s / (s**2 + 4 * delta), g))
      and close(0.002**2 / (0.002**2 + 4 * delta), 0.5))
check("(24) clean displacement and velocity shift at t>0",
      all(close(sub(clean(p1, t), clean(p0, t)),
                scale(-t, sub(velocity(p1), velocity(p0)))) for t in (0.2, 0.7, 1))
      and clean(p1, 0) == clean(p0, 0))

offset_ok = ratio_ok = fg0_ok = fg1_ok = True
for q in (-1, 1):
    a = q * dr / 2
    half = scale(q / 2, dx)
    psi = scale(1 / (sq(half) / dim + delta), half)
    offset_ok &= close(scale(a, psi), h_pair)
    target = sub(velocity(p0), psi)

    def log_ratio(p):
        return (sq(sub(velocity(p0), target)) - sq(sub(velocity(p), target))) / dim

    def fdfo_loss(p):
        rho = exp(log_ratio(p))
        return -a * rho + abs(a) * (rho - 1)**2 / (2 * 0.03)

    for t in (0.2, 0.7, 1):
        shift = scale(t, psi)
        e = sub(clean(p1, t), clean(p0, t))
        rho = exp(log_ratio(p1))
        ratio_ok &= (log_ratio(p0) == 0
                     and close(log_ratio(p1), (sq(shift) - sq(sub(e, shift))) / (dim * t**2))
                     and (rho > 1) == (sq(sub(e, shift)) < sq(shift)))
        fg0_ok &= close(descent(fdfo_loss, p0),
                        scale(2 / (dim * t), jt_clean(p0, t, h_pair)))
        coeff = 2 * rho * (a - abs(a) * (rho - 1) / 0.03) / (dim * t**2)
        fg1_ok &= close(descent(fdfo_loss, p1),
                        scale(coeff, jt_clean(p1, t, sub(shift, e))))
check("(26)/C both signed half-offsets produce the same stabilized H", offset_ok)
check("C velocity vs clean-space log ratio and closer-target test", ratio_ok)
check("(26) both branches, three times: finite differences at sampling", fg0_ok)
check("C both branches: full post-update gradient including penalty", fg1_ok)

forms_ok = ag0_ok = ag1_ok = True
for t, keep in product((0.2, 0.7, 1), (0, 1)):
    target = sub(velocity(p0), g)

    def art_loss(p):
        return keep * t * sq(sub(velocity(p), target)) / dim

    e = sub(clean(p1, t), clean(p0, t))
    err = sub(e, scale(t, g))
    forms_ok &= close(art_loss(p1), keep * sq(err) / (dim * t))
    forms_ok &= close(art_loss(p1), (2 * keep / dim) * (sq(err) / (2 * t)))
    ag0_ok &= close(descent(art_loss, p0), scale(2 * keep / dim, jt_clean(p0, t, g)))
    ag1_ok &= close(descent(art_loss, p1),
                    scale(2 * keep / dim, jt_clean(p1, t, sub(g, scale(1 / t, e)))))
check("(26) velocity MSE = clean MSE = (2m/D) times (25)", forms_ok)
check("(26) sampling-time gradient and detached zero mask", ag0_ok)
check("(26) post-update restoring gradient", ag1_ok)


def mask(kl, e, step):
    return int(not (kl >= 1e-5 and dot(e, step) > 0))


e, step = (0.5, 0), (0.5, 1)
check("D KL threshold is inclusive; radial dot threshold is strict",
      mask(0, (0, 0), step) == mask(9e-6, e, step) == 1
      and mask(1e-5, e, step) == 0 and mask(1e-4, e, (0, 1)) == 1
      and mask(1e-4, e, scale(-1, step)) == 1)
j = (1, -1)
check("D output-space outward step need not equal parameter-induced motion",
      all(sq(sub(e, scale(-alpha, step))) > sq(e) for alpha in (1e-4, 0.2, 1))
      and dot(e, scale(dot(j, step), j)) < 0)


def update(weights, anchors):
    outputs, advantages, b = (2, -2), (1, -1), (1, 3)
    return sum(b[i] * weights[i][k] * advantages[k] * (outputs[k] - anchors[i])
               for i, k in product(range(2), repeat=2)) / 2


identity, pooling = ((1, 0), (0, 1)), ((0.5, 0.5), (0.5, 0.5))
check("3.3 unequal Jacobians can still agree for an actual centered pair",
      update(identity, (0, 0)) == update(pooling, (0, 0)) == 4)
check("3.3 changing only the anchors produces the reference-point discrepancy",
      update(identity, (1, -2)) - update(pooling, (1, -2)) == -3.5)


# D=1, dr=dx=1, q=+1, delta=0; v(t1)=p[0], v(t2)=p[1], p0=(0,0).
def two_step_fdfo(p):
    ratios = [exp(4 - (v + 2)**2) for v in p]
    return sum(-0.5 * rho + 0.5 * (rho - 1)**2 / 0.06 for rho in ratios)


def two_step_art(p):
    return sum(t * (v + 1)**2 for t, v in zip((1, 0.5), p))


f = descent(two_step_fdfo, (0, 0))
a = descent(two_step_art, (0, 0))
check("3.4 extra 1/t can rotate the sum: (-2,-2) vs (-2,-1)",
      close(f, (-2, -2)) and close(a, (-2, -1)) and not close(f[0] * a[1], f[1] * a[0]))
if failures:
    raise SystemExit(1)
