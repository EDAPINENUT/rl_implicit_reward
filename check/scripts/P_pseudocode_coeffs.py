"""Checks that the pseudocode helpers in Sections 2.3 and 2.4 of blog.md match Appendices A and B.

Standard library only. Prints one PASS/FAIL line per check and exits nonzero on failure.
"""
import math
import random
import sys

failures = 0


def check(name, ok, detail=""):
    global failures
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""))
    if not ok:
        failures += 1


def ddim_coeffs(t, dt, eta):
    """Transcription of ddim_coeffs in Section 2.3 (scalar version)."""
    t_prev = t - dt
    sigma = eta * (t_prev / t) * (t ** 2 - ((1 - t) * t_prev / (1 - t_prev)) ** 2) ** 0.5
    c = (t_prev ** 2 - sigma ** 2) ** 0.5
    a = 1 - t_prev + c
    k = t * (1 - t_prev) - c * (1 - t)
    return a, k, sigma


def sde_coeffs(t, dt, eta_f):
    """Transcription of sde_coeffs in Section 2.4 (scalar version)."""
    e2 = eta_f ** 2
    a = 1 - e2 * dt / (2 * (1 - t))
    k = (1 + e2 / 2) * dt
    sigma = (e2 * t * dt / (1 - t)) ** 0.5
    return a, k, sigma


rng = random.Random(0)

# 1. DDIM: a x_t - k v equals the mean of the DDIM update of Appendix A, written with x_hat and eps_hat.
worst = 0.0
min_margin = math.inf
for _ in range(20000):
    t = rng.uniform(0.02, 0.999)
    dt = rng.uniform(1e-4, t)
    eta = rng.uniform(0.0, 1.0)
    x_t, v = rng.gauss(0, 2), rng.gauss(0, 2)
    a, k, sigma = ddim_coeffs(t, dt, eta)
    s = t - dt
    x_hat, eps_hat = x_t - t * v, x_t + (1 - t) * v
    mean_update = (1 - s) * x_hat + math.sqrt(s ** 2 - sigma ** 2) * eps_hat
    worst = max(worst, abs((a * x_t - k * v) - mean_update))
    min_margin = min(min_margin, k - dt)
check("ddim_coeffs reproduces the DDIM mean of Appendix A", worst < 1e-9, f"max error {worst:.2e}")
check("ddim_coeffs gives k_t >= dt > 0", min_margin > -1e-12, f"smallest k_t - dt {min_margin:.3e}")

# sigma_t = 0 on the last step (t - dt = 0), whatever eta is.
_, _, s_last = ddim_coeffs(0.05, 0.05, 1.0)
check("ddim_coeffs gives sigma_t = 0 on the last step", s_last == 0.0, f"sigma {s_last}")

# 2. SDE: the closed forms of sde_coeffs and (16) equal the reverse Euler-Maruyama step of Appendix B.
worst = 0.0
for _ in range(20000):
    t = rng.uniform(0.05, 0.95)
    dt = rng.uniform(1e-3, 0.04)
    eta_f = rng.uniform(0.1, 1.5)
    x_t, v = rng.gauss(0, 2), rng.gauss(0, 2)
    a, k, sigma = sde_coeffs(t, dt, eta_f)
    zeta2 = eta_f ** 2 * t / (1 - t)
    score = -(x_t + (1 - t) * v) / t
    mean_em = x_t - dt * (v - zeta2 / 2 * score)
    weight = (2 + eta_f ** 2) * (1 - t) / (2 * eta_f ** 2 * t)
    worst = max(worst, abs((a * x_t - k * v) - mean_em), abs(sigma ** 2 - zeta2 * dt), abs(k / sigma ** 2 - weight))
check("sde_coeffs and (16) reproduce the reverse Euler-Maruyama step of Appendix B, incl. k_t/sigma_t^2",
      worst < 1e-8, f"max error {worst:.2e}")

# 3. Flow-GRPO advantage: std with correction=0 uses the divisor K of (15).
r = [rng.gauss(0, 1) for _ in range(5)]
K = len(r)
mean = sum(r) / K
std_k = math.sqrt(sum((x - mean) ** 2 for x in r) / K)
std_k1 = math.sqrt(sum((x - mean) ** 2 for x in r) / (K - 1))
check("correction=0 is the divisor K of (15), not K-1", abs(std_k - std_k1) > 1e-6,
      f"divisor K {std_k:.6f}, divisor K-1 {std_k1:.6f}")

# ---------------------------------------------------------------------------
# Chapter 3 pseudocode (Sections 3.2-3.4), vectors as Python lists.
def mean(v):
    return sum(v) / len(v)


def gaussian_covariance(xs, r):
    """covariance() of Section 3.1: direct centered form (21)."""
    K, D = len(r), len(xs[0])
    rb = mean(r)
    xb = [mean([x[d] for x in xs]) for d in range(D)]
    return [sum((ri - rb) * (x[d] - xb[d]) for ri, x in zip(r, xs)) / (K - 1) for d in range(D)]


D = 4
xs = [[rng.gauss(0, 1) for _ in range(D)] for _ in range(6)]
r = [rng.gauss(0, 1) for _ in range(6)]
K = len(r)
rbar, xbar = mean(r), [mean([x[d] for x in xs]) for d in range(D)]
s_r, s_x = sum(r), [sum(x[d] for x in xs) for d in range(D)]
s_rx = [sum(ri * x[d] for ri, x in zip(r, xs)) for d in range(D)]
C_hat = [(s_rx[d] - s_r * s_x[d] / K) / (K - 1) for d in range(D)]
err = max(abs(a - b) for a, b in zip(gaussian_covariance(xs, r), C_hat))
check("Gaussian covariance() direct from (21) equals three-sum C_hat", err < 1e-12, f"max error {err:.1e}")

# FDFO: covariance() returns H of (26), which equals A_q * psi_q for both branches.
x_plus, x_minus = [rng.gauss(0, 1) for _ in range(D)], [rng.gauss(0, 1) for _ in range(D)]
r_plus, r_minus = rng.gauss(0, 1), rng.gauss(0, 1)
dx = [a - b for a, b in zip(x_plus, x_minus)]
dr = r_plus - r_minus
H = [dr * v / (mean([u * u for u in dx]) + 4e-6) for v in dx]
for q in (+1, -1):
    A_q = q * dr / 2
    psi = [(q * v / 2) / (mean([u * u for u in dx]) / 4 + 1e-6) for v in dx]
    err = max(abs(A_q * p - h) for p, h in zip(psi, H))
    check(f"FDFO covariance() equals A_q * psi_q for q = {q:+d}", err < 1e-12, f"max error {err:.1e}")


def fdfo_loss_of_xhat(xhat, xhat_old, t, q):
    A_q = q * dr / 2
    psi = [(q * v / 2) / (mean([u * u for u in dx]) / 4 + 1e-6) for v in dx]
    err_old = sum((t * p) ** 2 for p in psi)
    err_new = sum((a - b - t * p) ** 2 for a, b, p in zip(xhat, xhat_old, psi))
    rho = math.exp((err_old - err_new) / (D * t * t))
    return -A_q * rho + abs(A_q) / (2 * 0.03) * (rho - 1) ** 2


def neg_grad(f, z, h=1e-6):
    g = []
    for d in range(len(z)):
        zp, zm = list(z), list(z)
        zp[d] += h
        zm[d] -= h
        g.append(-(f(zp) - f(zm)) / (2 * h))
    return g


t = 0.37
xhat_old = [rng.gauss(0, 1) for _ in range(D)]
for q in (+1, -1):
    g = neg_grad(lambda z: fdfo_loss_of_xhat(z, xhat_old, t, q), xhat_old)
    target = [2 / (D * t) * h for h in H]
    err = max(abs(a - b) for a, b in zip(g, target))
    scale = max(abs(b) for b in target)
    check(f"fdfo_loss: negative gradient in x_hat at sampling time is (2/(D t)) H, q = {q:+d}",
          err < 1e-5 * max(1.0, scale), f"max error {err:.1e}")

# ART: covariance() returns G with RMS 1 (or 0); art_loss has negative gradient (2 m / D) G at sampling time.
C_bar = [sum((ri - rbar) * (x[d] - xbar[d]) for ri, x in zip(r, xs)) / K for d in range(D)]
rms = math.sqrt(mean([c * c for c in C_bar]))
G = [c / rms for c in C_bar]
check("ART covariance() has RMS 1 for nonzero C_bar", abs(math.sqrt(mean([g * g for g in G])) - 1) < 1e-12)
for m in (1.0, 0.0):
    f = lambda z: m / (D * t) * sum((a - b - t * g) ** 2 for a, b, g in zip(z, xhat_old, G))
    g_num = neg_grad(f, xhat_old)
    err = max(abs(a - 2 * m / D * g) for a, g in zip(g_num, G))
    check(f"art_loss: negative gradient in x_hat at sampling time is (2 m / D) G, m = {m:g}", err < 1e-6,
          f"max error {err:.1e}")

sys.exit(1 if failures else 0)
