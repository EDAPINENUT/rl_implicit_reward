#!/usr/bin/env python3
"""
A_appendices_ab.py -- Agent A, scope: Appendix A (DDIM step) and Appendix B
(SDE of Flow-GRPO) of blog.md.

Appendix A
  mu = sqrt(ab')*xhat + sqrt(1-ab'-sigma^2)*eps  =  a_t x_t - k_t eps_theta
  a_t = sqrt(ab'/ab),  k_t = sqrt(ab'(1-ab)/ab) - sqrt(1-ab'-sigma^2)
  sigma^2 = eta^2 (1-ab')/(1-ab) (1 - ab/ab')
  1 - ab' - sigma^2 >= 0 and k_t > 0 whenever ab' > ab (and k_t can fail if not)
  eta = 1 reproduces the DDPM transition on the grid (mean AND variance)
  eta = 0 gives sigma = 0 (deterministic)

Appendix B
  eps = x_t + (1-t)(eps - x_0)  and  E[eps|x_t] = x_t + (1-t) v(x_t)
  grad_z log p_t(z) = E[grad_z log p(z|x_0) | x_t=z] = -(z + (1-t)v(z))/t
  the SDE dx = (v + zeta^2/2 grad log p)dt + zeta dB and the ODE dx = v dt
      satisfy the same Fokker-Planck equation (checked by finite differences)
  reverse-time Euler-Maruyama from t to t-dt gives
      a_t = 1 - zeta^2 dt/(2t), k_t = dt(1 + zeta^2(1-t)/(2t)), sigma^2 = zeta^2 dt
  the discretized reverse SDE reproduces the marginals p_t (exact moment
      propagation for a Gaussian data law; error -> 0 at first order in dt)
  zeta_t = etaF sqrt(t/(1-t))  =>  k_t = dt (1 + etaF^2/2) > 0

Standard library only.
"""

import math
import random

FAILURES = []


def check(name, ok, extra=""):
    print(("PASS  " if ok else "FAIL  ") + name + (("   | " + extra) if extra else ""))
    if not ok:
        FAILURES.append(name)


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


print("=" * 72)
print("A_appendices_ab.py : Appendix A (DDIM) and Appendix B (Flow-GRPO SDE)")
print("=" * 72)
random.seed(31337)

# =====================================================================
# Appendix A : the DDIM step
# =====================================================================
def ddim(ab, abp, eta, x_t, eps_t):
    """One DDIM step, exactly as written in Appendix A.  ab = albar_t,
    abp = albar_{t-dt} (less noise, so abp > ab)."""
    sig2 = eta ** 2 * (1 - abp) / (1 - ab) * (1 - ab / abp)
    xhat = (x_t - math.sqrt(1 - ab) * eps_t) / math.sqrt(ab)
    mu = math.sqrt(abp) * xhat + math.sqrt(max(0.0, 1 - abp - sig2)) * eps_t
    a_t = math.sqrt(abp / ab)
    k_t = math.sqrt(abp * (1 - ab) / ab) - math.sqrt(max(0.0, 1 - abp - sig2))
    return mu, a_t, k_t, sig2


ok_mu, ok_pos, ok_rad = True, True, True
min_k = float("inf")
cases = 0
for _ in range(20000):
    ab = random.uniform(1e-4, 0.999)
    abp = random.uniform(ab, 0.99999)          # abp > ab
    if abp <= ab:
        continue
    eta = random.uniform(0.0, 1.0)
    x_t = random.uniform(-3, 3)
    e_t = random.uniform(-3, 3)
    mu, a_t, k_t, sig2 = ddim(ab, abp, eta, x_t, e_t)
    ok_mu = ok_mu and close(mu, a_t * x_t - k_t * e_t, 1e-9)
    ok_rad = ok_rad and (1 - abp - sig2) >= -1e-12
    ok_pos = ok_pos and k_t > 0
    min_k = min(min_k, k_t)
    cases += 1
check("A: mu = a_t x_t - k_t eps_theta with the stated a_t and k_t "
      "(%d random schedules)" % cases, ok_mu)
check("A: 1 - albar_{t-dt} - sigma_t^2 >= 0 for eta in [0,1]", ok_rad)
check("A: k_t > 0 whenever albar_{t-dt} > albar_t", ok_pos,
      "smallest k_t seen: %.3e" % min_k)

# the stated reason is sharp: reversing the ordering can make k_t <= 0
bad = 0
for _ in range(2000):
    abp = random.uniform(1e-3, 0.98)
    ab = random.uniform(abp, 0.999)            # now ab > abp, i.e. the wrong order
    _, _, k_t, _ = ddim(ab, abp, 0.0, 0.0, 0.0)
    if k_t <= 0:
        bad += 1
check("A: the condition albar_{t-dt} > albar_t is the right one "
      "(reversing it gives k_t <= 0)", bad > 0,
      "%d of 2000 reversed cases have k_t <= 0" % bad)

# eta = 1 reproduces the DDPM transition on the grid
ok_ddpm_m, ok_ddpm_v = True, True
for _ in range(5000):
    ab = random.uniform(1e-4, 0.995)
    abp = random.uniform(ab, 0.99999)
    if abp <= ab:
        continue
    x_t = random.uniform(-3, 3)
    e_t = random.uniform(-3, 3)
    mu, a_t, k_t, sig2 = ddim(ab, abp, 1.0, x_t, e_t)
    alpha = ab / abp                       # effective alpha of this grid
    beta = 1 - alpha                       # effective beta
    xhat = (x_t - math.sqrt(1 - ab) * e_t) / math.sqrt(ab)
    mu_ddpm = (math.sqrt(abp) * beta / (1 - ab) * xhat
               + math.sqrt(alpha) * (1 - abp) / (1 - ab) * x_t)
    var_ddpm = (1 - abp) / (1 - ab) * beta
    ok_ddpm_m = ok_ddpm_m and close(mu, mu_ddpm, 1e-8)
    ok_ddpm_v = ok_ddpm_v and close(sig2, var_ddpm, 1e-12)
check("A: eta_DDIM = 1 gives the DDPM posterior MEAN on the grid "
      "(alpha_eff = albar_t/albar_{t-dt})", ok_ddpm_m)
check("A: eta_DDIM = 1 gives the DDPM posterior VARIANCE on the grid", ok_ddpm_v)
_, _, _, s0 = ddim(0.3, 0.5, 0.0, 1.0, 1.0)
check("A: eta_DDIM = 0 gives sigma_t = 0 (deterministic step)", close(s0, 0.0, 1e-15))

# main.tex restricts the mu = a_t x_t - k_t eps_theta form to an UNCLIPPED clean
# prediction.  If xhat is clipped to [-1,1] the mean stops being linear in
# eps_theta, and on a saturated coordinate d mu / d eps_theta changes SIGN.
def ddim_clipped(ab, abp, eta, x_t, eps_t, lo=-1.0, hi=1.0):
    sig2 = eta ** 2 * (1 - abp) / (1 - ab) * (1 - ab / abp)
    xhat = (x_t - math.sqrt(1 - ab) * eps_t) / math.sqrt(ab)
    xhat = min(max(xhat, lo), hi)
    return math.sqrt(abp) * xhat + math.sqrt(max(0.0, 1 - abp - sig2)) * eps_t


ab, abp, eta, x_t = 0.2, 0.4, 0.6, 1.0
e_sat = -3.0                      # drives xhat well above +1, so the clip bites
mu_c, a_t, k_t, sig2 = ddim(ab, abp, eta, x_t, e_sat)
check("A: with a CLIPPED clean prediction mu is no longer a_t x_t - k_t eps_theta",
      abs(ddim_clipped(ab, abp, eta, x_t, e_sat) - (a_t * x_t - k_t * e_sat)) > 1e-3,
      "clipped %.5f vs linear form %.5f"
      % (ddim_clipped(ab, abp, eta, x_t, e_sat), a_t * x_t - k_t * e_sat))
h = 1e-6
d_clip = (ddim_clipped(ab, abp, eta, x_t, e_sat + h)
          - ddim_clipped(ab, abp, eta, x_t, e_sat - h)) / (2 * h)
check("A: on a saturated coordinate d mu/d eps_theta = +sqrt(1-ab'-sigma^2), "
      "opposite in sign to -k_t", d_clip * (-k_t) < 0,
      "clipped slope %.5f vs -k_t = %.5f" % (d_clip, -k_t))

# =====================================================================
# Appendix B : the SDE of Flow-GRPO
# =====================================================================
# algebraic identity eps = x_t + (1-t)(eps - x_0)
ok_id = True
for _ in range(2000):
    t = random.uniform(1e-3, 1 - 1e-3)
    x0 = random.uniform(-3, 3)
    e = random.uniform(-3, 3)
    xt = (1 - t) * x0 + t * e
    ok_id = ok_id and close(e, xt + (1 - t) * (e - x0), 1e-9)
check("B: eps = x_t + (1-t)(eps - x_0) identically", ok_id)
ok_x0 = all(close(x0, ((1 - t) * x0 + t * e) - t * (e - x0), 1e-9)
            for t, x0, e in [(random.uniform(1e-3, .999), random.uniform(-3, 3),
                              random.uniform(-3, 3)) for _ in range(2000)])
check("B: x_0 = x_t - t v  with v = eps - x_0  (used for xhat in (24))", ok_x0)

# Gaussian data law, so every conditional expectation is available in closed form
M0, S0 = 0.7, 0.6                 # x_0 ~ N(M0, S0^2)


def mu_t(t):
    return (1 - t) * M0


def Sig_t(t):
    return (1 - t) ** 2 * S0 ** 2 + t ** 2


def p_t(x, t):
    S = Sig_t(t)
    return math.exp(-(x - mu_t(t)) ** 2 / (2 * S)) / math.sqrt(2 * math.pi * S)


def Ex0(x, t):
    return M0 + (1 - t) * S0 ** 2 / Sig_t(t) * (x - mu_t(t))


def v(x, t):
    """E[eps - x_0 | x_t = x] = (x_t - E[x_0|x_t])/t."""
    return (x - Ex0(x, t)) / t


def Eeps(x, t):
    return (x - (1 - t) * Ex0(x, t)) / t


def score(x, t):
    return -(x - mu_t(t)) / Sig_t(t)


pts = [(0.4, 0.15), (-1.1, 0.5), (0.9, 0.8), (2.0, 0.33), (-0.2, 0.95)]
check("B: E[eps | x_t] = x_t + (1-t) v(x_t)",
      all(close(Eeps(x, t), x + (1 - t) * v(x, t), 1e-12) for x, t in pts))
check("B: grad_z log p_t(z) = -(z + (1-t) v(z))/t",
      all(close(score(x, t), -(x + (1 - t) * v(x, t)) / t, 1e-12) for x, t in pts))

# grad log p_t by finite differences of the true marginal density
ok_fd = True
for x, t in pts:
    h = 1e-5
    num = (math.log(p_t(x + h, t)) - math.log(p_t(x - h, t))) / (2 * h)
    ok_fd = ok_fd and close(num, score(x, t), 1e-6)
check("B: the score formula matches finite differences of log p_t", ok_fd)

# grad_z log p_t(z) = E[ grad_z log p(z|x_0) | x_t=z ] = -E[eps|x_t]/t
# checked by numerical integration over x_0
ok_tower = True
for x, t in pts:
    lo, hi, n = M0 - 12 * S0, M0 + 12 * S0, 200001
    hstep = (hi - lo) / (n - 1)
    num, den = 0.0, 0.0
    for i in range(n):
        x0 = lo + i * hstep
        w = 0.5 if i in (0, n - 1) else 1.0
        pr = math.exp(-(x0 - M0) ** 2 / (2 * S0 ** 2)) / math.sqrt(2 * math.pi * S0 ** 2)
        pk = math.exp(-(x - (1 - t) * x0) ** 2 / (2 * t ** 2)) / math.sqrt(2 * math.pi * t ** 2)
        g = -(x - (1 - t) * x0) / t ** 2            # grad_z log p(z|x_0)
        num += w * pr * pk * g * hstep
        den += w * pr * pk * hstep
    ok_tower = ok_tower and close(num / den, score(x, t), 1e-6)
check("B: grad_z log p_t(z) = E[grad_z log p(z|x_0) | x_t=z] (quadrature)", ok_tower)

# ----------------- Fokker-Planck: the SDE and the ODE agree
ETA_F = 0.7


def zeta(t):
    return ETA_F * math.sqrt(t / (1 - t))


def fp_residual(x, t, z):
    """partial_t p  +  partial_x(f p)  -  (z^2/2) partial_x^2 p,
    with f = v + z^2/2 * score.  z = 0 is the ODE continuity equation."""
    ht, hx = 1e-6, 1e-4
    dpdt = (p_t(x, t + ht) - p_t(x, t - ht)) / (2 * ht)

    def flux(xx):
        return (v(xx, t) + z ** 2 / 2 * score(xx, t)) * p_t(xx, t)

    dflux = (flux(x + hx) - flux(x - hx)) / (2 * hx)
    d2p = (p_t(x + hx, t) - 2 * p_t(x, t) + p_t(x - hx, t)) / hx ** 2
    return dpdt + dflux - z ** 2 / 2 * d2p


ok_ode = all(abs(fp_residual(x, t, 0.0)) < 1e-6 for x, t in pts)
ok_sde = all(abs(fp_residual(x, t, zeta(t))) < 1e-6 for x, t in pts)
check("B: the ODE dx = v dt satisfies the continuity equation for p_t", ok_ode,
      "max |residual| = %.2e" % max(abs(fp_residual(x, t, 0.0)) for x, t in pts))
check("B: the SDE dx = (v + z^2/2 grad log p)dt + z dB has the SAME "
      "Fokker-Planck equation", ok_sde,
      "max |residual| = %.2e" % max(abs(fp_residual(x, t, zeta(t))) for x, t in pts))

# ----------------- reverse-time Euler-Maruyama coefficients
ok_coef = True
for _ in range(3000):
    t = random.uniform(1e-2, 0.99)
    dt = random.uniform(1e-4, 0.05)
    z = random.uniform(0.0, 2.0)
    x = random.uniform(-3, 3)
    vv = random.uniform(-3, 3)
    sc = -(x + (1 - t) * vv) / t
    step = x - dt * (vv - z ** 2 / 2 * sc)                 # blog's reverse step
    a_t = 1 - z ** 2 * dt / (2 * t)
    k_t = dt * (1 + z ** 2 * (1 - t) / (2 * t))
    ok_coef = ok_coef and close(step, a_t * x - k_t * vv, 1e-9)
check("B: the reverse Euler-Maruyama step equals a_t x_t - k_t v_theta with "
      "a_t = 1 - z^2 dt/(2t), k_t = dt(1 + z^2(1-t)/(2t))", ok_coef)

ok_flow = True
for _ in range(2000):
    t = random.uniform(1e-2, 0.99)
    dt = random.uniform(1e-4, 0.05)
    z = zeta(t)
    k_t = dt * (1 + z ** 2 * (1 - t) / (2 * t))
    ok_flow = ok_flow and close(k_t, dt * (1 + ETA_F ** 2 / 2), 1e-9) and k_t > 0
check("B: zeta_t = etaF sqrt(t/(1-t))  =>  k_t = dt(1 + etaF^2/2) > 0", ok_flow)

# ----------------- the discretized reverse SDE reproduces the marginals p_t
def reverse_moments(n_steps, t_hi=0.9, t_lo=0.1):
    """Propagate (mean, variance) exactly through the discretized reverse SDE."""
    mu, S = mu_t(t_hi), Sig_t(t_hi)
    dt = (t_hi - t_lo) / n_steps
    t = t_hi
    for _ in range(n_steps):
        z = zeta(t)
        c1 = (v(1.0, t) - z ** 2 / 2 * score(1.0, t)) - \
             (v(0.0, t) - z ** 2 / 2 * score(0.0, t))      # slope (affine drift)
        c0 = v(0.0, t) - z ** 2 / 2 * score(0.0, t)
        mu = mu - dt * (c1 * mu + c0)
        S = (1 - dt * c1) ** 2 * S + z ** 2 * dt
        t -= dt
    return mu, S


errs = []
for n in (200, 400, 800, 1600):
    m, S = reverse_moments(n)
    errs.append(max(abs(m - mu_t(0.1)), abs(S - Sig_t(0.1))))
check("B: the reverse SDE reproduces the exact marginals p_t as dt -> 0",
      errs[-1] < 2e-3 and all(errs[i] > errs[i + 1] for i in range(len(errs) - 1)),
      "errors %s" % ["%.2e" % e for e in errs])
ratios = [errs[i] / errs[i + 1] for i in range(len(errs) - 1)]
check("B: the error decreases at first order in dt (Euler-Maruyama)",
      all(1.6 < r < 2.4 for r in ratios), "ratios %s" % ["%.2f" % r for r in ratios])
m, S = reverse_moments(1600)
check("B: target marginal at t=0.1 is matched",
      abs(m - mu_t(0.1)) < 2e-3 and abs(S - Sig_t(0.1)) < 2e-3,
      "mean %.6f vs %.6f, var %.6f vs %.6f" % (m, mu_t(0.1), S, Sig_t(0.1)))

print("-" * 72)
if FAILURES:
    print("FAILED checks: %d" % len(FAILURES))
    for f in FAILURES:
        print("   - " + f)
    raise SystemExit(1)
print("all checks passed")
raise SystemExit(0)
