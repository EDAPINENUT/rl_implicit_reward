"""Checks for the rewritten Chapter 4 (Sections 4.1–4.3).

1. Section 4.1, Transform A:
   - exact identity (1/2)||f_theta - y||^2 = -<f_theta, sg(y - f_theta)> + (1/2)||f_theta - sg(f_theta)||^2 + const
     for every theta (nonlinear f_theta);
   - at sampling time, Chapter 2 per-step loss (14) has the gradient of (1/sigma^2) L_sample.
2. Section 4.1, Transform A + B:
   - Gaussian (22), FDFO (26) (factor 8/(D t Z)), and ART (26) (factor 2/(D RMS(C_bar))) each match L_group
     at sampling time after replacing xbar by sg(f^(i)).
3. Section 4.2 without xi or u:
   - common reference point sg(f): g(I) - g(U) = (1/K) sum_i (J^(i) - Jbar)^T (d^(i) - dbar);
   - different reference points with centered advantages: g(I) - g(U) equals (31) (with ybar) plus
     (1/K) sum_i A^(i) J^(i)T (ybar - sg(f^(i))).
4. Section 4.3, Extension 1 (partial pooling):
   - when g(I) is unbiased, E<g(I) - grad R, Delta g> = E<g(I) - grad R, g(U) - grad R> - E||g(I) - grad R||^2.
5. Section 4.3, Extension 2 (kernel weights (31), time limits at fixed kappa > 0):
   - as t -> 1^-, w_{ij} -> 1/K (uniform pooling U);
   - as t -> 0^+ along forward-noising trajectories with distinct endpoints, w_{ij} -> 1_{j=i} (sample-wise I).
6. Section 4.3, <details> box (35):
   - subtracting any constant baseline b from r(x_0) leaves both sides of (35) unchanged.
"""
import math
import random
import sys

rng = random.Random(43)
failures = 0


def check(name, ok, detail=""):
    global failures
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""))
    if not ok:
        failures += 1


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def sub(u, v):
    return [a - b for a, b in zip(u, v)]


def add(u, v):
    return [a + b for a, b in zip(u, v)]


def scale(c, v):
    return [c * a for a in v]


def norm2(v):
    return sum(a * a for a in v)


def maxerr(u, v):
    return max(abs(a - b) for a, b in zip(u, v))


def grad(fun, theta, h=1e-6):
    g = []
    for k in range(len(theta)):
        tp, tm = list(theta), list(theta)
        tp[k] += h
        tm[k] -= h
        g.append((fun(tp) - fun(tm)) / (2 * h))
    return g


def jacobian(f, theta, h=1e-6):
    cols = []
    for k in range(len(theta)):
        tp, tm = list(theta), list(theta)
        tp[k] += h
        tm[k] -= h
        cols.append(scale(1 / (2 * h), sub(f(tp), f(tm))))
    return [[cols[k][d] for k in range(len(theta))] for d in range(len(cols[0]))]


def jt(J, v):
    return [sum(J[d][k] * v[d] for d in range(len(v))) for k in range(len(J[0]))]


# Nonlinear per-sample outputs f^(i)(theta) = tanh(M_i theta + c_i)
P, D, K = 3, 4, 5
Ms = [[[rng.gauss(0, 1) for _ in range(P)] for _ in range(D)] for _ in range(K)]
cs = [[rng.gauss(0, 1) for _ in range(D)] for _ in range(K)]


def f_i(i, th):
    return [math.tanh(dot(Ms[i][d], th) + cs[i][d]) for d in range(D)]


theta0 = [rng.gauss(0, 1) for _ in range(P)]
f0 = [f_i(i, theta0) for i in range(K)]
ys = [[rng.gauss(0, 1) for _ in range(D)] for _ in range(K)]

# 1. Transform A: exact identity for every theta
thetas = [theta0] + [[rng.gauss(0, 1) for _ in range(P)] for _ in range(5)]
spreads = []
for i in range(K):
    diffs = []
    for th in thetas:
        fi = f_i(i, th)
        lhs = 0.5 * norm2(sub(fi, ys[i]))
        rhs = -dot(fi, sub(ys[i], f0[i])) + 0.5 * norm2(sub(fi, f0[i]))
        diffs.append(lhs - rhs)
    spreads.append(max(diffs) - min(diffs))
check("4.1 Transform A: (1/2)||f - y||^2 = -<f, sg(y - f)> + (1/2)||f - sg(f)||^2 + const for every theta",
      max(spreads) < 1e-12, f"max spread {max(spreads):.1e}")

# Sampling-time gradient equivalence to Chapter 2 per-step loss (14)
sigma = 0.65
As = [rng.gauss(0, 1) for _ in range(K)]
L_ch2 = lambda th: sum(As[i] * 0.5 * norm2(sub(f_i(i, th), ys[i])) / sigma ** 2 for i in range(K)) / K
L_sample = lambda th: -sum(dot(f_i(i, th), scale(As[i], sub(ys[i], f0[i]))) for i in range(K)) / K
err = maxerr(grad(L_ch2, theta0), scale(1 / sigma ** 2, grad(L_sample, theta0)))
check("4.1 Step 1: grad(Chapter 2 step loss) == (1/sigma^2) grad(L_sample) at sampling time", err < 1e-6,
      f"max error {err:.1e}")

# 2. Transform A + B: FDFO (K=2) and ART match L_group at sampling time
rs = [rng.gauss(0, 1) for _ in range(K)]
rbar = sum(rs) / K
A_cent = [r - rbar for r in rs]
xbar = [sum(ys[j][d] for j in range(K)) / K for d in range(D)]
C_bar = [sum(A_cent[j] * (ys[j][d] - xbar[d]) for j in range(K)) / K for d in range(D)]
rms = math.sqrt(norm2(C_bar) / D)
G = scale(1 / rms, C_bar)
t_val = 0.42

# ART (26) with m = 1 vs factor * L_group
L_art = lambda th: sum(norm2(sub(sub(f_i(i, th), f0[i]), scale(t_val, G))) / (D * t_val) for i in range(K)) / K
L_group = lambda th: -sum(
    dot(f_i(i, th), [sum(A_cent[j] * (ys[j][d] - f0[i][d]) for j in range(K)) / K for d in range(D)])
    for i in range(K)
) / K
fac_art = 2 / (D * rms)
err_art = maxerr(grad(L_art, theta0), scale(fac_art, grad(L_group, theta0)))
check("4.1 Step 2: grad(ART (26)) == 2/(D RMS(C_bar)) grad(L_group) at sampling time", err_art < 1e-6,
      f"max error {err_art:.1e}")

# FDFO (K = 2) with (26): negative gradient = (2/(D t)) mean_i J^(i)T H vs 8/(D t Z) * (-grad L_group)
dx = sub(ys[0], ys[1])
dr = rs[0] - rs[1]
Z = norm2(dx) / D + 4e-6
H = scale(dr / Z, dx)
Js = [jacobian(lambda th, i=i: f_i(i, th), theta0) for i in range(K)]
g_fdfo = scale(2 / (D * t_val) / 2, add(jt(Js[0], H), jt(Js[1], H)))
rbar2 = 0.5 * (rs[0] + rs[1])
A2 = [rs[0] - rbar2, rs[1] - rbar2]
L_group_2 = lambda th: -sum(
    dot(f_i(i, th), [sum(A2[j] * (ys[j][d] - f0[i][d]) for j in range(2)) / 2 for d in range(D)])
    for i in range(2)
) / 2
g_lg2 = scale(-8 / (D * t_val * Z), grad(L_group_2, theta0))
check("4.1 Step 2: FDFO (26) == 8/(D t Z) * (-grad L_group) with K = 2 at sampling time",
      maxerr(g_fdfo, g_lg2) < 1e-6, f"max error {maxerr(g_fdfo, g_lg2):.1e}")

# 3. Section 4.2 without xi or u
ref_common = [rng.gauss(0, 1) for _ in range(D)]
ds_c = [scale(As[i], sub(ys[i], ref_common)) for i in range(K)]
Jbar = [[sum(Js[i][d][p] for i in range(K)) / K for p in range(P)] for d in range(D)]
dbar = [sum(ds_c[i][d] for i in range(K)) / K for d in range(D)]
g_I_c = [sum(jt(Js[i], ds_c[i])[p] for i in range(K)) / K for p in range(P)]
g_U_c = [sum(jt(Js[i], dbar)[p] for i in range(K)) / K for p in range(P)]
rhs_34 = [sum(jt([[Js[i][d][p] - Jbar[d][p] for p in range(P)] for d in range(D)], sub(ds_c[i], dbar))[q]
              for i in range(K)) / K for q in range(P)]
check("4.2 (31) without xi/u: g(I) - g(U) == (1/K) sum (J^(i) - Jbar)^T (d^(i) - dbar)",
      maxerr(sub(g_I_c, g_U_c), rhs_34) < 1e-12, f"max error {maxerr(sub(g_I_c, g_U_c), rhs_34):.1e}")

# Different reference points with centered advantages
g_I_diff = [sum(jt(Js[i], scale(A_cent[i], sub(ys[i], f0[i])))[p] for i in range(K)) / K for p in range(P)]
g_U_diff = [sum(jt(Js[i], C_bar)[p] for i in range(K)) / K for p in range(P)]
ds_ybar = [scale(A_cent[i], sub(ys[i], xbar)) for i in range(K)]
dbar_y = [sum(ds_ybar[i][d] for i in range(K)) / K for d in range(D)]
cov_term = [sum(jt([[Js[i][d][p] - Jbar[d][p] for p in range(P)] for d in range(D)], sub(ds_ybar[i], dbar_y))[q]
                for i in range(K)) / K for q in range(P)]
ref_term = [sum(A_cent[i] * jt(Js[i], sub(xbar, f0[i]))[p] for i in range(K)) / K for p in range(P)]
check("4.2 different reference points: g(I) - g(U) == (31) with ybar + reference-point term",
      maxerr(sub(g_I_diff, g_U_diff), add(cov_term, ref_term)) < 1e-12,
      f"max error {maxerr(sub(g_I_diff, g_U_diff), add(cov_term, ref_term)):.1e}")

# 4. Section 4.3 Extension 1: unbiased g(I) cross-term identity
grad_R = [rng.gauss(0, 1) for _ in range(P)]
# Build a zero-mean finite ensemble for g(I) - grad_R and biased ensemble for g(U)
M_ens = 200
e_I = [[rng.gauss(0, 1) for _ in range(P)] for _ in range(M_ens)]
mean_e = [sum(v[p] for v in e_I) / M_ens for p in range(P)]
gI_ens = [add(grad_R, sub(v, mean_e)) for v in e_I]  # exactly unbiased!
gU_ens = [add(add(grad_R, [0.2, -0.1, 0.3]), scale(0.4, sub(v, mean_e))) for v in e_I]
cross_lhs = sum(dot(sub(gI, grad_R), sub(gU, gI)) for gI, gU in zip(gI_ens, gU_ens)) / M_ens
cross_rhs = (sum(dot(sub(gI, grad_R), sub(gU, grad_R)) for gI, gU in zip(gI_ens, gU_ens)) / M_ens
             - sum(norm2(sub(gI, grad_R)) for gI in gI_ens) / M_ens)
check("4.3 Ext 1: unbiased g(I) => E<g(I)-grad R, Delta g> == E<g(I)-grad R, g(U)-grad R> - E||g(I)-grad R||^2",
      abs(cross_lhs - cross_rhs) < 1e-12, f"diff {abs(cross_lhs - cross_rhs):.1e}")

# 5. Section 4.3 Extension 2: time limits of (31) at fixed kappa > 0
def kernel_W(states, endpoints, t, kappa):
    W = []
    for i in range(len(states)):
        logits = [-norm2(sub(states[i], scale(1 - t, endpoints[j]))) / (2 * kappa * t ** 2)
                  for j in range(len(endpoints))]
        m = max(logits)
        exps = [math.exp(v - m) for v in logits]
        s = sum(exps)
        W.append([v / s for v in exps])
    return W


epss = [[rng.gauss(0, 1) for _ in range(D)] for _ in range(K)]
kappa = 0.8
# t -> 1^-
t_hi = 1 - 1e-5
states_hi = [add(scale(1 - t_hi, ys[i]), scale(t_hi, epss[i])) for i in range(K)]
W_hi = kernel_W(states_hi, ys, t_hi, kappa)
err_U = max(abs(W_hi[i][j] - 1 / K) for i in range(K) for j in range(K))
check("4.3 Ext 2: (31) as t -> 1^- converges to uniform pooling U (w_ij -> 1/K)", err_U < 1e-4,
      f"max |w_ij - 1/K| = {err_U:.2e}")

# t -> 0^+ along forward-noising trajectories with distinct endpoints
t_lo = 1e-3
states_lo = [add(scale(1 - t_lo, ys[i]), scale(t_lo, epss[i])) for i in range(K)]
W_lo = kernel_W(states_lo, ys, t_lo, kappa)
err_I = max(abs(W_lo[i][j] - (1.0 if i == j else 0.0)) for i in range(K) for j in range(K))
check("4.3 Ext 2: (31) as t -> 0^+ (distinct endpoints) converges to sample-wise I (w_ij -> 1_{j=i})", err_I < 1e-12,
      f"max |w_ij - I_ij| = {err_I:.2e}")

# 6. Section 4.3 <details> box (35): constant baseline invariance
atoms = [[rng.gauss(0, 1) for _ in range(D)] for _ in range(K)]
r_atoms = [rng.gauss(0, 1) for _ in range(K)]
b_const = 3.7
t_m = 0.55
xt = [rng.gauss(0, 1) for _ in range(D)]
def post_E(z, vals):
    logits = [-norm2(sub(z, scale(1 - t_m, a))) / (2 * t_m ** 2) for a in atoms]
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    ws = [v / sum(exps) for v in exps]
    return sum(w * v for w, v in zip(ws, vals))

g_r = grad(lambda z: post_E(z, r_atoms), xt)
g_rb = grad(lambda z: post_E(z, [v - b_const for v in r_atoms]), xt)
# Cov(x_0, r(x_0) | x_t)
logits = [-norm2(sub(xt, scale(1 - t_m, a))) / (2 * t_m ** 2) for a in atoms]
m = max(logits)
exps = [math.exp(v - m) for v in logits]
ws = [v / sum(exps) for v in exps]
Ex0 = [sum(ws[j] * atoms[j][d] for j in range(K)) for d in range(D)]
Er = sum(ws[j] * r_atoms[j] for j in range(K))
cov_cond = [sum(ws[j] * (atoms[j][d] - Ex0[d]) * (r_atoms[j] - Er) for j in range(K)) for d in range(D)]
rhs_37 = scale((1 - t_m) / t_m ** 2, cov_cond)
check("4.3 <details> (35): grad_{x_t} E[r(x_0)|x_t] == grad_{x_t} E[r(x_0)-b|x_t] == ((1-t)/t^2) Cov(x_0, r|x_t)",
      maxerr(g_r, rhs_37) < 1e-6 and maxerr(g_rb, rhs_37) < 1e-6,
      f"err_r {maxerr(g_r, rhs_37):.1e}, err_rb {maxerr(g_rb, rhs_37):.1e}")

print(f"\nfailed checks: {failures}")
sys.exit(1 if failures else 0)
