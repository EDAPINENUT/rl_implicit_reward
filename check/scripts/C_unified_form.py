#!/usr/bin/env python3
"""Agent C -- Section 4.1 of blog.md.

Checks, independently re-derived:
  (a) the loss L_W = -(1/K) sum_i <f_i, sg(d_i)> has gradient -g(W);
  (b) each row of the table of Section 4.1 reproduces the sampling-time
      gradient given earlier in the blog:
        DPOK (13), Flow-GRPO (16), Gaussian location (21), FDFO (26),
        ART (26) with m_i = 1;
  (c) the reference point cancels in the last three rows, and does *not*
      cancel for the W = I rows even when the advantages sum to zero;
  (d) the local-centering identity (28) and its two specialisations;
  (e) adding the losses (27) of N time steps reproduces the Monte Carlo
      estimate of (12) (Section 4.1 and pitfall-checklist item 9).

Arithmetic is exact (fractions.Fraction) except where a square root is
unavoidable (ART's RMS), where floats with a 1e-12 tolerance are used.
Standard library only.  Run:  python3 C_unified_form.py
"""

import random
import sys
from fractions import Fraction as F

random.seed(20261214)

FAILED = 0


def check(name, ok):
    global FAILED
    print(("PASS  " if ok else "FAIL  ") + name)
    if not ok:
        FAILED += 1


# ---------------------------------------------------------------- linear algebra
def tr(A):
    return [list(col) for col in zip(*A)]


def mv(A, x):
    return [sum(a * b for a, b in zip(row, x)) for row in A]


def vadd(a, b):
    return [x + y for x, y in zip(a, b)]


def vsub(a, b):
    return [x - y for x, y in zip(a, b)]


def smul(s, a):
    return [s * x for x in a]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def veq(a, b):
    return all(x == y for x, y in zip(a, b))


def vclose(a, b, tol=1e-12):
    return all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


def zeros(n):
    return [F(0)] * n


def inv(A):
    """Exact inverse of a square Fraction matrix (Gauss-Jordan)."""
    n = len(A)
    M = [list(A[i]) + [F(1) if i == j else F(0) for j in range(n)] for i in range(n)]
    for c in range(n):
        piv = next(r for r in range(c, n) if M[r][c] != 0)
        M[c], M[piv] = M[piv], M[c]
        pv = M[c][c]
        M[c] = [x / pv for x in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [row[n:] for row in M]


def rnd():
    return F(random.randint(-9, 9), random.randint(1, 5))


def rmat(n, m):
    return [[rnd() for _ in range(m)] for _ in range(n)]


def rvec(n):
    return [rnd() for _ in range(n)]


P, D, K = 4, 3, 3  # parameters, output dimension, samples


def g_of_W(W, Js, Ts, A, Y, xi):
    """g(W) of Eq. (27): J_i are D x P Jacobians, T_i are D x D matrices,
    A[j] scalars, Y[j] in R^D observations, xi[i] in R^D reference points."""
    n = len(Js)
    out = zeros(P)
    for i in range(n):
        s = zeros(D)
        for j in range(len(A)):
            s = vadd(s, smul(W[i][j] * A[j], vsub(Y[j], xi[i])))
        d_i = mv(Ts[i], s)
        out = vadd(out, mv(tr(Js[i]), d_i))
    return smul(F(1, n), out)


ident = lambda n: [[F(1) if i == j else F(0) for j in range(n)] for i in range(n)]
I_D = ident(D)
W_I = ident(K)
W_P = [[F(1, K)] * K for _ in range(K)]

print("=" * 72)
print("Section 4.1 -- unified form (27), its loss, the table, and (28)")
print("=" * 72)

# ---------------------------------------------------------------- (a) sign of grad L_W
# f_{i,theta} = M_i theta (so J_i = M_i, exactly).  L_W is linear in theta, so
# the exact finite difference equals the gradient.
Ms = [rmat(D, P) for _ in range(K)]
ds = [rvec(D) for _ in range(K)]
theta = rvec(P)


def L_W(th):
    return -F(1, K) * sum(dot(mv(Ms[i], th), ds[i]) for i in range(K))


grad = [L_W(vadd(theta, [F(1) if k == q else F(0) for q in range(P)])) - L_W(theta)
        for k in range(P)]
gW = smul(F(1, K), [sum(x) for x in zip(*[mv(tr(Ms[i]), ds[i]) for i in range(K)])])
check("(27) loss: -grad L_W == g(W)  [L_W = -(1/K) sum_i <f_i, sg(d_i)>]",
      veq(smul(F(-1), grad), gW))
check("(27) loss: grad L_W itself equals -g(W), not +g(W)",
      veq(grad, smul(F(-1), gW)) and not veq(grad, gW))

# ---------------------------------------------------------------- (b) DPOK row
k_t, sig2 = F(3, 7), F(2, 5)                       # k_t > 0, sigma_t^2 > 0
Jeps = [rmat(D, P) for _ in range(K)]              # J_eps at the state of sample i
Jmu = [[[-k_t * e for e in row] for row in Je] for Je in Jeps]   # J_mu = -k_t J_eps
mu = [rvec(D) for _ in range(K)]                   # mu_theta(x_{i,t}) = reference point
y = [rvec(D) for _ in range(K)]                    # y_j = x_{j,t-dt}
r = rvec(K)
V = rvec(K)                                        # V_omega(x_{j,t})
A_dpok = [r[j] - V[j] for j in range(K)]

# Eq. (13): phi_t = -(k_t/sigma_t^2) J_v^T (y - mu);  Chapter 2 update = (1/K) sum A_i phi_i
phi = [smul(-k_t / sig2, mv(tr(Jeps[i]), vsub(y[i], mu[i]))) for i in range(K)]
g_ch2 = smul(F(1, K), [sum(x) for x in zip(*[smul(A_dpok[i], phi[i]) for i in range(K)])])
g_row = g_of_W(W_I, Jmu, [[[e / sig2 for e in row] for row in I_D]] * K,
               A_dpok, y, mu)
check("DPOK row (f=mu, y=x_{t-dt}, W=I, A=r-V, factor 1/sigma^2) == (1/K) sum_i A_i phi_i of (13)",
      veq(g_ch2, g_row))

# ---------------------------------------------------------------- (b) Flow-GRPO row
Jv = [rmat(D, P) for _ in range(K)]
Jmu_f = [[[-k_t * e for e in row] for row in J] for J in Jv]
s_scale = F(7, 4)                                   # stand-in for std(r) > 0 (a group constant)
rbar = sum(r) / K
A_fg = [(r[j] - rbar) / s_scale for j in range(K)]
phi_f = [smul(-k_t / sig2, mv(tr(Jv[i]), vsub(y[i], mu[i]))) for i in range(K)]
g_ch2_f = smul(F(1, K), [sum(x) for x in zip(*[smul(A_fg[i], phi_f[i]) for i in range(K)])])
g_row_f = g_of_W(W_I, Jmu_f, [[[e / sig2 for e in row] for row in I_D]] * K,
                 A_fg, y, mu)
check("Flow-GRPO row == (1/K) sum_i A_i phi_i of (16) with A_i=(r_i-rbar)/std",
      veq(g_ch2_f, g_row_f))

# ---------------------------------------------------------------- (b) Gaussian location row
Amat = rmat(D, D)
Sigma = [[sum(Amat[i][k] * Amat[j][k] for k in range(D)) + (F(1) if i == j else F(0))
          for j in range(D)] for i in range(D)]
Sinv = inv(Sigma)
Jmu_g = rmat(D, P)
mu_star = rvec(D)
x = [rvec(D) for _ in range(K)]
b_loo = [sum(r[j] for j in range(K) if j != i) / (K - 1) for i in range(K)]
A_loo = [r[i] - b_loo[i] for i in range(K)]
check("LOO advantages sum to zero", sum(A_loo) == 0)
# Eq. (21): ghat = J^T Sigma^{-1} (1/K) sum_i A_i (x_i - mu_star)
s21 = zeros(D)
for i in range(K):
    s21 = vadd(s21, smul(A_loo[i], vsub(x[i], mu_star)))
g21 = mv(tr(Jmu_g), mv(Sinv, smul(F(1, K), s21)))
# row: n = 1, W = all entries 1/K, T = Sigma^{-1}
g_row_g = g_of_W([[F(1, K)] * K], [Jmu_g], [Sinv], A_loo, x, [mu_star])
check("Gaussian-location row (one output, W=1/K, A=r-b_{-j}, T=Sigma^{-1}) == ghat of (21)",
      veq(g21, g_row_g))
# row as written in Section 4.1: f_i = mu_theta for every i, W = P
g_row_k = g_of_W(W_P, [Jmu_g] * K, [Sinv] * K, A_loo, x, [mu_star] * K)
g_row_k_I = g_of_W(W_I, [Jmu_g] * K, [Sinv] * K, A_loo, x, [mu_star] * K)
check("Gaussian-location row (f_i = mu_theta for every i, W = P) == ghat of (21), and W = I gives the same",
      veq(g21, g_row_k) and veq(g21, g_row_k_I))
# Eq. (21) second equality: equals the unbiased covariance Chat
xbar = smul(F(1, K), [sum(c) for c in zip(*x)])
Chat = zeros(D)
for i in range(K):
    Chat = vadd(Chat, smul(r[i] - rbar, vsub(x[i], xbar)))
Chat = smul(F(1, K - 1), Chat)
check("LOO advantages: (1/K) sum_i A_i (x_i - mu_star) == Chat of (21)",
      veq(smul(F(1, K), s21), Chat))

# ---------------------------------------------------------------- (b) FDFO row
t = F(2, 3)
xp, xm = rvec(D), rvec(D)
rp, rm = F(5, 2), F(1, 3)
dx, dr = vsub(xp, xm), rp - rm
nrm2 = dot(dx, dx)
H = smul(dr / (nrm2 / D), dx)                       # Eq. (26)
Jx = [rmat(D, P) for _ in range(2)]                 # J_xhat of the two branches
# Eq. (26): -grad l = (2/(D t)) J^T H   (per branch)
g27 = smul(F(1, 2), [sum(c) for c in zip(*[mv(tr(Jx[q]), smul(F(2, D * 1) / t, H))
                                           for q in range(2)])])
# row: W = 1/2 on both members of the pair, A_j = r_j - pair mean, T = 8 I /(D t RMS(dx)^2)
rms2 = nrm2 / D
T_fd = [[(F(8) / (D * t * rms2)) * e for e in row] for row in I_D]
A_pair = [rp - (rp + rm) / 2, rm - (rp + rm) / 2]
g_row_fd = g_of_W([[F(1, 2), F(1, 2)], [F(1, 2), F(1, 2)]], Jx, [T_fd, T_fd],
                  A_pair, [xp, xm], [rvec(D), rvec(D)])   # arbitrary reference points
check("FDFO row (W=1/2 pair, A=r-pair mean, T=8I/(D t RMS(dx)^2)) == (2/(Dt)) J^T H of (26)",
      veq(g27, g_row_fd))
check("FDFO: sum_j w_ij A_j (x_j - xi) == Delta r Delta x / 4 = C_2",
      veq(smul(F(1, 2), [A_pair[0] * xp[c] + A_pair[1] * xm[c] for c in range(D)]),
          smul(dr / 4, dx)))

# ---------------------------------------------------------------- (b) ART row
A_art = [r[j] - rbar for j in range(K)]
C_bar = zeros(D)
for j in range(K):
    C_bar = vadd(C_bar, smul(A_art[j], vsub(x[j], xbar)))
C_bar = smul(F(1, K), C_bar)
xi_art = [rvec(D) for _ in range(K)]                # sg(xhat_theta(x_{i,t})), all different
inner = []
for i in range(K):
    s = zeros(D)
    for j in range(K):
        s = vadd(s, smul(F(1, K) * A_art[j], vsub(x[j], xi_art[i])))
    inner.append(s)
check("ART: sum_j (1/K) A_j (x_j - xi_i) == C_bar for every i (reference point cancels)",
      all(veq(s, C_bar) for s in inner))
rmsC = (sum(float(c) ** 2 for c in C_bar) ** 0.5) / (D ** 0.5)
G = [float(c) / rmsC for c in C_bar]
d_art_row = [float(F(2) / (D * 1)) / rmsC * float(c) for c in C_bar]   # T_i C_bar, T=2/(D RMS)
d_art_30 = [2.0 / D * gg for gg in G]                                # (2/D) G from (26)
check("ART row T_i = 2I/(D RMS(C_bar)) gives d_i = (2/D) G, i.e. -grad of (26) with m_i=1",
      vclose(d_art_row, d_art_30))

# ---------------------------------------------------------------- (c) reference point
# last three rows: changing xi leaves the direction unchanged
def direction(W, A, Y, xi_i):
    s = zeros(D)
    for j in range(len(A)):
        s = vadd(s, smul(W[j] * A[j], vsub(Y[j], xi_i)))
    return s


xi1, xi2 = rvec(D), rvec(D)
check("reference point cancels: Gaussian row (A = r - b_{-j}, uniform W)",
      veq(direction([F(1, K)] * K, A_loo, x, xi1), direction([F(1, K)] * K, A_loo, x, xi2)))
check("reference point cancels: ART row (A = r - rbar, uniform W)",
      veq(direction([F(1, K)] * K, A_art, x, xi1), direction([F(1, K)] * K, A_art, x, xi2)))
check("reference point cancels: FDFO row (A = r - pair mean, W = 1/2 on the pair)",
      veq(direction([F(1, 2), F(1, 2)], A_pair, [xp, xm], xi1),
          direction([F(1, 2), F(1, 2)], A_pair, [xp, xm], xi2)))
# Flow-GRPO: advantages also sum to zero, but with W = I the reference point does NOT cancel
check("counter-case: Flow-GRPO advantages sum to zero but W=I keeps the reference point",
      sum(A_fg) == 0 and
      not veq(direction([F(1) if j == 0 else F(0) for j in range(K)], A_fg, y, xi1),
              direction([F(1) if j == 0 else F(0) for j in range(K)], A_fg, y, xi2)))

# ---------------------------------------------------------------- (d) local centering (28)
Wrand = []
for i in range(K):
    w = [F(abs(random.randint(1, 9))) for _ in range(K)]
    tot = sum(w)
    Wrand.append([e / tot for e in w])
ok32 = True
for i in range(K):
    lhs = direction(Wrand[i], A_art, x, xi_art[i])
    Abar = sum(Wrand[i][j] * A_art[j] for j in range(K))
    ybar = zeros(D)
    for j in range(K):
        ybar = vadd(ybar, smul(Wrand[i][j], x[j]))
    cov = zeros(D)
    for j in range(K):
        cov = vadd(cov, smul(Wrand[i][j] * (A_art[j] - Abar), vsub(x[j], ybar)))
    rhs = vadd(cov, smul(Abar, vsub(ybar, xi_art[i])))
    ok32 = ok32 and veq(lhs, rhs)
check("(28) local-centering identity holds for a random row-stochastic W", ok32)

# W = I: covariance term is zero, everything is A_i (y_i - xi_i)
okI = True
for i in range(K):
    w = [F(1) if j == i else F(0) for j in range(K)]
    Abar = sum(w[j] * A_art[j] for j in range(K))
    ybar = [sum(w[j] * x[j][c] for j in range(K)) for c in range(D)]
    cov = zeros(D)
    for j in range(K):
        cov = vadd(cov, smul(w[j] * (A_art[j] - Abar), vsub(x[j], ybar)))
    okI = okI and veq(cov, zeros(D)) and \
        veq(smul(Abar, vsub(ybar, xi_art[i])), smul(A_art[i], vsub(x[i], xi_art[i])))
check("(28) with W=I: covariance term vanishes, second term = A_i (y_i - sg(f_i))", okI)

# uniform W + centered advantages: second term vanishes, first term = C_bar
okU = True
for i in range(K):
    Abar = sum(F(1, K) * A_art[j] for j in range(K))
    ybar = xbar
    cov = zeros(D)
    for j in range(K):
        cov = vadd(cov, smul(F(1, K) * (A_art[j] - Abar), vsub(x[j], ybar)))
    okU = okU and Abar == 0 and veq(cov, C_bar)
check("(28) with uniform W and centered advantages: Abar_i=0 and the covariance is C_bar", okU)

# ---------------------------------------------------------------- (e) N time steps
N = 2
Js_multi, Ts_multi, dirs = [], [], []
g_mc = zeros(P)          # Monte Carlo estimate of (12): (1/K) sum_i sum_t A phi
for step in range(N):
    Je = [rmat(D, P) for _ in range(K)]
    yy = [rvec(D) for _ in range(K)]
    mm = [rvec(D) for _ in range(K)]
    for i in range(K):
        ph = smul(-k_t / sig2, mv(tr(Je[i]), vsub(yy[i], mm[i])))
        g_mc = vadd(g_mc, smul(F(1, K) * A_dpok[i], ph))
        Js_multi.append([[-k_t * e for e in row] for row in Je[i]])
        Ts_multi.append([[e / sig2 for e in row] for row in I_D])
        dirs.append((A_dpok[i], yy[i], mm[i]))
g_unified = zeros(P)
for idx, (a, yy_i, mm_i) in enumerate(dirs):
    d_i = mv(Ts_multi[idx], smul(a, vsub(yy_i, mm_i)))
    g_unified = vadd(g_unified, mv(tr(Js_multi[idx]), d_i))
g_unified = smul(F(1, K), g_unified)                # (27) per time step; the N losses are added
check("with N time steps, adding the losses (27) of the steps gives the MC estimate of (12)",
      veq(g_unified, g_mc))

print()
print("failed checks:", FAILED)
sys.exit(1 if FAILED else 0)
