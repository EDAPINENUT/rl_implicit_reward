"""Compute a one-step, hand-constructed example of Algorithms 2–4 and 7–8.

Run with python demo/lesson_data.py. Only PyTorch is needed. The inputs are
given, including the value predictions, the branch pair, and the observed
transition offsets. There is no network, training run or trajectory sampler.

For each method d[i] is the negative derivative of a single loss term ell[i]
with respect to its own predicted mean. The batch loss is mean(ell), so the
illustrative independent-output step is eta * d[i] / K. The extrapolation to
x_new holds x - mu fixed. It is an illustration, not a rollout prediction.
"""
import json
from math import sqrt
from pathlib import Path

import torch


def vec(values):
    return torch.tensor(values, dtype=torch.float64)


# The same standardized two-moons reward landscape as the article's diagrams.
# Only the two constants defining the coordinate system are needed here.
ORIGIN = vec([0.5003049969673157, 0.2497081309556961])
SCALE = 0.7064949870109558
PEAKS = (vec([[0, 1], [1, -0.5]]) - ORIGIN) / SCALE
HEIGHTS = vec([1.0, 0.5])
WIDTH = 0.5
LEVELS = 10

X = vec([[-0.72, 1.12], [-0.42, 1.30], [-1.30, 0.78], [-0.06, 0.50]])
XT = vec([[-0.80, 1.00], [-0.40, 1.20], [-1.00, 0.80], [-0.20, 0.60]])
MU = vec([[-0.90, 1.02], [-0.28, 1.14], [-1.12, 0.62], [-0.02, 0.73]])
OFFSET = vec([[0.15, 0.10], [-0.15, 0.15], [0.10, 0.20], [0.20, -0.10]])
V = vec([0.65, 0.50, 0.28, 0.38])       # given frozen value predictions
T = 0.5
S = 0.25
ETA_DDIM = 0.75
ETA_F = sqrt(1 / 8)
EPS = 1e-6
LR = 0.08


def reward(x):
    dist2 = (x[:, None] - PEAKS).square().sum(-1)
    smooth = (HEIGHTS * torch.exp(-dist2 / (2 * WIDTH**2))).sum(-1)
    return torch.floor(LEVELS * smooth) / LEVELS


def check(x, y):
    torch.testing.assert_close(x, y, atol=1e-12, rtol=1e-12)


def comparison():
    """Section 4.1, Eq. (25). Use the shared reference considered in 4.2."""
    r = reward(X)
    A = r - r.mean()
    xbar = X.mean(0)
    d = A[:, None] * (X - xbar)
    dbar = d.mean(0)
    K = len(X)
    I = torch.eye(K, dtype=X.dtype)
    U = torch.ones_like(I) / K
    check(A.sum(), vec(0.0))
    check(I @ d, d)
    check(U @ d, dbar.expand_as(d))
    check(dbar, (A[:, None] * X).mean(0))
    # Fix the four references at the same value at sampling time. Differentiate
    # the outer prediction only, exactly as in the stop-gradient form of (25).
    steps = {}
    for key, W in (("I", I), ("U", U)):
        mu = xbar.repeat(K,1).requires_grad_(True)
        weighted = (W[:,:,None] * A[None,:,None] * (X[None] - mu[:,None])).sum(1)
        loss = -(mu * weighted.detach()).sum(1).mean()
        grad, = torch.autograd.grad(loss, mu)
        check(-grad, (W @ d) / K)
        steps["step_" + key] = -LR * grad
        steps["next_" + key] = X - LR * grad
    check(steps["step_I"].mean(0), steps["step_U"].mean(0))
    return dict(x=X, r=r, A=A, rbar=r.mean(), xbar=xbar, d=d, dbar=dbar,
                I=I @ d, U=U @ d, W_I=I, W_U=U, lr=LR, **steps)


def coefficients(method):
    """Return alpha, beta and transition variance for mu_s = alpha*x_t - beta*v."""
    t, s = T, S
    if method == "dpok":                                    # Algorithm 3
        sigma = ETA_DDIM * (s / t) * sqrt(t**2 - ((1 - t) * s / (1 - s))**2)
        root = sqrt(s**2 - sigma**2)
        alpha = 1 - s + root
        beta = t * (1 - s) - (1 - t) * root
        var = sigma**2
    elif method == "flowgrpo":                             # Algorithm 4
        dt = t - s
        alpha = 1 - ETA_F**2 * dt / (2 * (1 - t))
        beta = (1 + ETA_F**2 / 2) * dt
        var = ETA_F**2 * t * dt / (1 - t)
    else:                                                   # Algorithms 7 and 8
        return 1.0, t, 0.0
    assert abs(var - 1 / 32) < 1e-14
    return alpha, beta, var


def lesson(method):
    assert method in ("dpok", "flowgrpo", "art", "fdfo")
    pair = method == "fdfo"
    samplewise = method in ("dpok", "flowgrpo")
    ids = [0, 3] if pair else [0, 1, 2, 3]
    labels = ["+", "−"] if pair else list("ABCD")
    x, xt, mu = X[ids], XT[ids], MU[ids]
    n, D = x.shape
    r = reward(x)
    rbar = r.mean()
    std = r.std(correction=0)
    alpha, b, var = coefficients(method)
    v = (alpha * xt - mu) / b
    check(alpha * xt - b * v, mu)
    xs = mu + OFFSET if samplewise else x
    A = r - rbar
    extra = {}
    if samplewise:
        if method == "dpok":
            A = r - V
            extra.update(V=V, eta_ddim=ETA_DDIM)
        else:
            A = (r - rbar) / (std + EPS)
            extra.update(eps=EPS, eta_F=ETA_F)
        delta = xs - mu

        def log_prob(pred):
            # Algorithm 2. Keep the observation fixed. Omit the Gaussian constant.
            return -(xs - pred).square().sum(-1) / (2 * var)

        def terms(pred):
            return -A.detach() * log_prob(pred)

        d = A[:, None] * delta / var
        extra.update(delta=delta, logp=log_prob(mu), norm2=delta.square().sum(-1))
    else:
        if method == "art":
            contrib = A[:, None] * (x - x.mean(0))
            C = contrib.mean(0)
            rms = C.square().mean().sqrt()
            G = C / rms if rms > 0 else torch.zeros_like(C)
            extra.update(C=C, rms=rms, G=G, contrib=contrib)
            signal, weight = G, 2 / D
            check(C, comparison()["dbar"])
        else:
            dr, dx = r[0] - r[1], x[0] - x[1]
            Z = dx.square().mean() + 4e-6
            H = dr * dx / Z
            extra.update(dr=dr, dx=dx, Z=Z, H=H)
            signal, weight = H, 2 / (D * T)
            check(A, vec([0.5 * dr, -0.5 * dr]))
            check(H, (4 / Z) * (A[:, None] * (x - x.mean(0))).mean(0))

        def terms(pred):
            return -weight * (pred * signal.detach()).sum(-1)

        d = weight * signal.expand_as(mu)
        extra.update(dot=(mu * signal).sum(-1))

    # Verify the individual directions (including zero off-diagonal entries)
    # and verify that the group mean introduces exactly one factor of 1/K.
    ell = terms(mu)
    jac = torch.autograd.functional.jacobian(terms, mu)
    diagonal = torch.eye(n, dtype=mu.dtype)[:, :, None]
    check(-jac, diagonal * d[None])
    probe = mu.clone().requires_grad_(True)
    grad, = torch.autograd.grad(terms(probe).mean(), probe)
    check(-grad, d / n)
    mu_new = mu - LR * grad
    update = mu_new - mu
    check(update, (LR / n) * d)
    ell_new = terms(mu_new)         # same observations, rewards and advantages
    assert ell_new.mean() < ell.mean()
    xs_new = mu_new + OFFSET if samplewise else x + update
    x_new = x + update              # explicit fixed-offset extrapolation
    check(xs_new - xs, update)
    check(x_new - x, update)
    r_new = reward(x_new)
    if samplewise:
        extra.update(logp_new=log_prob(mu_new))

    return dict(n=n, ids=ids, labels=labels, t=T, s=S if samplewise else 0.0,
                x=x, x_t=xt, x_s=xs, mu=mu, v=v, r=r, rbar=rbar, std=std,
                alpha=alpha, b=b, beta=b, sigma=sqrt(var), sigma2=var, A=A,
                ell=ell, L=ell.mean(), d=d, eta=LR, lr=LR, update=update,
                mu_new=mu_new, x_s_new=xs_new, x_new=x_new, r_new=r_new,
                rbar_new=r_new.mean(), ell_new=ell_new, L_new=ell_new.mean(),
                xbar=x.mean(0), peak=PEAKS[0], peaks=PEAKS, amplitudes=HEIGHTS,
                width=WIDTH, levels=LEVELS, **extra)


def main():
    data = {name: lesson(name) for name in ("dpok", "flowgrpo", "art", "fdfo")}
    check(reward(X), vec([0.9, 0.7, 0.4, 0.2]))
    for name, row in data.items():
        print(f"{name}  L = {row['L']:.6f}  L' = {row['L_new']:.6f}")
    data["compare"] = comparison()
    target = Path(__file__).with_suffix(".json")
    target.write_text(json.dumps(data, default=torch.Tensor.tolist, allow_nan=False,
                                 indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
