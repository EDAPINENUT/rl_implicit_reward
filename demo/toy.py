"""Toy experiments for the post: everything the figures and animations call.

Sections, in order: utilities, configs, data, the velocity network, the rewards, the samplers, the metrics, the
base model, the RL trainers of Chapters 2-4, the training driver, and the figures and animations.

    python demo/toy.py base                     # pretrain the flow model on two moons
    python demo/toy.py run --method flowgrpo    # one RL run
    python demo/toy.py all                      # base, every run and every figure
    python demo/toy.py figures                  # redraw the figures from the stored runs

Everything runs on CPU. Run artifacts go to demo/artifacts/, figures and animations to materials/.
"""
import argparse
import copy
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

ROOT_ = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT_ / "artifacts" / "mpl"))
(ROOT_ / "artifacts" / "mpl").mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

os.environ.setdefault("OMP_NUM_THREADS", "4")
torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MATERIALS = ROOT.parent / "materials"
DIM = 2


# ====================================================================================================
# utilities
# ====================================================================================================
def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=float))


def load_json(path):
    return json.loads(Path(path).read_text())


def cosine_lr(step, total, lr, lr_min, warmup):
    if step < warmup:
        return lr * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * p))


class EMA:
    def __init__(self, net, decay):
        self.decay = decay
        self.shadow = copy.deepcopy(net).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, net):
        for s, p in zip(self.shadow.parameters(), net.parameters()):
            s.mul_(self.decay).add_(p, alpha=1 - self.decay)
        for s, p in zip(self.shadow.buffers(), net.buffers()):
            s.copy_(p)


# ====================================================================================================
# configs
# ====================================================================================================
@dataclass
class BaseCfg:
    width: int = 192
    depth: int = 4
    n_freq: int = 16
    steps: int = 20_000
    batch: int = 1024
    lr: float = 2e-3
    lr_min: float = 1e-5
    warmup: int = 300
    ema: float = 0.999
    clip: float = 1.0


@dataclass
class RLCfg:
    """One RL run. The four methods of Chapters 2-3 and the two extensions of Chapter 4 share it."""
    method: str = "flowgrpo"      # dpok | flowgrpo | art | fdfo | wgamma | kernel | refl
    reward: str = "stair"         # smooth | stair
    seed: int = 0
    iters: int = 200
    k_roll: int = 16              # sampler steps of a rollout
    groups: int = 8               # prompts (independent groups) per iteration
    group_size: int = 8           # K
    n_inner: int = 4              # optimizer steps per iteration
    lr: float = 1e-4
    clip: float = 1.0
    lam_kl: float = 0.3           # KL penalty: lam |v_theta - v_ref|^2 at the visited states
    adv_clip: float = 5.0
    clip_eps: float = 0.2         # ratio clip of DPOK (two-sided) and Flow-GRPO (PPO)
    sde_a: float = 0.7            # Flow-GRPO noise level, sigma_t = a sqrt(t / (1 - t))
    t_br: float = 0.6             # FDFO branching time
    art_rms: bool = True          # ART's RMS normalization of the group direction (Remark 1 of Section 3.3)
    art_tw: bool = False          # give ART the 1 / t_k time weight that FDFO carries in (24)
    t_lo: float = 0.0             # train only the stored states with t_lo <= t_k <= t_hi
    t_hi: float = 1.0
    art_std: bool = False         # standardize the advantages inside the group, as Flow-GRPO does
    gamma: float = 0.5            # partial pooling W_gamma
    kappa: float = 1.0            # kernel bandwidth
    refl_trunc: float = 0.4       # ReFL: differentiate the last steps below this time
    eval_every: int = 10
    n_eval: int = 2000

    tag: str = ""

    @property
    def name(self):
        tag = {"wgamma": f"-g{self.gamma:g}", "kernel": f"-k{self.kappa:g}"}.get(self.method, "")
        return f"{self.method}{tag}-{self.reward}" + (f"-{self.tag}" if self.tag else "")


# ====================================================================================================
# data: two moons, standardized
# ====================================================================================================
def moons_raw(n, noise=0.05, generator=None):
    phi = torch.rand(n, generator=generator) * math.pi
    upper = torch.rand(n, generator=generator) < 0.5
    xu = torch.stack([torch.cos(phi), torch.sin(phi)], 1)
    xl = torch.stack([1 - torch.cos(phi), 0.5 - torch.sin(phi)], 1)
    x = torch.where(upper[:, None], xu, xl)
    return x + noise * torch.randn(n, 2, generator=generator), upper.long()


class Moons:
    def __init__(self, noise=0.05):
        path = ARTIFACTS / "data_stats.json"
        if path.exists():
            s = load_json(path)
        else:
            x, _ = moons_raw(1_000_000, noise, torch.Generator().manual_seed(12345))
            s = dict(noise=noise, mean=x.mean(0).tolist(), scale=x.var(0).mean().sqrt().item())
            save_json(path, s)
        self.noise, self.mean, self.scale = noise, torch.tensor(s["mean"]), s["scale"]

    def standardize(self, x):
        return (x - self.mean) / self.scale

    def sample(self, n, generator=None):
        return self.standardize(moons_raw(n, self.noise, generator)[0])


# ====================================================================================================
# network: the velocity v_theta(x, t) of the base model and of every policy
# ====================================================================================================
def as_col(t, x):
    if not torch.is_tensor(t):
        return torch.full((x.shape[0], 1), float(t), dtype=x.dtype)
    t = t.to(dtype=x.dtype)
    return t.reshape(1, 1).expand(x.shape[0], 1) if t.dim() == 0 else (t.unsqueeze(-1) if t.dim() == 1 else t)


class TimeEmbed(nn.Module):
    def __init__(self, n_freq=16):
        super().__init__()
        self.register_buffer("freqs", math.pi * 2.0 ** torch.linspace(0, 4, n_freq))
        self.dim = 1 + 2 * n_freq

    def forward(self, t):
        a = t * self.freqs
        return torch.cat([t, torch.sin(a), torch.cos(a)], dim=-1)


class VelocityNet(nn.Module):
    def __init__(self, width=192, depth=4, n_freq=16):
        super().__init__()
        self.cfg = dict(width=width, depth=depth, n_freq=n_freq)
        self.emb = TimeEmbed(n_freq)
        layers = [nn.Linear(DIM + self.emb.dim, width), nn.SiLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.SiLU()]
        self.net = nn.Sequential(*layers, nn.Linear(width, DIM))

    def forward(self, x, t):
        return self.net(torch.cat([x, self.emb(as_col(t, x))], -1))


class ValueNet(nn.Module):
    """DPOK's baseline V_omega(x_t, t), trained by regression onto the reward of the rollout."""

    def __init__(self, width=128, n_freq=8):
        super().__init__()
        self.emb = TimeEmbed(n_freq)
        self.net = nn.Sequential(nn.Linear(DIM + self.emb.dim, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, x, t):
        return self.net(torch.cat([x, self.emb(as_col(t, x))], -1))[:, 0]


def save_net(path, net, **extra):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(cfg=net.cfg, state=net.state_dict(), **extra), path)


def load_net(path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    net = VelocityNet(**d["cfg"])
    net.load_state_dict(d["state"])
    return net.eval()


def freeze(net):
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


# ====================================================================================================
# rewards: a smooth bump with a usable gradient, and its staircase, which has none
# ====================================================================================================
# Two bumps, as in the first post: a high one on the midpoint of the upper arc and a half-height one on the
# lower arc, both in raw two-moon coordinates. The low bump is a local maximum the reward also likes.
PEAKS = ((0.0, 1.0), (1.0, -0.5))
AMPS = (1.0, 0.5)
SIGMA = 0.5
N_STEPS = 10           # levels of the staircase


class Reward:
    """smooth: R(x) = sum_m a_m exp(-|x - mu_m|^2 / 2 s^2), differentiable everywhere.
    stair:  R(x) = floor(N R_smooth(x)) / N, piecewise constant, so grad R = 0 wherever it is defined."""

    def __init__(self, kind="stair", data=None):
        data = data or Moons()
        self.kind = kind
        self.mu = data.standardize(torch.tensor(PEAKS, dtype=torch.float32))
        self.a = torch.tensor(AMPS)
        self.s2 = SIGMA ** 2

    def bumps(self, x):
        d2 = ((x[:, None, :] - self.mu.to(x)[None]) ** 2).sum(-1)
        return self.a.to(x) * torch.exp(-d2 / (2 * self.s2))

    def smooth(self, x):
        return self.bumps(x).sum(-1)

    def __call__(self, x):
        r = self.smooth(x)
        return r if self.kind == "smooth" else torch.floor(r * N_STEPS) / N_STEPS

    def grad(self, x):
        """The gradient a differentiable-reward method would use: exact for smooth, zero for the staircase."""
        if self.kind != "smooth":
            return torch.zeros_like(x)
        b = self.bumps(x)
        return -(b[:, :, None] * (x[:, None, :] - self.mu.to(x)[None])).sum(1) / self.s2


def high_mass(x, reward):
    """Fraction of samples the reward prefers to anything the low bump can offer, R > a_lo."""
    return (reward.smooth(x) > AMPS[1]).float().mean().item()


# ====================================================================================================
# samplers: K uniform Euler steps of the ODE, and the Euler-Maruyama SDE of Flow-GRPO
# ====================================================================================================
def time_grid(K):
    return torch.linspace(1.0, 0.0, K + 1).tolist()


def mu0(x_t, v, t):
    """The clean-sample prediction of (1), mu_0(x_t, v_theta) = x_t - t v_theta(x_t)."""
    return x_t - as_col(t, x_t) * v


@torch.no_grad()
def ode_sample(net, eps, K, keep_path=False):
    ts, x, path = time_grid(K), eps, [eps]
    for k in range(K):
        x = x - (ts[k] - ts[k + 1]) * net(x, ts[k])
        path.append(x)
    return (x, torch.stack(path)) if keep_path else x


def sde_coeffs(t, r, K, a):
    """x_r = alpha x_t - b v(x_t, t) + s xi, with sigma_t = a sqrt(t / (1 - t)); at t = 1 the denominator is
    taken at the first grid level (the boundary rule of the Flow-GRPO code)."""
    t, r = torch.as_tensor(t, dtype=torch.float32), torch.as_tensor(r, dtype=torch.float32)
    sig2 = a * a * torch.where(t >= 1 - 1e-6, torch.full_like(t, float(K)), t / (1 - t).clamp_min(1e-6))
    dt = t - r
    return 1 - sig2 * dt / (2 * t), (1 + sig2 * (1 - t) / (2 * t)) * dt, (sig2 * dt).sqrt()


@torch.no_grad()
def sde_sample(net, eps, K, a, generator=None):
    ts, x, path = time_grid(K), eps, [eps]
    for k in range(K):
        alpha, b, s = sde_coeffs(ts[k], ts[k + 1], K, a)
        x = alpha * x - b * net(x, ts[k]) + s * torch.randn(x.shape, generator=generator)
        path.append(x)
    return x, torch.stack(path)


# ====================================================================================================
# metrics
# ====================================================================================================
def sqdist(a, b):
    return ((a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T).clamp_min(0)


def knn_kl(p, q, k=5):
    """Kozachenko-Leonenko estimate of KL(p || q) from samples, in nats."""
    n, m, d = len(p), len(q), p.shape[1]
    rp = sqdist(p, p).sqrt().kthvalue(k + 1, dim=1).values.clamp_min(1e-12)
    rq = sqdist(p, q).sqrt().kthvalue(k, dim=1).values.clamp_min(1e-12)
    return float(d * (rq.log() - rp.log()).mean() + math.log(m / (n - 1)))


# ====================================================================================================
# the base model
# ====================================================================================================
BASE = ARTIFACTS / "base.pt"


def train_base(cfg=BaseCfg()):
    seed_all(0)
    data, net = Moons(), VelocityNet(cfg.width, cfg.depth, cfg.n_freq)
    ema, opt = EMA(net, cfg.ema), torch.optim.Adam(net.parameters(), lr=cfg.lr)
    t0 = time.time()
    for step in range(cfg.steps):
        for g in opt.param_groups:
            g["lr"] = cosine_lr(step, cfg.steps, cfg.lr, cfg.lr_min, cfg.warmup)
        x0 = data.sample(cfg.batch)
        eps = torch.randn_like(x0)
        t = torch.rand(cfg.batch, 1)
        loss = ((net((1 - t) * x0 + t * eps, t) - (eps - x0)) ** 2).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), cfg.clip)
        opt.step()
        ema.update(net)
        if step % 2000 == 0 or step == cfg.steps - 1:
            print(f"[base] {step:6d}  loss {loss.item():.4f}  {time.time() - t0:5.0f}s", flush=True)
    save_net(BASE, ema.shadow, train_cfg=asdict(cfg))
    x = ode_sample(ema.shadow, torch.randn(4000, DIM), 16)
    ref = Moons().sample(4000)
    print(f"[base] KL(model || data) = {knn_kl(x, ref):.3f} nats", flush=True)
    return ema.shadow


def load_base():
    return freeze(load_net(BASE))


# ====================================================================================================
# the RL trainers: the four methods of Chapters 2-3 and the two extensions of Chapter 4
# ====================================================================================================
class Trainer:
    """Common skeleton: roll out with the frozen old policy, score, then take n_inner optimizer steps.

    Every method adds the same KL penalty, lam |v_theta - v_ref|^2 at the visited states, which is the per-step
    KL of Appendix C up to the factor beta^2 / (2 sigma^2) that depends only on the sampler."""
    label = ""
    sampler = "ode"

    def __init__(self, cfg, base, reward):
        self.cfg, self.reward, self.K = cfg, reward, cfg.k_roll
        self.policy = copy.deepcopy(base).train()
        for p in self.policy.parameters():
            p.requires_grad_(True)
        self.old = freeze(copy.deepcopy(base))
        self.ref = freeze(copy.deepcopy(base))
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=cfg.lr)

    # ------------------------------------------------------------------ rollout
    @torch.no_grad()
    def rollout(self, n):
        eps = torch.randn(n, DIM)
        if self.sampler == "sde":
            x, path = sde_sample(self.old, eps, self.K, self.cfg.sde_a)
        else:
            x, path = ode_sample(self.old, eps, self.K, keep_path=True)
        return x, path, self.reward(x)

    def centered(self, R):
        """A^(j) = r^(j) - mean, per group of K."""
        g = R.view(-1, self.cfg.group_size)
        return (g - g.mean(1, keepdim=True)).reshape(-1)

    def standardized(self, R):
        """Flow-GRPO's advantage (15): centred and divided by the group standard deviation."""
        g = R.view(-1, self.cfg.group_size)
        A = ((g - g.mean(1, keepdim=True)) / (g.std(1, keepdim=True) + 1e-4)).reshape(-1)
        return A.clamp(-self.cfg.adv_clip, self.cfg.adv_clip)

    def kl_term(self, x_t, t):
        if self.cfg.lam_kl <= 0:
            return 0.0
        with torch.no_grad():
            v_ref = self.ref(x_t, t)
        return self.cfg.lam_kl * ((self.policy(x_t, t) - v_ref) ** 2).sum(-1).mean()

    def step(self):
        n = self.cfg.groups * self.cfg.group_size
        x, path, R = self.rollout(n)
        for _ in range(self.cfg.n_inner):
            loss = self.loss(x, path, R)
            if not torch.isfinite(loss):           # a diverged run should stall, not poison the weights
                continue
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.clip)
            self.opt.step()
        self.after()
        return float(R.mean())

    def after(self):
        self.old.load_state_dict(self.policy.state_dict())

    def loss(self, x, path, R):
        raise NotImplementedError


class SampleWise(Trainer):
    """Chapter 2: one scored transition per trajectory, W = I. The SDE sampler supplies the transitions."""
    sampler = "sde"

    def pick(self, path):
        """Every transition of every trajectory, flattened: the sums over k and i of (14) and (17)."""
        K, n = self.K, path.shape[1]
        ts = torch.tensor(time_grid(K))
        x_t = path[:K].reshape(K * n, DIM)
        x_next = path[1:].reshape(K * n, DIM)
        t = ts[:K].repeat_interleave(n)[:, None]
        r = ts[1:].repeat_interleave(n)[:, None]
        return x_t, t, x_next, r

    def per_step(self, a):
        """Repeat a per-trajectory quantity over the K steps, matching the order of pick()."""
        return a.repeat(self.K)

    def log_ratio(self, x_t, t, r, x_next):
        """u = log p_theta(x_next | x_t) - sg(log p_theta), the Gaussian normalizer cancelling."""
        alpha, b, s = sde_coeffs(t, r, self.K, self.cfg.sde_a)
        mu_new = alpha * x_t - b * self.policy(x_t, t)
        with torch.no_grad():
            mu_old = alpha * x_t - b * self.old(x_t, t)
        s2 = (s[:, 0] ** 2).clamp_min(1e-8)
        return (((x_next - mu_old) ** 2).sum(-1) - ((x_next - mu_new) ** 2).sum(-1)) / (2 * s2)


class DPOK(SampleWise):
    """(14) with a value baseline and the two-sided clip of Section 2.3."""
    label = "DPOK"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.value = ValueNet()
        self.vopt = torch.optim.Adam(self.value.parameters(), lr=3e-3)

    def loss(self, x, path, R):
        x_t, t, x_next, r = self.pick(path)
        with torch.no_grad():
            A = (self.per_step(R) - self.value(x_t, t)).clamp(-self.cfg.adv_clip, self.cfg.adv_clip)
        rho = torch.exp(self.log_ratio(x_t, t, r, x_next))
        e = self.cfg.clip_eps
        return -(A * rho.clamp(1 - e, 1 + e)).mean() + self.kl_term(x_t, t)

    def after(self):
        super().after()
        n = self.cfg.groups * self.cfg.group_size
        with torch.no_grad():
            x, path, R = self.rollout(n)
        x_t, t, _, _ = self.pick(path)
        Rk = self.per_step(R)
        for _ in range(4):                      # fit omega on this batch, used by the next ones
            vloss = ((self.value(x_t, t) - Rk) ** 2).mean()
            self.vopt.zero_grad(set_to_none=True)
            vloss.backward()
            self.vopt.step()


class FlowGRPO(SampleWise):
    """(17) with the group-standardized advantage (15) and PPO's one-sided clip."""
    label = "Flow-GRPO"

    def loss(self, x, path, R):
        x_t, t, x_next, r = self.pick(path)
        g = R.view(-1, self.cfg.group_size)
        A = ((g - g.mean(1, keepdim=True)) / (g.std(1, keepdim=True) + 1e-4)).reshape(-1)
        A = self.per_step(A.clamp(-self.cfg.adv_clip, self.cfg.adv_clip))
        rho = torch.exp(self.log_ratio(x_t, t, r, x_next))
        e = self.cfg.clip_eps
        return -torch.min(A * rho, A * rho.clamp(1 - e, 1 + e)).mean() + self.kl_term(x_t, t)


class GroupWise(Trainer):
    """Chapter 3-4: the linear loss (25) at one stored state per trajectory, with s = 0."""
    sampler = "ode"

    def pick(self, path):
        """Every stored state with t > 0 of every trajectory: the sums over k and i of (22). The time window
        [t_lo, t_hi] restricts which noise levels receive the update."""
        K, n = self.K, path.shape[1]
        ts = torch.tensor(time_grid(K))
        keep = [k for k in range(K) if self.cfg.t_lo <= ts[k] <= self.cfg.t_hi]
        x_t = torch.cat([path[k] for k in keep])
        t = torch.cat([ts[k].expand(n) for k in keep])[:, None]
        self._keep = keep
        return x_t, t

    def per_step(self, a):
        return a.repeat(len(self._keep), *([1] * (a.dim() - 1)))

    def direction(self, x, R, mu0_old):
        """The output-space direction of each trajectory, row i of sum_j w_ij A^(j) (x^(j) - sg(mu_0^(i)))."""
        raise NotImplementedError

    def loss(self, x, path, R):
        x_t, t = self.pick(path)
        with torch.no_grad():
            d = self.per_step(self.direction(x, R, None))
        out = mu0(x_t, self.policy(x_t, t), t)
        return -(2 / DIM) * (out * d).sum(-1).mean() + self.kl_term(x_t, t)


class ART(GroupWise):
    """(22): the group covariance of (21), RMS-normalized, applied at every stored state."""
    label = "ART"

    def loss(self, x, path, R):
        if not self.cfg.art_tw:
            return super().loss(x, path, R)
        x_t, t = self.pick(path)             # the 1 / t_k weight of (24), which (22) does not carry
        with torch.no_grad():
            d = self.per_step(self.direction(x, R, None))
            fac = (1.0 / t[:, 0]).clamp(max=8.0)
        out = mu0(x_t, self.policy(x_t, t), t)
        return -(2 / DIM) * (fac * (out * d).sum(-1)).mean() + self.kl_term(x_t, t)

    def direction(self, x, R, mu0_old):
        K = self.cfg.group_size
        A = (self.standardized(R) if self.cfg.art_std else self.centered(R)).view(-1, K, 1)
        xg = x.view(-1, K, DIM)
        C = (A * (xg - xg.mean(1, keepdim=True))).mean(1)                 # C-bar of (21), per group
        if not self.cfg.art_rms:                                          # the raw covariance, for the ablation
            return C.repeat_interleave(K, 0)
        rms = (C ** 2).mean(-1, keepdim=True).sqrt().clamp_min(1e-8)
        G = torch.where(rms > 1e-8, C / rms, torch.zeros_like(C))
        return G.repeat_interleave(K, 0)


class FDFO(GroupWise):
    """(24): one pair of branches from a shared state, with the normalized pair product (23)."""
    label = "FDFO"

    @torch.no_grad()
    def rollout(self, n):
        """Roll out to the branching time, then split each state into two branches."""
        ts = time_grid(self.K)
        k_br = min(range(self.K + 1), key=lambda k: abs(ts[k] - self.cfg.t_br))
        x = torch.randn(n // 2, DIM)
        for k in range(k_br):
            x = x - (ts[k] - ts[k + 1]) * self.old(x, ts[k])
        x = x.repeat_interleave(2, 0)                                      # the shared branching state
        path = [x]
        for k in range(k_br, self.K):                                      # independent noise after branching
            alpha, b, s = sde_coeffs(ts[k], ts[k + 1], self.K, self.cfg.sde_a)
            x = alpha * x - b * self.old(x, ts[k]) + s * torch.randn(x.shape)
            path.append(x)
        return x, torch.stack(path), self.reward(x)

    def pick(self, path):
        steps, n = path.shape[0] - 1, path.shape[1]
        ts = torch.tensor(time_grid(self.K))
        k_br = self.K - steps
        self._steps = steps
        return path[:steps].reshape(steps * n, DIM), ts[k_br:k_br + steps].repeat_interleave(n)[:, None]

    def direction(self, x, R, mu0_old):
        p = x.view(-1, 2, DIM)
        dr = (R.view(-1, 2)[:, 0] - R.view(-1, 2)[:, 1])[:, None]
        dx = p[:, 0] - p[:, 1]
        H = dr * dx / ((dx ** 2).mean(-1, keepdim=True) + 4e-6)
        # Both branches receive the same H: A^(q) psi^(q) = (q dr / 2)(q dx / 2) / Z is independent of q.
        return torch.stack([H, H], 1).reshape(-1, DIM)

    def loss(self, x, path, R):
        x_t, t = self.pick(path)
        with torch.no_grad():
            d = self.direction(x, R, None).repeat(self._steps, 1)
        out = mu0(x_t, self.policy(x_t, t), t)
        return -(2 / (DIM * t[:, 0])).mul((out * d).sum(-1)).mean() + self.kl_term(x_t, t)


class WGamma(GroupWise):
    """Section 4.3.1: W_gamma = (1 - gamma) I + gamma U, Algorithm 9, on top of Flow-GRPO's rollouts and
    standardized advantages. The sample-wise part subtracts each trajectory's own reference point, so the
    direction is rebuilt at every stored state."""
    label = "Flow-GRPO + partial pooling"
    sampler = "sde"

    def loss(self, x, path, R):
        x_t, t = self.pick(path)
        K, g = self.cfg.group_size, self.cfg.gamma
        with torch.no_grad():
            mu0_old = mu0(x_t, self.old(x_t, t), t)
            A = self.standardized(R)[:, None]
            xg = x.view(-1, K, DIM)
            C = (A.view(-1, K, 1) * (xg - xg.mean(1, keepdim=True))).mean(1).repeat_interleave(K, 0)
            d = (1 - g) * self.per_step(A) * (self.per_step(x) - mu0_old) + g * self.per_step(C)
        out = mu0(x_t, self.policy(x_t, t), t)
        return -(2 / DIM) * (out * d).sum(-1).mean() + self.kl_term(x_t, t)


class Kernel(GroupWise):
    """Section 4.3.2: the state-dependent kernel weights (28) with the factor (1 - t) / t^2, on top of
    Flow-GRPO's rollouts and standardized advantages."""
    label = "Flow-GRPO + kernel weights"
    sampler = "sde"

    def loss(self, x, path, R):
        x_t, t = self.pick(path)
        Ks = self.cfg.group_size
        with torch.no_grad():
            mu0_old = mu0(x_t, self.old(x_t, t), t)
            A = self.standardized(R).view(1, -1, Ks)                           # [1, G, Ks]
            xg = x.view(1, -1, Ks, DIM)                                    # endpoints, [1, G, Ks, D]
            xt = x_t.view(self.K, -1, Ks, DIM)                             # states, [steps, G, Ks, D]
            tt = t.view(self.K, -1, Ks, 1)
            d2 = ((xt[..., None, :] - (1 - tt)[..., None, :] * xg[..., None, :, :]) ** 2).sum(-1)
            w = torch.softmax(-d2 / (2 * self.cfg.kappa * tt ** 2).clamp_min(1e-8), dim=-1)
            dirs = (w * A[..., None, :]).unsqueeze(-1) * (xg[..., None, :, :] - mu0_old.view(self.K, -1, Ks, 1, DIM))
            d = dirs.sum(-2).reshape(-1, DIM)
            fac = ((1 - t[:, 0]) / t[:, 0] ** 2).clamp(max=8.0)   # the last grid steps would dominate
        out = mu0(x_t, self.policy(x_t, t), t)
        return -(fac * (out * d).sum(-1)).mean() + self.kl_term(x_t, t)


class ReFL(Trainer):
    """The differentiable-reward baseline: backpropagate R through the last sampling steps. It needs grad R,
    so it moves on the smooth reward and stalls on the staircase."""
    label = "ReFL"
    sampler = "ode"

    def step(self):
        ts = time_grid(self.K)
        k0 = min(range(self.K), key=lambda k: abs(ts[k] - self.cfg.refl_trunc))
        n = self.cfg.groups * self.cfg.group_size
        with torch.no_grad():
            x = torch.randn(n, DIM)
            for k in range(k0):
                x = x - (ts[k] - ts[k + 1]) * self.old(x, ts[k])
        x_t0 = x.detach()
        for _ in range(self.cfg.n_inner):
            x, kl = x_t0, 0.0
            for k in range(k0, self.K):                                    # differentiated steps
                kl = kl + self.kl_term(x.detach(), torch.full((n, 1), ts[k]))
                x = x - (ts[k] - ts[k + 1]) * self.policy(x, ts[k])
            loss = -self.reward(x).mean() + kl / (self.K - k0)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.clip)
            self.opt.step()
        self.after()
        with torch.no_grad():
            return float(self.reward(ode_sample(self.policy, torch.randn(n, DIM), self.K)).mean())


METHODS = {"dpok": DPOK, "flowgrpo": FlowGRPO, "art": ART, "fdfo": FDFO,
           "wgamma": WGamma, "kernel": Kernel, "refl": ReFL}


# ====================================================================================================
# the training driver
# ====================================================================================================
def run_rl(cfg):
    seed_all(cfg.seed)
    base, reward = load_base(), Reward(cfg.reward)
    tr = METHODS[cfg.method](cfg, base, reward)
    smooth = Reward("smooth")
    ref = ode_sample(base, torch.randn(cfg.n_eval, DIM), cfg.k_roll)
    hist, snaps, t0 = [], [], time.time()
    for it in range(cfg.iters + 1):
        if it % cfg.eval_every == 0:
            with torch.no_grad():
                xe = ode_sample(tr.policy, torch.randn(cfg.n_eval, DIM), cfg.k_roll)
            hist.append(dict(it=it, reward=float(reward(xe).mean()), smooth=float(smooth(xe).mean()),
                             high=high_mass(xe, reward), kl=knn_kl(xe, ref)))
            snaps.append(xe[:600].numpy())
            print(f"[{cfg.name}] it {it:4d}  R {hist[-1]['reward']:.3f}  high {hist[-1]['high']:.3f} "
                  f" KL {hist[-1]['kl']:.3f}  {time.time() - t0:5.0f}s", flush=True)
        if it < cfg.iters:
            tr.step()
    out = run_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "hist.json", dict(cfg=asdict(cfg), hist=hist))
    np.save(out / "snaps.npy", np.stack(snaps))
    save_net(out / "policy.pt", tr.policy)
    return hist


def run_dir(cfg):
    return ARTIFACTS / "runs" / cfg.name


def load_run(name):
    d = ARTIFACTS / "runs" / name
    return load_json(d / "hist.json"), np.load(d / "snaps.npy")


# ====================================================================================================
# figures and animations
# ====================================================================================================
OUT = MATERIALS
COLORS = {"dpok": "#D62728", "flowgrpo": "#FF7F0E", "art": "#E377C2", "fdfo": "#9467BD",
          "refl": "#1F77B4", "wgamma": "#17BECF", "kernel": "#8C564B"}
C_DATA, C_LINES, C_RWD = "#6F6F6F", "#1B5E20", "#F2B701"
XLIM, YLIM = (-2.45, 2.45), (-1.9, 2.1)
EXTENT = (-4.0, 4.0, -3.5, 3.5)
_GRID = None


# The page lays its figures out in a column of COLUMN css pixels and scales anything wider down to it, so an
# asset is sharp exactly when it carries DENSITY pixels per displayed pixel. Every figure below is rendered at
# the dpi that reaches that density at its own displayed width, which is the column unless stated otherwise.
COLUMN = 964
DENSITY = 2


def retina_dpi(width_in, css=COLUMN, floor=150):
    return max(DENSITY * css / width_in, floor)


def grab(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def write_gif(frames, path, fps, colors=96):
    """A GIF with one palette for the whole animation: no per-frame requantization, no dithering, so the flat
    reward field and the dots stay clean and the file stays small."""
    step = max(1, len(frames) // 8)
    master = Image.fromarray(np.concatenate(frames[::step], axis=0)).quantize(colors=colors, method=Image.MEDIANCUT)
    qs = [Image.fromarray(f).quantize(palette=master, dither=Image.Dither.NONE) for f in frames]
    qs[0].save(path, save_all=True, append_images=qs[1:], duration=int(1000 / fps), loop=0, optimize=True,
               disposal=1)


def write(frames, name, fps=6, hold=8, gif=True, crf=18):
    import av
    frames = frames + [frames[-1]] * hold
    OUT.mkdir(parents=True, exist_ok=True)
    if gif:
        write_gif(frames, OUT / f"{name}.gif", fps)
    h, w = (s - s % 2 for s in frames[0].shape[:2])
    with av.open(str(OUT / f"{name}.mp4"), "w") as box:
        stream = box.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        stream.options = {"crf": str(crf), "preset": "slow"}
        for f in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(f[:h, :w], format="rgb24")):
                box.mux(packet)
        for packet in stream.encode():
            box.mux(packet)
    print(f"[anim] {OUT / name}{'.gif / ' if gif else ''}.mp4 ({len(frames)} frames)", flush=True)


def save(fig, name, css=COLUMN):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=retina_dpi(fig.get_size_inches()[0], css), bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {OUT / name}.png", flush=True)


def plane(ax, title=None):
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("0.85")
    if title:
        ax.set_title(title, fontsize=9)


def reward_field(ax, kind="stair", alpha=1.0):
    global _GRID
    if _GRID is None:
        x0, x1, y0, y1 = EXTENT
        gx, gy = np.meshgrid(np.linspace(x0, x1, 400), np.linspace(y0, y1, 360))
        _GRID = (gx, gy, torch.tensor(np.stack([gx.ravel(), gy.ravel()], 1), dtype=torch.float32))
    gx, gy, pts = _GRID
    R = Reward(kind)(pts).numpy().reshape(gx.shape)
    ax.imshow(R, extent=EXTENT, origin="lower", cmap="YlGn", vmin=0, vmax=1.05, alpha=0.8 * alpha,
              interpolation="nearest" if kind == "stair" else "bilinear", aspect="auto", zorder=0)
    ax.set_aspect("equal")      # imshow sets its own aspect, so every panel keeps the one plane() asked for
    levels = [i / N_STEPS for i in range(1, N_STEPS, 2)] if kind == "stair" else np.linspace(0.1, 0.9, 9)
    ax.contour(gx, gy, R, levels=levels, colors=C_LINES, linewidths=0.6, alpha=0.55 * alpha, zorder=0.5)
    mu = Reward(kind).mu.numpy()
    ax.scatter(mu[:, 0], mu[:, 1], marker="*", s=[95, 55], c="white", edgecolors=C_LINES, linewidths=0.8, zorder=3)


_DATA_FIELD = None


def data_field(ax, alpha=0.9, n=200_000):
    """The distribution the base model was trained on, as a blue density: the target the rollout converges to.
    Blue, never the yellow-green of the reward, so the two backgrounds are never confused."""
    global _DATA_FIELD
    if _DATA_FIELD is None:
        seed_all(5)
        x = Moons().sample(n).numpy()
        x0, x1, y0, y1 = EXTENT
        h, xe, ye = np.histogram2d(x[:, 0], x[:, 1], bins=(260, 230), range=[[x0, x1], [y0, y1]])
        h = h / h.max()
        _DATA_FIELD = np.clip(h.T ** 0.45, 0, 1)
    ax.imshow(_DATA_FIELD, extent=EXTENT, origin="lower", cmap="Blues", vmin=0, vmax=1.25, alpha=alpha,
              interpolation="bilinear", aspect="auto", zorder=0)
    ax.set_aspect("equal")


def dots(ax, x, c, s=2.0, alpha=0.55, z=1):
    ax.scatter(x[:, 0], x[:, 1], s=s, c=c, alpha=alpha, lw=0, zorder=z)


def arrow(ax, p, q, c, lw=1.8, z=6, ls="-"):
    ax.annotate("", xy=q, xytext=p, zorder=z,
                arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=12, ls=ls))


def frames_of(snaps, kind, titles, every=1, dpi=150):
    """One frame per snapshot: the reward field with the sample clouds of each panel on top."""
    n_panel = len(snaps)
    fig, axs = plt.subplots(1, n_panel, figsize=(3.6 * n_panel, 3.8), layout="constrained", dpi=dpi)
    axs = np.atleast_1d(axs)
    out = []
    for f in range(0, len(snaps[0]), every):
        for ax, s, title in zip(axs, snaps, titles):
            ax.clear()
            plane(ax, title)
            reward_field(ax, kind, alpha=0.75)
            dots(ax, s[f], "#1F3B73", s=2.6, alpha=0.6, z=2)
        fig.suptitle(f"iteration {f * 10}", fontsize=10)
        out.append(grab(fig))
    plt.close(fig)
    return out


def fig_base(name="toy_base"):
    """The base model and the two rewards: the smooth bump and its staircase."""
    base, data = load_base(), Moons()
    seed_all(0)
    x = ode_sample(base, torch.randn(3000, DIM), 16).numpy()
    ref = data.sample(3000).numpy()
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.4), layout="constrained")
    plane(axs[0], "data")
    dots(axs[0], ref, C_DATA, s=2.2, alpha=0.5)
    plane(axs[1], "base model, 16 Euler steps")
    dots(axs[1], x, "#1F3B73", s=2.2, alpha=0.5)
    for ax, kind, ttl in [(axs[2], "smooth", "smooth reward"), (axs[3], "stair", f"staircase reward, {N_STEPS} levels")]:
        plane(ax, ttl)
        reward_field(ax, kind)
        dots(ax, x, "#1F3B73", s=1.6, alpha=0.35, z=2)
    save(fig, name)


def fig_rollout(name="toy_rollout", K=16):
    """The rollout itself: noise at t = 1 flowing down the grid to the samples at t = 0."""
    base = load_base()
    seed_all(1)
    _, path = ode_sample(base, torch.randn(1200, DIM), K, keep_path=True)
    ts = time_grid(K)
    frames = []
    fig, ax = plt.subplots(figsize=(4.4, 4.0), layout="constrained", dpi=retina_dpi(4.4, css=660))
    for k in range(K + 1):
        ax.clear()
        plane(ax)
        data_field(ax)
        dots(ax, path[k].numpy(), "#B3402B", s=3.4, alpha=0.7, z=2)
        ax.text(0.03, 0.03, f"$t_k$ = {ts[k]:.2f}", transform=ax.transAxes, fontsize=9.5, color="0.25")
        fig.suptitle("one rollout of the base model\nblue: the data distribution it was trained on",
                     fontsize=10.5)
        frames.append(grab(fig))
    plt.close(fig)
    write(frames, name, fps=4, hold=6)


def fig_refl(name="toy_refl"):
    """Pass-through R: it climbs the smooth reward and stalls on the staircase."""
    hs, ss = {}, {}
    for kind in ("smooth", "stair"):
        h, s = load_run(f"refl-{kind}")
        hs[kind], ss[kind] = h["hist"], s
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.7), layout="constrained")
    for ax, kind, ttl in [(axs[0], "smooth", "pass-through R, smooth reward"),
                          (axs[1], "stair", "pass-through R, staircase reward")]:
        plane(ax, ttl)
        reward_field(ax, kind)
        dots(ax, ss[kind][-1], "#1F3B73", s=2.4, alpha=0.6, z=2)
    ax = axs[2]
    for kind, c in [("smooth", COLORS["refl"]), ("stair", "#B0B0B0")]:
        it = [r["it"] for r in hs[kind]]
        ax.plot(it, [r["smooth"] for r in hs[kind]], color=c, lw=1.8, label=f"{kind} reward")
    ax.set_xlabel("iteration", fontsize=9)
    ax.set_ylabel("mean smooth reward of the samples", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, name)


def fig_refl_anim(name="toy_refl_samples"):
    _, s_sm = load_run("refl-smooth")
    _, s_st = load_run("refl-stair")
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 4.1), layout="constrained", dpi=retina_dpi(8.2))
    frames = []
    for f in range(len(s_sm)):
        for ax, s, kind, ttl in [(axs[0], s_sm, "smooth", "smooth reward: grad R moves the model"),
                                 (axs[1], s_st, "stair", "staircase reward: grad R = 0")]:
            ax.clear()
            plane(ax, ttl)
            reward_field(ax, kind, alpha=0.75)
            dots(ax, s[f], "#1F3B73", s=3.0, alpha=0.65, z=2)
        fig.suptitle(f"differentiating the reward through the sampler, iteration {f * 10}", fontsize=12)
        frames.append(grab(fig))
    plt.close(fig)
    write(frames, name, fps=5)


def _smooth(y, w=5):
    if len(y) < w:
        return np.asarray(y, dtype=float)
    pad = np.r_[[y[0]] * (w // 2), y, [y[-1]] * (w // 2)]
    return np.convolve(pad, np.ones(w) / w, mode="valid")[:len(y)]


def _curve(ax, hist, key, c, label, ls="-"):
    """The raw evaluations in a light tone, with their running mean on top."""
    it, y = [r["it"] for r in hist], [r[key] for r in hist]
    ax.plot(it, y, color=c, lw=0.8, alpha=0.3)
    ax.plot(it, _smooth(y), color=c, lw=1.8, ls=ls, label=label)


def _endpoint(hist, n=5):
    """The operating point a run settles at: the mean of its last n evaluations."""
    tail = hist[-n:]
    return float(np.mean([r["kl"] for r in tail])), float(np.mean([r["reward"] for r in tail]))


def frontier(method):
    """The (KL, reward) point each KL weight settles at, sorted along the KL axis."""
    pts = []
    for lam in LAMS:
        kl, r = _endpoint(load_run(f"{method}-stair-{kl_tag(lam)}")[0]["hist"])
        pts.append((kl, r, lam))
    return sorted(pts)


def reward_at(method, budget=None):
    """Linear interpolation of the frontier at a common KL budget; None if the method never reaches it."""
    budget = TARGET_KL if budget is None else budget
    pts = frontier(method)
    for (k0, r0, _), (k1, r1, _) in zip(pts, pts[1:]):
        if k0 <= budget <= k1:
            w = 0.0 if k1 == k0 else (budget - k0) / (k1 - k0)
            return r0 + w * (r1 - r0)
    return None


def fig_methods(name="toy_methods", n_pts=420):
    """What each method does to the distribution, and what it buys per nat of KL."""
    fig = plt.figure(figsize=(16.5, 8.2), dpi=150, layout="constrained")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.0])
    data = data_ref()
    for col, (m, label) in enumerate(MAIN):
        lam, hist, snaps, _ = matched(m)
        ax = fig.add_subplot(gs[0, col])
        reward_field(ax, "stair", alpha=0.7)
        dots(ax, data, C_DATA, s=1.4, alpha=0.3)
        dots(ax, snaps[-1][:n_pts], COLORS[m], s=3.2, alpha=0.65, z=2)
        kl1, r1 = _endpoint(hist)
        plane(ax, f"{label}\nreward {r1:.2f}   at KL {kl1:.2f}   ($\\lambda$ = {lam:.3g})")
    axA, axB = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    axC = fig.add_subplot(gs[1, 2:])
    at_budget = []
    for m, label in MAIN:
        c = COLORS[m]
        lam, hist, _, _ = matched(m)
        _curve(axA, hist, "reward", c, label)
        _curve(axB, hist, "kl", c, label)
        pts = frontier(m)
        axC.plot([q[0] for q in pts], [q[1] for q in pts], color=c, lw=1.8, marker="o", ms=4.5, alpha=0.85,
                 label=label)
        for kl, r, lam2 in pts:
            axC.annotate(f"{lam2:g}", (kl, r), textcoords="offset points", xytext=(4, -11), fontsize=7,
                         color="0.55")
        kl1, r1 = _endpoint(hist)
        axC.scatter([kl1], [r1], color=c, s=170, marker="*", zorder=6, edgecolors="w", linewidths=0.9)
        at_budget.append((label, c, r1, kl1))
    axC.axvline(TARGET_KL, color="0.6", lw=1.0, ls=":")
    axC.set_xscale("log")
    axC.text(0.985, 0.04, "reward at one nat", transform=axC.transAxes, ha="right", fontsize=9.5, color="0.3",
             fontweight="bold")
    for i, (lab, c, r1, kl1) in enumerate(sorted(at_budget, key=lambda q: -q[2])):
        axC.text(0.985, 0.04 + 0.068 * (len(at_budget) - i), f"{lab}   {r1:.2f}   (KL {kl1:.2f})",
                 transform=axC.transAxes, ha="right", fontsize=9.5, color=c)
    for ax, ttl, xl, yl in [(axA, "mean staircase reward", "iteration", ""),
                            (axB, "KL to the base model (nats)", "iteration", ""),
                            (axC, "reward against KL: the frontier over five weights, stars at the common budget",
                             "KL to the base model (nats, log scale)", "mean staircase reward")]:
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel(xl, fontsize=9)
        ax.set_ylabel(yl, fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axA.legend(fontsize=8.5, frameon=False)
    axC.legend(fontsize=9, frameon=False, loc="upper left")
    fig.suptitle("The four methods at one nat of KL: the distribution each one produces (top) and the reward "
                 "each one buys along the way (bottom)", fontsize=12.5)
    save(fig, name)


def fig_extensions(name="toy_extensions"):
    """Partial pooling and kernel weights between the two extremes, at one common step size and KL weight."""
    fig, axs = plt.subplots(1, 3, figsize=(12.8, 3.6), layout="constrained")
    cmap = plt.get_cmap("viridis")
    pts_g, pts_k = [], []
    for i, g in enumerate(GAMMAS):
        h = load_run(f"wgamma-g{g:g}-stair")[0]["hist"]
        c = cmap(0.08 + 0.85 * i / (len(GAMMAS) - 1))
        _curve(axs[0], h, "reward", c, f"$\\gamma$ = {g:g}")
        pts_g.append((*_endpoint(h), c, f"{g:g}"))
    for i, k in enumerate(KAPPAS):
        h = load_run(f"kernel-k{k:g}-stair")[0]["hist"]
        c = plt.get_cmap("autumn")(0.05 + 0.6 * i / (len(KAPPAS) - 1))
        _curve(axs[1], h, "reward", c, f"$\\kappa$ = {k:g}")
        pts_k.append((*_endpoint(h), c, f"{k:g}"))
    ax = axs[2]
    for pts, marker, lab in [(pts_g, "o", "$W_\\gamma$"), (pts_k, "s", "kernel")]:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color="0.75", lw=1.0, zorder=1)
        for kl, r, c, txt in pts:
            ax.scatter([kl], [r], color=c, s=46, marker=marker, zorder=3, edgecolors="w", linewidths=0.6)
            ax.annotate(txt, (kl, r), textcoords="offset points", xytext=(6, -2), fontsize=7.5, color="0.35")
        ax.scatter([], [], color="0.5", marker=marker, s=40, label=lab)
    for ax, ttl, xl, yl in [(axs[0], "partial pooling $W_\\gamma$", "iteration", "mean staircase reward"),
                            (axs[1], "kernel weights, bandwidth $\\kappa$", "iteration", ""),
                            (axs[2], "where each setting settles", "KL to the base model (nats)", "")]:
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel(xl, fontsize=8)
        ax.set_ylabel(yl, fontsize=8)
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7.5, frameon=False)
    save(fig, name)


def data_ref(n=1500):
    seed_all(99)
    return Moons().sample(n).numpy()


def fig_method_train(method, label, name=None, n_pts=420, run=None):
    """Training: the samples of the policy on the reward landscape, with the curves growing beside them."""
    if run is None:
        lam, hist, snaps, _ = matched(method)
    else:
        h, snaps = load_run(run)
        lam, hist = h["cfg"]["lam_kl"], h["hist"]
    data, c = data_ref(), COLORS[method]
    it = [h["it"] for h in hist]
    rew, kl = [h["reward"] for h in hist], [h["kl"] for h in hist]
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(9.4, 4.1), dpi=retina_dpi(9.4), layout="constrained",
                                   gridspec_kw=dict(width_ratios=[1.0, 1.05]))
    axK = axR.twinx()
    frames = []
    for f in range(len(snaps)):
        axL.cla()
        reward_field(axL, "stair", alpha=0.7)
        dots(axL, data, C_DATA, s=1.6, alpha=0.3)
        dots(axL, snaps[f][:n_pts], c, s=3.4, alpha=0.65, z=2)
        plane(axL, f"{label}, iteration {it[f]}\nreward {rew[f]:.2f}   top mass {hist[f]['high']:.2f}   "
                   f"KL {kl[f]:.2f}")
        axR.cla()
        axK.cla()
        axR.plot(it[:f + 1], rew[:f + 1], c=c, lw=1.8, label="staircase reward")
        axK.plot(it[:f + 1], kl[:f + 1], c="0.45", lw=1.4, ls="--", label="KL(model || base)")
        axR.scatter([it[f]], [rew[f]], c=c, s=26, zorder=4)
        axR.set(xlabel="iteration", xlim=(0, it[-1]), ylim=(0, max(rew) * 1.15 + 0.02))
        axR.set_ylabel("staircase reward", fontsize=9, color=c)
        axK.yaxis.set_label_position("right")
        axK.set_ylabel("KL to the base model (nats)", fontsize=9, color="0.45")
        axK.set_ylim(0, max(kl) * 1.15 + 0.02)
        axR.set_title(f"reward and KL, $\\lambda$ = {lam:.3g}", fontsize=10)
        axR.tick_params(labelsize=8)
        axK.tick_params(labelsize=8)
        axR.grid(alpha=0.25)
        axR.spines[["top"]].set_visible(False)
        axK.spines[["top"]].set_visible(False)
        fig.suptitle(f"{label}: training at a KL budget of one nat   "
                     f"(data in grey; reward: yellow-to-green with contour lines)", fontsize=11)
        frames.append(grab(fig))
    plt.close(fig)
    write(frames, name or f"toy_{method}_train", fps=5, hold=10)


def fig_method_sample(method, label, name=None, n_pts=600, K=16, run=None):
    """Sampling: one rollout of the model the run produced, measured step by step on the states themselves:
    the reward they carry, and how far their distribution still is from the data."""
    if run is None:
        lam, hist, _, run = matched(method)
    policy = freeze(load_net(ARTIFACTS / "runs" / run / "policy.pt"))
    seed_all(7)
    _, path = ode_sample(policy, torch.randn(n_pts, DIM), K, keep_path=True)
    ts, data, c = time_grid(K), data_ref(), COLORS[method]
    ref = torch.tensor(data)
    stair = Reward("stair")
    rew = [float(stair(path[k]).mean()) for k in range(K + 1)]          # the reward the states carry
    kl = [max(0.0, knn_kl(path[k], ref)) for k in range(K + 1)]         # how far they still are from the data
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.8, 3.4), dpi=retina_dpi(7.8), layout="constrained",
                                   gridspec_kw=dict(width_ratios=[1.0, 1.05]))
    axK = axR.twinx()
    frames = []
    for k in range(K + 1):
        axL.cla()
        reward_field(axL, "stair", alpha=0.7)
        dots(axL, data, C_DATA, s=1.4, alpha=0.3)
        dots(axL, path[k].numpy(), c, s=3.2, alpha=0.65, z=2)
        plane(axL, f"step {k} of {K},   $t_k$ = {ts[k]:.2f}")
        axR.cla()
        axK.cla()
        axR.plot(ts[:k + 1], rew[:k + 1], color=c, lw=1.9)
        axK.plot(ts[:k + 1], kl[:k + 1], color="0.45", lw=1.4, ls="--")
        axR.scatter([ts[k]], [rew[k]], color=c, s=26, zorder=4)
        axK.scatter([ts[k]], [kl[k]], color="0.45", s=22, zorder=4)
        axR.set(xlabel="$t_k$ (sampling runs right to left)", xlim=(1.02, -0.02), ylim=(-0.02, max(rew) * 1.15))
        axR.set_ylabel("reward of the states $x_{t_k}$", fontsize=9, color=c)
        axK.yaxis.set_label_position("right")
        axK.set_ylabel("KL(states || data) (nats)", fontsize=9, color="0.45")
        axK.set_ylim(-0.05, max(kl) * 1.1)
        axR.set_title("the reward rises as the distribution settles on the data", fontsize=10)
        axR.tick_params(labelsize=8)
        axK.tick_params(labelsize=8)
        axR.grid(alpha=0.25)
        axR.spines[["top"]].set_visible(False)
        axK.spines[["top"]].set_visible(False)
        fig.suptitle(f"{label}: sampling with the trained model   (data in grey)", fontsize=11)
        frames.append(grab(fig))
    plt.close(fig)
    write(frames, name or f"toy_{method}_sample", fps=4, hold=8)


def fig_sweep_train(kind="wgamma", name=None, every=2, n_pts=380):
    """The knob of Section 4.3 as it is turned: three settings as clouds, every setting as a growing curve."""
    if kind == "wgamma":
        vals, cmap, sym = GAMMAS, plt.get_cmap("viridis"), "\\gamma"
        runs = [(f"wgamma-g{v:g}-stair", f"${sym}$ = {v:g}") for v in vals]
        show, title = (0.0, 0.5, 1.0), "partial pooling $W_\\gamma=(1-\\gamma)I_K+\\gamma U$"
        ends = {0.0: "$\\gamma=0$: the identity weighting", 1.0: "$\\gamma=1$: uniform pooling"}
    else:
        vals, cmap, sym = KAPPAS, plt.get_cmap("autumn"), "\\kappa"
        runs = [(f"kernel-k{v:g}-stair", f"${sym}$ = {v:g}") for v in vals]
        show, title = tuple(KAPPAS), "kernel weights (28), bandwidth $\\kappa$"
        ends = {KAPPAS[0]: "small $\\kappa$: each state keeps its own endpoint",
                KAPPAS[-1]: "large $\\kappa$: every row becomes uniform"}
    cols = {v: cmap(0.08 + 0.85 * i / max(1, len(vals) - 1)) for i, v in enumerate(vals)}
    hist = {v: load_run(r)[0]["hist"] for v, (r, _) in zip(vals, runs)}
    snaps = {v: load_run(r)[1] for v, (r, _) in zip(vals, runs)}
    data, nsnap = data_ref(), min(len(s) for s in snaps.values())
    fig, axs = plt.subplots(1, len(show) + 1, figsize=(3.5 * (len(show) + 1), 3.9),
                            dpi=retina_dpi(3.5 * (len(show) + 1)), layout="constrained")
    frames = []
    for f in range(0, nsnap, every):
        for ax, v in zip(axs, show):
            ax.cla()
            reward_field(ax, "stair", alpha=0.7)
            dots(ax, data, C_DATA, s=1.4, alpha=0.3)
            dots(ax, snaps[v][f][:n_pts], cols[v], s=3.2, alpha=0.65, z=2)
            h = hist[v][f]
            plane(ax, f"${sym}$ = {v:g}" + (f"\n{ends[v]}" if v in ends else "\n ")
                      + f"\nreward {h['reward']:.2f}   KL {h['kl']:.2f}")
        ax = axs[-1]
        ax.cla()
        for v in vals:
            y = [r["reward"] for r in hist[v][:f + 1]]
            ax.plot([r["it"] for r in hist[v][:f + 1]], y, color=cols[v], lw=1.7, label=f"${sym}$ = {v:g}")
            if y:
                ax.scatter([hist[v][f]["it"]], [y[-1]], color=cols[v], s=20, zorder=4)
        ax.set(xlabel="iteration", xlim=(0, hist[vals[0]][nsnap - 1]["it"]),
               ylim=(0.09, max(max(r["reward"] for r in h) for h in hist.values()) * 1.1))
        ax.set_title("mean staircase reward", fontsize=10)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, frameon=False, loc="lower right")
        fig.suptitle(f"{title}: one step size and one KL weight, only the weight matrix changes   "
                     f"(data in grey)", fontsize=11)
        frames.append(grab(fig))
    plt.close(fig)
    write(frames, name or f"toy_{kind}_sweep", fps=5, hold=10)


GROUP_SIZES = (2, 4, 8, 16)
GS_SAMPLES = 64                 # samples per iteration, held fixed so that only K varies along the sweep
GS_LAMS = (1.0, 0.3, 0.2, 0.1, 0.05, 0.03, 0.01)
GS_FILE = ARTIFACTS / "groupsize.json"


def reward_at_budget(method, K, lr, lams=GS_LAMS, iters=300, budget=None):
    """Run one method at one group size over a range of KL weights, and read the reward off its frontier at
    the common budget. Comparing anywhere else would compare distances travelled, not weight matrices."""
    budget = TARGET_KL if budget is None else budget
    pts = []
    for lam in lams:
        h = run_rl(RLCfg(method=method, reward="stair", iters=iters, lr=lr, lam_kl=lam, group_size=K,
                         groups=GS_SAMPLES // K, eval_every=iters, n_eval=1500, tag=f"gs{K}"))
        pts.append((h[-1]["kl"], h[-1]["reward"]))
    pts.sort()
    for (k0, r0), (k1, r1) in zip(pts, pts[1:]):
        if k0 <= budget <= k1:
            w = 0.0 if k1 == k0 else (budget - k0) / (k1 - k0)
            return r0 + w * (r1 - r0)
    return None


def run_groupsize():
    """Section 4.2 predicts that pooling loses as the group grows: its bias does not shrink with K, while the
    variance it removes does. One sample-wise method and one group-wise method, swept over K."""
    out = {}
    for method, lr in (("flowgrpo", 4e-3), ("art", 5e-5)):
        for K in GROUP_SIZES:
            out[f"{method}-{K}"] = reward_at_budget(method, K, lr)
            print(f"[groupsize] {method} K={K} -> {out[f'{method}-{K}']}", flush=True)
    save_json(GS_FILE, out)
    return out


def fig_groupsize(name="toy_groupsize"):
    out = load_json(GS_FILE)
    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=150, layout="constrained")
    for method, label, mark in (("flowgrpo", "Flow-GRPO  ($W=I_K$, sample-wise)", "o"),
                                ("art", "ART  ($W=U$, group-wise)", "s")):
        y = [out[f"{method}-{K}"] for K in GROUP_SIZES]
        ax.plot(GROUP_SIZES, y, color=COLORS[method], lw=2.0, marker=mark, ms=7, label=label)
        for K, v in zip(GROUP_SIZES, y):
            ax.annotate(f"{v:.2f}", (K, v), textcoords="offset points",
                        xytext=(13 if method == "art" else 13, 4 if method == "art" else -11),
                        fontsize=8.5, color=COLORS[method], ha="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks(GROUP_SIZES)
    ax.set_xticklabels([str(K) for K in GROUP_SIZES])
    ax.set(xlabel="group size $K$", ylabel="mean staircase reward at one nat of KL", xlim=(1.8, 19),
           ylim=(0.33, 0.58))
    ax.set_title("Pooling wins at small groups and loses at large ones", fontsize=11)
    ax.tick_params(labelsize=9)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=9, frameon=False, loc="lower center")
    save(fig, name)


# ====================================================================================================
# teaching videos: article pseudocode on a controlled set of illustrative points
# ====================================================================================================
def fig_teaching(method, label, name=None, K=16):
    """Rebuild a worked example independently of the training and sampling figures."""
    if __package__:
        from .lesson import render
    else:
        from lesson import render
    render(method, MATERIALS)


# ====================================================================================================
# orchestration
# ====================================================================================================
# Per-method step sizes, chosen so that each run converges within the iteration budget. They differ because the
# losses of Table 3 differ by the positive factor each method drops, so a common step size would compare those
# factors rather than the weight matrices.
LR = {"dpok": 8e-3, "flowgrpo": 4e-3, "art": 5e-5, "fdfo": 1.5e-3, "wgamma": 1e-3, "kernel": 1.5e-3, "refl": 2e-4}
# Group sizes. The sample-wise methods take the default K; FDFO is a branched pair by construction, and ART
# pools the whole group, which (27) penalizes as the group grows. Every run draws the same SAMPLES endpoints
# per iteration, so a smaller group means proportionally more groups.
KGROUP = {"art": 4, "fdfo": 2}
SAMPLES = 64
# The KL weight sets how far a run travels, so every method is run at three budgets and compared on the
# reward-KL plane, which does not depend on the weight.
LAMS = (1.0, 0.3, 0.1, 0.03, 0.01)
MAIN = [("dpok", "DPOK"), ("flowgrpo", "Flow-GRPO"), ("art", "ART"), ("fdfo", "FDFO")]
GAMMAS = (0.0, 0.25, 0.5, 0.75, 1.0)
KAPPAS = (0.1, 1.0, 10.0)
LAM_EXT = 0.1
LAM_REFL = 0.1
TARGET_KL = 1.0


def kl_tag(lam):
    return f"kl{lam:g}"


def main_cfg(method, **kw):
    """One run of a main method, at its own step size and group size and the common sample budget."""
    K = KGROUP.get(method, RLCfg.group_size)
    return RLCfg(method=method, reward="stair", lr=LR[method], group_size=K, groups=SAMPLES // K, **kw)


def run_all(iters=300, iters_ext=300):
    for kind in ("smooth", "stair"):
        run_rl(RLCfg(method="refl", reward=kind, iters=iters, lr=LR["refl"], lam_kl=LAM_REFL))
    for m, _ in MAIN:
        for lam in LAMS:
            run_rl(main_cfg(m, iters=iters, lam_kl=lam, tag=kl_tag(lam)))
        calibrate(m, iters=iters)
    run_groupsize()
    for g in GAMMAS:
        run_rl(RLCfg(method="wgamma", gamma=g, reward="stair", iters=iters_ext, lr=LR["wgamma"], lam_kl=LAM_EXT))
    for k in KAPPAS:
        run_rl(RLCfg(method="kernel", kappa=k, reward="stair", iters=iters_ext, lr=LR["kernel"], lam_kl=LAM_EXT))


def calibrate(method, target=None, tol=0.12, steps=5, iters=300):
    """Bisect the KL weight in log space until the run settles at the common budget, and keep that run."""
    target = TARGET_KL if target is None else target
    lo, hi = None, None                      # lo: a weight that overshoots the budget, hi: one that undershoots
    for kl, _, lam in frontier(method):
        if kl < target:
            hi = lam if hi is None else min(hi, lam)
        else:
            lo = lam if lo is None else max(lo, lam)
    assert lo is not None and hi is not None, f"the sweep of {method} does not bracket {target} nats"
    best = None
    for _ in range(steps):
        lam = math.sqrt(lo * hi)
        h = run_rl(main_cfg(method, iters=iters, lam_kl=lam, tag="klfit"))
        kl = _endpoint(h)[0]
        print(f"[calibrate] {method} lam {lam:.4f} -> KL {kl:.2f}", flush=True)
        if best is None or abs(kl - target) < best[0]:
            best = (abs(kl - target), lam)
        if abs(kl - target) < tol:
            return lam
        # a larger weight keeps the run closer to the base model, so it lowers the KL
        lo, hi = (lo, lam) if kl < target else (lam, hi)
    if best[1] != lam:                       # keep the closest run of the search, not the last one
        run_rl(main_cfg(method, iters=iters, lam_kl=best[1], tag="klfit"))
    return best[1]


def matched(method):
    """The run of this method whose final KL is closest to the common budget."""
    fit = ARTIFACTS / "runs" / f"{method}-stair-klfit"
    if fit.exists():
        h, s = load_run(fit.name)
        return h["cfg"]["lam_kl"], h["hist"], s, fit.name
    best = None
    for lam in LAMS:
        name = f"{method}-stair-{kl_tag(lam)}"
        h, s = load_run(name)
        d = abs(h["hist"][-1]["kl"] - TARGET_KL)
        if best is None or d < best[0]:
            best = (d, lam, h["hist"], s, name)
    return best[1], best[2], best[3], best[4]


def pick_ext(method, values, fmt, budget=2.0):
    """The setting a practitioner would keep: the most reward among the runs that stay inside the KL budget."""
    best = None
    for v in values:
        name = f"{method}-{fmt(v)}-stair"
        kl, r = _endpoint(load_run(name)[0]["hist"])
        if kl <= budget and (best is None or r > best[0]):
            best = (r, v, name)
    return best[1], best[2]


def figures():
    fig_base()
    fig_rollout()
    fig_refl()
    fig_refl_anim()
    fig_methods()
    fig_groupsize()
    for m, label in MAIN:
        fig_method_train(m, label)
        fig_method_sample(m, label)
        fig_teaching(m, label)
    fig_teaching("compare", "Sample-wise vs. group-wise")
    fig_extensions()
    fig_sweep_train("wgamma")
    fig_sweep_train("kernel")
    g, run_g = pick_ext("wgamma", GAMMAS, lambda v: f"g{v:g}")
    fig_method_train("wgamma", f"Flow-GRPO + partial pooling, $\\gamma$ = {g:g}", run=run_g)
    fig_method_sample("wgamma", f"Flow-GRPO + partial pooling, $\\gamma$ = {g:g}", run=run_g)
    k, run_k = pick_ext("kernel", KAPPAS, lambda v: f"k{v:g}")
    fig_method_train("kernel", f"Flow-GRPO + kernel weights, $\\kappa$ = {k:g}", run=run_k)
    fig_method_sample("kernel", f"Flow-GRPO + kernel weights, $\\kappa$ = {k:g}", run=run_k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["base", "run", "all", "figures"])
    ap.add_argument("--method", default="flowgrpo")
    ap.add_argument("--reward", default="stair")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--lam", type=float, default=0.3)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.cmd == "base":
        train_base()
    elif a.cmd == "run":
        run_rl(RLCfg(method=a.method, reward=a.reward, iters=a.iters, gamma=a.gamma, kappa=a.kappa, tag=a.tag,
                     lam_kl=a.lam, lr=a.lr if a.lr is not None else LR[a.method]))
    elif a.cmd == "all":
        if not BASE.exists():
            train_base()
        run_all(a.iters)
        figures()
    else:
        figures()


if __name__ == "__main__":
    main()
