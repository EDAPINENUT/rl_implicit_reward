"""Deterministic updates of the original endpoints after 'Next step' or 'One step'.

No data is sampled or fitted here. The first update must coincide with lesson_data.json.
The fixed-offset recurrence is a teaching experiment, not an optimizer for a shared policy.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
METHOD_STEPS = 100
COMPARISON_STEPS = 2000
METHOD_SECONDS = 28
COMPARISON_SECONDS = 32


@dataclass(frozen=True)
class Trace:
    method: str
    x: np.ndarray       # (steps + 1, K, 2), including the unmodified starting state
    reward: np.ndarray  # (steps + 1, K)
    delta: np.ndarray   # step n -> n+1, including the proposed step from the last displayed state

    @property
    def mean(self):
        return self.reward.mean(1)

    @property
    def steps(self):
        return len(self.x) - 1

    @property
    def fixed_at(self):
        vanishes = np.flatnonzero((self.delta == 0).all(axis=(1, 2)))
        return int(vanishes[0]) if len(vanishes) else None

    def span(self, count):
        """Largest distance between two positions of the same endpoint in a window."""
        recent = self.x[-count:]
        return float(np.linalg.norm(recent[:, None] - recent[None, :], axis=-1).max())


def simulate(data, method, steps=None):
    """Rescore each new endpoint. Keep the first step's noise, offsets and step size.

    The target noise is held fixed between steps, and the observations are detached
    *within* each gradient. The predicted means are independent. In the comparison
    the common reference and centered advantages are recalculated on each side.
    """
    compare = method in ("I", "U")
    if method not in ("dpok", "flowgrpo", "art", "fdfo", "I", "U"):
        raise ValueError(method)
    raw = data["compare" if compare else method]
    field = data["dpok"]
    peaks = np.asarray(field["peaks"])
    heights = np.asarray(field["amplitudes"])
    levels, width = field["levels"], field["width"]
    if steps is None:
        steps = COMPARISON_STEPS if compare else METHOD_STEPS
    k = len(raw["x"])
    lr = raw["lr"]
    positions = np.empty((steps + 1, k, 2), dtype=np.float64)
    rewards = np.empty((steps + 1, k), dtype=np.float64)
    changes = np.empty_like(positions)
    positions[0] = raw["x"]
    if method in ("dpok", "flowgrpo"):
        noise = np.array(raw["delta"])
    if compare:
        weights = np.asarray(raw["W_" + method])
    for n, x in enumerate(positions):
        dist2 = np.square(x[:, None, :] - peaks).sum(axis=-1)
        smooth = np.exp(-dist2 / (2 * width ** 2)) @ heights
        r = rewards[n] = np.floor(levels * smooth) / levels
        centered = r - r.mean() if np.ptp(r) else np.zeros_like(r)
        if method == "dpok":
            d = (r - raw["V"])[:, None] * noise / raw["sigma2"]
        elif method == "flowgrpo":
            adv = centered / (r.std(ddof=0) + raw["eps"])
            d = adv[:, None] * noise / raw["sigma2"]
        elif method == "fdfo":
            gap = x[0] - x[1]
            z = np.square(gap).mean() + 4e-6
            d = (r[0] - r[1]) * gap / (z * raw["t"])
        else:
            contributions = centered[:, None] * (x - x.mean(axis=0))
            if method == "art":
                cov = contributions.mean(axis=0)
                rms = np.sqrt(np.square(cov).mean())
                d = cov / rms if rms > 0 else np.zeros_like(cov)
            else:
                d = weights @ contributions
        changes[n] = lr * d / k
        if n < steps:
            positions[n + 1] = x + changes[n]
    if not np.isfinite(positions).all():
        raise ArithmeticError(f"{method}: non-finite positions")
    target = raw["next_" + method] if compare else raw["x_new"]
    np.testing.assert_allclose(positions[1], target, atol=1e-12, rtol=0)
    np.testing.assert_allclose(changes[0], raw["step_" + method] if compare else raw["update"],
                               atol=1e-12, rtol=0)
    np.testing.assert_array_equal(rewards[0], raw["r"])
    if not compare:
        np.testing.assert_array_equal(rewards[1], raw["r_new"])
    return Trace(method, positions, rewards, changes)


def check():
    """Check all claims in the narration and compare with much longer traces."""
    data = json.loads((BASE / "lesson_data.json").read_text())
    for method in ("dpok", "flowgrpo", "art", "fdfo", "I", "U"):
        tr = simulate(data, method)
        extended = simulate(data, method, 5000)
        np.testing.assert_array_equal(extended.x[:len(tr.x)], tr.x)
        if method in ("art", "fdfo", "U"):
            np.testing.assert_allclose(extended.x - extended.x[:, :1],
                                       np.broadcast_to(tr.x[0] - tr.x[0, 0], extended.x.shape),
                                       rtol=0, atol=1e-10)
        if method == "dpok":
            np.testing.assert_allclose(extended.x[69:-10], extended.x[79:], rtol=0, atol=1e-10)
            assert all(not np.allclose(tr.x[80:90], tr.x[80+i:90+i]) for i in range(1, 10))
            assert tr.span(20) < .012
            assert (extended.delta[19:, 1] == 0).all()
            assert np.all(np.ptp(tr.reward[-21:, [0, 2, 3]], axis=0) > 0)
        elif method == "art":
            np.testing.assert_allclose(np.linalg.norm(extended.delta, axis=2), .02 * np.sqrt(2))
            assert tr.fixed_at is None and tr.span(40) < .06
        elif method == "U":
            assert tr.fixed_at is None and 0 < tr.span(101) < .0005
            assert 0.000235 < np.linalg.norm(tr.x[-101:, 2] - tr.x[-101, 2], axis=1).max() < 0.000236
        else:
            stop, value = {"flowgrpo": (17, 0.), "fdfo": (6, .6), "I": (276, .7)}[method]
            assert tr.fixed_at == stop
            assert np.all(extended.reward[stop:] == value) and not extended.delta[stop:].any()
        print(f"{method:9}  step {tr.steps:4}, fixed at {str(tr.fixed_at):>4}, "
              f"last 20 mean {tr.mean[-20:].mean():.6f}, span {tr.span(20):.6g}")


if __name__ == "__main__":
    check()
