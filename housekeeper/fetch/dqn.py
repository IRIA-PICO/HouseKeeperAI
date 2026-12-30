"""Double DQN for tasks that last different times (SMDP Q-learning with a neural network).

    target = R + discount^seconds * Q_target(s', argmax_a Q(s', a))

R already holds the discounted cost of the whole task. Compared with ordinary DQN only the exponent changes, and
that is why it is written here: Stable-Baselines3 uses the same discount for every transition. Options that make
no sense in a state (delivering with an empty tray) are masked when acting and in the target.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from housekeeper.fetch.tasks import N_FEATURES, N_OPTIONS, House, HouseTasks, TaskConfig, View, evaluate

COST_SCALE = 100.0      # rewards are divided by this for the network


def make_network(hidden: int = 128) -> nn.Sequential:
    return nn.Sequential(nn.Linear(N_FEATURES, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, N_OPTIONS))


class LearnedPolicy:
    """Chooses the valid option with the highest value."""

    def __init__(self, network: nn.Module):
        self.network = network.eval()

    def values(self, view: View) -> np.ndarray:
        """Expected discounted cost from now on, as a negative number, for each option (-inf if not valid)."""
        with torch.no_grad():
            q = self.network(torch.from_numpy(view.features())[None])[0].numpy() * COST_SCALE
        return np.where(view.mask(), q, -np.inf)

    def __call__(self, view: View) -> int:
        return int(np.argmax(self.values(view)))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.network.state_dict(), path)

    @classmethod
    def load(cls, path: Path) -> "LearnedPolicy":
        network = make_network()
        network.load_state_dict(torch.load(path, weights_only=True))
        return cls(network)


def train(houses: list[House], seed: int = 0, decisions: int = 400_000, config: TaskConfig | None = None,
          validation: list[House] | None = None, log=print, batch: int = 256, buffer: int = 200_000,
          learn_every: int = 4, warm_up: int = 5_000, episode_s: float = 600.0,
          checks: int = 100) -> tuple[LearnedPolicy, list[dict]]:
    """Returns the policy of the best validation (average of `checks` episodes) and the learning curve."""
    torch.manual_seed(seed)
    rng = np.random.default_rng([7005, seed])
    config = config or TaskConfig()
    online, target = make_network(), make_network()
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.Adam(online.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.LinearLR(optimizer, 1.0, 0.05, decisions // learn_every)
    policy = LearnedPolicy(online)

    S, S2 = np.zeros((buffer, N_FEATURES), np.float32), np.zeros((buffer, N_FEATURES), np.float32)
    M2 = np.zeros((buffer, N_OPTIONS), bool)
    A, R, G = np.zeros(buffer, np.int64), np.zeros(buffer, np.float32), np.zeros(buffer, np.float32)

    env, episode = HouseTasks(houses, config), 0
    view = env.reset(1_000_000 * (seed + 1))
    curve, best = [], (np.inf, None)
    for n in range(decisions + 1):
        if n % (decisions // 20) == 0:
            cost = float(np.mean([r["cost_per_min"] for r in evaluate(policy, validation or houses, range(checks), config)]))
            curve.append({"seed": seed, "decisions": n, "cost_per_min": cost})
            log(f"seed {seed}  {n:>7} decisions  cost {cost:.1f}")
            if cost < best[0]:
                best = cost, {k: v.clone() for k, v in online.state_dict().items()}
        epsilon = max(0.05, 1.0 - 0.95 * n / (0.3 * decisions))
        state, valid = view.features(), view.mask()
        option = int(rng.choice(np.flatnonzero(valid))) if rng.random() < epsilon else policy(view)
        seconds, reward = env.step(option)
        view = env.view()
        i = n % buffer
        S[i], A[i], R[i], G[i] = state, option, reward / COST_SCALE, config.discount ** seconds
        S2[i], M2[i] = view.features(), view.mask()
        if env.time > episode_s:        # a cut, not an end: the last value still looks ahead
            episode += 1
            view = env.reset(1_000_000 * (seed + 1) + episode)
        if n < warm_up or n % learn_every:
            continue
        k = rng.integers(min(n + 1, buffer), size=batch)
        s2, m2 = torch.from_numpy(S2[k]), torch.from_numpy(M2[k])
        with torch.no_grad():
            choice = online(s2).masked_fill(~m2, -1e9).argmax(1, keepdim=True)
            goal = torch.from_numpy(R[k]) + torch.from_numpy(G[k]) * target(s2).gather(1, choice)[:, 0]
        value = online(torch.from_numpy(S[k])).gather(1, torch.from_numpy(A[k])[:, None])[:, 0]
        loss = nn.functional.smooth_l1_loss(value, goal)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(online.parameters(), 10.0)
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            for old, new in zip(target.parameters(), online.parameters()):
                old.lerp_(new, 0.005)
    online.load_state_dict(best[1])
    return LearnedPolicy(online), curve
