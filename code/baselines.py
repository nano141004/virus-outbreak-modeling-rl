"""Baseline policies for Pandemic-v3.

Two reference policies for benchmarking algorithm runs in the next phase:

- random_policy: uniform over MultiDiscrete([4, 3, 4] * 4)
- do_nothing_policy: all-zero action (no lockdown, no travel restriction,
  no vaccination)

Each returns the per-step reward list for one episode.
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym

from env import DEFAULT_EPISODE_STEPS, make_env


def random_policy(env: gym.Env, seed: int, max_steps: int = DEFAULT_EPISODE_STEPS) -> list[float]:
    """Run one episode with uniform-random actions; return per-step rewards."""
    rewards: list[float] = []
    env.reset(seed=seed)
    env.action_space.seed(seed)
    for _ in range(max_steps):
        action = env.action_space.sample()
        _, reward, terminated, truncated, _ = env.step(action)
        rewards.append(float(reward))
        if terminated or truncated:
            break
    return rewards


def do_nothing_policy(env: gym.Env, seed: int, max_steps: int = DEFAULT_EPISODE_STEPS) -> list[float]:
    """Run one episode with all-zero action; return per-step rewards."""
    rewards: list[float] = []
    env.reset(seed=seed)
    do_nothing = np.zeros(12, dtype=np.int64)
    for _ in range(max_steps):
        _, reward, terminated, truncated, _ = env.step(do_nothing)
        rewards.append(float(reward))
        if terminated or truncated:
            break
    return rewards


if __name__ == "__main__":
    env = make_env(max_episode_steps=DEFAULT_EPISODE_STEPS)
    rs = random_policy(env, seed=0)
    dn = do_nothing_policy(env, seed=0)
    print(f"random:     return={sum(rs):>10.2f}  steps={len(rs)}")
    print(f"do-nothing: return={sum(dn):>10.2f}  steps={len(dn)}")
