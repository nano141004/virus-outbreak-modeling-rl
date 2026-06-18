"""
Action-space wrappers for Pandemic-v3.

UniformNationalDQNWrapper exposes a single Discrete(48) action that
replicates one (a, t, v) triple to all four cities. This loses the
per-city decision structure but is the only way to wire the env into
stable-baselines3's DQN, which only supports Discrete action spaces.

Per-city policies are recovered by PPO/A2C which handle MultiDiscrete natively.
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class UniformNationalDQNWrapper(gym.ActionWrapper):
    """Discrete(48) → MultiDiscrete([4,3,4]*4), same action for all 4 cities.

    The 48 = 4 (lockdown) · 3 (travel) · 4 (vaccine) joint sub-actions for
    one city are replicated across all four cities.
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        # Decompose: action_id = ((a · 3) + t) · 4 + v   with a ∈ [0,4), t ∈ [0,3), v ∈ [0,4)
        self.action_space = spaces.Discrete(4 * 3 * 4)

    def action(self, action: int) -> np.ndarray:
        a, rem = divmod(int(action), 12)   # a ∈ [0, 4)
        t, v = divmod(rem, 4)              # t ∈ [0, 3), v ∈ [0, 4)
        # Replicate the single per-city triple across all 4 cities
        return np.array([a, t, v] * 4, dtype=np.int64)
