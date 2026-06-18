"""
Virus-outbreak intervention environment with continuous SEIRD per city.

The MDP is infinite-horizon: calendar time is not part of the observation and
episode cutoffs are handled outside the environment, typically with Gymnasium's
TimeLimit wrapper. Disease-ending outcomes are represented as absorbing
self-loops instead of Gym termination.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from gymnasium.envs.registration import register, registry


# ------------------------------------------------------------------------------
# Constants & parameter dataclasses

CITIES = ["jkt", "smr", "mks", "srq"]
N_CITIES = 4
DEFAULT_EPISODE_STEPS = 104
OBS_DIM = 22
ENV_ID = "virus-outbreak-intervention/PandemicResponse-v0"

POPULATION = np.array([10_600_000, 850_000, 1_500_000, 280_000], dtype=np.int64)
OMEGA = np.array([1.0, 5.0, 4.0, 10.0], dtype=np.float64)
PHI   = np.array([10.0, 3.0, 4.0, 1.0], dtype=np.float64)

CONNECTIVITY = np.array([
    [0.00, 0.10, 0.15, 0.05],   # jkt -> others
    [0.20, 0.00, 0.05, 0.05],   # smr -> others
    [0.25, 0.05, 0.00, 0.10],   # mks -> others
    [0.10, 0.05, 0.15, 0.00],   # srq -> others
], dtype=np.float64)

A_MAX = 3
T_MAX = 2
V_MAX = 3


@dataclass(frozen=True)
class EpiParams:
    beta_0: float = 1.2
    sigma: float = 0.7
    gamma: float = 0.7
    mu: float = 0.015
    omega: float = 0.005
    nu_max: float = 0.04
    alpha_lockdown: float = 0.6
    beta_vax: float = 0.5


@dataclass(frozen=True)
class EconParams:
    kappa_r: float = 0.10
    kappa_t: float = 0.05
    kappa_v: float = 0.04
    kappa_recov: float = 0.03


@dataclass(frozen=True)
class RewardWeights:
    lambda_H: float = 100.0
    # Deaths are scaled per 100k population so the signal is not lost in tiny
    # normalized fractions.
    lambda_D: float = 100.0
    lambda_E: float = 10.0
    lambda_P: float = 5.0
    lambda_C: float = 5.0
    lambda_B: float = 20.0
    r_term: float = 200.0
    r_high_death_eradication: float = -100.0
    r_catastrophe: float = -500.0


# Per-week marginal cost as fraction of starting budget (B = 1.0).
ACTION_COSTS = {
    "a": [0.0, 0.0005, 0.0010, 0.0020],
    "t": [0.0, 0.0005, 0.0010],
    "v": [0.0, 0.0030, 0.0060, 0.0100],
}

CITY_CATASTROPHE_DEATH_PCT = 0.05
TOTAL_CATASTROPHE_DEATH_PCT = 0.01
ERADICATION_MAX_DEATH_PCT = 0.005
ERADICATION_THRESHOLD = 1e-5

EPI_PARAMS = EpiParams()
ECON_PARAMS = EconParams()
REWARD_WEIGHTS = RewardWeights()


# ------------------------------------------------------------------------------
# EnvState dataclass

@dataclass
class EnvState:
    S: np.ndarray
    E: np.ndarray
    I: np.ndarray
    R: np.ndarray
    D: np.ndarray
    econ: float
    budget: float
    t: int
    absorbing: bool = False
    terminal_event: str | None = None

    def copy(self) -> "EnvState":
        return EnvState(
            S=self.S.copy(), E=self.E.copy(), I=self.I.copy(),
            R=self.R.copy(), D=self.D.copy(),
            econ=self.econ, budget=self.budget, t=self.t,
            absorbing=self.absorbing, terminal_event=self.terminal_event,
        )


def _initial_state(rng: np.random.Generator | None,
                   stochastic: bool) -> EnvState:
    """Gateway-Import scenario from README §8."""
    S = np.ones(N_CITIES, dtype=np.float64)
    E = np.zeros(N_CITIES, dtype=np.float64)
    I = np.zeros(N_CITIES, dtype=np.float64)
    R = np.zeros(N_CITIES, dtype=np.float64)
    D = np.zeros(N_CITIES, dtype=np.float64)

    if stochastic and rng is not None:
        i0 = float(rng.uniform(1e-4, 1e-3))
    else:
        i0 = 5e-4
    E[0] = i0
    I[0] = i0
    S[0] = 1.0 - E[0] - I[0]

    return EnvState(
        S=S, E=E, I=I, R=R, D=D,
        econ=1.0, budget=1.0, t=0,
        absorbing=False, terminal_event=None,
    )


# ------------------------------------------------------------------------------
# Helpers 

def _decode_action(action) -> dict:
    """Length-12 vector → per-city {a, t, v} dict.

    Layout: [a_jkt, t_jkt, v_jkt, a_smr, t_smr, v_smr,
             a_mks, t_mks, v_mks, a_srq, t_srq, v_srq].
    """
    arr = np.asarray(action, dtype=np.int64).reshape(-1)
    if arr.shape != (12,):
        raise ValueError(f"action shape must be (12,), got {arr.shape}")
    decoded: dict[str, dict[str, int]] = {}
    for i, c in enumerate(CITIES):
        decoded[c] = {
            "a": int(arr[3 * i + 0]),
            "t": int(arr[3 * i + 1]),
            "v": int(arr[3 * i + 2]),
        }
    return decoded


def _action_cost(decoded: dict) -> float:
    total = 0.0
    for c in CITIES:
        total += ACTION_COSTS["a"][decoded[c]["a"]]
        total += ACTION_COSTS["t"][decoded[c]["t"]]
        total += ACTION_COSTS["v"][decoded[c]["v"]]
    return total


def _clip_action(decoded: dict, budget: float) -> tuple[dict, bool]:
    """Downgrade per §5.3 priority: v_c (highest level first) → a_c → t_c.

    Tie-break: lowest city index in CITIES order.
    """
    clipped = {c: dict(decoded[c]) for c in CITIES}
    if _action_cost(clipped) <= budget + 1e-12:
        return clipped, False

    while _action_cost(clipped) > budget + 1e-12:
        max_v = max(clipped[c]["v"] for c in CITIES)
        if max_v > 0:
            for c in CITIES:
                if clipped[c]["v"] == max_v:
                    clipped[c]["v"] -= 1
                    break
            continue
        max_a = max(clipped[c]["a"] for c in CITIES)
        if max_a > 0:
            for c in CITIES:
                if clipped[c]["a"] == max_a:
                    clipped[c]["a"] -= 1
                    break
            continue
        max_t = max(clipped[c]["t"] for c in CITIES)
        if max_t > 0:
            for c in CITIES:
                if clipped[c]["t"] == max_t:
                    clipped[c]["t"] -= 1
                    break
            continue
        # All-zero action has cost 0 ≤ any non-negative budget; should not reach here.
        break

    return clipped, True


def _effective_beta(beta_0: float, a_c: int, R_c: float,
                    alpha_lockdown: float, beta_vax: float) -> float:
    return beta_0 * (1.0 - alpha_lockdown * a_c / A_MAX) * (1.0 - beta_vax * R_c)


def _compute_I_eff(I: np.ndarray, t_per_city: np.ndarray) -> np.ndarray:
    """Force-of-infection per city, including cross-city imports.

    I_eff[c] = I[c] + att_dst[c] · Σ_{c'} W[c', c] · att_src[c'] · I[c']
    with att = 1 - t / T_MAX (same vector at both endpoints).
    Diagonal of W is 0 so summing over all c' is safe.
    """
    att = 1.0 - t_per_city.astype(np.float64) / T_MAX
    incoming = CONNECTIVITY.T @ (att * I.astype(np.float64))
    return I.astype(np.float64) + att * incoming


def _vax_flow(v_c: int, nu_max: float) -> float:
    if v_c <= 0:
        return 0.0
    return nu_max * v_c / V_MAX


def _seird_step(state_c: tuple,
                beta_eff: float,
                I_eff_c: float,
                vax_rate: float,
                params: EpiParams,
                rng: np.random.Generator,
                pop: int) -> tuple:
    """One-city stochastic SEIRD update.

    Returns new (S, E, I, R, D) as proportions in [0, 1] summing to 1.
    """
    S, E, I, R, D = state_c
    n_S = int(round(S * pop))
    n_E = int(round(E * pop))
    n_I = int(round(I * pop))
    n_R = int(round(R * pop))

    # Clamp every probability to [0, 1] before binomial draws.
    p_vax = float(np.clip(vax_rate, 0.0, 1.0))
    p_inf = float(np.clip(beta_eff * I_eff_c, 0.0, 1.0))
    p_inc = float(np.clip(params.sigma, 0.0, 1.0))
    p_rec = float(np.clip(params.gamma * (1.0 - params.mu), 0.0, 1.0))
    # Death is conditional on not having recovered this step.
    denom = max(1.0 - p_rec, 1e-12)
    p_die = float(np.clip(params.gamma * params.mu / denom, 0.0, 1.0))
    p_wane = float(np.clip(params.omega, 0.0, 1.0))

    n_vax       = int(rng.binomial(n_S, p_vax))                            # S → R
    n_inf_new   = int(rng.binomial(max(n_S - n_vax, 0), p_inf))             # S → E
    n_incubated = int(rng.binomial(n_E, p_inc))                             # E → I
    n_recovered = int(rng.binomial(n_I, p_rec))                             # I → R
    n_died      = int(rng.binomial(max(n_I - n_recovered, 0), p_die))       # I → D
    n_waned     = int(rng.binomial(n_R, p_wane))                            # R → S

    new_n_S = n_S - n_vax - n_inf_new + n_waned
    new_n_E = n_E - n_incubated + n_inf_new
    new_n_I = n_I - n_recovered - n_died + n_incubated
    new_n_R = n_R - n_waned + n_vax + n_recovered

    new_S = max(new_n_S, 0) / pop
    new_E = max(new_n_E, 0) / pop
    new_I = max(new_n_I, 0) / pop
    new_R = max(new_n_R, 0) / pop
    new_D = D + n_died / pop

    # Conserve mass: residual goes back into S (rounding drift, not biology).
    total = new_S + new_E + new_I + new_R + new_D
    new_S += (1.0 - total)
    new_S = float(np.clip(new_S, 0.0, 1.0))
    return new_S, new_E, new_I, new_R, new_D


def _economy_step(econ: float, decoded: dict, params: EconParams) -> float:
    sum_phi = float(PHI.sum())
    a_arr = np.array([decoded[c]["a"] for c in CITIES])
    t_arr = np.array([decoded[c]["t"] for c in CITIES])
    v_arr = np.array([decoded[c]["v"] for c in CITIES])
    restrict_drag = params.kappa_r * float((PHI * (a_arr >= 2)).sum()) / sum_phi
    travel_drag   = params.kappa_t * float((PHI * (t_arr >= 1)).sum()) / sum_phi
    vax_drag      = params.kappa_v * float(v_arr.sum()) / (N_CITIES * V_MAX)
    all_zero = (restrict_drag == 0.0 and travel_drag == 0.0 and vax_drag == 0.0)
    recovery = params.kappa_recov if all_zero else 0.0
    new_econ = econ - restrict_drag - travel_drag - vax_drag + recovery
    return float(np.clip(new_econ, 0.0, 1.0))


def _compute_reward(prev: EnvState, new: EnvState, decoded: dict,
                    did_clip: bool, weights: RewardWeights,
                    reward_shaping: bool) -> tuple[float, dict]:
    health_term = -weights.lambda_H * float((OMEGA * new.I).sum())
    new_deaths = float((POPULATION * (new.D - prev.D)).sum())
    death_per_100k = new_deaths / float(POPULATION.sum()) * 100_000.0
    death_term = -weights.lambda_D * death_per_100k
    econ_term   = -weights.lambda_E * (1.0 - new.econ)
    budget_term = weights.lambda_B * new.budget
    if reward_shaping:
        delta_R = new.R - prev.R
        progress_term = weights.lambda_P * float(np.clip(delta_R, 0.0, None).sum())
    else:
        progress_term = 0.0
    clip_term = -weights.lambda_C * float(did_clip)
    components = {
        "health":   float(health_term),
        "death":    float(death_term),
        "econ":     float(econ_term),
        "budget":   float(budget_term),
        "progress": float(progress_term),
        "clip":     float(clip_term),
    }
    total = float(sum(components.values()))
    return total, components


def _terminal_event(state: EnvState) -> str | None:
    total_death_pct = float((POPULATION * state.D).sum()) / float(POPULATION.sum())
    total_active_pct = float((POPULATION * (state.E + state.I)).sum()) / float(POPULATION.sum())
    city_catastrophe = bool(np.any(state.D > CITY_CATASTROPHE_DEATH_PCT))
    total_catastrophe = total_death_pct > TOTAL_CATASTROPHE_DEATH_PCT
    eradicated = bool(total_active_pct < ERADICATION_THRESHOLD)
    if city_catastrophe or total_catastrophe:
        return "catastrophe"
    if eradicated:
        if total_death_pct > ERADICATION_MAX_DEATH_PCT:
            return "eradication_high_deaths"
        return "eradication"
    return None


# ------------------------------------------------------------------------------
# Obs packing

def _pack_obs(state: EnvState) -> np.ndarray:
    obs = np.empty(OBS_DIM, dtype=np.float32)
    for i in range(N_CITIES):
        obs[5 * i + 0] = state.S[i]
        obs[5 * i + 1] = state.E[i]
        obs[5 * i + 2] = state.I[i]
        obs[5 * i + 3] = state.R[i]
        obs[5 * i + 4] = state.D[i]
    obs[20] = state.econ
    obs[21] = state.budget
    np.clip(obs, 0.0, 1.0, out=obs)
    return obs


def _unpack_obs(obs: np.ndarray) -> EnvState:
    """Test-only inverse of _pack_obs."""
    arr = np.asarray(obs, dtype=np.float64).reshape(-1)
    if arr.shape != (OBS_DIM,):
        raise ValueError(f"obs shape must be ({OBS_DIM},), got {arr.shape}")
    S = np.empty(N_CITIES); E = np.empty(N_CITIES); I = np.empty(N_CITIES)
    R = np.empty(N_CITIES); D = np.empty(N_CITIES)
    for i in range(N_CITIES):
        S[i], E[i], I[i], R[i], D[i] = arr[5 * i: 5 * i + 5]
    return EnvState(
        S=S, E=E, I=I, R=R, D=D,
        econ=float(arr[20]), budget=float(arr[21]),
        t=0,
    )


# ------------------------------------------------------------------------------
# andemicEnv class

class PandemicEnv(gym.Env):

    metadata = {"render_modes": ["human", "ansi"], "render_fps": 4}

    def __init__(self,
                 stochastic_start: bool = False,
                 reward_shaping: bool = True,
                 render_mode: str | None = None):
        super().__init__()
        self.stochastic_start = bool(stochastic_start)
        self.reward_shaping = bool(reward_shaping)
        self.render_mode = render_mode

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32,
        )
        self.action_space = spaces.MultiDiscrete([4, 3, 4] * 4)

        self.epi_params = EPI_PARAMS
        self.econ_params = ECON_PARAMS
        self.reward_weights = REWARD_WEIGHTS

        self._state: EnvState | None = None

    # ---------- Gymnasium API ----------

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._state = _initial_state(self.np_random, self.stochastic_start)
        info = self._build_info(self._state, decoded=None,
                                did_clip=False, components=None)
        return _pack_obs(self._state), info

    def step(self, action):
        if self._state is None:
            raise RuntimeError("must call reset() before step()")

        # 1) Coerce + validate action
        action = np.asarray(action, dtype=np.int64).reshape(-1)
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action: {action}")

        if self._state.absorbing:
            self._state = self._state.copy()
            self._state.t += 1
            decoded = _decode_action(np.zeros(12, dtype=np.int64))
            info = self._build_info(
                self._state, decoded=decoded, did_clip=False,
                components=self._zero_reward_components(),
            )
            return _pack_obs(self._state), 0.0, False, False, info

        # 2) Decode
        decoded = _decode_action(action)
        # 3) Clip against budget
        clipped, did_clip = _clip_action(decoded, self._state.budget)

        # 4) Snapshot prev
        prev = self._state.copy()

        # 5) Cross-city I_eff (computed once, then per-city in parallel)
        t_per_city = np.array([clipped[c]["t"] for c in CITIES], dtype=np.int64)
        I_eff = _compute_I_eff(prev.I, t_per_city)

        # 6) Per-city SEIRD update
        new_S = np.empty(N_CITIES); new_E = np.empty(N_CITIES); new_I = np.empty(N_CITIES)
        new_R = np.empty(N_CITIES); new_D = np.empty(N_CITIES)
        for i, c in enumerate(CITIES):
            beta_eff = _effective_beta(
                self.epi_params.beta_0, clipped[c]["a"], float(prev.R[i]),
                self.epi_params.alpha_lockdown, self.epi_params.beta_vax,
            )
            vax_rate = _vax_flow(clipped[c]["v"], self.epi_params.nu_max)
            s, e, ii, r, d = _seird_step(
                (float(prev.S[i]), float(prev.E[i]), float(prev.I[i]),
                 float(prev.R[i]), float(prev.D[i])),
                beta_eff=beta_eff,
                I_eff_c=float(I_eff[i]),
                vax_rate=vax_rate,
                params=self.epi_params,
                rng=self.np_random,
                pop=int(POPULATION[i]),
            )
            new_S[i] = s; new_E[i] = e; new_I[i] = ii; new_R[i] = r; new_D[i] = d

        # 7) Economy
        new_econ = _economy_step(prev.econ, clipped, self.econ_params)

        # 8) Budget
        new_budget = float(np.clip(prev.budget - _action_cost(clipped), 0.0, 1.0))

        # 9) Time
        new_t = prev.t + 1

        # 10) Bundle new state
        self._state = EnvState(
            S=new_S, E=new_E, I=new_I, R=new_R, D=new_D,
            econ=new_econ, budget=new_budget, t=new_t,
        )

        # 11) Reward
        reward, components = _compute_reward(
            prev, self._state, clipped, did_clip,
            self.reward_weights, self.reward_shaping,
        )

        # 12) Absorbing-state entry. Episode cutoffs are external TimeLimit logic.
        terminal_event = _terminal_event(self._state)
        if terminal_event is not None:
            self._state.absorbing = True
            self._state.terminal_event = terminal_event

        # 13) One-time terminal reward on entry into the absorbing state.
        if terminal_event == "eradication":
            reward += self.reward_weights.r_term
            components["terminal"] = float(self.reward_weights.r_term)
        elif terminal_event == "eradication_high_deaths":
            reward += self.reward_weights.r_high_death_eradication
            components["terminal"] = float(self.reward_weights.r_high_death_eradication)
        elif terminal_event == "catastrophe":
            reward += self.reward_weights.r_catastrophe
            components["terminal"] = float(self.reward_weights.r_catastrophe)
        else:
            components["terminal"] = 0.0

        # 14) Info
        info = self._build_info(self._state, decoded=clipped,
                                did_clip=did_clip, components=components)

        return _pack_obs(self._state), float(reward), False, False, info

    def render(self):
        if self._state is None or self.render_mode is None:
            return None
        line = (f"t={self._state.t:03d} "
                f"I_total={float((POPULATION * self._state.I).sum()):.0f} "
                f"D_total={float((POPULATION * self._state.D).sum()):.0f} "
                f"B={self._state.budget:.2f} "
                f"E={self._state.econ:.2f} "
                f"absorbing={self._state.absorbing}")
        if self.render_mode == "human":
            print(line)
            return None
        if self.render_mode == "ansi":
            return line
        return None

    def close(self):
        pass

    # ---------- internals ----------

    @staticmethod
    def _zero_reward_components() -> dict[str, float]:
        return {
            "health": 0.0,
            "death": 0.0,
            "econ": 0.0,
            "progress": 0.0,
            "clip": 0.0,
            "terminal": 0.0,
        }

    def _build_info(self, state: EnvState, decoded: dict | None,
                    did_clip: bool, components: dict | None) -> dict:
        per_city: dict[str, dict[str, Any]] = {}
        for i, c in enumerate(CITIES):
            living_city = float(state.S[i] + state.E[i] + state.I[i] + state.R[i])
            living_city_denominator = max(living_city, 1e-12)
            entry: dict[str, Any] = {
                "S": float(state.S[i]),
                "E": float(state.E[i]),
                "I": float(state.I[i]),
                "R": float(state.R[i]),
                "D": float(state.D[i]),
                "living": living_city,
                "S_alive_pct": float(state.S[i] / living_city_denominator),
                "E_alive_pct": float(state.E[i] / living_city_denominator),
                "I_alive_pct": float(state.I[i] / living_city_denominator),
                "R_alive_pct": float(state.R[i] / living_city_denominator),
                "S_people": float(POPULATION[i] * state.S[i]),
                "E_people": float(POPULATION[i] * state.E[i]),
                "I_people": float(POPULATION[i] * state.I[i]),
                "R_people": float(POPULATION[i] * state.R[i]),
                "D_people": float(POPULATION[i] * state.D[i]),
                "living_people": float(POPULATION[i] * living_city),
            }
            if decoded is not None:
                entry["a"] = int(decoded[c]["a"])
                entry["t"] = int(decoded[c]["t"])
                entry["v"] = int(decoded[c]["v"])
            else:
                entry["a"] = 0
                entry["t"] = 0
                entry["v"] = 0
            per_city[c] = entry
        totals = {
            "S": float((POPULATION * state.S).sum()),
            "E": float((POPULATION * state.E).sum()),
            "I": float((POPULATION * state.I).sum()),
            "R": float((POPULATION * state.R).sum()),
            "D": float((POPULATION * state.D).sum()),
        }
        population_total = float(POPULATION.sum())
        living_total = totals["S"] + totals["E"] + totals["I"] + totals["R"]
        living_denominator = max(living_total, 1e-12)
        return {
            "step": int(state.t),
            "S_total": totals["S"],
            "E_total": totals["E"],
            "I_total": totals["I"],
            "R_total": totals["R"],
            "D_total": totals["D"],
            "S_pct": totals["S"] / population_total,
            "E_pct": totals["E"] / population_total,
            "I_pct": totals["I"] / population_total,
            "R_pct": totals["R"] / population_total,
            "D_pct": totals["D"] / population_total,
            "living_total": living_total,
            "S_alive_pct": totals["S"] / living_denominator,
            "E_alive_pct": totals["E"] / living_denominator,
            "I_alive_pct": totals["I"] / living_denominator,
            "R_alive_pct": totals["R"] / living_denominator,
            "budget":  float(state.budget),
            "action_clipped": bool(did_clip),
            "is_absorbing": bool(state.absorbing),
            "terminal_event": state.terminal_event,
            "per_city": per_city,
            "reward_components": components if components is not None else self._zero_reward_components(),
        }


def register_env() -> None:
    if ENV_ID not in registry:
        register(id=ENV_ID, entry_point="env:PandemicEnv")


def make_env(
    *,
    stochastic_start: bool = False,
    reward_shaping: bool = True,
    render_mode: str | None = None,
    max_episode_steps: int | None = DEFAULT_EPISODE_STEPS,
    action_mode: str = "native",
) -> gym.Env:
    register_env()
    env = gym.make(
        ENV_ID,
        stochastic_start=stochastic_start,
        reward_shaping=reward_shaping,
        render_mode=render_mode,
    )
    if max_episode_steps is not None:
        env = gym.wrappers.TimeLimit(env, max_episode_steps=max_episode_steps)
    if action_mode == "dqn_uniform":
        from wrappers import UniformNationalDQNWrapper

        env = UniformNationalDQNWrapper(env)
    elif action_mode != "native":
        raise ValueError(f"unknown action_mode={action_mode!r}")
    return env


register_env()


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env

    env = make_env(max_episode_steps=None)
    check_env(env.unwrapped)
    print("env_checker: OK")

    rollout_env = make_env(max_episode_steps=DEFAULT_EPISODE_STEPS)
    obs, info = rollout_env.reset(seed=0)
    total_reward = 0.0
    for _ in range(DEFAULT_EPISODE_STEPS):
        action = rollout_env.action_space.sample()
        obs, reward, terminated, truncated, info = rollout_env.step(action)
        total_reward += reward
        if terminated or truncated:
            break
    print(f"random rollout total reward: {total_reward:.2f}")
    print(f"final  I_total={info['I_total']:.0f}  D_total={info['D_total']:.0f}  B={info['budget']:.3f}")
