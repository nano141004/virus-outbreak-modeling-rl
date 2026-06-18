from __future__ import annotations

import argparse
import csv
import json
import os
import time
from dataclasses import dataclass
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stable_baselines3 import A2C, DQN, PPO

from env import CITIES, DEFAULT_EPISODE_STEPS, POPULATION, make_env


@dataclass
class SimConfig:
    n_episodes: int = 50
    max_steps: int = DEFAULT_EPISODE_STEPS
    seed_base: int = 20_000
    bootstrap_reps: int = 2_000
    bootstrap_seed: int = 12345
    bootstrap_percentiles: tuple[float, float, float] = (2.5, 50.0, 97.5)
    verbose: bool = True
    models_dir: str = "models"
    logs_dir: str = "logs"
    figs_dir: str = "figs"


PolicyFn = Callable[[np.ndarray, dict], np.ndarray | int]

DISEASE_GUIDE_LEVELS = (10, 100, 1_000, 10_000, 100_000, 1_000_000)
BUDGET_GUIDE_LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)


def _zero_action(_: np.ndarray, __: dict) -> np.ndarray:
    return np.zeros(12, dtype=np.int64)


def _random_action(_: np.ndarray, ctx: dict) -> np.ndarray:
    return ctx["env"].action_space.sample()


def _sb3_action(model, deterministic: bool = True) -> PolicyFn:
    def act(obs: np.ndarray, _: dict):
        action, _state = model.predict(obs, deterministic=deterministic)
        return action

    return act


def _discrete_uniform_action_to_native(action: int) -> np.ndarray:
    a, rem = divmod(int(action), 12)
    t, v = divmod(rem, 4)
    return np.array([a, t, v] * len(CITIES), dtype=np.int64)


def _native_action_to_city_dict(action: np.ndarray) -> dict:
    arr = np.asarray(action, dtype=np.int64).reshape(-1)
    if arr.shape != (12,):
        raise ValueError(f"native action must have 12 entries, got {arr.shape}")
    return {
        city: {
            "lockdown": int(arr[3 * i + 0]),
            "travel": int(arr[3 * i + 1]),
            "vaccine": int(arr[3 * i + 2]),
        }
        for i, city in enumerate(CITIES)
    }


def _parse_state_vector(raw: str) -> np.ndarray:
    """Parse a 22-value observation from JSON, a CSV string, or a JSON file."""
    source = raw
    if os.path.exists(raw):
        with open(raw, "r", encoding="utf-8") as f:
            source = f.read()

    source = source.strip()
    try:
        parsed = json.loads(source)
    except json.JSONDecodeError:
        parsed = [float(part.strip()) for part in source.split(",") if part.strip()]

    if isinstance(parsed, dict):
        if "state" in parsed:
            parsed = parsed["state"]
        elif "observation" in parsed:
            parsed = parsed["observation"]
        else:
            raise ValueError("state JSON object must contain a 'state' or 'observation' key")

    arr = np.asarray(parsed, dtype=np.float32).reshape(-1)
    if arr.shape != (22,):
        raise ValueError(f"state must contain 22 values, got {arr.shape[0]}")
    return arr


def _policy_action(policy_name: str, obs: np.ndarray, cfg: SimConfig, deterministic: bool = True) -> dict:
    policy_key = policy_name.lower()
    if policy_key == "do_nothing":
        raw_action: int | np.ndarray = _zero_action(obs, {})
        native_action = np.asarray(raw_action, dtype=np.int64)
        action_space = "MultiDiscrete([4,3,4] x 4)"
    elif policy_key == "random":
        env = make_env(max_episode_steps=cfg.max_steps, action_mode="native")
        raw_action = _random_action(obs, {"env": env})
        native_action = np.asarray(raw_action, dtype=np.int64)
        action_space = "MultiDiscrete([4,3,4] x 4)"
        env.close()
    else:
        canonical_name = policy_name.upper()
        model, env = _load_model(canonical_name, cfg)
        if model is None or env is None:
            raise FileNotFoundError(f"could not load model for policy {canonical_name}")
        raw_action, _state = model.predict(obs, deterministic=deterministic)
        if canonical_name == "DQN":
            native_action = _discrete_uniform_action_to_native(int(raw_action))
            action_space = "Discrete(48), decoded to uniform national MultiDiscrete action"
        else:
            native_action = np.asarray(raw_action, dtype=np.int64)
            action_space = "MultiDiscrete([4,3,4] x 4)"
        env.close()

    return {
        "policy": policy_name,
        "deterministic": deterministic,
        "action_space": action_space,
        "raw_action": raw_action.tolist() if hasattr(raw_action, "tolist") else int(raw_action),
        "native_action": native_action.tolist(),
        "decoded_by_city": _native_action_to_city_dict(native_action),
    }


def _extract_policy_rows(
    policy_name: str,
    episode: int,
    step: int,
    action,
    reward: float,
    cumulative_reward: float,
    info: dict,
    is_active_decision: bool,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    normalized_rows, people_rows = [], []
    for city in CITIES:
        c = info["per_city"][city]
        action_row = {
            "policy": policy_name,
            "episode": episode,
            "step": step,
            "city": city,
            "a": int(c["a"]),
            "t": int(c["t"]),
            "v": int(c["v"]),
            "raw_action": json.dumps(action.tolist() if hasattr(action, "tolist") else action),
            "is_active_decision": bool(is_active_decision),
        }
        common = {
            **action_row,
            "reward": reward,
            "cumulative_reward": cumulative_reward,
            "budget": float(info["budget"]),
            "is_absorbing": bool(info["is_absorbing"]),
            "terminal_event": info["terminal_event"] or "",
        }
        normalized_rows.append({
            **common,
            "S": float(c["S"]),
            "E": float(c["E"]),
            "I": float(c["I"]),
            "R": float(c["R"]),
            "D": float(c["D"]),
            "living": float(c["living"]),
            "S_alive_pct": float(c["S_alive_pct"]),
            "E_alive_pct": float(c["E_alive_pct"]),
            "I_alive_pct": float(c["I_alive_pct"]),
            "R_alive_pct": float(c["R_alive_pct"]),
        })
        people_rows.append({
            **common,
            "S": float(c["S_people"]),
            "E": float(c["E_people"]),
            "I": float(c["I_people"]),
            "R": float(c["R_people"]),
            "D": float(c["D_people"]),
            "living": float(c["living_people"]),
        })

    reward_row = {
        "policy": policy_name,
        "episode": episode,
        "step": step,
        **{k: float(v) for k, v in info["reward_components"].items()},
    }
    action_rows = [
        {k: row[k] for k in ("policy", "episode", "step", "city", "a", "t", "v", "raw_action", "is_active_decision")}
        for row in normalized_rows
    ]
    totals_row = {
        "policy": policy_name,
        "episode": episode,
        "step": step,
        "reward": reward,
        "cumulative_reward": cumulative_reward,
        "S_total": float(info["S_total"]),
        "E_total": float(info["E_total"]),
        "I_total": float(info["I_total"]),
        "R_total": float(info["R_total"]),
        "D_total": float(info["D_total"]),
        "living_total": float(info["living_total"]),
        "S_pct": float(info["S_pct"]),
        "E_pct": float(info["E_pct"]),
        "I_pct": float(info["I_pct"]),
        "R_pct": float(info["R_pct"]),
        "D_pct": float(info["D_pct"]),
        "S_alive_pct": float(info["S_alive_pct"]),
        "E_alive_pct": float(info["E_alive_pct"]),
        "I_alive_pct": float(info["I_alive_pct"]),
        "R_alive_pct": float(info["R_alive_pct"]),
        "budget": float(info["budget"]),
        "action_clipped": bool(info["action_clipped"]),
        "is_absorbing": bool(info["is_absorbing"]),
        "is_active_decision": bool(is_active_decision),
        "terminal_event": info["terminal_event"] or "",
    }
    return normalized_rows, people_rows, action_rows, reward_row | totals_row


def run_episode(
    policy_name: str,
    env,
    policy_fn: PolicyFn,
    episode: int,
    seed: int,
    max_steps: int,
) -> dict:
    obs, _info = env.reset(seed=seed)
    if hasattr(env.action_space, "seed"):
        env.action_space.seed(seed)

    cumulative_reward = 0.0
    norm_rows: list[dict] = []
    people_rows: list[dict] = []
    action_rows: list[dict] = []
    reward_rows: list[dict] = []
    total_rows: list[dict] = []
    already_absorbed = False

    for step in range(max_steps):
        is_active_decision = not already_absorbed
        action = policy_fn(obs, {"env": env})
        obs, reward, terminated, truncated, info = env.step(action)
        cumulative_reward += float(reward)
        n_rows, p_rows, a_rows, totals_row = _extract_policy_rows(
            policy_name, episode, step, action, float(reward), cumulative_reward, info, is_active_decision
        )
        norm_rows.extend(n_rows)
        people_rows.extend(p_rows)
        action_rows.extend(a_rows)
        reward_rows.append({
            k: totals_row[k]
            for k in ("policy", "episode", "step", "health", "death", "econ", "progress", "clip", "terminal")
            if k in totals_row
        })
        total_rows.append(totals_row)
        already_absorbed = bool(info["is_absorbing"])
        if terminated or truncated:
            break

    if not total_rows:
        raise RuntimeError("episode produced no transitions")

    final = total_rows[-1]
    peak = max(total_rows, key=lambda row: row["I_total"])
    absorbing_steps = [row["step"] for row in total_rows if row["is_absorbing"]]
    absorbing_step = min(absorbing_steps) if absorbing_steps else ""
    effective_length = int(absorbing_step) + 1 if absorbing_steps else len(total_rows)
    active_rows = [row for row in total_rows if row["is_active_decision"]]
    clipped_actions = sum(1 for row in total_rows if row["action_clipped"])
    active_clipped_actions = sum(1 for row in active_rows if row["action_clipped"])
    initial_infected = total_rows[0]["I_total"]
    final_infected = final["I_total"]
    infection_reduction = 0.0
    if initial_infected > 0:
        infection_reduction = (initial_infected - final_infected) / initial_infected

    summary = {
        "policy": policy_name,
        "episode": episode,
        "seed": seed,
        "return": cumulative_reward,
        "length": len(total_rows),
        "effective_length": effective_length,
        "absorbing_step": absorbing_step,
        "final_S_people": final["S_total"],
        "final_E_people": final["E_total"],
        "final_I_people": final["I_total"],
        "final_R_people": final["R_total"],
        "final_D_people": final["D_total"],
        "final_living_people": final["living_total"],
        "final_S_pct": final["S_pct"],
        "final_E_pct": final["E_pct"],
        "final_I_pct": final["I_pct"],
        "final_R_pct": final["R_pct"],
        "final_D_pct": final["D_pct"],
        "final_S_alive_pct": final["S_alive_pct"],
        "final_E_alive_pct": final["E_alive_pct"],
        "final_I_alive_pct": final["I_alive_pct"],
        "final_R_alive_pct": final["R_alive_pct"],
        "peak_I_people": peak["I_total"],
        "peak_I_pct": peak["I_pct"],
        "peak_I_alive_pct": peak["I_alive_pct"],
        "peak_I_step": peak["step"],
        "infection_reduction_from_step0": infection_reduction,
        "final_budget": final["budget"],
        "clipped_actions": clipped_actions,
        "active_clipped_actions": active_clipped_actions,
        "absorbing_at_end": final["is_absorbing"],
        "terminal_event": final["terminal_event"],
    }
    return {
        "summary": summary,
        "normalized_rows": norm_rows,
        "people_rows": people_rows,
        "action_rows": action_rows,
        "reward_rows": reward_rows,
        "total_rows": total_rows,
    }


def _load_model(name: str, cfg: SimConfig):
    path = os.path.join(cfg.models_dir, f"{name.lower()}.zip")
    if not os.path.exists(path):
        print(f"[SKIP] {name} model not found at {path}")
        return None, None
    try:
        if name == "DQN":
            env = make_env(max_episode_steps=cfg.max_steps, action_mode="dqn_uniform")
            return DQN.load(path, env=env), env
        if name == "PPO":
            env = make_env(max_episode_steps=cfg.max_steps, action_mode="native")
            return PPO.load(path, env=env), env
        if name == "A2C":
            env = make_env(max_episode_steps=cfg.max_steps, action_mode="native")
            return A2C.load(path, env=env), env
    except Exception as exc:  # old 23-dim checkpoints will fail after the env redesign.
        print(f"[SKIP] {name} model at {path} could not be loaded: {exc}")
    return None, None


def _write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _policy_summary(episode_summaries: list[dict]) -> dict:
    payload = {}
    policies = sorted({row["policy"] for row in episode_summaries})
    for policy in policies:
        rows = [row for row in episode_summaries if row["policy"] == policy]
        returns = np.array([row["return"] for row in rows], dtype=np.float64)
        effective_lengths = np.array([row["effective_length"] for row in rows], dtype=np.float64)
        final_i = np.array([row["final_I_people"] for row in rows], dtype=np.float64)
        final_d = np.array([row["final_D_people"] for row in rows], dtype=np.float64)
        final_i_alive = np.array([row["final_I_alive_pct"] for row in rows], dtype=np.float64)
        peak_i = np.array([row["peak_I_people"] for row in rows], dtype=np.float64)
        peak_i_alive = np.array([row["peak_I_alive_pct"] for row in rows], dtype=np.float64)
        budgets = np.array([row["final_budget"] for row in rows], dtype=np.float64)
        terminal_events = {
            event: int(sum(1 for row in rows if row["terminal_event"] == event))
            for event in sorted({row["terminal_event"] for row in rows})
        }
        payload[policy] = {
            "n_episodes": len(rows),
            "return_mean": float(returns.mean()),
            "return_std": float(returns.std()),
            "effective_length_mean": float(effective_lengths.mean()),
            "final_I_people_mean": float(final_i.mean()),
            "final_D_people_mean": float(final_d.mean()),
            "final_I_alive_pct_mean": float(final_i_alive.mean()),
            "peak_I_people_mean": float(peak_i.mean()),
            "peak_I_alive_pct_mean": float(peak_i_alive.mean()),
            "final_budget_mean": float(budgets.mean()),
            "absorbing_episodes": int(sum(1 for row in rows if row["absorbing_at_end"])),
            "terminal_events": terminal_events,
        }
    return payload


def _episode_metric_matrix(rows: list[dict], metric: str) -> tuple[list[int], np.ndarray]:
    episodes = sorted({int(row["episode"]) for row in rows})
    steps = sorted({int(row["step"]) for row in rows})
    step_to_col = {step: i for i, step in enumerate(steps)}
    matrix = np.full((len(episodes), len(steps)), np.nan, dtype=np.float64)
    for r, episode in enumerate(episodes):
        ep_rows = [row for row in rows if int(row["episode"]) == episode]
        last_val = np.nan
        for row in sorted(ep_rows, key=lambda item: int(item["step"])):
            last_val = float(row[metric])
            matrix[r, step_to_col[int(row["step"])]] = last_val
        # Defensive forward-fill for policies that may truncate early.
        if not np.isnan(last_val):
            for c in range(len(steps)):
                if np.isnan(matrix[r, c]):
                    matrix[r, c] = last_val
    return steps, matrix


def _episode_action_intensity_matrix(action_rows: list[dict]) -> tuple[list[int], np.ndarray]:
    episodes = sorted({int(row["episode"]) for row in action_rows})
    steps = sorted({int(row["step"]) for row in action_rows})
    step_to_col = {step: i for i, step in enumerate(steps)}
    matrix = np.full((len(episodes), len(steps)), np.nan, dtype=np.float64)
    for r, episode in enumerate(episodes):
        ep_rows = [row for row in action_rows if int(row["episode"]) == episode]
        for step in steps:
            rows_at_step = [row for row in ep_rows if int(row["step"]) == step]
            if not rows_at_step:
                continue
            vals = [
                float(row["a"]) + float(row["t"]) + float(row["v"])
                for row in rows_at_step
            ]
            matrix[r, step_to_col[step]] = float(np.mean(vals))
        last_val = np.nan
        for c in range(len(steps)):
            if np.isnan(matrix[r, c]):
                matrix[r, c] = last_val
            else:
                last_val = matrix[r, c]
    return steps, matrix


def _bootstrap_mean_percentile_curves(
    matrix: np.ndarray,
    *,
    n_resamples: int,
    percentiles: tuple[float, float, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Bootstrap seed trajectories and return percentile curves of the mean.

    This mirrors the Facebook bootstrapped idea: sample observed seeds with
    replacement, compute the statistic for each resample, then take percentile
    bands. The statistic here is the mean trajectory at every timestep.
    """
    n_episodes = matrix.shape[0]
    boot_means = np.empty((n_resamples, matrix.shape[1]), dtype=np.float64)
    for i in range(n_resamples):
        sample_idx = rng.integers(0, n_episodes, size=n_episodes)
        boot_means[i] = np.nanmean(matrix[sample_idx], axis=0)
    return np.percentile(boot_means, percentiles, axis=0)


def _write_bootstrap_curve_rows(
    rows_out: list[dict],
    policy: str,
    metric: str,
    steps: list[int],
    percentile_curves: np.ndarray,
    percentiles: tuple[float, float, float],
) -> None:
    for col, step in enumerate(steps):
        row = {
            "policy": policy,
            "metric": metric,
            "step": step,
        }
        for p_idx, pct in enumerate(percentiles):
            row[f"p{pct:g}"] = float(percentile_curves[p_idx, col])
        rows_out.append(row)


def _plot_total_metric(
    total_rows: list[dict],
    metric: str,
    ylabel: str,
    path: str,
    cfg: SimConfig,
    bootstrap_curve_rows: list[dict],
) -> None:
    policies = sorted({row["policy"] for row in total_rows})
    n_policies = len(policies)
    fig, axes = plt.subplots(
        n_policies,
        1,
        figsize=(8, max(3.0, 2.4 * n_policies)),
        sharex=True,
        squeeze=False,
    )
    rng = np.random.default_rng(cfg.bootstrap_seed)
    for ax, policy in zip(axes[:, 0], policies):
        rows = [row for row in total_rows if row["policy"] == policy]
        steps, matrix = _episode_metric_matrix(rows, metric)

        # Show each seed/episode trajectory directly.
        for seed_curve in matrix:
            ax.plot(steps, seed_curve, color="0.6", alpha=0.18, linewidth=0.8)

        percentile_curves = _bootstrap_mean_percentile_curves(
            matrix,
            n_resamples=cfg.bootstrap_reps,
            percentiles=cfg.bootstrap_percentiles,
            rng=rng,
        )
        _write_bootstrap_curve_rows(
            bootstrap_curve_rows,
            policy,
            metric,
            steps,
            percentile_curves,
            cfg.bootstrap_percentiles,
        )

        low, mid, high = percentile_curves
        ax.plot(steps, low, linestyle="--", color="tab:blue", linewidth=1.4, label=f"p{cfg.bootstrap_percentiles[0]:g}")
        ax.plot(steps, mid, linestyle="-", color="tab:blue", linewidth=2.0, label=f"p{cfg.bootstrap_percentiles[1]:g}")
        ax.plot(steps, high, linestyle="--", color="tab:blue", linewidth=1.4, label=f"p{cfg.bootstrap_percentiles[2]:g}")
        ax.set_ylabel(ylabel)
        ax.set_title(policy)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)
    axes[-1, 0].set_xlabel("episode step")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_action_heatmap(action_rows: list[dict], path: str) -> None:
    if not action_rows:
        return
    def as_bool(value) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes"}
        return bool(value)

    action_rows = [row for row in action_rows if as_bool(row["is_active_decision"])]
    if not action_rows:
        return
    policies = sorted({row["policy"] for row in action_rows})
    labels = []
    data = []
    for policy in policies:
        for city in CITIES:
            rows = [row for row in action_rows if row["policy"] == policy and row["city"] == city]
            if not rows:
                continue
            city_label = "srg" if city == "srq" else city
            labels.append(f"{policy}-{city_label}")
            data.append([
                np.mean([float(row["a"]) for row in rows]),
                np.mean([float(row["t"]) for row in rows]),
                np.mean([float(row["v"]) for row in rows]),
            ])
    fig, ax = plt.subplots(figsize=(6, max(4, 0.35 * len(labels))))
    im = ax.imshow(np.asarray(data), aspect="auto", cmap="viridis")
    ax.set_xticks([0, 1, 2], labels=["lockdown", "travel", "vaccine"])
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_title("Mean active action level by policy and city")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _first_absorbing_by_episode(rows: list[dict]) -> list[dict]:
    def as_bool(value) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes"}
        return bool(value)

    episodes = sorted({int(row["episode"]) for row in rows})
    markers: list[dict] = []
    for episode in episodes:
        ep_rows = sorted(
            [row for row in rows if int(row["episode"]) == episode],
            key=lambda item: int(item["step"]),
        )
        for row in ep_rows:
            if as_bool(row["is_absorbing"]):
                markers.append({
                    "episode": episode,
                    "step": int(row["step"]),
                    "terminal_event": row["terminal_event"] or "absorbing",
                })
                break
    return markers


def _terminal_marker_label(markers: list[dict], total_episodes: int) -> str:
    if not markers:
        return "no absorbing entry"
    counts = {
        event: sum(1 for marker in markers if marker["terminal_event"] == event)
        for event in sorted({marker["terminal_event"] for marker in markers})
    }
    events = ", ".join(f"{event} {count}/{total_episodes}" for event, count in counts.items())
    median_step = int(round(float(np.median([marker["step"] for marker in markers]))))
    return f"self-loop median t={median_step}; {events}"


def _add_absorbing_marker(ax, rows: list[dict]) -> str:
    markers = _first_absorbing_by_episode(rows)
    if not markers:
        return "no absorbing entry"
    median_step = float(np.median([marker["step"] for marker in markers]))
    ax.axvline(median_step, color="tab:purple", linestyle=":", linewidth=1.6, alpha=0.9)
    total_episodes = len({int(row["episode"]) for row in rows})
    return _terminal_marker_label(markers, total_episodes)


def _add_disease_y_guides(ax) -> None:
    ax.set_yticks(DISEASE_GUIDE_LEVELS)
    for y in DISEASE_GUIDE_LEVELS:
        ax.axhline(y, color="0.75", linewidth=0.7, linestyle=":", alpha=0.65, zorder=0)


def _add_budget_y_guides(ax) -> None:
    ax.set_yticks(BUDGET_GUIDE_LEVELS)
    for y in BUDGET_GUIDE_LEVELS:
        ax.axhline(y, color="0.75", linewidth=0.7, linestyle=":", alpha=0.65, zorder=0)


def _plot_bootstrap_band(
    ax,
    steps: list[int],
    matrix: np.ndarray,
    cfg: SimConfig,
    *,
    color: str,
    label: str,
    linestyle: str = "-",
    alpha: float = 0.15,
) -> None:
    for seed_curve in matrix:
        ax.plot(steps, seed_curve, color=color, alpha=0.12, linewidth=0.7)

    percentile_curves = _bootstrap_mean_percentile_curves(
        matrix,
        n_resamples=cfg.bootstrap_reps,
        percentiles=cfg.bootstrap_percentiles,
        rng=np.random.default_rng(cfg.bootstrap_seed),
    )
    low, mid, high = percentile_curves
    ax.plot(
        steps,
        low,
        color=color,
        linewidth=1.2,
        linestyle="--",
        alpha=0.85,
        label=f"{label} p{cfg.bootstrap_percentiles[0]:g}",
    )
    ax.plot(
        steps,
        mid,
        color=color,
        linewidth=2.0,
        linestyle=linestyle,
        label=f"{label} p{cfg.bootstrap_percentiles[1]:g}",
    )
    ax.plot(
        steps,
        high,
        color=color,
        linewidth=1.2,
        linestyle="--",
        alpha=0.85,
        label=f"{label} p{cfg.bootstrap_percentiles[2]:g}",
    )


def run_simulation(cfg: SimConfig) -> None:
    os.makedirs(cfg.logs_dir, exist_ok=True)
    os.makedirs(cfg.figs_dir, exist_ok=True)

    episode_summaries: list[dict] = []
    normalized_rows: list[dict] = []
    people_rows: list[dict] = []
    action_rows: list[dict] = []
    reward_rows: list[dict] = []
    total_rows: list[dict] = []
    bootstrap_curve_rows: list[dict] = []

    policies: list[tuple[str, PolicyFn, object]] = []
    policies.append(("random", _random_action, make_env(max_episode_steps=cfg.max_steps, action_mode="native")))
    policies.append(("do_nothing", _zero_action, make_env(max_episode_steps=cfg.max_steps, action_mode="native")))

    for name in ("DQN", "PPO", "A2C"):
        model, env = _load_model(name, cfg)
        if model is not None and env is not None:
            policies.append((name, _sb3_action(model), env))

    for policy_name, policy_fn, env in policies:
        print("\n" + "=" * 60)
        print(f"Simulating {policy_name}")
        print("=" * 60)
        t0 = time.time()
        for ep in range(cfg.n_episodes):
            seed = cfg.seed_base + ep
            result = run_episode(policy_name, env, policy_fn, ep, seed, cfg.max_steps)
            episode_summaries.append(result["summary"])
            normalized_rows.extend(result["normalized_rows"])
            people_rows.extend(result["people_rows"])
            action_rows.extend(result["action_rows"])
            reward_rows.extend(result["reward_rows"])
            total_rows.extend(result["total_rows"])
            if cfg.verbose:
                s = result["summary"]
                print(
                    f"  ep {ep + 1:>3d}/{cfg.n_episodes} "
                    f"return={s['return']:>10.2f} "
                    f"final_I={s['final_I_people']:>10.0f} "
                    f"budget={s['final_budget']:.3f}"
                )
        env.close()
        print(f"{policy_name} simulated in {time.time() - t0:.1f}s")

    _write_csv(os.path.join(cfg.logs_dir, "episode_summary.csv"), episode_summaries)
    _write_csv(os.path.join(cfg.logs_dir, "seird_trajectory_normalized.csv"), normalized_rows)
    _write_csv(os.path.join(cfg.logs_dir, "seird_trajectory_people.csv"), people_rows)
    _write_csv(os.path.join(cfg.logs_dir, "action_trace.csv"), action_rows)
    _write_csv(os.path.join(cfg.logs_dir, "reward_components.csv"), reward_rows)
    _write_csv(os.path.join(cfg.logs_dir, "total_trajectory.csv"), total_rows)

    summary = {
        "config": {
            "n_episodes": cfg.n_episodes,
            "max_steps": cfg.max_steps,
            "seed_base": cfg.seed_base,
            "bootstrap_reps": cfg.bootstrap_reps,
            "bootstrap_seed": cfg.bootstrap_seed,
            "bootstrap_percentiles": list(cfg.bootstrap_percentiles),
        },
        "policy_summary": _policy_summary(episode_summaries),
    }
    with open(os.path.join(cfg.logs_dir, "policy_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    _plot_combined_disease_log(total_rows, os.path.join(cfg.figs_dir, "combined_disease_trajectory.png"), cfg)
    _plot_budget_with_actions(total_rows, action_rows, os.path.join(cfg.figs_dir, "budget_over_time_with_actions.png"), cfg)
    _write_csv(os.path.join(cfg.logs_dir, "bootstrap_curve_percentiles.csv"), bootstrap_curve_rows)
    _plot_action_heatmap(action_rows, os.path.join(cfg.figs_dir, "action_heatmap_by_city.png"))

    print(f"\nSaved descriptive evaluation outputs to {cfg.logs_dir}/ and {cfg.figs_dir}/")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run policy simulations or query a trained policy for one state."
    )
    parser.add_argument("--n-episodes", type=int, default=SimConfig.n_episodes)
    parser.add_argument("--max-steps", type=int, default=SimConfig.max_steps)
    parser.add_argument("--seed-base", type=int, default=SimConfig.seed_base)
    parser.add_argument("--bootstrap-reps", type=int, default=SimConfig.bootstrap_reps)
    parser.add_argument("--bootstrap-seed", type=int, default=SimConfig.bootstrap_seed)
    parser.add_argument("--models-dir", default=SimConfig.models_dir)
    parser.add_argument("--logs-dir", default=SimConfig.logs_dir)
    parser.add_argument("--figs-dir", default=SimConfig.figs_dir)
    parser.add_argument("--quiet", action="store_true", help="suppress per-episode simulation output")
    parser.add_argument(
        "--act",
        choices=["random", "do_nothing", "DQN", "PPO", "A2C"],
        help="print the selected policy action for one provided state instead of running simulations",
    )
    parser.add_argument(
        "--state",
        help="22-value state as JSON array, comma-separated values, or path to a JSON file",
    )
    parser.add_argument(
        "--stochastic-action",
        action="store_true",
        help="sample stochastic SB3 actions instead of deterministic model actions",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    cfg = SimConfig(
        n_episodes=args.n_episodes,
        max_steps=args.max_steps,
        seed_base=args.seed_base,
        bootstrap_reps=args.bootstrap_reps,
        bootstrap_seed=args.bootstrap_seed,
        verbose=not args.quiet,
        models_dir=args.models_dir,
        logs_dir=args.logs_dir,
        figs_dir=args.figs_dir,
    )

    if args.act:
        if not args.state:
            raise SystemExit("--state is required when using --act")
        obs = _parse_state_vector(args.state)
        result = _policy_action(args.act, obs, cfg, deterministic=not args.stochastic_action)
        print(json.dumps(result, indent=2))
        return

    run_simulation(cfg)


def _plot_combined_disease_log(total_rows: list[dict], path: str, cfg: SimConfig) -> None:
    policies = sorted({row["policy"] for row in total_rows})
    n_policies = len(policies)
    fig, axes = plt.subplots(
        n_policies, 1, figsize=(8, max(3.0, 2.4 * n_policies)), sharex=True, squeeze=False
    )
    for ax, policy in zip(axes[:, 0], policies):
        rows = [row for row in total_rows if row["policy"] == policy]

        steps_i, matrix_i = _episode_metric_matrix(rows, "I_total")
        steps_d, matrix_d = _episode_metric_matrix(rows, "D_total")
        _plot_bootstrap_band(
            ax,
            steps_i,
            matrix_i,
            cfg,
            color="red",
            label="Active infected",
        )
        _plot_bootstrap_band(
            ax,
            steps_d,
            matrix_d,
            cfg,
            color="black",
            label="Cumulative deaths",
            alpha=0.10,
        )
        
        ax.set_yscale("log")
        ax.set_ylim(1, 15_000_000)
        _add_disease_y_guides(ax)
        ax.set_ylabel("people (log scale)")
        ax.set_title(policy)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)
    axes[-1, 0].set_xlabel("episode step")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_budget_with_actions(total_rows: list[dict], action_rows: list[dict], path: str, cfg: SimConfig) -> None:
    policies = sorted({row["policy"] for row in total_rows})
    n_policies = len(policies)
    fig, axes = plt.subplots(
        n_policies, 1, figsize=(8, max(3.0, 2.4 * n_policies)), sharex=True, squeeze=False
    )
    for ax, policy in zip(axes[:, 0], policies):
        rows = [row for row in total_rows if row["policy"] == policy]
        steps, matrix = _episode_metric_matrix(rows, "budget")
        _plot_bootstrap_band(
            ax,
            steps,
            matrix,
            cfg,
            color="tab:blue",
            label="Budget",
        )
        _add_budget_y_guides(ax)
        
        p_actions = [r for r in action_rows if r["policy"] == policy]
        if p_actions:
            steps_a, action_matrix = _episode_action_intensity_matrix(p_actions)
            ax2 = ax.twinx()
            _plot_bootstrap_band(
                ax2,
                steps_a,
                action_matrix,
                cfg,
                color="tab:orange",
                label="Action intensity",
                alpha=0.18,
            )
            ax2.set_ylabel("agg. action level", color="tab:orange")
            ax2.tick_params(axis='y', labelcolor="tab:orange")
            ax2.set_ylim(0, 8) # Max theoretical: a(3) + t(2) + v(3) = 8
            ax2.legend(loc="upper right", fontsize=8)
            
        ax.set_ylabel("budget fraction", color="tab:blue")
        ax.tick_params(axis='y', labelcolor="tab:blue")
        ax.set_title(policy)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)
    axes[-1, 0].set_xlabel("episode step")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
