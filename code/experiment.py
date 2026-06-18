from __future__ import annotations

import os
import time
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback

from baselines import do_nothing_policy, random_policy
from env import DEFAULT_EPISODE_STEPS, make_env


GAMMA = 0.99
TRAIN_SEED = 0
VALIDATION_SEEDS = list(range(5))
FINAL_EVAL_SEEDS = list(range(30))
VALIDATION_SEED_BASE = 10_000
FINAL_EVAL_SEED_BASE = 20_000
EVAL_FREQ = 2_000
BOOTSTRAP_REPS = 2_000
BOOTSTRAP_SEED = 12345
BOOTSTRAP_PERCENTILES = (2.5, 50.0, 97.5)

TIMESTEPS = {
    "DQN": 50_000,
    "PPO": 50_000,
    "A2C": 50_000,
}

LOGS_DIR = "logs"
FIGS_DIR = "figs"
MODELS_DIR = "models"


@dataclass(frozen=True)
class AlgorithmSpec:
    name: str
    action_mode: str


ALGORITHMS = [
    AlgorithmSpec("DQN", "dqn_uniform"),
    AlgorithmSpec("PPO", "native"),
    AlgorithmSpec("A2C", "native"),
]


def native_env():
    return make_env(max_episode_steps=DEFAULT_EPISODE_STEPS, action_mode="native")


def dqn_env():
    return make_env(max_episode_steps=DEFAULT_EPISODE_STEPS, action_mode="dqn_uniform")


def eval_sb3_model(model, env_fn, seeds: list[int], seed_base: int) -> tuple[list[float], list[int]]:
    env = env_fn()
    returns, lengths = [], []
    for s in seeds:
        obs, _ = env.reset(seed=seed_base + s)
        ep_r, ep_l = 0.0, 0
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_r += float(reward)
            ep_l += 1
            if terminated or truncated:
                break
        returns.append(ep_r)
        lengths.append(ep_l)
    env.close()
    return returns, lengths


def eval_baseline(policy_fn, seeds: list[int], seed_base: int) -> list[float]:
    returns = []
    for s in seeds:
        env = native_env()
        rewards = policy_fn(env, seed=seed_base + s, max_steps=DEFAULT_EPISODE_STEPS)
        env.close()
        returns.append(float(sum(rewards)))
    return returns


class PeriodicEvalCallback(BaseCallback):
    """Evaluate a policy every eval_freq environment steps.

    Each value is a full-episode, undiscounted return over the finite evaluation
    protocol. The x-axis is training environment steps, not episode time.
    """

    def __init__(
        self,
        env_fn,
        eval_freq: int,
        eval_seeds: list[int],
        seed_base: int,
        best_model_path: str,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.env_fn = env_fn
        self.eval_freq = eval_freq
        self.eval_seeds = eval_seeds
        self.seed_base = seed_base
        self.best_model_path = best_model_path
        self.best_mean_return = -np.inf
        self.history: dict[str, list] = {
            "timestep": [],
            "mean_return": [],
            "std_return": [],
            "returns": [],
        }

    def _on_step(self) -> bool:
        if self.num_timesteps % self.eval_freq < self.training_env.num_envs:
            rs, _ = eval_sb3_model(self.model, self.env_fn, self.eval_seeds, self.seed_base)
            mean_return = float(np.mean(rs))
            std_return = float(np.std(rs))
            self.history["timestep"].append(int(self.num_timesteps))
            self.history["mean_return"].append(mean_return)
            self.history["std_return"].append(std_return)
            self.history["returns"].append([float(r) for r in rs])
            if mean_return > self.best_mean_return:
                self.best_mean_return = mean_return
                self.model.save(self.best_model_path)
            if self.verbose:
                print(
                    f"   [eval@{self.num_timesteps:>7d}] "
                    f"mean_return={mean_return:>8.2f} std={std_return:>7.2f}"
                )
        return True


def train_dqn():
    env_fn = dqn_env
    model = DQN(
        "MlpPolicy",
        env_fn(),
        learning_rate=1e-3,
        buffer_size=20_000,
        learning_starts=1_000,
        batch_size=64,
        gamma=GAMMA,
        target_update_interval=500,
        train_freq=4,
        gradient_steps=1,
        exploration_fraction=0.3,
        exploration_final_eps=0.05,
        policy_kwargs=dict(net_arch=[128, 128]),
        seed=TRAIN_SEED,
        verbose=0,
    )
    cb = PeriodicEvalCallback(
        env_fn,
        eval_freq=EVAL_FREQ,
        eval_seeds=VALIDATION_SEEDS,
        seed_base=VALIDATION_SEED_BASE,
        best_model_path=os.path.join(MODELS_DIR, "dqn"),
        verbose=1,
    )
    t0 = time.time()
    model.learn(total_timesteps=TIMESTEPS["DQN"], callback=cb)
    elapsed = time.time() - t0
    model.save(os.path.join(MODELS_DIR, "dqn_final"))
    print(f"DQN trained in {elapsed:.1f}s")
    return model, env_fn, cb.history, elapsed


def train_ppo():
    env_fn = native_env
    model = PPO(
        "MlpPolicy",
        env_fn(),
        learning_rate=3e-4,
        n_steps=512,
        batch_size=128,
        n_epochs=10,
        gamma=GAMMA,
        gae_lambda=0.95,
        clip_range=0.2,
        policy_kwargs=dict(net_arch=[128, 128]),
        seed=TRAIN_SEED,
        verbose=0,
    )
    cb = PeriodicEvalCallback(
        env_fn,
        eval_freq=EVAL_FREQ,
        eval_seeds=VALIDATION_SEEDS,
        seed_base=VALIDATION_SEED_BASE,
        best_model_path=os.path.join(MODELS_DIR, "ppo"),
        verbose=1,
    )
    t0 = time.time()
    model.learn(total_timesteps=TIMESTEPS["PPO"], callback=cb)
    elapsed = time.time() - t0
    model.save(os.path.join(MODELS_DIR, "ppo_final"))
    print(f"PPO trained in {elapsed:.1f}s")
    return model, env_fn, cb.history, elapsed


def train_a2c():
    env_fn = native_env
    model = A2C(
        "MlpPolicy",
        env_fn(),
        learning_rate=7e-4,
        n_steps=64,
        gamma=GAMMA,
        gae_lambda=0.95,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(net_arch=[128, 128]),
        seed=TRAIN_SEED,
        verbose=0,
    )
    cb = PeriodicEvalCallback(
        env_fn,
        eval_freq=EVAL_FREQ,
        eval_seeds=VALIDATION_SEEDS,
        seed_base=VALIDATION_SEED_BASE,
        best_model_path=os.path.join(MODELS_DIR, "a2c"),
        verbose=1,
    )
    t0 = time.time()
    model.learn(total_timesteps=TIMESTEPS["A2C"], callback=cb)
    elapsed = time.time() - t0
    model.save(os.path.join(MODELS_DIR, "a2c_final"))
    print(f"A2C trained in {elapsed:.1f}s")
    return model, env_fn, cb.history, elapsed


def write_summary(results: dict[str, dict], train_times: dict[str, float | None]) -> list[str]:
    print()
    print(f"{'policy':<14}  {'mean':>10}  {'std':>10}  {'train_time':>12}")
    print("-" * 54)
    summary_lines = []
    for name, d in results.items():
        m = float(np.mean(d["returns"]))
        s = float(np.std(d["returns"]))
        t = train_times[name]
        t_str = f"{t:>9.1f}s" if t is not None else f"{'N/A':>10}"
        line = f"{name:<14}  {m:>10.2f}  {s:>10.2f}  {t_str:>12}"
        print(line)
        summary_lines.append(line)
    return summary_lines


def bootstrap_percentile_curves(
    matrix: np.ndarray,
    rng: np.random.Generator,
    percentiles: tuple[float, float, float] = BOOTSTRAP_PERCENTILES,
    reps: int = BOOTSTRAP_REPS,
) -> np.ndarray:
    """Bootstrap validation mean returns at each checkpoint.

    The single training run is evaluated on several validation seeds. For each
    checkpoint, resample those validation returns with replacement and summarize
    the bootstrapped mean.
    """
    if matrix.ndim != 2:
        raise ValueError(f"matrix must be 2D, got shape={matrix.shape}")
    # matrix shape: checkpoint x validation_seed
    n_checkpoints, n_eval = matrix.shape
    samples = rng.integers(0, n_eval, size=(reps, n_eval))
    out = np.empty((len(percentiles), n_checkpoints), dtype=np.float64)
    for checkpoint_idx in range(n_checkpoints):
        returns = matrix[checkpoint_idx]
        boot_means = returns[samples].mean(axis=1)
        out[:, checkpoint_idx] = np.percentile(boot_means, percentiles)
    return out


def write_learning_csvs(curves: dict[str, dict]) -> None:
    raw_path = os.path.join(LOGS_DIR, "learning_curve_raw.csv")
    boot_path = os.path.join(LOGS_DIR, "learning_curve_bootstrap.csv")

    with open(raw_path, "w", encoding="utf-8") as f:
        f.write("algorithm,train_seed,timestep,validation_seed,return,mean_return,std_return\n")
        for algo, curve in curves.items():
            for idx, timestep in enumerate(curve["timestep"]):
                returns = curve["returns"][idx]
                mean_return = curve["mean_return"][idx]
                std_return = curve["std_return"][idx]
                for val_seed, ret in zip(VALIDATION_SEEDS, returns):
                    f.write(
                        f"{algo},{TRAIN_SEED},{timestep},{val_seed},"
                        f"{ret:.6f},{mean_return:.6f},{std_return:.6f}\n"
                    )

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    with open(boot_path, "w", encoding="utf-8") as f:
        f.write("algorithm,timestep,p2.5,p50,p97.5,n_validation_seeds\n")
        for algo, curve in curves.items():
            timesteps = curve["timestep"]
            matrix = np.asarray(curve["returns"], dtype=np.float64)
            percentiles = bootstrap_percentile_curves(matrix, rng)
            for col, timestep in enumerate(timesteps):
                f.write(
                    f"{algo},{timestep},"
                    f"{percentiles[0, col]:.6f},{percentiles[1, col]:.6f},"
                    f"{percentiles[2, col]:.6f},{matrix.shape[1]}\n"
                )


def plot_learning_curves(curves: dict[str, dict]) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    colors = {"DQN": "tab:blue", "PPO": "tab:red", "A2C": "tab:purple"}
    rng = np.random.default_rng(BOOTSTRAP_SEED)

    for name, curve in curves.items():
        timesteps = curve["timestep"]
        matrix = np.asarray(curve["returns"], dtype=np.float64)
        color = colors.get(name, "tab:gray")

        for val_seed_curve in matrix.T:
            ax.plot(timesteps, val_seed_curve, color=color, alpha=0.12, linewidth=0.8)

        low, mid, high = bootstrap_percentile_curves(matrix, rng)
        ax.plot(timesteps, low, linestyle="--", color=color, linewidth=1.3, label=f"{name} p2.5")
        ax.plot(timesteps, mid, linestyle="-", color=color, linewidth=2.1, label=f"{name} p50")
        ax.plot(timesteps, high, linestyle="--", color=color, linewidth=1.3, label=f"{name} p97.5")

    ax.set_xlabel("env steps")
    ax.set_ylabel(f"validation episodic return ({DEFAULT_EPISODE_STEPS}-step sum)")
    ax.set_title("Learning curves from one training seed")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=14))
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS_DIR, "learning_curves.png"), dpi=150)
    plt.close(fig)


def plot_eval_summary(results: dict[str, dict]) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    names = list(results.keys())
    means = [np.mean(results[n]["returns"]) for n in names]
    stds = [np.std(results[n]["returns"]) for n in names]
    colors = ["#bbb", "#888", "tab:blue", "tab:red", "tab:purple"]
    ax.bar(names, means, yerr=stds, capsize=6, color=colors[:len(names)])
    ax.set_ylabel(f"mean return ({len(FINAL_EVAL_SEEDS)} final eval seeds)")
    ax.set_title(f"Final eval (gamma={GAMMA})")
    ax.axhline(0, color="black", lw=0.5)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS_DIR, "algos_compare.png"), dpi=120)
    plt.close(fig)


def main():
    os.makedirs(LOGS_DIR, exist_ok=True)
    os.makedirs(FIGS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    trainers = {
        "DQN": train_dqn,
        "PPO": train_ppo,
        "A2C": train_a2c,
    }
    trained = {}
    curves: dict[str, dict] = {}
    selection_rows: list[dict] = []
    train_times = {"random": None, "do_nothing": None}

    for spec in ALGORITHMS:
        note = "restricted uniform-national action wrapper" if spec.name == "DQN" else "native MultiDiscrete"
        print("\n" + "=" * 72)
        print(f"Training {spec.name} seed {TRAIN_SEED} ({note})")
        print("=" * 72)
        _model, env_fn, curve, elapsed = trainers[spec.name]()
        trained[spec.name] = {"env_fn": env_fn}
        curves[spec.name] = curve
        train_times[spec.name] = elapsed
        best_idx = int(np.argmax(curve["mean_return"]))
        best_mean = float(curve["mean_return"][best_idx])
        best_step = int(curve["timestep"][best_idx])
        selection_rows.append(
            {
                "algorithm": spec.name,
                "best_timestep": best_step,
                "best_mean_return": best_mean,
                "train_time": elapsed,
            }
        )
        print(
            f"Selected {spec.name} checkpoint at step {best_step} "
            f"(validation mean return={best_mean:.2f})"
        )

    print("\n" + "=" * 72)
    print(f"Final eval over {len(FINAL_EVAL_SEEDS)} seeds")
    print("=" * 72)

    results: dict[str, dict] = {}
    print("Evaluating random_policy ...")
    results["random"] = {"returns": eval_baseline(random_policy, FINAL_EVAL_SEEDS, FINAL_EVAL_SEED_BASE)}
    print("Evaluating do_nothing_policy ...")
    results["do_nothing"] = {"returns": eval_baseline(do_nothing_policy, FINAL_EVAL_SEEDS, FINAL_EVAL_SEED_BASE)}

    for name, trained_info in trained.items():
        print(f"Evaluating {name} ...")
        model_cls = {"DQN": DQN, "PPO": PPO, "A2C": A2C}[name]
        env_fn = trained_info["env_fn"]
        env = env_fn()
        model = model_cls.load(os.path.join(MODELS_DIR, name.lower()), env=env)
        rs, lengths = eval_sb3_model(model, env_fn, FINAL_EVAL_SEEDS, FINAL_EVAL_SEED_BASE)
        env.close()
        results[name] = {"returns": rs, "lengths": lengths}

    summary_lines = write_summary(results, train_times)
    write_learning_csvs(curves)

    with open(os.path.join(LOGS_DIR, "algos_results.txt"), "w", encoding="utf-8") as f:
        f.write(f"Virus-outbreak intervention eval ({len(FINAL_EVAL_SEEDS)} final eval seeds, gamma={GAMMA})\n")
        f.write("DQN is a restricted uniform-national baseline; PPO/A2C use native MultiDiscrete actions.\n")
        f.write(
            f"Training seed: {TRAIN_SEED}. Validation seeds: {VALIDATION_SEEDS} "
            f"(base={VALIDATION_SEED_BASE}). Final eval seed base: {FINAL_EVAL_SEED_BASE}.\n"
        )
        f.write(
            "Selected model per algorithm = best validation checkpoint within the single training run; "
            "final eval seeds are not used for selection.\n"
        )
        f.write("=" * 72 + "\n")
        f.write(f"{'policy':<14}  {'mean':>10}  {'std':>10}  {'train_time':>12}\n")
        f.write("-" * 54 + "\n")
        for line in summary_lines:
            f.write(line + "\n")
        f.write("\nModel selection:\n")
        f.write(f"{'algorithm':<10}  {'train_seed':>10}  {'best_step':>9}  {'validation_mean':>16}  {'train_time':>10}\n")
        for row in selection_rows:
            f.write(
                f"{row['algorithm']:<10}  {TRAIN_SEED:>10}  "
                f"{row['best_timestep']:>9}  {row['best_mean_return']:>16.2f}  "
                f"{row['train_time']:>9.1f}s\n"
            )
        f.write("\nPer-seed returns:\n")
        f.write(f"{'seed':>4}  " + "  ".join(f"{n:>10}" for n in results.keys()) + "\n")
        for i, s in enumerate(FINAL_EVAL_SEEDS):
            row = f"{s:>4}  " + "  ".join(f"{results[n]['returns'][i]:>10.2f}" for n in results.keys())
            f.write(row + "\n")

    plot_learning_curves(curves)
    plot_eval_summary(results)
    print(
        f"\nWrote {LOGS_DIR}/algos_results.txt, "
        f"{LOGS_DIR}/learning_curve_raw.csv, "
        f"{LOGS_DIR}/learning_curve_bootstrap.csv, "
        f"{FIGS_DIR}/learning_curves.png, {FIGS_DIR}/algos_compare.png"
    )


if __name__ == "__main__":
    main()
