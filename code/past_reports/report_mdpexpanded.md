# p2gym — Expanded Pandemic MDP (4 Cities, Continuous SEIRD)

## 1. Environment

The original 2-city tabular MDP (see `report_mdpv2.md`) has been
**expanded** into a full continuous-state Gymnasium environment with
stochastic SEIRD dynamics across **4 cities** (Jakarta, Samarinda,
Makassar, Surabaya).

| Component         | Shape                                                     |
| ----------------- | --------------------------------------------------------- |
| Observation space | `Box(0, 1, shape=(23,))` — per-city `(S,E,I,R,D)` × 4 + econ + budget + t/H |
| Action space      | `MultiDiscrete([4,3,4] × 4)` — per-city `(lockdown, travel, vaccine)` |
| Horizon           | 104 weeks (`truncated=True` at `t = 104`)                |
| Discount          | γ = 0.99                                                  |
| Start state       | Gateway-Import: infection seeded in Jakarta only          |

Key differences from the v2 tabular MDP:

- **Continuous state** (23-dim float) instead of `Discrete(256)`.
- **Stochastic transitions** via binomial draws on each SEIRD compartment.
- **Per-city actions** — each city independently chooses lockdown level,
  travel restriction, and vaccination effort.
- **Cross-city coupling** via a connectivity matrix governing imported
  infection force.
- **Budget constraint** — actions cost resources; overspending triggers
  automatic downgrade (clipping).

The environment passes `gymnasium.utils.env_checker.check_env` and is
fully compatible with Stable-Baselines3.

## 2. Algorithms Tested

Four deep RL algorithms were trained, plus two baselines. All trained
algorithms use γ = 0.99 and neural networks with `[128, 128]` hidden
layers.

### 2.1 Baselines

- **Random** — uniform random action from `MultiDiscrete([4,3,4] × 4)`
  every step.
- **Do-nothing** — constant all-zero action (no lockdown, no travel
  restriction, no vaccination).

### 2.2 DQN (Stable-Baselines3)

Standard DQN with ε-greedy exploration (ε: 1.0 → 0.05 over 30% of
training).

**Action space limitation:** DQN requires a `Discrete` action space
(it outputs `Q(s, a)` for every action in one forward pass). The native
`MultiDiscrete([4,3,4]×4)` would produce a joint space of
`48⁴ = 5,308,416` actions — impractical. A `UniformNationalDQNWrapper`
collapses this to `Discrete(48)` by applying the same `(a, t, v)` triple
to all 4 cities. This sacrifices per-city policy granularity.

- Training: 30,000 env steps
- Hyperparameters: `lr=1e-3`, `buffer=20k`, `batch=64`,
  `target_update=500`, `train_freq=4`

### 2.3 PPO (Stable-Baselines3)

Proximal Policy Optimization with clipped surrogate objective.
Handles `MultiDiscrete` natively — one categorical distribution per
action factor (12 heads total), allowing independent per-city decisions.

- Training: 30,000 env steps
- Inner loop: `n_epochs=10` passes per batch
- Hyperparameters: `lr=3e-4`, `n_steps=512`, `batch=128`,
  `clip_range=0.2`, `gae_lambda=0.95`

### 2.4 TRPO (sb3-contrib)

Trust Region Policy Optimization with hard KL-divergence constraint.
Same `MultiDiscrete` native support as PPO.

- Training: 30,000 env steps
- Inner loop: conjugate gradient (`cg_max_steps=15`) + line search
- Hyperparameters: `lr=1e-3`, `n_steps=512`, `batch=128`,
  `target_kl=0.01`, `gae_lambda=0.95`

### 2.5 REINFORCE (Custom Implementation)

Vanilla policy gradient (Williams 1992), implemented from scratch in
PyTorch. Shared MLP trunk with 12 categorical heads for the
`MultiDiscrete` action space. Episode-by-episode updates with
Monte-Carlo returns and an EMA baseline for variance reduction.

This is essentially the **vanilla approximate generalized policy
iteration** framework — one episode of data collection (evaluation)
followed by one gradient step (improvement), with no inner optimization
loop. In contrast, PPO reuses each batch for `n_epochs=10` passes and
TRPO solves a constrained optimization via conjugate gradient iterations.

- Training: 1,500 episodes (~60,300 total env steps, i.e. ~2× the SB3 budget)
- Hyperparameters: `lr=3e-4`, `baseline_momentum=0.9`,
  `grad_clip=1.0`

## 3. Results

### 3.1 Training-Time Evaluation (30 seeds)

Evaluated each trained policy over 30 deterministic seeds
(`seed_base=10,000`):

```
Pandemic-v3 algorithms-phase eval (30 seeds, gamma=0.99)
============================================================
policy                mean         std    train_time
------------------------------------------------------
random            -1086.78      298.29           N/A
do_nothing        -2088.46        3.19           N/A
DQN                -931.78        3.58         39.2s
PPO                -403.56       17.81        101.4s
TRPO               -306.41       26.60        123.2s
REINFORCE          -656.60       84.82        273.5s
```

![Learning curves during training](figs/learning_curves.png)

### 3.2 Agent-Environment Interaction (50 episodes)

Independent evaluation via `simulate.py` — 50 episodes per policy with
fresh seeds (`seed_base=20,000`):

```
Rank  Policy       Mean Return       Std       Min       Max  Episodes
----------------------------------------------------------------------
1     TRPO            -308.60     30.80   -447.86   -238.87        50
2     PPO             -409.73     17.12   -453.34   -363.72        50
3     REINFORCE       -659.53     81.95   -867.22   -450.97        50
4     DQN             -931.60      3.55   -940.25   -925.10        50
5     random         -1152.44    349.10  -2009.31   -753.55        50
6     do_nothing     -2089.30      3.12  -2096.82  -2083.55        50
```

![Policy comparison — bar chart](figs/policy_comparison.png)

![Policy comparison — box plot](figs/policy_boxplot.png)

### 3.3 Pairwise Statistical Comparison (Welch's t-test)

All 15 pairwise comparisons are statistically significant at p < 0.05:

```
Policy A       Policy B       Mean A     Mean B     t-stat      p-value  Sig
----------------------------------------------------------------------------
random         do_nothing   -1152.44   -2089.30     18.785   4.89e-24   YES
random         DQN          -1152.44    -931.60     -4.428   5.32e-05   YES
random         PPO          -1152.44    -409.73    -14.875   7.61e-20   YES
random         TRPO         -1152.44    -308.60    -16.855   3.29e-22   YES
random         REINFORCE    -1152.44    -659.53     -9.622   2.44e-13   YES
do_nothing     DQN          -2089.30    -931.60  -1714.092  6.89e-218   YES
do_nothing     PPO          -2089.30    -409.73   -675.638  1.19e-104   YES
do_nothing     TRPO         -2089.30    -308.60   -402.709   1.84e-89   YES
do_nothing     REINFORCE    -2089.30    -659.53   -122.046   1.11e-62   YES
DQN            PPO           -931.60    -409.73   -208.932   3.09e-79   YES
DQN            TRPO          -931.60    -308.60   -140.679   5.69e-67   YES
DQN            REINFORCE     -931.60    -659.53    -23.219   3.69e-28   YES
PPO            TRPO          -409.73    -308.60    -20.091   2.82e-32   YES
PPO            REINFORCE     -409.73    -659.53     20.888   2.53e-27   YES
TRPO           REINFORCE     -308.60    -659.53     28.061   3.72e-37   YES
```

## 4. Discussion

### 4.1 Policy Ranking: TRPO > PPO > REINFORCE > DQN > random > do-nothing

All four trained policies significantly outperform both baselines.
The strict ranking **TRPO > PPO > REINFORCE > DQN** is confirmed by
pairwise t-tests (all p < 10⁻⁵).

### 4.2 TRPO vs PPO

TRPO achieves the best mean return (−309 vs −410 for PPO). Both use
the same network architecture, training budget (30k steps), and handle
`MultiDiscrete` natively. The key difference is the policy update rule:
TRPO's hard KL constraint (`target_kl=0.01`) appears to provide a more
principled trust region than PPO's clipped surrogate, resulting in
better final performance on this environment. TRPO's variance is also
higher (std 30.8 vs 17.1), suggesting it explores a slightly broader
range of strategies.

### 4.3 DQN's Handicap

DQN (−932) barely outperforms random (−1152) and is decisively beaten
by all other trained policies. This is **not** an algorithm weakness
but an action-space limitation: the `UniformNationalDQNWrapper` forces
DQN to apply the same action to all 4 cities, preventing it from
tailoring per-city strategies (e.g., locking down Jakarta while
vaccinating Makassar). The very low variance (std 3.55) reflects that
DQN found a single deterministic strategy that it applies rigidly.

### 4.4 REINFORCE: Simple but Effective

REINFORCE (−660) lands between DQN and PPO/TRPO. Despite being the
simplest algorithm — vanilla policy gradient with no data reuse and
no inner optimization loop — it still learns a meaningful per-city
policy. Its higher variance (std 82.0) and slower wall-clock time
(273.5s vs ~100s for SB3 algorithms) reflect the well-known drawbacks
of Monte-Carlo policy gradients: high variance from single-episode
returns and no data reuse.

Critically, REINFORCE's 1,500 training episodes consume approximately
**60,300 total environment steps** — roughly **2× the 30,000-step
budget** of DQN, PPO, and TRPO. Despite having access to *more*
environment samples, REINFORCE still underperforms PPO and TRPO because
it uses each transition exactly once and performs a single gradient step
per episode, whereas PPO reuses each batch for 10 epochs of minibatch
updates. This illustrates that **sample efficiency** (how much learning
is extracted per environment step) matters more than raw sample count.

### 4.5 Training Time vs Performance

| Algorithm  | Train Time | Env Steps | Mean Return | Data Reuse |
| ---------- | ---------: | --------: | ----------: | ---------- |
| DQN        |      39.2s |    30,000 |     −931.78 | Replay buffer |
| PPO        |     101.4s |    30,000 |     −403.56 | 10 epochs/batch |
| TRPO       |     123.2s |    30,000 |     −306.41 | CG + line search |
| REINFORCE  |     273.5s |   ~60,300 |     −656.60 | None (1 ep → 1 step) |

DQN is fastest but worst; REINFORCE is slowest but middle despite
consuming 2× more environment steps than the SB3 algorithms. The extra
training time for PPO/TRPO is well spent — inner-loop optimization
extracts more learning per environment step, and the trust-region /
clipping mechanisms prevent destructive updates. REINFORCE's pure Python
implementation (vs. SB3's optimized C++ rollout infrastructure) also
contributes to its disproportionate wall-clock time.

### 4.6 Baselines

- **Do-nothing** (−2089) is by far the worst: without any intervention,
  the pandemic runs unchecked, catastrophic death thresholds are often
  hit early, and the economy suffers maximum infection drag.
- **Random** (−1152) is better simply because random actions sometimes
  include vaccination or lockdown, but its extreme variance (std 349)
  reflects the incoherent nature of unstructured random policy.

## 5. Files

| File | Description |
| ---- | ----------- |
| `env.py` | Gymnasium environment (`PandemicEnv`) — 4-city continuous SEIRD |
| `wrappers.py` | `UniformNationalDQNWrapper` — Discrete(48) for DQN |
| `baselines.py` | `random_policy`, `do_nothing_policy` callables |
| `reinforce.py` | Custom REINFORCE with `MultiDiscretePolicy` (PyTorch) |
| `experiment.py` | Training driver — DQN, PPO, TRPO, REINFORCE |
| `simulate.py` | Agent-env interaction & policy comparison (50 episodes) |
| `report_mdpv2.md` | Report for the original 2-city tabular MDP |
| `report_mdpexpanded.md` | This report |
| `figs/learning_curves.png` | Training learning curves |
| `figs/algos_compare.png` | Training-time eval bar chart (30 seeds) |
| `figs/policy_comparison.png` | Simulation eval bar chart (50 episodes) |
| `figs/policy_boxplot.png` | Simulation eval box plot (50 episodes) |
| `logs/algos_results.txt` | Training-time eval summary |
| `logs/simulation_results.txt` | Simulation eval summary |
| `logs/pairwise_ttest.txt` | Pairwise Welch's t-test output |
| `logs/simulation_trace.csv` | Step-by-step interaction trace |
| `models/{dqn,ppo,trpo}.zip` | Saved SB3 model weights |
| `models/reinforce.pt` | Saved REINFORCE PyTorch weights |

To reproduce:

```bash
pip install gymnasium numpy matplotlib torch stable-baselines3 sb3-contrib scipy
python experiment.py      # train all 4 algorithms
python simulate.py        # run 50-episode agent-env interaction + comparison
```
