# p2gym — Gymnasium Port of the Pandemic MDP

## 1. Environment

A simplified version of the Project 1 "Indonesian Pandemic Response" MDP
(v2), re-implemented from scratch in the Gymnasium abstraction
(`env.py::PandemicEnv`).

To keep things minimal while still showing all the original dynamics,
the model was scaled down to **2 cities** (Jakarta, Samarinda) instead
of 4.  All dimensions use 4 levels.

| Component          | Shape                                           |
| ------------------ | ----------------------------------------------- |
| Observation space  | `Discrete(256)` — `(L_jkt, L_smr, V_nat, E)`    |
| Action space       | `Discrete(64)`  — `(a_jkt, a_smr, v)`           |
| Horizon            | 52 weeks (`truncated=True` at `t = 52`)         |
| Discount           | γ = 0.95                                        |
| Start state        | `(1, 0, 0, 3)` — JKT Mild, no immunity, Booming |

Per step:

- **Infection** at each city evolves up/stay/down driven by a risk
  score combining local prevalence, imported cases through an open
  link (closed if either endpoint has `a ≥ 2`) and national immunity.
- **National immunity** `V_nat` rises with vaccination effort `v` and
  wanes slowly when `v = 0`.
- **Economy** `E` drifts down when cities are under restriction or
  vaccination is heavy, and slowly recovers when nothing is restricted.
- **Reward** `r(s,a) = −(Σ ω_c · L_c + λ · (E_max − E))`.

Beyond the required Gymnasium API (`reset`, `step`, `observation_space`,
`action_space`), the env also exposes `get_transition_probs(s, a)` and
`reward(s, a)`.  These are the handles that let the tabular DP methods
work directly on the Gymnasium env without a separate MDP object.

<!-- The env passes `gymnasium.utils.env_checker.check_env` without errors. -->

## 2. Algorithms tested

All three are plain tabular implementations in `experiment.py`.
They share a single `PandemicEnv` instance — VI and PI read
`get_transition_probs` / `reward`, while Q-Learning only uses
`reset` / `step`.

- **Value Iteration** — Bellman optimality backups until the value
  function (or the greedy policy) stabilizes.
- **Policy Iteration** — **exact** policy evaluation via the linear
  solve `V = (I − γ P_π)⁻¹ r_π` (matches `p1edp/agents/pi.py`),
  followed by greedy improvement, until the policy stops changing.
- **Q-Learning** — ε-greedy with exponential decay
  (1.0 → 0.05, factor 0.9985/episode), α = 0.1, 3 000 episodes of
  52 steps each, greedy policy logged every 50 episodes.

### Logged metric

Every logged point is the **exact** V^π(s₀) under γ = 0.95 obtained
from the same linear solve used inside PI.  This is applied to every
algorithm, including Q-Learning (greedy policy → linear solve).
The metric is noise-free for VI/PI and near noise-free for Q-Learning
(any per-episode variation reflects the greedy policy actually changing,
not rollout sampling noise).

## 3. Results

Two baselines are included for reference:

- **random** — uniform random action every step.
- **do-nothing** — constant action `(a_jkt=0, a_smr=0, v=0)`
  (Normal everywhere, no vaccination).

```
Metric: V^pi(s0), exact linear solve, gamma=0.95

random        : -90.77
do-nothing    : -97.33

Q-Learning    : -74.69   (final; noisy but clearly improving)
Value Iter    : -46.07
Policy Iter   : -45.96   (optimum)
```

All three algorithms clearly **improve** on both baselines.  VI and PI
converge to essentially the same optimum (~ −46); PI is ever so
slightly higher because VI was stopped by the `policy-stable` heuristic
one or two iterations before V converged exactly.

![Learning curves](figs/learning.png)

## 4. Discussion

- **Policy Iteration** shows a strictly monotonic climb:
  `−49.776 → −46.183 → −45.964` (stable).  This matches the
  theoretical guarantee that `V^{π_{k+1}} ≥ V^{π_k}` pointwise.
- **Value Iteration** rises almost as fast as PI in the first two
  backups (−97.33 → −49.09 → −46.78) but takes ~19 iterations for
  `V` to fully relax (to −46.07), visible as the small flat plateau
  around the top of the VI plot.
- **Q-Learning** improves gradually over ~1 500 episodes as ε decays
  and visit counts build up; it finishes noticeably below DP
  (−74.7 vs −46.1), which is expected: with 256 × 64 = 16 384
  state-action pairs and 52-step episodes, 3 000 episodes yields
  ~160 k samples — plenty to beat random/do-nothing decisively but
  not enough for tabular Q-learning to identify the DP optimum.

## 5. Files

- `env.py`              — Gymnasium environment (`PandemicEnv`)
- `experiment.py`       — VI / PI / Q-Learning experiment + plotting
- `figs/learning.png`   — learning graph produced by `experiment.py`
- `logs/results.txt`    — final numeric summary
- `logs/{qlearning,vi,pi}_curve.csv` — per-iteration `V^π(s₀)` curves
- `report_mdpv2.md`     — this report

To reproduce:

```bash
pip install gymnasium numpy matplotlib
python experiment.py
```
