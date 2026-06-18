# P2DRL Code

This folder contains the code for the Project 2 DRL pandemic intervention experiment.
The current version models a four-city virus outbreak as an infinite-horizon Gymnasium
MDP and evaluates deep RL policies through finite rollout protocols.

## Environment

The registered Gymnasium ID is:

```text
virus-outbreak-intervention/PandemicResponse-v0
```

The state is a 22-dimensional continuous observation:

```text
(S, E, I, R, D) for 4 cities + economy + remaining budget
```

Time is intentionally not part of the MDP state. Practical episode length is handled
outside the environment with a `TimeLimit` wrapper, using 104 steps by default.
Disease-ending outcomes are represented as absorbing self-loops, not environment
termination. The environment distinguishes successful eradication from high-death
burnout/catastrophe, so a disease fade-out after excessive deaths is not rewarded
as a successful intervention.

The action space is:

```text
MultiDiscrete([4, 3, 4] * 4)
```

Each city receives one lockdown level, one travel restriction level, and one
vaccination level. DQN cannot use this action space directly, so DQN is kept only
as a restricted appendix baseline through `UniformNationalDQNWrapper`, which applies
the same city-level action triple nationally.

## Methods

Active algorithms:

- `PPO`: main policy-gradient baseline, native `MultiDiscrete`.
- `A2C`: comparable actor-critic baseline, native `MultiDiscrete`.
- `DQN`: restricted value-based baseline, `Discrete(48)` uniform-national wrapper.

Removed from active experiments:

- `TRPO`
- `REINFORCE`
- pairwise significance tests / p-tests

## Setup

Create or activate a Python environment, then install dependencies:

```powershell
pip install -r requirements.txt
```

Required packages are listed in `requirements.txt`.

<!-- ## Validation

Run the environment smoke tests:

```powershell
python env_smoke_test.py
```

This checks the 22-dimensional observation, external episode truncation, and absorbing
self-loop behavior. -->

## Training

Train PPO, A2C, and restricted DQN:

```powershell
python experiment.py
```

`experiment.py` trains one training seed per algorithm, using 50,000 environment
steps. During training, each checkpoint is evaluated on 5 fixed validation seeds.
The canonical model for each algorithm (`models/ppo.zip`, `models/a2c.zip`,
`models/dqn.zip`) is selected as the best validation checkpoint within that single
training run. The final 30-seed evaluation is held out and is not used for model
selection.

Outputs:

- `models/dqn.zip`
- `models/ppo.zip`
- `models/a2c.zip`
- `models/dqn_final.zip`
- `models/ppo_final.zip`
- `models/a2c_final.zip`
- `logs/algos_results.txt`
- `logs/learning_curve_raw.csv`
- `logs/learning_curve_bootstrap.csv`
- `figs/learning_curves.png`
- `figs/algos_compare.png`

The learning curve y-axis is full-episode undiscounted return over the 104-step
validation rollout. It is not cumulative training reward up to that x-axis step.
The x-axis is the number of environment steps already used for training.

Because the environment changed from 23 to 22 observation dimensions, old model files
from the previous implementation are not compatible and should not be reused.

## Descriptive Evaluation

After training, run:

```powershell
python simulate.py
```

This produces report-ready descriptive outputs, not significance tests.
Percentages are reported both against the original population and, where relevant,
against the living population (`*_alive_pct`). Action summaries mark
`is_active_decision` so post-absorbing self-loop actions are not mixed into policy
behavior analysis.

Useful simulation arguments:

```powershell
# Run fewer episodes for a quick check
python simulate.py --n-episodes 5 --quiet

# Change rollout length and output folders
python simulate.py --max-steps 104 --logs-dir logs --figs-dir figs

# Change bootstrap settings for plotted uncertainty bands
python simulate.py --bootstrap-reps 5000 --bootstrap-seed 12345
```

Main CSV/JSON outputs:

- `logs/episode_summary.csv`
- `logs/total_trajectory.csv`
- `logs/seird_trajectory_normalized.csv`
- `logs/seird_trajectory_people.csv`
- `logs/action_trace.csv`
- `logs/reward_components.csv`
- `logs/bootstrap_curve_percentiles.csv`
- `logs/policy_summary.json`

Main figures:

- `figs/combined_disease_trajectory.png`
  - active infections and cumulative deaths on a shared log-scale y-axis
  - faint per-seed trajectories plus bootstrapped `p2.5`, `p50`, and `p97.5` curves
- `figs/budget_over_time_with_actions.png`
  - budget trajectory and aggregate intervention intensity
  - faint per-seed trajectories plus bootstrapped `p2.5`, `p50`, and `p97.5` curves
- `figs/infected_people_over_time.png`
- `figs/deaths_people_over_time.png`
- `figs/budget_over_time.png`
- `figs/action_heatmap_by_city.png`

The bootstrapped plots show every seed trajectory as a faint background line and
overlay percentile curves from seed-level trajectory resampling (`p2.5`, `p50`,
`p97.5` by default).
The action heatmap uses active decisions only, excluding post-absorbing self-loop
zeros.

## Single-State Policy Action Query

`simulate.py` can also be used as a simple policy-maker interface: provide one
22-dimensional observation state and choose a policy. The script prints the raw
model action and the decoded city-level intervention recommendation.

State layout:

```text
jkt: S,E,I,R,D,
smr: S,E,I,R,D,
mks: S,E,I,R,D,
srq: S,E,I,R,D,
economy,
remaining budget
```

Example using PPO:

```powershell
python simulate.py --act PPO --state "0.999,0.0005,0.0005,0,0,1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1,1"
```

Example output shape:

```json
{
  "policy": "PPO",
  "deterministic": true,
  "action_space": "MultiDiscrete([4,3,4] x 4)",
  "raw_action": [3, 1, 3, 1, 2, 2, 3, 1, 1, 3, 1, 1],
  "native_action": [3, 1, 3, 1, 2, 2, 3, 1, 1, 3, 1, 1],
  "decoded_by_city": {
    "jkt": {"lockdown": 3, "travel": 1, "vaccine": 3},
    "smr": {"lockdown": 1, "travel": 2, "vaccine": 2},
    "mks": {"lockdown": 3, "travel": 1, "vaccine": 1},
    "srq": {"lockdown": 3, "travel": 1, "vaccine": 1}
  }
}
```

Supported policies:

- `PPO`
- `A2C`
- `DQN`
- `random`
- `do_nothing`

For DQN, the raw action is a single `Discrete(48)` action id. The script also
prints `native_action`, which is the decoded 12-entry uniform-national action
applied to all four cities.

State input can be a comma-separated string, a JSON array, or a path to a JSON file
containing either a raw array or an object with a `state` / `observation` key.
Use `--stochastic-action` if you want SB3 to sample a stochastic action instead
of using deterministic inference.

## Recommended Run Order

```powershell
pip install -r requirements.txt
python experiment.py
python simulate.py
```

All generated results stay inside this `code/` folder under `models/`, `logs/`, and
`figs/`.
