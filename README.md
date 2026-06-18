# Modeling Infectious Disease Outbreak for Optimal Government Intervention

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29.1-green.svg)](https://gymnasium.farama.org/)
[![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.1.0-orange.svg)](https://stable-baselines3.readthedocs.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)

This repository contains the codebase and compiled report for **"Modeling Infectious Disease Outbreak for Optimal Government Intervention"**, a Project 2 Deep Reinforcement Learning (P2DRL) experiment for the Reinforcement Learning course (Semester 8) at Universitas Indonesia.

The project models a four-city virus outbreak in Indonesia as an infinite-horizon Markov Decision Process (MDP) implemented in Gymnasium, comparing PPO, A2C, and DQN against random and "do-nothing" baselines to find the optimal trade-off between public-health outcomes, economic health, and budget preservation.

---

## 👥 Authors
* **Mariano Gerardus Senduk** (2206814236)
* **Maulana Seto** (2206081471)
* **Mario Michael Jeremy Sitanggang** (2206828626)

---

## 🗺️ Project Architecture & Framework

```mermaid
graph TD
    A[Start State: Gateway Import in Jakarta] --> B[Environment Step]
    B --> C{Agent Action Proposes Cost}
    C -->|Cost <= Budget| D[Execute Action]
    C -->|Cost > Budget| E[Priority-Ordered Clipping: Vaccine -> Lockdown -> Travel]
    E --> F[Clipping Penalty applied]
    F --> D
    D --> G[Stochastic SEIRD Binomial Draws per City]
    D --> H[Economic Drag / Recovery Update]
    D --> I[Budget Update]
    G & H & I --> J[Calculate Step Reward]
    J --> K{Absorbing State Triggered?}
    K -->|Yes: Eradication or Catastrophe| L[Absorbing Self-Loop: Reward=0, State Unchanged]
    K -->|No| M[Next Step]
    M --> B
```

---

## ⚙️ Markov Decision Process (MDP) Specification

### 1. State Space (22-Dimensional Continuous)
The state observation vector $s \in [0, 1]^{22}$ is defined as:
$$s = \Big[ (S_c, E_c, I_c, R_c, D_c)_{c \in \mathcal{C}}, \; e, \; b \Big]$$
* **$\mathcal{C}$ (Cities)**: Jakarta (`jkt`), Samarinda (`smr`), Makassar (`mks`), and Sorong (`srg`). Ordered respectively in the vector.
* **$S_c, E_c, I_c, R_c, D_c$**: The fractions of susceptible, exposed, infectious, recovered, and deceased populations for each city $c$.
* **$e$**: The national economic health level ($e \in [0, 1]$).
* **$b$**: The remaining global budget fraction ($b \in [0, 1]$).

### 2. Action Space (MultiDiscrete)
Represented as a Gymnasium `MultiDiscrete([4, 3, 4] * 4)` space, containing 12 action parameters in total:
$$a = \big[ a_c, t_c, v_c \big]_{c \in \mathcal{C}}$$
For each city $c$:
* **Lockdown level ($a_c \in \{0, 1, 2, 3\}$)**: Controls mobility restrictions (0: None, 1: Mild, 2: Moderate, 3: Strict).
* **Travel restrictions ($t_c \in \{0, 1, 2\}$)**: Limits inter-city movements (0: None, 1: Medium, 2: High).
* **Vaccination intensity ($v_c \in \{0, 1, 2, 3\}$)**: Speeds up immunization rollouts (0: None, 1: Low, 2: Medium, 3: High).

### 3. Epidemiological Dynamics (Stochastic SEIRD)
Each city's disease propagation follows a discrete-time stochastic SEIRD process governed by binomial draws to handle small population limits and stochasticity:

```mermaid
flowchart LR
    S[Susceptible S] -- "Exposure (beta_c * I_eff)" --> E[Exposed E]
    S -- "Vaccination (nu_c)" --> R[Recovered R]
    E -- "Incubation (sigma)" --> I[Infectious I]
    I -- "Recovery (gamma * (1-mu))" --> R
    I -- "Mortality (gamma * mu)" --> D[Deceased D]
    R -- "Waning Immunity (omega)" --> S
```

Inter-city spread is modulated by a directed asymmetric connectivity matrix $W$ representing cross-city infectious pressure.

### 4. Fiscal Constraints & Action Clipping
The environment enforces a global, non-replenishing budget starting at $b_0 = 1.0$. If a policy proposes actions whose weekly marginal costs exceed the remaining budget $b_t$, the environment applies a **priority-ordered downgrade** to guarantee validity:
1. **Vaccination intensities ($v_c$)** are reduced first.
2. **Lockdown levels ($a_c$)** are reduced next.
3. **Travel restrictions ($t_c$)** are reduced last.
*A clipping penalty ($\lambda_C = 5.0$) is applied to the reward function to discourage infeasible action selections.*

### 5. Absorbing States
To support an infinite-horizon formulation while permitting finite-horizon evaluation (using `Gymnasium.wrappers.TimeLimit` set to $H=104$ steps):
* **Eradication**: Triggered when active cases $\sum (E_c + I_c) < 10^{-5}$. Yields a terminal reward of $+200$ (or a penalty of $-100$ if cumulative deaths exceed $0.5\%$).
* **Catastrophe**: Triggered when any city's death rate $D_c > 5\%$ or national death rate $D_{\text{total}} > 1\%$. Yields a terminal penalty of $-500$.
* **Self-Loop**: In both absorbing states, the environment transitions to a self-loop where all future rewards are fixed at zero and policy actions are ignored.

### 6. Reward Design
$$r_t = - \lambda_H \sum_{c \in \mathcal{C}} \Omega_c I_c^{t+1} - \lambda_D D_{\text{100k}} - \lambda_E (1 - e_{t+1}) + \lambda_P \sum_{c \in \mathcal{C}} \max(R_c^{t+1} - R_c^t, 0) + \lambda_B b_{t+1} - \lambda_C \mathbb{I}_{\text{clip}}$$
* **$\Omega_c$**: Healthcare vulnerability weight (Jakarta: 1, Samarinda: 5, Makassar: 4, Sorong: 10) representing healthcare equity.
* **$D_{\text{100k}}$**: New deaths per 100k population.
* **Economic penalty**: Scaled by national GDP weight $\Phi_c$ (Jakarta: 10, Samarinda: 3, Makassar: 4, Sorong: 1).
* **Immunity Shaping**: Reward for immunization progress.
* **Fiscal preservation**: Reward for keeping budget.

---

## 📊 Results Summary

| Policy | Final Evaluation Return (30 Seeds) | Eradication Rate | Remaining Budget (%) | Summary of Policy Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **PPO** | **$32.36 \pm 12.98$** | **100%** | **44.65%** | Active early targeted lockdowns and selective high-intensity vaccination in outbreaks. |
| **A2C** | $13.60 \pm 15.88$ | 100% | 0.00% | Rapid budget exhaustion via high, uniform vaccination rates across all cities. |
| **DQN (National)** | $3.28 \pm 18.40$ | 96.7% | 0.00% | Non-spatially differentiated national policies leading to budget starvation. |
| **Random** | $-138.35 \pm 52.88$ | 0% | 0.00% | Chaotic interventions that deplete the budget rapidly with poor health control. |
| **Do Nothing** | $-106,465.54 \pm 542.68$ | 0% | 100% | Epidemic runaway causing extreme mortality rates across all cities. |

---

## 📂 Repository Directory Structure

```text
virus-outbreak/
├── README.md                          # Repository documentation (this file)
├── p2drl-2206081471.pdf               # Compiled project report / academic paper
└── code/                              # Gymnasium environment and training code
    ├── README.md                      # Detailed setup and run instructions for the code
    ├── env.py                         # Gymnasium environment implementation
    ├── env_smoke_test.py              # Basic unit tests for environment verification
    ├── experiment.py                  # Agent training script (PPO, A2C, restricted DQN)
    ├── simulate.py                    # Evaluation, bootstrapping, and policy querying
    ├── baselines.py                   # Random and do-nothing policy logic
    ├── wrappers.py                    # DQN action space projection wrappers
    ├── requirements.txt               # Dependencies list
    ├── models/                        # Saved models (*.zip)
    ├── logs/                          # Episode outputs, summaries, CSV data
    └── figs/                          # Plotted graphs and heatmap visualizations
```

---

## 🚀 Getting Started

### 1. Installation
Navigate into the [code](file:///C:/Users/nano/Documents/Kuliah/SEM%208/RL/virus-outbreak/code) folder, set up your Python environment, and install the required dependencies:
```powershell
cd code
pip install -r requirements.txt
```

### 2. Run Environment Smoke Test
Ensure the Gymnasium environment works correctly (states, actions, transitions, and absorbing self-loops):
```powershell
python env_smoke_test.py
```

### 3. Train the Reinforcement Learning Agents
Train PPO, A2C, and DQN agents on the environment (50k steps):
```powershell
python experiment.py
```
This saves trained policy weights into `code/models/` and logs output trends to `code/logs/`.

### 4. Run Policy Simulations & Analytics
Generate comprehensive policy metrics, bootstrap curves, and trajectory plots:
```powershell
python simulate.py
```
Key plots like `figs/combined_disease_trajectory.png` and `figs/action_heatmap_by_city.png` will be compiled into the `code/figs/` directory.

### 5. Policy Inference Query
Query a single state intervention recommendation from a policy:
```powershell
python simulate.py --act PPO --state "0.999,0.0005,0.0005,0,0,1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1,1"
```

For more details on simulation parameters, refer to the [code README](file:///C:/Users/nano/Documents/Kuliah/SEM%208/RL/virus-outbreak/code/README.md).
