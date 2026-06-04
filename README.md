# Reinforcement Learning for Games — Tic-Tac-Toe (Q-Learning)

A clean, well-documented RL project that trains an agent to play Tic-Tac-Toe
using **tabular Q-Learning**.

---

## Project Structure

```
rl_tictactoe/
├── environment.py    # Tic-Tac-Toe Gym-like environment
├── agent.py          # Tabular Q-Learning agent
├── train.py          # Training loop + evaluation
├── play.py           # Play against the trained agent (interactive)
├── plot_results.py   # Plot learning curves
└── requirements.txt
```

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Train (50 000 episodes vs random opponent)
python train.py

# 2. Train vs optimal minimax opponent (harder)
python train.py --opponent minimax --episodes 100000

# 3. Play against the trained agent
python play.py

# 4. Human moves first
python play.py --human-first

# 5. Plot learning curves
python plot_results.py
```

---

## Algorithm: Q-Learning

**Q-Learning** is an off-policy, model-free RL algorithm.
It learns a Q-table: **Q(s, a)** — the expected cumulative reward
when taking action *a* in state *s* and following the optimal policy thereafter.

### Update Rule

```
Q(s, a) ← Q(s, a) + α [ r + γ · max_a' Q(s', a') - Q(s, a) ]
```

| Symbol | Meaning                    | Default |
|--------|----------------------------|---------|
| α      | Learning rate              | 0.1     |
| γ      | Discount factor            | 0.95    |
| ε      | Exploration (ε-greedy)     | 1.0→0.05|
| r      | Reward from environment    | —       |

### Rewards

| Outcome | Reward |
|---------|--------|
| Win     | +1.0   |
| Draw    | +0.5   |
| Loss    | -1.0   |
| Step    |  0.0   |

---

## State Space

Each board state is a tuple of 9 integers ∈ {-1, 0, 1}.
- `0`  = empty cell
- `1`  = agent (X)
- `-1` = opponent (O)

The total unique Tic-Tac-Toe states are ~5 478. The Q-table grows
as new states are visited during training.

---

## Training Flags

```
--episodes      Number of training episodes  (default: 50000)
--opponent      random | minimax             (default: random)
--alpha         Learning rate                (default: 0.1)
--gamma         Discount factor              (default: 0.95)
--epsilon_decay Epsilon decay per episode    (default: 0.0001)
--log_interval  Print every N episodes       (default: 5000)
--eval_interval Evaluate every N episodes    (default: 10000)
--save          Output path for Q-table      (default: q_table.pkl)
```

---

## Expected Results (vs Random Opponent)

| Episodes | Win % | Draw % | Loss % |
|----------|-------|--------|--------|
| 10 000   | ~70%  | ~15%   | ~15%   |
| 50 000   | ~88%  | ~9%    | ~3%    |
| 100 000  | ~90%+ | ~8%    | ~2%    |

---

## Extending the Project

- **Self-play**: pit two Q-agents against each other.
- **DQN**: replace the Q-table with a neural network for larger state spaces.
- **Other games**: Connect Four, Checkers — swap in a new `environment.py`.
