"""
Q-Learning Agent for Tic-Tac-Toe
==================================
Implements a tabular Q-Learning agent with:
  - Epsilon-greedy exploration (with linear decay)
  - Q-table stored as a dict  {state -> np.array of size 9}
  - Configurable learning rate, discount factor, and exploration schedule
"""

import numpy as np
import pickle
from pathlib import Path


class QLearningAgent:
    """
    Tabular Q-Learning agent.

    Parameters
    ----------
    alpha        : learning rate            (default 0.1)
    gamma        : discount factor          (default 0.95)
    epsilon      : initial exploration rate (default 1.0)
    epsilon_min  : minimum exploration rate (default 0.05)
    epsilon_decay: linear decay per episode (default 0.0005)
    """

    def __init__(
        self,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.0005,
        seed: int = 42,
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)

        # Q-table: state (tuple) -> array of Q-values for all 9 cells
        self.q_table: dict[tuple, np.ndarray] = {}

        # Training statistics
        self.episode_rewards: list[float] = []
        self.episode_outcomes: list[int] = []  # 1=win, 0=draw, -1=loss

    # ------------------------------------------------------------------
    # Q-table helpers
    # ------------------------------------------------------------------

    def _get_q(self, state: tuple) -> np.ndarray:
        """Return Q-values for a state, initialising to zeros if unseen."""
        if state not in self.q_table:
            self.q_table[state] = np.zeros(9, dtype=np.float32)
        return self.q_table[state]

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def choose_action(self, state: tuple, valid_actions: list[int]) -> int:
        """Epsilon-greedy action selection restricted to valid actions."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.choice(valid_actions))   # explore
        q = self._get_q(state)
        # Mask invalid actions with -inf so argmax always picks a valid cell
        masked = np.full(9, -np.inf)
        masked[valid_actions] = q[valid_actions]
        return int(np.argmax(masked))                    # exploit

    def choose_action_greedy(self, state: tuple, valid_actions: list[int]) -> int:
        """Pure greedy (for evaluation / play)."""
        q = self._get_q(state)
        masked = np.full(9, -np.inf)
        masked[valid_actions] = q[valid_actions]
        return int(np.argmax(masked))

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------

    def update(
        self,
        state: tuple,
        action: int,
        reward: float,
        next_state: tuple,
        next_valid_actions: list[int],
        done: bool,
    ) -> float:
        """
        Perform one Q-Learning update.

        Q(s,a) ← Q(s,a) + α [ r + γ max_a' Q(s',a') - Q(s,a) ]

        Returns the TD error (for diagnostics).
        """
        q_sa = self._get_q(state)[action]

        if done or not next_valid_actions:
            target = reward
        else:
            q_next = self._get_q(next_state)
            best_next = max(q_next[a] for a in next_valid_actions)
            target = reward + self.gamma * best_next

        td_error = target - q_sa
        self.q_table[state][action] += self.alpha * td_error
        return float(td_error)

    def decay_epsilon(self) -> None:
        """Call once per episode to linearly decay exploration."""
        self.epsilon = max(self.epsilon_min, self.epsilon - self.epsilon_decay)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str = "q_table.pkl") -> None:
        data = {
            "q_table": self.q_table,
            "epsilon": self.epsilon,
            "episode_rewards": self.episode_rewards,
            "episode_outcomes": self.episode_outcomes,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
        print(f"[Agent] Q-table saved → {path}  ({len(self.q_table):,} states)")

    def load(self, path: str = "q_table.pkl") -> None:
        if not Path(path).exists():
            raise FileNotFoundError(f"No saved Q-table found at {path}")
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.q_table = data["q_table"]
        self.epsilon = data["epsilon"]
        self.episode_rewards = data.get("episode_rewards", [])
        self.episode_outcomes = data.get("episode_outcomes", [])
        print(f"[Agent] Q-table loaded ← {path}  ({len(self.q_table):,} states)")

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats_summary(self, last_n: int = 1000) -> dict:
        outcomes = self.episode_outcomes[-last_n:]
        total = len(outcomes)
        if total == 0:
            return {}
        wins   = outcomes.count(1)  / total * 100
        draws  = outcomes.count(0)  / total * 100
        losses = outcomes.count(-1) / total * 100
        return {
            "episodes_total": len(self.episode_outcomes),
            "last_n": total,
            f"win%  (last {total})": f"{wins:.1f}%",
            f"draw% (last {total})": f"{draws:.1f}%",
            f"loss% (last {total})": f"{losses:.1f}%",
            "q_table_states": len(self.q_table),
            "epsilon": round(self.epsilon, 4),
        }
