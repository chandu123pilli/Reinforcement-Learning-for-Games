"""
Visualise Training Results
===========================
Loads the saved Q-table and plots:
  1. Win / Draw / Loss rates over training (rolling window)
  2. Q-table state coverage growth
  3. Epsilon decay curve

Usage
-----
    python plot_results.py
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path


def rolling(data: list, window: int) -> np.ndarray:
    arr = np.array(data, dtype=float)
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")


def load_stats(path: str = "q_table.pkl") -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"No saved data at {path}. Run train.py first.")
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data


def plot(path: str = "q_table.pkl", window: int = 1000, save_fig: str = "training_results.png"):
    data = load_stats(path)
    outcomes = data["episode_outcomes"]
    n = len(outcomes)
    print(f"Loaded {n:,} episodes from '{path}'")

    wins   = [1 if o == 1  else 0 for o in outcomes]
    draws  = [1 if o == 0  else 0 for o in outcomes]
    losses = [1 if o == -1 else 0 for o in outcomes]

    win_r   = rolling(wins,   window) * 100
    draw_r  = rolling(draws,  window) * 100
    loss_r  = rolling(losses, window) * 100
    x = np.arange(window, n + 1)

    fig = plt.figure(figsize=(14, 9))
    fig.suptitle("Q-Learning Agent – Tic-Tac-Toe Training Results", fontsize=15, fontweight="bold")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    # ── 1. Win / Draw / Loss rates ──
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(x, win_r,  label="Win %",  color="#2ecc71", linewidth=1.8)
    ax1.plot(x, draw_r, label="Draw %", color="#f39c12", linewidth=1.8)
    ax1.plot(x, loss_r, label="Loss %", color="#e74c3c", linewidth=1.8)
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Rate (%)")
    ax1.set_title(f"Win / Draw / Loss Rate (rolling {window:,}-ep window)")
    ax1.legend(loc="upper left")
    ax1.set_ylim(0, 105)
    ax1.grid(alpha=0.3)

    # ── 2. Reward curve ──
    ax2 = fig.add_subplot(gs[1, 0])
    rewards = data.get("episode_rewards", [])
    if rewards:
        rew_r = rolling(rewards, window)
        ax2.plot(np.arange(window, len(rewards)+1), rew_r, color="#3498db", linewidth=1.8)
        ax2.set_xlabel("Episode")
        ax2.set_ylabel("Avg Reward")
        ax2.set_title(f"Avg Reward (rolling {window:,}-ep)")
        ax2.grid(alpha=0.3)

    # ── 3. Epsilon decay ──
    ax3 = fig.add_subplot(gs[1, 1])
    eps_start, eps_min, eps_decay = 1.0, 0.05, 0.0001
    eps_curve = [max(eps_min, eps_start - eps_decay * i) for i in range(n)]
    ax3.plot(eps_curve, color="#9b59b6", linewidth=1.8)
    ax3.set_xlabel("Episode")
    ax3.set_ylabel("Epsilon")
    ax3.set_title("Exploration Rate (ε) Decay")
    ax3.grid(alpha=0.3)

    plt.savefig(save_fig, dpi=150, bbox_inches="tight")
    print(f"Figure saved → {save_fig}")
    plt.show()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--model",  type=str, default="q_table.pkl")
    p.add_argument("--window", type=int, default=1000)
    p.add_argument("--out",    type=str, default="training_results.png")
    args = p.parse_args()
    plot(args.model, args.window, args.out)
