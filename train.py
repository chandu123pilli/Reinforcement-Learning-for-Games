"""
Training Script
================
Trains the Q-Learning agent against a random (or minimax) opponent,
logs progress, and saves the Q-table.

Usage
-----
    python train.py                        # default: 50 000 episodes vs random
    python train.py --episodes 100000 --opponent minimax
"""

import argparse
import time
import numpy as np
from environment import TicTacToeEnv
from agent import QLearningAgent


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

def run_episode(env: TicTacToeEnv, agent: QLearningAgent, training: bool = True) -> tuple[float, int]:
    """
    Run one full episode.

    Returns (total_reward, outcome)  where outcome ∈ {1=win, 0=draw, -1=loss}
    """
    state, valid = env.reset()
    total_reward = 0.0

    while True:
        if training:
            action = agent.choose_action(state, valid)
        else:
            action = agent.choose_action_greedy(state, valid)

        next_state, reward, done, info = env.step(action)
        next_valid = env.valid_actions()

        if training:
            agent.update(state, action, reward, next_state, next_valid, done)

        state = next_state
        valid = next_valid
        total_reward += reward

        if done:
            outcome = info.get("winner", 0)
            return total_reward, outcome


def evaluate(env: TicTacToeEnv, agent: QLearningAgent, n_games: int = 500) -> dict:
    """Evaluate agent greedily over n_games episodes."""
    wins = draws = losses = 0
    old_epsilon = agent.epsilon
    agent.epsilon = 0.0                     # pure greedy evaluation

    for _ in range(n_games):
        _, outcome = run_episode(env, agent, training=False)
        if outcome == 1:    wins   += 1
        elif outcome == 0:  draws  += 1
        else:               losses += 1

    agent.epsilon = old_epsilon
    return {
        "wins":   wins,
        "draws":  draws,
        "losses": losses,
        "win_pct":  round(wins   / n_games * 100, 1),
        "draw_pct": round(draws  / n_games * 100, 1),
        "loss_pct": round(losses / n_games * 100, 1),
    }


# -----------------------------------------------------------------------
# Main training loop
# -----------------------------------------------------------------------

def train(
    episodes: int = 50_000,
    opponent: str = "random",
    alpha: float = 0.1,
    gamma: float = 0.95,
    epsilon_decay: float = 0.0001,
    log_interval: int = 5_000,
    eval_interval: int = 10_000,
    save_path: str = "q_table.pkl",
    seed: int = 42,
) -> QLearningAgent:

    env   = TicTacToeEnv(opponent=opponent, seed=seed)
    agent = QLearningAgent(
        alpha=alpha,
        gamma=gamma,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=epsilon_decay,
        seed=seed,
    )

    print("=" * 60)
    print("  Q-Learning: Tic-Tac-Toe")
    print(f"  Episodes  : {episodes:,}")
    print(f"  Opponent  : {opponent}")
    print(f"  α={alpha}  γ={gamma}  ε-decay={epsilon_decay}")
    print("=" * 60)

    t0 = time.time()
    window_rewards = []

    for ep in range(1, episodes + 1):
        reward, outcome = run_episode(env, agent, training=True)
        agent.decay_epsilon()
        agent.episode_rewards.append(reward)
        agent.episode_outcomes.append(outcome)
        window_rewards.append(reward)

        if ep % log_interval == 0:
            recent = agent.episode_outcomes[-log_interval:]
            w = recent.count(1)  / log_interval * 100
            d = recent.count(0)  / log_interval * 100
            l = recent.count(-1) / log_interval * 100
            avg_r = np.mean(window_rewards)
            elapsed = time.time() - t0
            print(
                f"  Ep {ep:>7,}  |  ε={agent.epsilon:.3f}  |"
                f"  W={w:5.1f}%  D={d:5.1f}%  L={l:5.1f}%  |"
                f"  avg_r={avg_r:.3f}  |  states={len(agent.q_table):,}"
                f"  |  {elapsed:.0f}s"
            )
            window_rewards = []

        if ep % eval_interval == 0:
            result = evaluate(env, agent)
            print(
                f"  ── EVAL (greedy, 500 games): "
                f"Win {result['win_pct']}%  Draw {result['draw_pct']}%  Loss {result['loss_pct']}%"
            )

    print("=" * 60)
    print(f"  Training complete in {time.time() - t0:.1f}s")
    agent.save(save_path)

    # Final evaluation
    final = evaluate(env, agent, n_games=1000)
    print("\n  Final evaluation (1 000 greedy games):")
    for k, v in final.items():
        print(f"    {k}: {v}")

    return agent


# -----------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Q-Learning agent on Tic-Tac-Toe")
    parser.add_argument("--episodes",      type=int,   default=50_000)
    parser.add_argument("--opponent",      type=str,   default="random",   choices=["random", "minimax"])
    parser.add_argument("--alpha",         type=float, default=0.1)
    parser.add_argument("--gamma",         type=float, default=0.95)
    parser.add_argument("--epsilon_decay", type=float, default=0.0001)
    parser.add_argument("--log_interval",  type=int,   default=5_000)
    parser.add_argument("--eval_interval", type=int,   default=10_000)
    parser.add_argument("--save",          type=str,   default="q_table.pkl")
    parser.add_argument("--seed",          type=int,   default=42)
    args = parser.parse_args()

    train(
        episodes=args.episodes,
        opponent=args.opponent,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon_decay=args.epsilon_decay,
        log_interval=args.log_interval,
        eval_interval=args.eval_interval,
        save_path=args.save,
        seed=args.seed,
    )
