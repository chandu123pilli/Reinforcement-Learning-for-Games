"""
Play Against the Trained Agent
================================
Load the saved Q-table and let a human play against the agent.

Usage
-----
    python play.py                  # agent moves first
    python play.py --human-first    # human moves first
"""

import argparse
from environment import TicTacToeEnv
from agent import QLearningAgent


CELL_LABELS = """
  Position reference:
  ┌───┬───┬───┐
  │ 0 │ 1 │ 2 │
  ├───┼───┼───┤
  │ 3 │ 4 │ 5 │
  ├───┼───┼───┤
  │ 6 │ 7 │ 8 │
  └───┴───┴───┘
"""


def play_game(agent: QLearningAgent, human_first: bool = False) -> None:
    """One interactive game: human (O) vs agent (X)."""
    env = TicTacToeEnv(opponent="random")   # opponent logic not used in play mode
    board = [0] * 9
    done = False

    WIN_LINES = [
        [0,1,2],[3,4,5],[6,7,8],
        [0,3,6],[1,4,7],[2,5,8],
        [0,4,8],[2,4,6],
    ]

    def check_win(player):
        return any(all(board[c] == player for c in line) for line in WIN_LINES)

    def valid():
        return [i for i in range(9) if board[i] == 0]

    def render():
        symbols = {0: ".", 1: "X", -1: "O"}
        print()
        for row in range(3):
            row_str = " | ".join(symbols[board[row*3+col]] for col in range(3))
            print(f"  {row_str}")
            if row < 2:
                print("  ---------")
        print()

    def state():
        return tuple(board)

    print(CELL_LABELS)
    print("  You are O  |  Agent is X")
    print()

    turn = "human" if human_first else "agent"

    while not done:
        render()
        v = valid()

        if turn == "human":
            print(f"  Valid moves: {v}")
            while True:
                try:
                    move = int(input("  Your move (O): "))
                    if move in v:
                        break
                    print(f"  ✗ Cell {move} is taken. Choose from {v}.")
                except ValueError:
                    print("  ✗ Enter a number 0–8.")
            board[move] = -1
            if check_win(-1):
                render(); print("  🎉 You win!"); return
            if not valid():
                render(); print("  🤝 Draw!"); return
            turn = "agent"
        else:
            move = agent.choose_action_greedy(state(), v)
            print(f"  Agent plays: {move}")
            board[move] = 1
            if check_win(1):
                render(); print("  🤖 Agent wins!"); return
            if not valid():
                render(); print("  🤝 Draw!"); return
            turn = "human"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--human-first", action="store_true")
    parser.add_argument("--model", type=str, default="q_table.pkl")
    args = parser.parse_args()

    agent = QLearningAgent()
    try:
        agent.load(args.model)
        agent.epsilon = 0.0   # pure greedy
    except FileNotFoundError:
        print(f"  No trained model found at '{args.model}'.")
        print("  Run  python train.py  first.\n")
        return

    while True:
        play_game(agent, human_first=args.human_first)
        again = input("\n  Play again? [y/n]: ").strip().lower()
        if again != "y":
            print("  Thanks for playing!")
            break


if __name__ == "__main__":
    main()
