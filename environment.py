"""
Tic-Tac-Toe Environment
========================
A clean, self-contained Tic-Tac-Toe environment for Reinforcement Learning.

Board encoding:
  0 = empty, 1 = X (agent), -1 = O (opponent)
"""

import numpy as np


class TicTacToeEnv:
    """
    A two-player Tic-Tac-Toe environment following an OpenAI Gym-like interface.

    The RL agent always plays as X (player 1). The opponent can be:
      - random   : picks a random valid move
      - minimax  : plays optimally (impossible to beat)
    """

    WIN_REWARD   =  1.0
    DRAW_REWARD  =  0.5
    LOSS_REWARD  = -1.0
    STEP_REWARD  =  0.0   # small reward per non-terminal step

    # All winning lines: rows, cols, diagonals
    WIN_LINES = [
        [0, 1, 2], [3, 4, 5], [6, 7, 8],   # rows
        [0, 3, 6], [1, 4, 7], [2, 5, 8],   # cols
        [0, 4, 8], [2, 4, 6],               # diags
    ]

    def __init__(self, opponent: str = "random", seed: int = 42):
        assert opponent in ("random", "minimax"), "opponent must be 'random' or 'minimax'"
        self.opponent = opponent
        self.rng = np.random.default_rng(seed)
        self.board = np.zeros(9, dtype=np.int8)
        self.done = False
        self.winner = None   # 1=agent, -1=opponent, 0=draw

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def reset(self) -> tuple:
        """Reset the board and return the initial state."""
        self.board = np.zeros(9, dtype=np.int8)
        self.done = False
        self.winner = None
        return self._state(), self._valid_actions()

    def step(self, action: int) -> tuple[tuple, float, bool, dict]:
        """
        Agent (X=1) plays at `action`.

        Returns
        -------
        state       : tuple  – board as a hashable tuple
        reward      : float
        done        : bool
        info        : dict   – e.g. {'winner': 1}
        """
        assert not self.done, "Game is over. Call reset()."
        assert self.board[action] == 0, f"Cell {action} is already occupied."

        # --- Agent move ---
        self.board[action] = 1
        if self._check_win(1):
            self.done, self.winner = True, 1
            return self._state(), self.WIN_REWARD, True, {"winner": 1}
        if self._is_draw():
            self.done, self.winner = True, 0
            return self._state(), self.DRAW_REWARD, True, {"winner": 0}

        # --- Opponent move ---
        opp_action = self._opponent_move()
        self.board[opp_action] = -1
        if self._check_win(-1):
            self.done, self.winner = True, -1
            return self._state(), self.LOSS_REWARD, True, {"winner": -1}
        if self._is_draw():
            self.done, self.winner = True, 0
            return self._state(), self.DRAW_REWARD, True, {"winner": 0}

        return self._state(), self.STEP_REWARD, False, {}

    def valid_actions(self) -> list[int]:
        return self._valid_actions()

    def render(self) -> None:
        symbols = {0: ".", 1: "X", -1: "O"}
        print("\n")
        for row in range(3):
            row_str = " | ".join(symbols[self.board[row * 3 + col]] for col in range(3))
            print(f"  {row_str}")
            if row < 2:
                print("  ---------")
        print()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _state(self) -> tuple:
        return tuple(self.board)

    def _valid_actions(self) -> list[int]:
        return [i for i in range(9) if self.board[i] == 0]

    def _check_win(self, player: int) -> bool:
        for line in self.WIN_LINES:
            if all(self.board[c] == player for c in line):
                return True
        return False

    def _is_draw(self) -> bool:
        return all(self.board[i] != 0 for i in range(9))

    def _opponent_move(self) -> int:
        valid = self._valid_actions()
        if self.opponent == "random":
            return int(self.rng.choice(valid))
        else:  # minimax
            return self._minimax_move()

    # ------------------------------------------------------------------
    # Minimax (for strong opponent)
    # ------------------------------------------------------------------

    def _minimax_move(self) -> int:
        best_score = float("inf")   # opponent minimises agent's score
        best_action = None
        for action in self._valid_actions():
            self.board[action] = -1
            score = self._minimax(True, 0)
            self.board[action] = 0
            if score < best_score:
                best_score, best_action = score, action
        return best_action

    def _minimax(self, is_agent_turn: bool, depth: int) -> float:
        if self._check_win(1):
            return 1 - depth * 0.01
        if self._check_win(-1):
            return -1 + depth * 0.01
        valid = self._valid_actions()
        if not valid:
            return 0
        if is_agent_turn:
            best = float("-inf")
            for a in valid:
                self.board[a] = 1
                best = max(best, self._minimax(False, depth + 1))
                self.board[a] = 0
            return best
        else:
            best = float("inf")
            for a in valid:
                self.board[a] = -1
                best = min(best, self._minimax(True, depth + 1))
                self.board[a] = 0
            return best
