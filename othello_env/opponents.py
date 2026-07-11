"""Built-in opponent engine that plays White against the LLM policy (Black).

Two modes, matching the article this project is based on:

- ``RandomOpponent`` picks uniformly among legal moves. Useful for early
  training, since the policy can win just by making reasonable decisions.
- ``MinimaxOpponent`` runs a depth-limited minimax search with alpha-beta
  pruning over a static evaluation function (corner control + positional
  weights + mobility). Depth 3 means it looks three plies ahead: enough to
  set traps and avoid obvious blunders without being unbeatable.

Both opponents accept a ``randomness`` parameter in [0, 1]: the probability
that, on a given turn, the opponent ignores its strategy and plays a
uniformly random legal move instead. Lower randomness means more consistent,
punishing play. Both are seeded so that, for a fixed board position and fixed
seed, the opponent always produces the same response -- determinism lets you
compare different policies under identical conditions.
"""

from __future__ import annotations

import random
from typing import Protocol

from othello_env.board import Board, opponent

# Classic static-evaluation weight matrix for Othello: corners are the most
# valuable squares (they can never be flipped back), the squares diagonally
# adjacent to a corner are dangerous to play (they hand the opponent the
# corner), and edges are mildly favorable.
_POSITION_WEIGHTS = [
    [100, -20, 10, 5, 5, 10, -20, 100],
    [-20, -50, -2, -2, -2, -2, -50, -20],
    [10, -2, -1, -1, -1, -1, -2, 10],
    [5, -2, -1, -1, -1, -1, -2, 5],
    [5, -2, -1, -1, -1, -1, -2, 5],
    [10, -2, -1, -1, -1, -1, -2, 10],
    [-20, -50, -2, -2, -2, -2, -50, -20],
    [100, -20, 10, 5, 5, 10, -20, 100],
]


class Opponent(Protocol):
    """Common interface both built-in opponents implement."""

    def choose_move(self, board: Board, player: int) -> tuple[int, int] | None:
        """Return the (row, col) to play, or None if there is no legal move."""
        ...


def seeded_rng(board: Board, player: int, seed: int) -> random.Random:
    """Derive a deterministic RNG from the board position + seed, so the same
    position under the same seed always yields the same opponent response.
    Shared with othello_env.policies so RandomPolicy uses the same scheme.

    The key is built as a plain string (rather than passed as a tuple) since
    `random.Random` only treats int/float/str/bytes/bytearray seeds as
    stable across Python versions -- anything else falls back to hashing,
    which is explicitly unstable and deprecated as a seeding path.
    """
    board_key = "".join(str(cell) for row in board.grid for cell in row)
    return random.Random(f"{seed}:{player}:{board_key}")


class RandomOpponent:
    """Plays a uniformly random legal move every turn."""

    def __init__(self, seed: int = 0):
        self.seed = seed

    def choose_move(self, board: Board, player: int) -> tuple[int, int] | None:
        moves = board.legal_moves(player)
        if not moves:
            return None
        rng = seeded_rng(board, player, self.seed)
        return rng.choice(moves)


def evaluate(board: Board, player: int) -> float:
    """Static heuristic score of `board` from `player`'s perspective: higher
    is better for `player`. Combines positional weights with mobility."""
    opp = opponent(player)
    positional = 0
    for row in range(8):
        for col in range(8):
            cell = board.grid[row][col]
            if cell == player:
                positional += _POSITION_WEIGHTS[row][col]
            elif cell == opp:
                positional -= _POSITION_WEIGHTS[row][col]

    my_moves = len(board.legal_moves(player))
    opp_moves = len(board.legal_moves(opp))
    if my_moves + opp_moves > 0:
        mobility = 100 * (my_moves - opp_moves) / (my_moves + opp_moves)
    else:
        mobility = 0

    return positional + 0.5 * mobility


def _minimax(board: Board, player: int, root_player: int, depth: int, alpha: float, beta: float) -> float:
    if depth == 0 or board.is_terminal():
        return evaluate(board, root_player)

    moves = board.legal_moves(player)
    opp = opponent(player)
    if not moves:
        # Turn passes to the opponent; doesn't consume a ply of search depth
        # so the lookahead stays meaningful even through pass turns.
        if not board.has_any_legal_move(opp):
            return evaluate(board, root_player)
        return _minimax(board, opp, root_player, depth - 1, alpha, beta)

    maximizing = player == root_player
    best = float("-inf") if maximizing else float("inf")
    for row, col in moves:
        child = board.copy()
        child.apply_move(row, col, player)
        value = _minimax(child, opp, root_player, depth - 1, alpha, beta)
        if maximizing:
            best = max(best, value)
            alpha = max(alpha, best)
        else:
            best = min(best, value)
            beta = min(beta, best)
        if beta <= alpha:
            break
    return best


class MinimaxOpponent:
    """Depth-limited minimax with alpha-beta pruning over `evaluate()`."""

    def __init__(self, depth: int = 3, randomness: float = 0.1, seed: int = 0):
        self.depth = depth
        self.randomness = randomness
        self.seed = seed

    def choose_move(self, board: Board, player: int) -> tuple[int, int] | None:
        moves = board.legal_moves(player)
        if not moves:
            return None

        rng = seeded_rng(board, player, self.seed)
        if rng.random() < self.randomness:
            return rng.choice(moves)

        opp = opponent(player)
        best_move = moves[0]
        best_value = float("-inf")
        alpha, beta = float("-inf"), float("inf")
        for row, col in moves:
            child = board.copy()
            child.apply_move(row, col, player)
            value = _minimax(child, opp, player, self.depth - 1, alpha, beta)
            if value > best_value:
                best_value = value
                best_move = (row, col)
            alpha = max(alpha, best_value)
        return best_move


def make_opponent(name: str, *, depth: int = 3, randomness: float = 0.1, seed: int = 0) -> Opponent:
    """Factory used by the CLI / env config: `name` is "random" or "minimax"."""
    name = name.lower()
    if name == "random":
        return RandomOpponent(seed=seed)
    if name == "minimax":
        return MinimaxOpponent(depth=depth, randomness=randomness, seed=seed)
    raise ValueError(f"Unknown opponent '{name}'; expected 'random' or 'minimax'")
