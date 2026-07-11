"""Othello RL environment package.

A self-contained implementation of Othello (Reversi) built to be played by an
LLM policy inside a turn-based reinforcement learning loop: state -> action ->
reward -> environment. See the top-level README for the full write-up.
"""

from othello_env.board import Board, BLACK, WHITE, EMPTY

__all__ = ["Board", "BLACK", "WHITE", "EMPTY"]
