"""Reward functions for the Othello environment.

At game end, four signals combine into a single reward. Each one is a
function that reads something off the final game state and returns a
number; every score comes directly from the game state and rules, with no
judge model or LLM evaluator involved, so the reward is fully deterministic
and reproducible.

The reason for four signals instead of a single win/loss bit is resolution:

- Early in training, most games are losses, and to a pure win/loss reward
  they all look identical, so the policy has nothing to optimize.
- `piece_advantage` separates a close loss from a blowout, giving the policy
  a gradient before it starts winning.
- `format_compliance` carries a low weight, so clean formatting never
  outweighs good play.
- `invalid_move_penalty` is capped, so one broken game can't drown out
  everything the policy did right.
"""

from __future__ import annotations

from dataclasses import dataclass

from othello_env.board import BLACK, WHITE

# Policy-facing weights used by combine_rewards(). Kept as module-level
# constants (rather than buried magic numbers) so an experiment can import
# and override them directly.
DEFAULT_WEIGHTS = {
    "win_loss": 1.0,
    "piece_advantage": 0.5,
    "format_compliance": 0.1,
    "invalid_move_penalty": 1.0,
}

INVALID_MOVE_PENALTY_PER_ATTEMPT = 0.1
INVALID_MOVE_PENALTY_CAP = 0.5


@dataclass
class GameOutcome:
    """Everything the reward functions need from a finished game. The policy
    always plays Black; the built-in opponent (Random or Minimax) plays
    White."""

    winner: int | None  # BLACK, WHITE, or None for a draw
    black_count: int
    white_count: int
    num_turns: int  # number of successful moves the policy (Black) made
    num_completions: int  # total policy responses, including invalid attempts
    num_well_formatted_completions: int  # of those, how many had a <think><move>
    num_invalid_move_attempts: int  # illegal moves proposed before a legal one


def reward_win_loss(outcome: GameOutcome) -> float:
    """+1 for a win, -1 for a loss, 0 for a draw. The simplest possible
    signal: it tells the policy whether it won, nothing more."""
    if outcome.winner == BLACK:
        return 1.0
    if outcome.winner == WHITE:
        return -1.0
    return 0.0


def reward_piece_advantage(outcome: GameOutcome) -> float:
    """Continuous signal in [-1, 1]: the final disc-count margin, normalized
    by board size. Distinguishes a 33-31 nail-biter from a 60-4 blowout even
    though both are "just a loss" under reward_win_loss."""
    return (outcome.black_count - outcome.white_count) / 64.0


def reward_format_compliance(outcome: GameOutcome) -> float:
    """Fraction of turns that used the required <think>/<move> format. Kept
    as its own signal (rather than folded into the invalid-move penalty)
    because a well-formatted but illegal move and a malformed response are
    different failure modes."""
    if outcome.num_completions == 0:
        return 0.0
    return outcome.num_well_formatted_completions / outcome.num_completions


def reward_invalid_move_penalty(outcome: GameOutcome) -> float:
    """Negative, capped penalty for proposing illegal moves. Capped so that
    one especially broken game can't drown out every other reward signal the
    policy earned."""
    penalty = outcome.num_invalid_move_attempts * INVALID_MOVE_PENALTY_PER_ATTEMPT
    return -min(penalty, INVALID_MOVE_PENALTY_CAP)


REWARD_FUNCTIONS = {
    "win_loss": reward_win_loss,
    "piece_advantage": reward_piece_advantage,
    "format_compliance": reward_format_compliance,
    "invalid_move_penalty": reward_invalid_move_penalty,
}


def combine_rewards(outcome: GameOutcome, weights: dict[str, float] | None = None) -> dict[str, float]:
    """Compute every reward signal plus the weighted total. Returns a dict
    with each component and a "total" key so callers can log the breakdown
    instead of only seeing the final scalar."""
    weights = weights or DEFAULT_WEIGHTS
    components = {name: fn(outcome) for name, fn in REWARD_FUNCTIONS.items()}
    total = sum(components[name] * weights.get(name, 0.0) for name in components)
    components["total"] = total
    return components
