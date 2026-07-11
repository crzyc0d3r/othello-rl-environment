"""The Othello RL environment: state, action, reward, environment.

`OthelloEnv` mirrors the interface contract of `verifiers.MultiTurnEnv` from
the Verifiers RL framework (https://github.com/PrimeIntellect-ai/verifiers):
a `env_response(state, completion_text)` method that the training loop calls
every time the policy sends a move, plus an `is_completed(state)` stop
condition. Every RL setup is a loop with four moving parts:

    State       -> what the policy sees right now (the board + valid moves)
    Action      -> the choice it makes from that state (a <move> tag)
    Reward      -> a number that says how good that choice was (see rewards.py)
    Environment -> the thing that holds the state, accepts the action, and
                   returns the reward (this class)

This is implemented as a small dependency-free class instead of a real
`verifiers.MultiTurnEnv` subclass so this repository installs and runs with
nothing beyond the standard library -- see "Integrating with the real
Verifiers framework" in the README for the handful of lines needed to wire
this into an actual `vf.MultiTurnEnv` subclass once you have `verifiers`
installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from othello_env.board import BLACK, WHITE, Board
from othello_env.opponents import Opponent, make_opponent
from othello_env.parsing import extract_move, is_well_formatted
from othello_env.rewards import GameOutcome, combine_rewards

DEFAULT_SYSTEM_PROMPT = """You are playing Othello (Reversi) as Black against a built-in engine playing White.

Rules: place a disc so it brackets one or more White discs in a straight line (horizontally, \
vertically, or diagonally); every bracketed disc flips to Black. Whoever owns more discs when \
the board fills up (or neither side has a legal move) wins.

On each turn you will be shown the board and the list of valid moves in algebraic notation \
(column a-h, row 1-8, e.g. "d3"). Respond with a short <think>...</think> section reasoning \
about the position, followed by exactly one <move>xx</move> tag naming one of the valid moves.
"""

MAX_INVALID_ATTEMPTS_PER_TURN = 3


class Policy(Protocol):
    """Anything that can play a turn: given the current board, which color it
    is playing, and the state text the environment would show an LLM, return
    a raw completion string (ideally containing <think> and <move>)."""

    def act(self, board: Board, player: int, state_text: str) -> str: ...


@dataclass
class EnvState:
    """Everything env_response needs to carry across turns for one episode."""

    board: Board
    opponent: Opponent
    turn: int = 0
    invalid_attempts_this_turn: int = 0
    total_invalid_attempts: int = 0
    num_completions: int = 0
    well_formatted_completions: int = 0
    done: bool = False
    trajectory: list[dict[str, str]] = field(default_factory=list)


@dataclass
class EpisodeResult:
    trajectory: list[dict[str, str]]
    outcome: GameOutcome
    rewards: dict[str, float]


class OthelloEnv:
    """Turn-based Othello environment for a policy playing Black against the
    built-in Random or Minimax engine playing White."""

    def __init__(
        self,
        opponent_name: str = "minimax",
        opponent_depth: int = 3,
        opponent_randomness: float = 0.1,
        max_turns: int = 120,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        seed: int = 0,
    ):
        self.opponent_name = opponent_name
        self.opponent_depth = opponent_depth
        self.opponent_randomness = opponent_randomness
        self.max_turns = max_turns
        self.system_prompt = system_prompt
        self.seed = seed

    def _make_opponent(self, seed: int) -> Opponent:
        return make_opponent(
            self.opponent_name,
            depth=self.opponent_depth,
            randomness=self.opponent_randomness,
            seed=seed,
        )

    def init_state(self, seed: int | None = None) -> EnvState:
        """Set up a fresh game: standard starting board, a freshly-seeded
        opponent, and the first state message the policy will see."""
        seed = self.seed if seed is None else seed
        board = Board()
        state = EnvState(board=board, opponent=self._make_opponent(seed))
        state.trajectory.append({"role": "system", "content": self.system_prompt})
        state.trajectory.append({"role": "user", "content": board.render(to_move=BLACK)})
        return state

    def is_completed(self, state: EnvState) -> bool:
        return state.done or state.turn >= self.max_turns

    def _apply_white_response(self, state: EnvState) -> None:
        """Let the built-in opponent engine respond, if it has a move."""
        if not state.board.has_any_legal_move(WHITE):
            return
        move = state.opponent.choose_move(state.board, WHITE)
        if move is not None:
            state.board.apply_move(*move, WHITE)

    def _finalize(self, state: EnvState, note: str) -> str:
        counts = state.board.counts()
        summary = f"{note} Game over. Final score - Black: {counts[BLACK]}  White: {counts[WHITE]}."
        state.trajectory.append({"role": "user", "content": summary})
        return summary

    def env_response(self, state: EnvState, completion_text: str) -> str:
        """Generate the environment's reply to one policy completion.

        Validates the proposed move against the current valid-move list,
        applies it to the board, lets White respond, and returns the updated
        board as text. An invalid move gets an error message and a retry,
        with a penalty applied to the reward via `total_invalid_attempts`.
        Assumes the caller (`run_episode`) only invokes this when Black
        actually has at least one legal move -- turn-passing when Black has
        none is handled by the run loop, not by env_response.
        """
        state.trajectory.append({"role": "assistant", "content": completion_text})
        state.num_completions += 1
        if is_well_formatted(completion_text):
            state.well_formatted_completions += 1

        legal = state.board.legal_moves_alg(BLACK)
        move_str = extract_move(completion_text)

        if move_str is None or move_str.lower() not in {m.lower() for m in legal}:
            state.invalid_attempts_this_turn += 1
            state.total_invalid_attempts += 1
            if state.invalid_attempts_this_turn > MAX_INVALID_ATTEMPTS_PER_TURN:
                state.done = True
                reply = (
                    f"Too many invalid move attempts ({state.invalid_attempts_this_turn}) "
                    "on this turn. Forfeiting the game."
                )
                state.trajectory.append({"role": "user", "content": reply})
                return reply
            shown = move_str if move_str is not None else "(no <move> tag found)"
            reply = (
                f"'{shown}' is not a valid move. Valid moves are: {', '.join(legal)}. "
                "Respond again with <think>...</think><move>xx</move>."
            )
            state.trajectory.append({"role": "user", "content": reply})
            return reply

        # Legal move: apply it, reset the retry counter, advance the turn.
        state.board.apply_move_alg(move_str, BLACK)
        state.invalid_attempts_this_turn = 0
        state.turn += 1

        if state.board.is_terminal():
            state.done = True
            return self._finalize(state, f"Black played {move_str}.")

        self._apply_white_response(state)

        if state.board.is_terminal():
            state.done = True
            return self._finalize(state, f"Black played {move_str}.")

        reply = f"Black played {move_str}.\n\n" + state.board.render(to_move=BLACK)
        state.trajectory.append({"role": "user", "content": reply})
        return reply

    def outcome(self, state: EnvState) -> GameOutcome:
        counts = state.board.counts()
        return GameOutcome(
            winner=state.board.winner(),
            black_count=counts[BLACK],
            white_count=counts[WHITE],
            num_turns=state.turn,
            num_completions=state.num_completions,
            num_well_formatted_completions=state.well_formatted_completions,
            num_invalid_move_attempts=state.total_invalid_attempts,
        )

    def run_episode(self, policy: Policy, seed: int | None = None) -> EpisodeResult:
        """Play one full game of `policy` (Black) against the built-in
        opponent (White) and return the transcript, final outcome, and
        reward breakdown."""
        state = self.init_state(seed=seed)

        while not self.is_completed(state):
            if not state.board.has_any_legal_move(BLACK):
                note = "No legal moves for Black -- turn passes to White."
                self._apply_white_response(state)
                if state.board.is_terminal():
                    state.done = True
                    self._finalize(state, note)
                    break
                reply = note + "\n\n" + state.board.render(to_move=BLACK)
                state.trajectory.append({"role": "user", "content": reply})
                continue

            state_text = state.trajectory[-1]["content"]
            completion = policy.act(state.board, BLACK, state_text)
            self.env_response(state, completion)

        outcome = self.outcome(state)
        rewards = combine_rewards(outcome)
        return EpisodeResult(trajectory=state.trajectory, outcome=outcome, rewards=rewards)


def load_environment(
    opponent_name: str = "minimax",
    opponent_depth: int = 3,
    opponent_randomness: float = 0.1,
    max_turns: int = 120,
    seed: int = 0,
    **kwargs,
) -> OthelloEnv:
    """Factory that wires up a ready-to-use OthelloEnv. Named `load_environment`
    to match the Verifiers convention: this is the one function a `prime eval`
    -style CLI (see `othello_env/cli_eval.py`) calls to build the environment
    it evaluates against."""
    return OthelloEnv(
        opponent_name=opponent_name,
        opponent_depth=opponent_depth,
        opponent_randomness=opponent_randomness,
        max_turns=max_turns,
        seed=seed,
        **kwargs,
    )
