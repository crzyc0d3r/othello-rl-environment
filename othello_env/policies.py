"""Policies that can play Black through `OthelloEnv`.

`RandomPolicy` and `MinimaxPolicy` don't call any model -- they compute a
move directly from the board and format it as `<think>...</move>` text, so
the exact same environment loop, parsing, and reward pipeline can be
exercised and unit tested without an LLM or API key. `OpenAIChatPolicy` talks
to any OpenAI-compatible chat completions endpoint, which is what makes the
environment model-agnostic in practice: a local vLLM server, Lightning AI's
hosted inference, or plain OpenAI all speak the same protocol, so swapping
between e.g. a local Ministral-3B and a hosted GPT-4.1 is a config change,
not a code change.
"""

from __future__ import annotations

import os

from othello_env.board import Board, coord_to_alg
from othello_env.env import DEFAULT_SYSTEM_PROMPT
from othello_env.opponents import MinimaxOpponent, seeded_rng


class RandomPolicy:
    """Picks a uniformly random legal move. Useful as a weak baseline and for
    smoke-testing the environment end-to-end with zero dependencies."""

    name = "random-policy"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def act(self, board: Board, player: int, state_text: str) -> str:
        moves = board.legal_moves_alg(player)
        if not moves:
            return "<think>No legal moves are available.</think><move>pass</move>"
        rng = seeded_rng(board, player, self.seed)
        move = rng.choice(moves)
        return (
            "<think>No model is configured for this offline demo; selecting a "
            f"random legal move from {moves}.</think><move>{move}</move>"
        )


class MinimaxPolicy:
    """Wraps the same depth-limited minimax search used for the built-in
    opponent so it can be benchmarked as a policy through the identical
    environment loop -- a useful "how good is a strong scripted player"
    reference point for the results table."""

    def __init__(self, depth: int = 2, randomness: float = 0.1, seed: int = 0):
        self.name = f"minimax-policy-depth{depth}"
        self._engine = MinimaxOpponent(depth=depth, randomness=randomness, seed=seed)

    def act(self, board: Board, player: int, state_text: str) -> str:
        move = self._engine.choose_move(board, player)
        if move is None:
            return "<think>No legal moves are available.</think><move>pass</move>"
        alg = coord_to_alg(*move)
        return (
            "<think>Evaluating candidate moves with a depth-limited search over corner "
            f"control, board position, and mobility, and picking the strongest one.</think>"
            f"<move>{alg}</move>"
        )


class OpenAIChatPolicy:
    """Talks to any OpenAI-compatible chat completions endpoint so a real
    model can be swapped in with no code changes, only environment variables:

        OPENAI_API_KEY   API key for the endpoint (required by most servers)
        OPENAI_BASE_URL  e.g. a Lightning AI or local vLLM OpenAI-compatible
                          URL; omit to use the default OpenAI API
        OTHELLO_MODEL    model name/id, e.g. "gpt-4.1" or "ministral-3b"

    Requires the `openai` package (see requirements-llm.txt); it is not a
    hard dependency of the rest of this repository.
    """

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ):
        self.model = model or os.environ.get("OTHELLO_MODEL", "gpt-4o-mini")
        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.system_prompt = system_prompt
        self.name = f"openai:{self.model}"
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover - exercised only without the extra installed
                raise RuntimeError(
                    "OpenAIChatPolicy requires the 'openai' package: pip install -r requirements-llm.txt"
                ) from exc
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def act(self, board: Board, player: int, state_text: str) -> str:
        client = self._get_client()
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": state_text},
            ],
        )
        return response.choices[0].message.content or ""


def make_policy(name: str, **kwargs) -> "RandomPolicy | MinimaxPolicy | OpenAIChatPolicy":
    """Factory used by the CLI: name is 'random', 'minimax', or 'openai'."""
    name = name.lower()
    if name == "random":
        return RandomPolicy(seed=kwargs.get("seed", 0))
    if name == "minimax":
        return MinimaxPolicy(
            depth=kwargs.get("policy_depth", 2),
            randomness=kwargs.get("policy_randomness", 0.1),
            seed=kwargs.get("seed", 0),
        )
    if name == "openai":
        return OpenAIChatPolicy(model=kwargs.get("model"))
    raise ValueError(f"Unknown policy '{name}'; expected 'random', 'minimax', or 'openai'")
