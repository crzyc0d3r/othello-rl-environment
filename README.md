# Othello RL Environment

A complete, runnable reinforcement-learning environment that teaches a language
model to play Othello (Reversi) against a scripted opponent, built around the
same loop used by modern LLM-RL frameworks: **state -> action -> reward ->
environment**.

## Why this exists

Recent LLM training has moved from *text* (pretraining) to *conversations*
(supervised fine-tuning) to *environments* (reinforcement learning on
verifiable tasks). Frontier labs treat environments as a scarce, often
proprietary resource: something has to present the task, accept the model's
actions, enforce the rules, and turn the outcome into a reward signal, and
that "something" is rarely open-sourced.

This project builds one from the ground up, using a board game as the worked
example because every piece of an RL environment has a natural home in it:

| RL concept    | Othello equivalent                                             |
|---------------|------------------------------------------------------------------|
| **State**     | The board plus the list of legal moves                          |
| **Action**    | A move, in algebraic notation (`d3`, `h8`, ...)                 |
| **Reward**    | Win/loss, final piece margin, format compliance, invalid-move penalty |
| **Environment** | The game engine: validates moves, flips discs, runs the opponent, scores the result |

The policy always plays **Black**; a built-in engine (Random, or depth-limited
Minimax) plays **White**. Every reward comes directly from the deterministic
game state and rules -- there is no judge model or LLM-as-evaluator anywhere
in the loop, so results are fully reproducible.

The same skeleton generalizes past games: a coding agent swaps the "apply
action" step for running a test suite against generated code, a support agent
swaps it for checking whether a tool call retrieved the right record, and a
research agent swaps it for verifying a claim against a cited source. See
[*Adapting this to your own task*](#adapting-this-to-your-own-task) below.

## Built on

- **[Verifiers](https://github.com/PrimeIntellect-ai/verifiers)** -- the
  open-source RL-environment framework this project's `OthelloEnv` mirrors
  the interface of (`env_response(state, completion)` / `MultiTurnEnv`) and
  the `load_environment(...)` wiring convention it follows.
- The **[Lightning AI](https://lightning.ai/)** OpenAI-compatible inference
  pattern, so the exact same code can call a hosted model or a locally served
  open-weight model (e.g. via [vLLM](https://github.com/vllm-project/vllm))
  through one interface -- see `othello_env/policies.py`.

This repository does not depend on the `verifiers` package at runtime (see
[*Integrating with the real Verifiers framework*](#integrating-with-the-real-verifiers-framework)
for why, and how to wire it in for actual GRPO training).

## Quickstart

No API keys or third-party packages required for the default path -- the
game engine, opponents, and two of the three policies are pure Python.

```bash
pip install -r requirements-dev.txt   # only needed to run the test suite

# Watch one full game: a random policy (Black) vs. the minimax engine (White)
python scripts/play_demo.py --policy random --opponent minimax --verbose

# Run the test suite
pytest

# Evaluate a policy across many games against both built-in opponents
python -m othello_env.cli_eval --policy minimax --opponent random minimax --games 20
```

Example output of the eval command:

```
Policy                 Opponent  Games  WinRate  DrawRate  AvgReward  AvgTurns  AvgInvalid
---------------------  --------  -----  -------  --------  ---------  --------  ----------
minimax-policy-depth2  random    20     1.00     0.00      1.28       30.5      0.00
minimax-policy-depth2  minimax   20     0.05     0.05      -0.61      29.8      0.00
```

To drive the environment with a real model instead of the scripted
policies, point `--policy openai` at any OpenAI-compatible endpoint --
the official OpenAI API, a local vLLM server, or Lightning AI hosted
inference all speak the same protocol:

```bash
pip install -r requirements-llm.txt
export OPENAI_API_KEY=...
export OPENAI_BASE_URL=https://your-vllm-server/v1   # omit to use api.openai.com
export OTHELLO_MODEL=gpt-4.1                          # or a local model id, e.g. ministral-3b
python -m othello_env.cli_eval --policy openai --opponent random minimax --games 50 --save games.jsonl
```

## Architecture

```mermaid
flowchart LR
    subgraph Loop["One turn"]
        S["State\nboard text + legal moves"] --> P["Policy\n(LLM or scripted)"]
        P -->|"&lt;think&gt;...&lt;/think&gt;\n&lt;move&gt;d3&lt;/move&gt;"| A["Action"]
        A --> E["OthelloEnv.env_response"]
        E -->|"invalid: retry\n(capped, penalized)"| P
        E -->|"valid: apply move,\nlet White reply"| S2["Next state"]
        S2 --> P
    end
    E -->|"game over"| R["4 reward signals\nwin/loss + piece advantage\n+ format + invalid-move penalty"]
    R --> T["combine_rewards -> total"]
```

```mermaid
flowchart TD
    A["cli_eval.py --save games.jsonl\n(data generation: strongest policy\nplays N games)"] --> B["scripts/filter_dataset.py\nkeep wins + draws only"]
    B --> C["Supervised fine-tuning\n(teach format + valid moves)"]
    C --> D["RL training (GRPO)\nmultiple rollouts per position,\nscored against the group average"]
    D -.->|"swap OTHELLO_MODEL,\nre-run eval"| A
```

## Code map

```
othello-rl-environment/
├── othello_env/
│   ├── board.py       # Othello rules engine: legal moves, flips, scoring, text rendering. Zero dependencies.
│   ├── opponents.py    # RandomOpponent + MinimaxOpponent(depth, randomness) that play White. Deterministic per seed.
│   ├── parsing.py      # Extracts <move> / <think> tags from a policy's raw completion text.
│   ├── rewards.py      # GameOutcome + the four reward functions + combine_rewards().
│   ├── env.py           # OthelloEnv: the turn loop (env_response, is_completed, run_episode) and load_environment().
│   ├── policies.py      # RandomPolicy / MinimaxPolicy (no API needed) and OpenAIChatPolicy (real models).
│   └── cli_eval.py      # `python -m othello_env.cli_eval` results-table harness, with --save for dataset generation.
├── scripts/
│   ├── play_demo.py     # Zero-dependency smoke test: play and print one full game.
│   └── filter_dataset.py# Filters a saved games.jsonl down to wins/draws for SFT.
├── tests/                # pytest suite for every module above (35 tests)
├── requirements.txt      # (empty -- stdlib only for the core path)
├── requirements-llm.txt  # `openai`, only needed for --policy openai
└── requirements-dev.txt  # `pytest`
```

**How the pieces fit together:** `board.py` is the only module that knows the
rules of Othello. `opponents.py` and `policies.py` both consume `board.py`
to choose moves -- opponents always play White inside the environment,
while policies play Black (either through the environment loop, or directly
for benchmarking). `env.py` is the environment: it owns the turn loop,
calls `parsing.py` to interpret what the policy said, applies moves through
`board.py`, calls `opponents.py` for White's reply, and at game end hands
the final board to `rewards.py`. `cli_eval.py` is the only piece that ties
`env.py` and `policies.py` together into a batch evaluation with a printed
results table, mirroring what a `prime eval`-style command does in Verifiers.

## The game loop

On each turn, the policy sees the board and the list of valid moves as text,
for example:

```
   a  b  c  d  e  f  g  h
1  .  .  .  .  .  .  .  .
...
4  .  .  .  W  B  .  .  .
5  .  .  .  B  W  .  .  .
...
Score - Black: 2  White: 2
Black to move. Valid moves: c4, d3, e6, f5
```

It must respond with a `<think>` section followed by a `<move>` tag, which
forces it to reason through the position before committing to a move, e.g.
`<think>Taking d3 flips the White disc at d4...</think><move>d3</move>`.
`OthelloEnv.env_response` validates the move against the legal list, applies
it, lets the built-in engine respond as White, and sends the updated board
back. An invalid move gets an error message and a retry (capped at
`MAX_INVALID_ATTEMPTS_PER_TURN`, after which the game is forfeited so a
single stuck turn can't stall an episode forever).

### The built-in opponent

`MinimaxOpponent` runs alpha-beta-pruned minimax to a configurable depth
(default 3 plies) over a static evaluator that combines the classic Othello
corner/edge weight matrix with mobility (how many replies each side has).
A `randomness` parameter controls how often it ignores the search and plays
a uniformly random legal move instead -- lower randomness means more
consistent, punishing play. Both opponents derive their randomness from a
seed plus the exact board position, so the same position under the same seed
always produces the same response, which is what makes A/B comparisons
between policies fair.

### The four reward signals

A pure win/loss signal gives the policy nothing to optimize early in
training, when almost every game is a loss and they all look identical.
`combine_rewards()` blends four signals instead:

- **`win_loss`** (weight 1.0): +1 / -1 / 0.
- **`piece_advantage`** (weight 0.5): the final disc margin, normalized --
  separates a 33-31 nail-biter from a 60-4 blowout even though both are
  "just a loss".
- **`format_compliance`** (weight 0.1): fraction of turns that used the
  `<think>/<move>` format. Low weight, so clean formatting never outweighs
  good play.
- **`invalid_move_penalty`** (weight 1.0, itself capped at -0.5): so one
  especially broken game can't drown out everything else the policy did
  right.

## Adapting this to your own task

Once you remove the Othello specifics, `OthelloEnv` is a skeleton that fits
any turn-based task. Adapting it comes down to four swaps:

- **Task logic** (`board.py`): your domain's rules for what counts as a
  valid action and how the state changes.
- **Response engine** (`opponents.py`): whatever the model reacts to, from a
  rule-based simulator to a live API to another model.
- **Reward functions** (`rewards.py`): keep the pattern (outcome signal,
  partial credit, format, penalty) and replace the domain logic.
- **State rendering** (`board.render` / `env.py`): whatever the model needs
  to see, whether that's a file diff, a conversation transcript, or a tool's
  response.

The structure underneath stays the same regardless of domain: parse,
validate, apply, respond, score.

## Integrating with the real Verifiers framework

`OthelloEnv` in `env.py` is a small, dependency-free class that mirrors the
*contract* of [`verifiers.MultiTurnEnv`](https://github.com/PrimeIntellect-ai/verifiers/blob/main/verifiers/envs/multiturn_env.py)
(an `env_response(state, completion)` method the training loop calls every
turn) rather than subclassing it directly, so this repository installs with
nothing beyond the standard library. To wire it into the real framework for
actual GRPO training:

```python
import verifiers as vf
from othello_env.board import BLACK
from othello_env.env import OthelloEnv as _Core

class OthelloEnv(vf.MultiTurnEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._core = _Core()

    @vf.stop
    async def game_over(self, state) -> bool:
        return state.get("othello_done", False)

    async def env_response(self, messages, state):
        # Adapt vf's `state`/`messages` to the EnvState + completion text
        # this project's env_response expects, then translate the reply
        # back into vf.Messages (see verifiers' wordle / doublecheck
        # environments under environments/ in that repo for the pattern).
        ...

def load_environment(**kwargs) -> vf.Environment:
    return OthelloEnv(**kwargs)
```

From there, `verifiers`' own CLI and `prime-rl` handle rollouts, GRPO
updates, and the data-generation-to-SFT-to-RL pipeline described above.
The full runnable version of that pipeline (GPUs included) is shared as a
[Lightning AI Studio template](https://lightning.ai/lightning-ai/templates/build-a-custom-rl-environment).

## Run instructions (full reference)

```bash
# 1. Zero-dependency smoke test
python scripts/play_demo.py --policy random --opponent minimax --seed 0

# 2. Test suite
pip install -r requirements-dev.txt
pytest -q

# 3. Batch evaluation + results table
python -m othello_env.cli_eval \
  --policy minimax --opponent random minimax \
  --games 20 --opponent-depth 3 --opponent-randomness 0.1

# 4. Data generation for fine-tuning: save transcripts, then filter to wins/draws
python -m othello_env.cli_eval --policy minimax --opponent random --games 200 --save games.jsonl
python scripts/filter_dataset.py games.jsonl games.sft.jsonl

# 5. Drive the environment with a real model (OpenAI / local vLLM / Lightning AI)
pip install -r requirements-llm.txt
export OPENAI_API_KEY=... OPENAI_BASE_URL=... OTHELLO_MODEL=...
python -m othello_env.cli_eval --policy openai --opponent random minimax --games 50
```
