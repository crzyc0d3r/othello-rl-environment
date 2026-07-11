"""Evaluation CLI: play N games of a policy against a built-in opponent and
print an aggregated results table -- rewards, token-free "turn count", and
win rate, matching what a `prime eval`-style command reports.

Examples
--------
Random policy vs. the Minimax(depth=3) engine, 20 games each way::

    python -m othello_env.cli_eval --policy random --opponent minimax --games 20

A real model behind an OpenAI-compatible endpoint (a local vLLM server or
Lightning AI hosted inference) vs. both opponents, saving full transcripts
for later filtering into a training dataset::

    export OPENAI_API_KEY=...
    export OPENAI_BASE_URL=https://your-vllm-server/v1
    export OTHELLO_MODEL=ministral-3b
    python -m othello_env.cli_eval --policy openai --opponent random minimax --games 100 --save games.jsonl
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict

from othello_env.env import EpisodeResult, load_environment
from othello_env.policies import make_policy


def run_eval(
    policy_name: str,
    opponent_names: list[str],
    games: int,
    opponent_depth: int,
    opponent_randomness: float,
    seed: int,
    model: str | None,
    save_path: str | None,
) -> list[dict]:
    policy = make_policy(policy_name, seed=seed, model=model)
    rows = []
    saved_records = []

    for opponent_name in opponent_names:
        env = load_environment(
            opponent_name=opponent_name,
            opponent_depth=opponent_depth,
            opponent_randomness=opponent_randomness,
        )
        wins = draws = losses = 0
        rewards: list[float] = []
        turns: list[int] = []
        invalid_attempts: list[int] = []

        for game_idx in range(games):
            result: EpisodeResult = env.run_episode(policy, seed=seed + game_idx)
            if result.outcome.winner == 1:
                wins += 1
            elif result.outcome.winner == -1:
                losses += 1
            else:
                draws += 1
            rewards.append(result.rewards["total"])
            turns.append(result.outcome.num_turns)
            invalid_attempts.append(result.outcome.num_invalid_move_attempts)

            if save_path:
                saved_records.append(
                    {
                        "policy": policy.name,
                        "opponent": opponent_name,
                        "game_index": game_idx,
                        "seed": seed + game_idx,
                        "outcome": asdict(result.outcome),
                        "rewards": result.rewards,
                        "trajectory": result.trajectory,
                    }
                )

        rows.append(
            {
                "policy": policy.name,
                "opponent": opponent_name,
                "games": games,
                "win_rate": wins / games,
                "draw_rate": draws / games,
                "loss_rate": losses / games,
                "avg_reward": statistics.fmean(rewards),
                "avg_turns": statistics.fmean(turns),
                "avg_invalid_attempts": statistics.fmean(invalid_attempts),
            }
        )

    if save_path:
        with open(save_path, "w", encoding="utf-8") as f:
            for record in saved_records:
                f.write(json.dumps(record) + "\n")

    return rows


def print_table(rows: list[dict]) -> None:
    headers = [
        "Policy",
        "Opponent",
        "Games",
        "WinRate",
        "DrawRate",
        "AvgReward",
        "AvgTurns",
        "AvgInvalid",
    ]
    formatted = [headers]
    for row in rows:
        formatted.append(
            [
                row["policy"],
                row["opponent"],
                str(row["games"]),
                f"{row['win_rate']:.2f}",
                f"{row['draw_rate']:.2f}",
                f"{row['avg_reward']:.3f}",
                f"{row['avg_turns']:.1f}",
                f"{row['avg_invalid_attempts']:.2f}",
            ]
        )
    widths = [max(len(r[i]) for r in formatted) for i in range(len(headers))]
    for i, row in enumerate(formatted):
        line = "  ".join(cell.ljust(widths[j]) for j, cell in enumerate(row))
        print(line)
        if i == 0:
            print("  ".join("-" * w for w in widths))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", default="random", choices=["random", "minimax", "openai"])
    parser.add_argument("--model", default=None, help="Model name, only used with --policy openai")
    parser.add_argument(
        "--opponent",
        nargs="+",
        default=["random", "minimax"],
        choices=["random", "minimax"],
        help="One or more built-in opponents to evaluate against",
    )
    parser.add_argument("--opponent-depth", type=int, default=3)
    parser.add_argument("--opponent-randomness", type=float, default=0.1)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", default=None, help="Write full game transcripts + rewards to this JSONL path")
    args = parser.parse_args(argv)

    start = time.time()
    rows = run_eval(
        policy_name=args.policy,
        opponent_names=args.opponent,
        games=args.games,
        opponent_depth=args.opponent_depth,
        opponent_randomness=args.opponent_randomness,
        seed=args.seed,
        model=args.model,
        save_path=args.save,
    )
    print_table(rows)
    print(f"\n{sum(r['games'] for r in rows)} games in {time.time() - start:.1f}s", file=sys.stderr)
    if args.save:
        print(f"Saved transcripts to {args.save}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
