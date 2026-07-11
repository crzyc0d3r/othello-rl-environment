#!/usr/bin/env python3
"""Zero-dependency smoke test: play one full game with a scripted policy and
print every move plus the final reward breakdown. No API key required.

Usage:
    python scripts/play_demo.py
    python scripts/play_demo.py --policy minimax --opponent minimax --verbose
"""

from __future__ import annotations

import argparse
import sys

sys.path.insert(0, ".")

from othello_env.env import load_environment  # noqa: E402
from othello_env.policies import make_policy  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="random", choices=["random", "minimax"])
    parser.add_argument("--opponent", default="minimax", choices=["random", "minimax"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verbose", action="store_true", help="Print every board state, not just the final one")
    args = parser.parse_args()

    env = load_environment(opponent_name=args.opponent)
    policy = make_policy(args.policy, seed=args.seed)

    result = env.run_episode(policy, seed=args.seed)

    if args.verbose:
        for message in result.trajectory:
            print(f"--- {message['role']} ---")
            print(message["content"])
            print()
    else:
        print(result.trajectory[-1]["content"])
        print()

    print(f"Policy: {policy.name}  Opponent: {args.opponent}")
    print(f"Outcome: {result.outcome}")
    print("Reward breakdown:")
    for name, value in result.rewards.items():
        print(f"  {name:>20}: {value:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
