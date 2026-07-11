#!/usr/bin/env python3
"""Filter a JSONL file of game transcripts (from `cli_eval.py --save`) down
to wins and draws, for supervised fine-tuning.

Data generation -> SFT -> RL is the three-stage path from evaluation to
training described in the README:

1. Data generation: have your strongest policy play a few hundred games and
   save the results (`cli_eval.py --save games.jsonl`).
2. Filter it down to wins and draws before training on it (this script), so
   you're not teaching the model your strongest player's mistakes alongside
   its format.
3. Supervised fine-tuning on the filtered transcripts, then RL (GRPO) on top.

Usage:
    python scripts/filter_dataset.py games.jsonl games.sft.jsonl
"""

from __future__ import annotations

import argparse
import json


def filter_wins_and_draws(input_path: str, output_path: str) -> tuple[int, int]:
    kept = total = 0
    with open(input_path, encoding="utf-8") as infile, open(output_path, "w", encoding="utf-8") as outfile:
        for line in infile:
            line = line.strip()
            if not line:
                continue
            total += 1
            record = json.loads(line)
            winner = record.get("outcome", {}).get("winner")
            # winner is 1 (Black/policy win) or None (draw) -- both are kept.
            # -1 (a loss) is dropped so the model isn't trained on its own mistakes.
            if winner == 1 or winner is None:
                outfile.write(json.dumps(record) + "\n")
                kept += 1
    return kept, total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input_path", help="JSONL produced by `python -m othello_env.cli_eval --save ...`")
    parser.add_argument("output_path", help="Where to write the filtered JSONL")
    args = parser.parse_args()

    kept, total = filter_wins_and_draws(args.input_path, args.output_path)
    print(f"Kept {kept}/{total} games (wins + draws) -> {args.output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
