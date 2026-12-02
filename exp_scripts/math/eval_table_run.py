"""AIME 2024+2025 table for one run's adapters (eval_run_adapters.sh output): base, then s<step> in step order.

  python3 eval_table_run.py /works/yanan/sao-math/eval/<run> [--steps-per-epoch 62.5]

Reads <dir>/<model>.jsonl.summary.json (written by eval_math.py). Accuracy is avg@16 with the strict score; pass@16
counts problems solved at least once. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def cell(correct: int, total: int) -> str:
    return f"{100 * correct / total:.1f}% ({correct}/{total})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("eval_dir", type=Path)
    parser.add_argument("--steps-per-epoch", type=float, default=62.5)
    args = parser.parse_args()
    steps = sorted(int(m.group(1)) for p in args.eval_dir.glob("s*.jsonl.summary.json")
                   if (m := re.fullmatch(r"s(\d+)\.jsonl\.summary\.json", p.name)))
    header = ["Epoch", "Step", "Acc (avg@16, strict)", "AIME24", "AIME25", "pass@16", "Truncated @16k"]
    rows = []
    for step in [0] + steps:
        name = "base" if step == 0 else f"s{step}"
        path = args.eval_dir / f"{name}.jsonl.summary.json"
        if not path.exists():
            continue
        sources = json.loads(path.read_text())["sources"]
        correct = sum(v["strict_correct"] for v in sources.values())
        samples = sum(v["strict_samples"] for v in sources.values())
        solved = sum(v["pass_at_n"] for v in sources.values())
        problems = sum(v["problems"] for v in sources.values())
        truncated = sum(v["truncated"] for v in sources.values())
        rows.append([f"{step / args.steps_per_epoch:.2f}", str(step) if step else "0 (base)", cell(correct, samples),
                     cell(sources["aime2024"]["strict_correct"], sources["aime2024"]["strict_samples"]),
                     cell(sources["aime2025"]["strict_correct"], sources["aime2025"]["strict_samples"]),
                     cell(solved, problems), cell(truncated, samples)])
    widths = [max(len(r[i]) for r in [header] + rows) for i in range(len(header))]
    line = lambda r: "| " + " | ".join(v.ljust(w) for v, w in zip(r, widths)) + " |"  # noqa: E731
    print("\n".join([line(header), "|" + "|".join("-" * (w + 2) for w in widths) + "|"] + [line(r) for r in rows]))


if __name__ == "__main__":
    main()
