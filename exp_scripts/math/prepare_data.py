"""Write the PRPO-vs-SAO math data as the JSONL stream.py and eval_math.py read (problem_idx, problem, gold, source).

  aime  -> data/aime_2024_2025.jsonl: the test set, AIME 2024 (30; AI-MO/aimo-validation-aime rows whose AoPS url
           names 2024) and AIME 2025 (30; MathArena/aime_2025), problem_idx 0..59. Never trained on.
  pool  -> data/deepmath_candidates.jsonl: DeepMath-103K (zwhe99/DeepMath-103K, decontaminated against AIME by its
           authors) rows with an integer final answer of at least 2 and difficulty in [--min-difficulty,
           --max-difficulty], a seeded sample of --candidates rows, problem_idx = row index in DeepMath.
           Rows whose text repeats an AIME 2024/2025 problem's first 80 characters are dropped as well.
  select -> data/train_pool.jsonl: candidates whose measured base pass rate (eval_math.py --pass-rates, 4 samples
           at the 8192-token training window) lies in [--min-pass, --max-pass]: the shared training set of both
           arms. Truncated samples stay in (about a quarter of them hit 8192; excluding those problems would bias
           the pool toward short answers).
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import re
from pathlib import Path

import pandas as pd

HF = Path.home() / ".cache/huggingface/hub"
DATA = Path(__file__).resolve().parent / "data"


def one_parquet(pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(str(HF / pattern)))
    if not files:
        raise SystemExit(f"no parquet matches {pattern}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def aime_rows() -> list[dict]:
    aimo = one_parquet("datasets--AI-MO--aimo-validation-aime/snapshots/*/data/*.parquet")
    aime24 = aimo[aimo["url"].str.contains("2024_AIME")]
    aime25 = one_parquet("datasets--MathArena--aime_2025/snapshots/*/data/*.parquet").sort_values("problem_idx")
    if len(aime24) != 30 or len(aime25) != 30:
        raise SystemExit(f"expected 30 + 30 AIME problems, got {len(aime24)} + {len(aime25)}")
    rows = [{"problem": r.problem, "gold": str(int(r.answer)), "source": "aime2024"} for r in aime24.itertuples()]
    rows += [{"problem": r.problem, "gold": str(int(r.answer)), "source": "aime2025"} for r in aime25.itertuples()]
    return [{"problem_idx": i, **row} for i, row in enumerate(rows)]


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    print(f"wrote {len(rows)} rows to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["aime", "pool", "select"])
    parser.add_argument("--min-difficulty", type=float, default=5.0)
    parser.add_argument("--max-difficulty", type=float, default=8.0)
    parser.add_argument("--candidates", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pass-rates", default=str(DATA / "deepmath_candidates.pass_rates.jsonl"))
    parser.add_argument("--min-pass", type=float, default=0.125)
    parser.add_argument("--max-pass", type=float, default=0.875)
    args = parser.parse_args()

    if args.stage == "aime":
        write(DATA / "aime_2024_2025.jsonl", aime_rows())
    elif args.stage == "pool":
        deepmath = one_parquet("datasets--zwhe99--DeepMath-103K/snapshots/*/data/*.parquet")
        answer = deepmath["final_answer"].astype(str).str.strip().str.strip("$")
        # 0 and 1 are mostly yes/no questions written as numbers, which a guess solves half the time.
        keep = answer.str.fullmatch(r"\d{1,6}") & ~answer.str.fullmatch(r"0*[01]")
        keep &= deepmath["difficulty"].between(args.min_difficulty, args.max_difficulty)
        aime_heads = {re.sub(r"\s+", " ", row["problem"])[:80] for row in aime_rows()}
        keep &= ~deepmath["question"].map(lambda q: re.sub(r"\s+", " ", q)[:80] in aime_heads)
        indices = sorted(deepmath.index[keep])
        print(f"{len(indices)} DeepMath rows pass the answer/difficulty filter")
        chosen = sorted(random.Random(args.seed).sample(indices, min(args.candidates, len(indices))))
        rows = [
            {
                "problem_idx": int(i),
                "problem": deepmath.at[i, "question"],
                "gold": answer.at[i].lstrip("0") or "0",
                "source": "deepmath",
                "difficulty": float(deepmath.at[i, "difficulty"]),
            }
            for i in chosen
        ]
        write(DATA / "deepmath_candidates.jsonl", rows)
    else:
        rates = {}
        for line in open(args.pass_rates):
            row = json.loads(line)
            rates[row["problem_idx"]] = row
        candidates = [json.loads(line) for line in open(DATA / "deepmath_candidates.jsonl")]
        selected = [
            row
            for row in candidates
            if row["problem_idx"] in rates
            and args.min_pass <= rates[row["problem_idx"]]["pass_rate"] <= args.max_pass
        ]
        print(f"{len(rates)} candidates measured, {len(selected)} with pass rate in [{args.min_pass}, {args.max_pass}]")
        write(DATA / "train_pool.jsonl", selected)


if __name__ == "__main__":
    main()
