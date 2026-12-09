"""Score a served model on the DeepCoder test split (687 problems: codeforces 408, lcbv5 279).

    DEEPCODER_DATA=<dir> PYTHONPATH=exp_scripts/deepcoder exp_scripts/.venv-driver/bin/python \
        exp_scripts/deepcoder/eval_deepcoder.py --urls http://127.0.0.1:31001 --model s38 --label s38 \
        --out <eval_dir>/s38.jsonl

The prompt and the grader are the training ones: deepcoder/stream.py's messages (the rLLM DeepCoder system prompt,
then the problem text of test_problems.jsonl) and deepcoder_grader.grade() with DEEPCODER_SPLIT=test (set here
before the import), i.e. the rLLM hidden-test verifier, reward 1 only if every hidden test passes, with the same
bounded re-grade on a verifier timeout. Thinking is off (chat_template_kwargs on every request, as the drivers send).

Sampling defaults are the protocol of the earlier DeepCoder test evaluations (reef/exp_scripts/deepcoder/
eval_sao_checkpoints.sh, the 2026-09 Reef and rLLM DeepCoder lines): greedy (temperature 0, top_p 1, seed 1234),
one sample per problem, max_tokens 16384, 32 requests in flight. --runs/--temperature give sampled variants.

Requests go round-robin over --urls. One JSON line per sample goes to --out (response text included); rows already
there with a score are skipped, so a rerun resumes. A request or grading failure is written with score null, counted,
and makes the script exit 1 after the summary (rerun to retry). The summary (per subset and overall: solved,
accuracy, truncated, grader timeouts, mean completion tokens) goes to <out>.summary.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ["DEEPCODER_SPLIT"] = "test"  # before deepcoder_grader reads it
sys.path.insert(0, str(Path(__file__).resolve().parent))
import deepcoder_grader  # noqa: E402

EXPECTED_SUBSETS = {"codeforces": 408, "lcbv5": 279}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--problems", default="", help="default: $DEEPCODER_DATA/test_problems.jsonl")
    parser.add_argument("--urls", required=True, help="comma-separated base URLs, e.g. http://127.0.0.1:31001")
    parser.add_argument("--model", required=True, help="served model name (base or a LoRA adapter name)")
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1234, help="-1: no seed")
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--timeout-s", type=float, default=3600)
    parser.add_argument("--limit", type=int, default=0, help="first N problems only (0 = all; a smoke)")
    return parser.parse_args()


def post_json(url: str, payload: dict, timeout_s: float) -> dict:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        return json.loads(response.read())


def main() -> None:
    args = parse_args()
    problems_path = args.problems or os.path.join(os.environ.get("DEEPCODER_DATA", ""), "test_problems.jsonl")
    problems = [json.loads(line) for line in open(problems_path) if line.strip()]
    counts = defaultdict(int)
    for p in problems:
        counts[p["subset"]] += 1
    if dict(counts) != EXPECTED_SUBSETS:
        raise SystemExit(f"{problems_path}: subsets {dict(counts)}, expected {EXPECTED_SUBSETS}")
    deepcoder_grader._table()  # the test parquet's row count, before any request
    if args.limit:
        problems = problems[: args.limit]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple[int, int]] = set()
    if out_path.exists():
        for line in open(out_path):
            row = json.loads(line)
            if row.get("score") is not None:
                done.add((row["problem_idx"], row["run"]))
    jobs = [(p, r) for p in problems for r in range(args.runs) if (p["problem_idx"], r) not in done]
    urls = itertools.cycle([u.rstrip("/") + "/v1/chat/completions" for u in args.urls.split(",") if u.strip()])
    url_lock, write_lock = threading.Lock(), threading.Lock()
    print(f"{args.label}: {len(problems)} problems x {args.runs} runs, {len(jobs)} to do", flush=True)

    def one(problem: dict, run: int) -> dict:
        with url_lock:
            url = next(urls)
        payload = {
            "model": args.model,
            "messages": [
                {"role": "system", "content": deepcoder_grader.SYSTEM_PROMPT},
                {"role": "user", "content": problem["problem"]},
            ],
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if args.seed >= 0:
            payload["seed"] = args.seed
        started = time.time()
        row = {"arm": args.label, "problem_idx": problem["problem_idx"], "subset": problem["subset"], "run": run}
        try:
            body = post_json(url, payload, args.timeout_s)
            choice = body["choices"][0]
            text = choice["message"]["content"] or ""
            row.update(
                completion_tokens=body["usage"]["completion_tokens"],
                finish_reason=choice.get("finish_reason"),
            )
            score, grading = deepcoder_grader.grade(problem["problem_idx"], text)
            row.update(score=score, **grading, response=text)
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, IndexError, json.JSONDecodeError) as error:
            row.update(score=None, error=f"{type(error).__name__}: {error}")
        row["seconds"] = round(time.time() - started, 1)
        with write_lock, open(out_path, "a") as out:
            out.write(json.dumps(row) + "\n")
        return row

    failures = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(one, p, r) for p, r in jobs]
        for index, future in enumerate(as_completed(futures), 1):
            if future.result()["score"] is None:
                failures += 1
            if index % 50 == 0 or index == len(futures):
                print(f"{args.label}: {index}/{len(futures)} done, {failures} failed", flush=True)
    summarize(out_path, args, {p["problem_idx"] for p in problems})
    if failures:
        raise SystemExit(f"{failures} requests failed; rerun to retry them")


def summarize(out_path: Path, args: argparse.Namespace, wanted: set[int]) -> None:
    rows: dict[tuple[int, int], dict] = {}
    for line in open(out_path):
        row = json.loads(line)
        if row.get("score") is not None and row["problem_idx"] in wanted and row["run"] < args.runs:
            rows[(row["problem_idx"], row["run"])] = row
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows.values():
        groups[row["subset"]].append(row)
        groups["all"].append(row)
    summary = {"label": args.label, "runs": args.runs, "max_tokens": args.max_tokens,
               "temperature": args.temperature, "seed": args.seed, "subsets": {}}
    for subset, items in sorted(groups.items()):
        correct = sum(r["score"] for r in items)
        by_problem: dict[int, float] = defaultdict(float)
        for r in items:
            by_problem[r["problem_idx"]] = max(by_problem[r["problem_idx"]], r["score"])
        summary["subsets"][subset] = {
            "samples": len(items),
            "correct": int(correct),
            "accuracy": round(100 * correct / len(items), 2),
            "problems": len(by_problem),
            "pass_at_n": int(sum(by_problem.values())),
            "truncated": sum(1 for r in items if r.get("finish_reason") == "length"),
            "grader_timeouts": sum(1 for r in items if r.get("grader_timeout")),
            "mean_completion_tokens": round(sum(r["completion_tokens"] for r in items) / len(items)),
        }
    print(json.dumps(summary, indent=1), flush=True)
    Path(str(out_path) + ".summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
