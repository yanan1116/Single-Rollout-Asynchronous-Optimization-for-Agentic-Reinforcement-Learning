"""Score a served model on math problems with the SAO example's strict grader (PRPO vs SAO on AIME).

The prompt and the grader are the ones stream.py trains with: the problem text plus the \\boxed{} instruction,
graded by recipes/sao/examples/imo_answerbench/harness/grader.py (imported from --grader-dir, not copied).
Thinking is off unless --enable-thinking is given: every request carries chat_template_kwargs, so a plain
SGLang server renders the same prompt that Reef's handler renders during training.

Requests go round-robin over one or more OpenAI-compatible servers (--urls). One JSON line per sample goes to
--out; rows already there with a completion are skipped, so a rerun resumes. --summary prints per-source accuracy
(mean over samples), pass@n, mean completion tokens and the truncation rate, and per-problem pass rates go to
--pass-rates when given (used to select the training pool).

Each sample gets two scores. "score" is the training grader as is: the last \\boxed{} answer, or, when the
response has no \\boxed{}, the last standalone integer in its final 400 characters. That fallback also scores
truncated responses: in prpo-b32 it gave reward 1 to 46 of 2368 rollouts that never wrote \\boxed{} (2.7% of all
positive rewards). "score_strict" requires \\boxed{} and compares integer answers as integers (so 070 equals 70);
use it for the AIME numbers. Each row also keeps the response text.

Standard library only, so it runs on the host.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

INSTRUCTION_SUFFIX = "\n\nPut your final answer within \\boxed{}."  # stream.py's suffix, verbatim


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--problems", required=True, help="JSONL with problem_idx, problem, gold (and source)")
    parser.add_argument("--urls", required=True, help="comma-separated base URLs, e.g. http://127.0.0.1:31000")
    parser.add_argument("--model", required=True, help="served model name (or LoRA adapter name)")
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--grader-dir", required=True, help="directory that holds harness/grader.py")
    parser.add_argument("--runs", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=16384)  # AIME evaluation cap (2026-11-27); training stays at 6144
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--timeout-s", type=float, default=3600)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="first N problems only (0 = all)")
    parser.add_argument("--pass-rates", default="", help="write per-problem pass rates (JSONL) here")
    return parser.parse_args()


def post_json(url: str, payload: dict, timeout_s: float) -> dict:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        return json.loads(response.read())


def main() -> None:
    args = parse_args()
    sys.path.insert(0, args.grader_dir)
    from harness.grader import answers_equal, extract_answer

    problems = [json.loads(line) for line in open(args.problems) if line.strip()]
    if args.limit:
        problems = problems[: args.limit]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple[int, int]] = set()
    if out_path.exists():
        for line in open(out_path):
            row = json.loads(line)
            if row.get("completion_tokens") is not None:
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
            "messages": [{"role": "user", "content": problem["problem"] + INSTRUCTION_SUFFIX}],
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "chat_template_kwargs": {"enable_thinking": args.enable_thinking},
        }
        started = time.time()
        row = {"arm": args.label, "problem_idx": problem["problem_idx"], "source": problem.get("source"), "run": run}
        try:
            body = post_json(url, payload, args.timeout_s)
            choice = body["choices"][0]
            text = choice["message"]["content"] or ""
            predicted = extract_answer(text)
            gold = str(problem["gold"])
            boxed = "\\boxed{" in text
            if not boxed:
                strict_correct = False
            elif predicted is not None and predicted.strip().isdigit() and gold.strip().isdigit():
                strict_correct = int(predicted.strip()) == int(gold.strip())
            else:
                strict_correct = answers_equal(gold, predicted)
            row.update(
                score=1.0 if answers_equal(gold, predicted) else 0.0,
                score_strict=1.0 if strict_correct else 0.0,
                boxed=boxed,
                predicted=predicted,
                gold=gold,
                completion_tokens=body["usage"]["completion_tokens"],
                finish_reason=choice.get("finish_reason"),
                response=text,
            )
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, IndexError, json.JSONDecodeError) as error:
            row.update(score=None, error=f"{type(error).__name__}: {error}", completion_tokens=None)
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
    by_source: dict[str, list[dict]] = defaultdict(list)
    by_problem: dict[int, list[dict]] = defaultdict(list)
    for row in rows.values():
        by_source[row.get("source") or "all"].append(row)
        by_problem[row["problem_idx"]].append(row)
    summary = {"label": args.label, "runs": args.runs, "max_tokens": args.max_tokens, "sources": {}}
    for source, items in sorted(by_source.items()):
        problems_here = {r["problem_idx"] for r in items}
        solved = sum(1 for idx in problems_here if any(r["score"] == 1.0 for r in by_problem[idx]))
        correct = sum(r["score"] for r in items)
        strict_rows = [r for r in items if "score_strict" in r]  # rows written before 2026-11-27 lack it
        strict_correct = sum(r["score_strict"] for r in strict_rows)
        summary["sources"][source] = {
            "samples": len(items),
            "correct": int(correct),
            "accuracy": round(100 * correct / len(items), 2),
            "strict_samples": len(strict_rows),
            "strict_correct": int(strict_correct),
            "strict_accuracy": round(100 * strict_correct / len(strict_rows), 2) if strict_rows else None,
            "no_boxed": sum(1 for r in strict_rows if not r["boxed"]),
            "problems": len(problems_here),
            "pass_at_n": solved,
            "mean_completion_tokens": round(sum(r["completion_tokens"] for r in items) / len(items)),
            "truncated": sum(1 for r in items if r.get("finish_reason") == "length"),
        }
    print(json.dumps(summary, indent=1), flush=True)
    Path(str(out_path) + ".summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    if args.pass_rates:
        with open(args.pass_rates, "w") as out:
            for idx, items in sorted(by_problem.items()):
                out.write(
                    json.dumps(
                        {
                            "problem_idx": idx,
                            "samples": len(items),
                            "pass_rate": sum(r["score"] for r in items) / len(items),
                            "truncated": sum(1 for r in items if r.get("finish_reason") == "length"),
                            "mean_completion_tokens": sum(r["completion_tokens"] for r in items) / len(items),
                        }
                    )
                    + "\n"
                )


if __name__ == "__main__":
    main()
