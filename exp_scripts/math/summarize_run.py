"""Training-side summary of one SAO math or DeepCoder run (run directory written by launch.sh), standard library only.

  python3 summarize_run.py /works/yanan/sao-math/runs/<run> [--json out.json]

Reads:
  records/stream.jsonl  one line per scored rollout (stream.py): score, completion_tokens, finish_reason,
                        recorded_at and seconds (so the time the rollout was sent)
  releases.json         the scenario's release chain (launch.sh saves it before the stack stops): the base release,
                        then one release per committed training step, each with recorded_at. This Reef lists the
                        newest first, so the rows are ordered by recorded_at here.

A rollout belongs to the newest release recorded before the rollout was sent. stream.py's own serving_release_id
cannot be used: it takes the last row of the list, which on this Reef is always the base release.
  gpu.csv               nvidia-smi every 10 s (memory.used MiB, utilization %) per GPU

Prints, per release (the weights that served the rollouts): rollouts, mean reward, truncation rate and
mean generated tokens; then the wall time between consecutive steps, peak and mean GPU memory per GPU, mean
GPU utilization, and GPU-hours (wall time x 2 GPUs).
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
from collections import OrderedDict
from pathlib import Path

def releases(path: Path) -> "OrderedDict[str, float]":
    """Release id -> recorded time (epoch seconds), oldest first: the base, then one release per training step."""
    rows = json.loads(path.read_text())["releases"]
    recorded = [(float(row["recorded_at"] or 0.0), str(row["release_id"])) for row in rows]  # the base has none
    return OrderedDict((release, recorded_at) for recorded_at, release in sorted(recorded))


def gpu_stats(path: Path) -> dict:
    per_gpu: dict[str, dict] = {}
    with open(path) as handle:
        rows = csv.reader(handle)
        next(rows, None)
        for row in rows:
            if len(row) < 4:
                continue
            gpu, memory, utilization = row[1].strip(), float(row[2]), float(row[3])
            stats = per_gpu.setdefault(gpu, {"samples": 0, "peak_mib": 0.0, "memory_sum": 0.0, "util_sum": 0.0})
            stats["samples"] += 1
            stats["peak_mib"] = max(stats["peak_mib"], memory)
            stats["memory_sum"] += memory
            stats["util_sum"] += utilization
    return {
        gpu: {"peak_mib": int(s["peak_mib"]), "mean_mib": round(s["memory_sum"] / s["samples"]),
              "mean_util_pct": round(s["util_sum"] / s["samples"], 1), "samples": s["samples"]}
        for gpu, s in sorted(per_gpu.items())
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    run = args.run_dir
    records = [json.loads(line) for line in open(run / "records" / "stream.jsonl") if line.strip()]
    order = releases(run / "releases.json")
    times = list(order.values())
    by_step: dict[int, list[dict]] = {}
    for record in records:
        sent_at = record["recorded_at"] - record["seconds"]
        by_step.setdefault(max(0, bisect.bisect_right(times, sent_at) - 1), []).append(record)
    steps = []
    for index, (release, recorded_at) in enumerate(order.items()):
        served = by_step.get(index, [])
        if not served:
            steps.append({"step": index, "release": release, "rollouts": 0, "recorded_at": recorded_at})
            continue
        steps.append({
            "step": index, "release": release, "rollouts": len(served), "recorded_at": recorded_at,
            "reward": round(sum(r["score"] for r in served) / len(served), 4),
            "truncated": round(sum(r.get("finish_reason") == "length" for r in served) / len(served), 4),
            "mean_tokens": round(sum(r["completion_tokens"] for r in served) / len(served)),
        })
    times = [s["recorded_at"] for s in steps]
    gaps = [round(b - a) for a, b in zip(times, times[1:])]
    wall_s = (records[-1]["recorded_at"] - min(r["recorded_at"] - r["seconds"] for r in records)) if records else 0
    summary = {
        "run": run.name,
        "rollouts": len(records),
        "reward": round(sum(r["score"] for r in records) / max(1, len(records)), 4),
        "steps_committed": max(0, len(steps) - 1),
        "step_seconds": {"mean": round(sum(gaps[1:]) / max(1, len(gaps) - 1)) if len(gaps) > 1 else None,
                         "each": gaps},
        "rollout_wall_hours": round(wall_s / 3600, 2),
        "gpu_hours": round(2 * wall_s / 3600, 2),
        "gpu": gpu_stats(run / "gpu.csv"),
        "per_step": steps,
    }
    print(f"{run.name}: {summary['rollouts']} rollouts, mean reward {summary['reward']:.3f}, "
          f"{summary['steps_committed']} steps committed, step time mean {summary['step_seconds']['mean']} s, "
          f"wall {summary['rollout_wall_hours']} h, {summary['gpu_hours']} GPU-h")
    for gpu, stats in summary["gpu"].items():
        print(f"  GPU{gpu}: peak {stats['peak_mib']} MiB, mean {stats['mean_mib']} MiB, util {stats['mean_util_pct']}%")
    print("  step  rollouts  reward  truncated  mean_tokens")
    for s in steps:
        if s["rollouts"]:
            print(f"  {s['step']:>4}  {s['rollouts']:>8}  {s['reward']:.3f}   {s['truncated']:.3f}      {s['mean_tokens']:>6}")
    if args.json:
        args.json.write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
