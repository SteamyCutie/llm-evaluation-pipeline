"""Generate or import answers, apply configured scorers, and write a per-item report."""

import argparse
import json
import os
import statistics
from pathlib import Path

from pipeline.common import digest, generate, jsonl, write
from scoring.methods import SCORERS


def usage_summary(items):
    return {
        "input_tokens": sum(x["input_tokens"] for x in items),
        "output_tokens": sum(x["output_tokens"] for x in items),
        "usd": None
        if any(x["usd"] is None for x in items)
        else sum(x["usd"] for x in items),
        "mean_seconds": statistics.mean(x["seconds"] for x in items) if items else 0,
    }


def evaluate(cfg, cases, batch, workers=1):
    if batch["dataset_hash"] != digest(cases) or [r["id"] for r in cases] != [
        r["id"] for r in batch["rows"]
    ]:
        raise ValueError("Outputs and dataset must match exactly, including row order")
    rows = [
        dict(r, group=c.get("group", "all"), scores={})
        for c, r in zip(cases, batch["rows"])
    ]
    names = cfg["scorers"]
    for name in names:
        scores = SCORERS[name](cases, [r["output"] for r in rows], cfg, workers)
        for row, score in zip(rows, scores, strict=True):
            row["scores"][name] = score
    rule = cfg.get("pass", {"scorer": "judge", "minimum": 1})
    for row in rows:
        row["passed"] = row["scores"][rule["scorer"]]["value"] >= rule["minimum"]
    totals = {n: statistics.mean(r["scores"][n]["value"] for r in rows) for n in names}
    totals["pass_rate"] = statistics.mean(r["passed"] for r in rows)
    criteria = (
        {
            k: statistics.mean(r["scores"]["judge"]["criteria"][k] for r in rows)
            for k in cfg["criteria"]
        }
        if "judge" in names
        else {}
    )
    return {
        "model": batch["model"],
        "judge_model": os.getenv("JUDGE_MODEL") if "judge" in names else None,
        "prompt_hash": batch["prompt_hash"],
        "dataset_hash": batch["dataset_hash"],
        "config_hash": digest(cfg),
        "metrics": totals,
        "criteria": criteria,
        "failures": [r["id"] for r in rows if not r["passed"]],
        "generation": usage_summary([r["generation"] for r in rows]),
        "judging": usage_summary([r["scores"]["judge"]["usage"] for r in rows])
        if "judge" in names
        else None,
        "rows": rows,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/task.json")
    p.add_argument("--workers", type=int, default=1)
    pair = p.add_mutually_exclusive_group(required=True)
    pair.add_argument("--prompt")
    pair.add_argument("--outputs")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cases = jsonl(cfg["dataset"])
    batch = (
        json.loads(Path(args.outputs).read_text(encoding="utf-8"))
        if args.outputs
        else generate(
            cfg, cases, Path(args.prompt).read_text(encoding="utf-8"), args.workers
        )
    )
    result = evaluate(cfg, cases, batch, args.workers)
    write(args.output, result)
    print(json.dumps(result["metrics"]))


if __name__ == "__main__":
    main()
