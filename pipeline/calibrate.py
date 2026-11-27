"""Validate the blind meaning verdict against the published PAWS human label."""

import argparse
import json
from pathlib import Path

from pipeline.common import Client, jsonl, parallel, write
from pipeline.run_eval import usage_summary
from scoring.methods import absolute


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/task.json")
    p.add_argument("--criterion", default="meaning")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--output", default="reports/calibration.json")
    args = p.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if cfg.get("judge_uses_reference"):
        p.error("Calibration must be blind to reference labels")
    client = Client("JUDGE")

    def one(row):
        score = absolute(client, {"input": row["input"]}, row["candidate"], cfg)
        return {
            "id": row["id"],
            "human": row["human"],
            "prediction": int(score["criteria"][args.criterion]),
            "reason": score["reason"],
            "usage": score["usage"],
        }

    rows = parallel(one, jsonl(cfg["calibration"]), args.workers)
    n = len(rows)
    matrix = [
        [sum(r["human"] == h and r["prediction"] == p for r in rows) for p in (0, 1)]
        for h in (0, 1)
    ]
    acc = sum(matrix[i][i] for i in (0, 1)) / n
    chance = sum(sum(matrix[i]) * sum(r[i] for r in matrix) for i in (0, 1)) / n**2
    write(
        args.output,
        dict(
            model=client.model,
            criterion=args.criterion,
            agreement=acc,
            kappa=(acc - chance) / (1 - chance) if chance < 1 else None,
            confusion=matrix,
            accounting=usage_summary([r["usage"] for r in rows]),
            rows=rows,
        ),
    )


if __name__ == "__main__":
    main()
