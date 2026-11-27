"""Compare matched scorecards; repeat blind pairwise votes in opposite positions."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from pipeline.common import Client, digest, jsonl, parallel, write
from pipeline.run_eval import usage_summary
from scoring.methods import preference


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--config", default="config/task.json")
    p.add_argument("--output", default="reports/comparison.json")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cases = jsonl(cfg["dataset"])
    a, b = [json.loads(Path(f).read_text(encoding="utf-8")) for f in (args.a, args.b)]
    if a["judge_model"] != b["judge_model"]:
        raise ValueError("Absolute scores must come from the same judge")
    for report in (a, b):
        if (
            report["dataset_hash"] != digest(cases)
            or report["config_hash"] != digest(cfg)
            or [r["id"] for r in report["rows"]] != [c["id"] for c in cases]
        ):
            raise ValueError("Mismatched evaluations")
    client = Client("JUDGE")

    def one(item):
        case, ra, rb = item
        outputs = {"a": ra["output"], "b": rb["output"]}
        order = ["a", "b"]
        random.Random("paired-v1:" + case["id"]).shuffle(order)
        votes = []
        for left, right in (order, order[::-1]):
            v, usage = preference(client, case, outputs[left], outputs[right], cfg)
            mapped = {"A": left, "B": right, "tie": "tie"}[v["winner"]]
            votes.append(
                dict(
                    left=left,
                    right=right,
                    winner=mapped,
                    reason=v["reason"],
                    usage=usage,
                )
            )
        verdict = (
            votes[0]["winner"]
            if votes[0]["winner"] == votes[1]["winner"]
            else "unstable"
        )
        return dict(
            id=case["id"],
            winner=verdict,
            votes=votes,
            words={k: len(v.split()) for k, v in outputs.items()},
        )

    rows = parallel(one, zip(cases, a["rows"], b["rows"]), args.workers)
    metric = cfg["gate"]["metric"]
    delta = b["metrics"][metric] - a["metrics"][metric]
    write(
        args.output,
        dict(
            a=args.a,
            b=args.b,
            primary=metric,
            delta_b_minus_a=delta,
            winner="b" if delta > 0 else "a" if delta < 0 else "tie",
            judge=client.model,
            paired_changes=Counter(
                ("pass" if x["passed"] else "fail")
                + "->"
                + ("pass" if y["passed"] else "fail")
                for x, y in zip(a["rows"], b["rows"])
            ),
            preferences=Counter(r["winner"] for r in rows),
            accounting=usage_summary([v["usage"] for r in rows for v in r["votes"]]),
            rows=rows,
        ),
    )


if __name__ == "__main__":
    main()
