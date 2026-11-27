"""Ensure the published comparison and validation can be audited row by row."""

import json
from collections import Counter
from pathlib import Path

from pipeline.common import jsonl


def test_calibration_uses_disjoint_human_labels():
    report = json.loads(Path("reports/calibration.json").read_text(encoding="utf-8"))
    labels = {r["id"]: r["human"] for r in jsonl("data/calibration-manifest.jsonl")}
    pilot = {r["id"] for r in jsonl("data/calibration-pilot-manifest.jsonl")}
    assert not (pilot & labels.keys())
    assert {r["id"]: r["human"] for r in report["rows"]} == labels
    counts = Counter((r["human"], r["prediction"]) for r in report["rows"])
    assert report["confusion"] == [[counts[i, j] for j in (0, 1)] for i in (0, 1)]
    assert report["agreement"] == (counts[0, 0] + counts[1, 1]) / len(labels)


def test_pairwise_votes_are_order_balanced():
    report = json.loads(Path("reports/comparison.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in report["rows"]] == [
        r["id"] for r in jsonl("data/golden.jsonl")
    ]
    for row in report["rows"]:
        first, second = row["votes"]
        assert (first["left"], first["right"]) == (second["right"], second["left"])
        assert row["winner"] == (
            first["winner"] if first["winner"] == second["winner"] else "unstable"
        )
    assert report["preferences"] == dict(Counter(r["winner"] for r in report["rows"]))
