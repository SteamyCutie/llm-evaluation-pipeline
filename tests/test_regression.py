import json
import os
from pathlib import Path

import pytest

from pipeline.common import digest, generate, jsonl
from pipeline.gate import violations
from pipeline.run_eval import evaluate
from scoring.methods import exact


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_prompt_regression():
    cfg = load(os.getenv("EVAL_CONFIG", "config/task.json"))
    cases = jsonl(cfg["dataset"])
    baseline = load(os.getenv("BASELINE_REPORT", "reports/concise.json"))
    prompt = Path(os.getenv("CANDIDATE_PROMPT", "prompts/faithful.txt")).read_text(
        encoding="utf-8"
    )
    if os.getenv("EVAL_LIVE") == "1":
        workers = int(os.getenv("EVAL_WORKERS", "1"))
        candidate = evaluate(cfg, cases, generate(cfg, cases, prompt, workers), workers)
    else:
        candidate = load(os.getenv("CANDIDATE_REPORT", "reports/faithful.json"))
    for report in (baseline, candidate):
        assert report["dataset_hash"] == digest(cases) and report[
            "config_hash"
        ] == digest(cfg)
        assert [r["id"] for r in report["rows"]] == [r["id"] for r in cases]
        rule = cfg.get("pass", {"scorer": "judge", "minimum": 1})
        flags = [
            r["scores"][rule["scorer"]]["value"] >= rule["minimum"]
            for r in report["rows"]
        ]
        assert report["metrics"]["pass_rate"] == sum(flags) / len(flags)
        if "exact" in cfg["scorers"]:
            scores = exact(cases, [r["output"] for r in report["rows"]], cfg, 1)
            assert scores == [r["scores"]["exact"] for r in report["rows"]]
    assert candidate["prompt_hash"] == digest(prompt), (
        "Regenerate the candidate report after changing its prompt"
    )
    issues = violations(candidate, baseline, cfg["gate"])
    assert not issues, "; ".join(issues)


def test_bad_candidate_is_blocked():
    common = {"dataset_hash": "d", "config_hash": "r", "judge_model": "j"}
    base = dict(common, metrics={"pass_rate": 0.9})
    bad = dict(common, metrics={"pass_rate": 0.4})
    policy = {"metric": "pass_rate", "minimum": 0.65, "max_drop": 0.1}
    assert len(violations(bad, base, policy)) == 2
    with pytest.raises(ValueError):
        violations(dict(bad, dataset_hash="other"), base, policy)
