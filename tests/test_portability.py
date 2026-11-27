"""A second task exercises the same harness without an LLM or embedding weights."""

import pytest

from pipeline.common import digest
from pipeline.run_eval import evaluate


def test_routing_config_and_mismatched_input():
    cases = [
        {
            "id": "ticket-1",
            "input": "Please send a copy of my receipt.",
            "expected": "billing",
        },
        {"id": "ticket-2", "input": "My password expired.", "expected": "account"},
    ]
    cfg = {
        "criteria": [],
        "scorers": ["exact"],
        "pass": {"scorer": "exact", "minimum": 1},
    }
    usage = {"input_tokens": 4, "output_tokens": 1, "seconds": 0.1, "usd": None}
    batch = {
        "dataset_hash": digest(cases),
        "model": "fixture",
        "prompt_hash": "routing-v1",
        "rows": [
            {"id": "ticket-1", "output": " BILLING ", "generation": usage},
            {"id": "ticket-2", "output": "technical", "generation": usage},
        ],
    }
    result = evaluate(cfg, cases, batch)
    assert result["metrics"] == {"exact": 0.5, "pass_rate": 0.5}
    assert result["failures"] == ["ticket-2"]
    assert result["generation"]["usd"] is None
    with pytest.raises(ValueError):
        evaluate(cfg, cases[::-1], batch)
