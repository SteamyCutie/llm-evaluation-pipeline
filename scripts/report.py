"""Render the example experiment from measured JSON; requires reports/requirements.txt."""

import json
from pathlib import Path

import pandas as pd

DIR = Path("reports")


def load(name):
    return json.loads((DIR / f"{name}.json").read_text(encoding="utf-8"))


def table(rows):
    return pd.DataFrame(rows).to_markdown(index=False, floatfmt=".3f")


def main():
    scores = {n: load(n) for n in ("concise", "faithful")}
    cmp = load("comparison")
    cal = load("calibration")
    pilot = load("calibration-pilot")
    primary = cmp["primary"]
    delta = cmp["delta_b_minus_a"]
    winner = {"a": "concise", "b": "faithful", "tie": "tie"}[cmp["winner"]]
    sections = [
        "# Measured prompt comparison",
        f"Generator: **{scores['faithful']['model']}**. Final judge: **{cal['model']}**. "
        f"The predeclared primary metric is {primary}. Result: **{winner}**. "
        f"The faithful prompt scored {100 * delta:+.2f} percentage points relative to concise.",
        "## Absolute scores",
        table(
            [
                {
                    "Prompt": name,
                    "Passes": f"{len(s['rows']) - len(s['failures'])}/{len(s['rows'])}",
                    "Exact": s["metrics"]["exact"],
                    "Cosine": s["metrics"]["similarity"],
                    "Judge pass rate": s["metrics"]["judge"],
                    **s["criteria"],
                }
                for name, s in scores.items()
            ]
        ),
    ]
    frame = pd.DataFrame(
        [
            {"Group": r["group"], "Prompt": name, "Pass": int(r["passed"])}
            for name, s in scores.items()
            for r in s["rows"]
        ]
    )
    sections += [
        frame.pivot_table(
            index="Group", columns="Prompt", values="Pass", aggfunc="sum"
        ).to_markdown(),
        "Each group has eight examples. The entries above are pass counts.",
        "## Pairwise comparison",
    ]
    pref = cmp["preferences"]
    tally = {k: pref.get(k, 0) for k in ("a", "b", "tie", "unstable")}
    sections.append(
        table(
            [
                {
                    "Concise wins": tally["a"],
                    "Faithful wins": tally["b"],
                    "Stable ties": tally["tie"],
                    "Order-sensitive": tally["unstable"],
                }
            ]
        )
    )
    decisive = [
        r
        for r in cmp["rows"]
        if r["winner"] in ("a", "b") and r["words"]["a"] != r["words"]["b"]
    ]
    longer = sum(r["words"][r["winner"]] == max(r["words"].values()) for r in decisive)
    sections.append(
        f"Each of the {len(cmp['rows'])} pairs received two blind votes in opposite orders. "
        f"In {longer} of {len(decisive)} stable, decisive comparisons with unequal lengths, "
        "the longer answer won. This is a diagnostic for possible verbosity bias, not a causal estimate."
    )
    sections += [
        "## Human-label calibration",
        table(
            [
                {
                    "Judge": x["model"],
                    "Agreement": x["agreement"],
                    "Cohen kappa": x["kappa"],
                    "True negative": x["confusion"][0][0],
                    "False positive": x["confusion"][0][1],
                    "False negative": x["confusion"][1][0],
                    "True positive": x["confusion"][1][1],
                }
                for x in (pilot, cal)
            ]
        ),
        "Each row uses 20 balanced PAWS-Wiki cases. The initial judge's positive bias prompted a switch to Phi. "
        "The final judge was tested on a separate, preselected set. These are independent small samples, "
        "not a paired comparison between judges. Only meaning preservation was human-labeled. "
        "[Human-label provenance](../data/SOURCES.md) · [Per-pair validation](calibration.json)",
        "## Inference accounting",
    ]
    items = [(f"{n} generation", s["generation"]) for n, s in scores.items()]
    items += [(f"{n} absolute judging", s["judging"]) for n, s in scores.items()]
    items += [
        ("Pairwise judging (64 calls)", cmp["accounting"]),
        ("Final calibration", cal["accounting"]),
        ("Pilot calibration", pilot["accounting"]),
    ]
    sections.append(
        table(
            [
                {
                    "Stage": label,
                    "Input tokens": u["input_tokens"],
                    "Output tokens": u["output_tokens"],
                    "Mean seconds/request": u["mean_seconds"],
                    "Estimated API USD": u["usd"],
                }
                for label, u in items
            ]
        )
    )
    sections.append(
        "Both prompts used the same Qwen weights, four concurrent requests, temperature zero and an "
        "80-token output limit. Generation ran on a local Windows CPU. Final judging ran on a Linux "
        "GitHub-hosted CPU runner. Latency includes queue time at the endpoint. API fees were zero "
        "for self-hosted inference. Compute, model download, and embedding time are outside those fees "
        "and model-call timings."
    )
    sections.append("## Interpretation")
    sections.append(
        "The absolute winner leads by one example. Stable pairwise votes favor the other prompt. "
        "On relations-4, the faithful rewrite reverses whether Pine Hall closes in winter, yet the "
        "judge passes it. Its calibration false positives and the rate of order reversals make the "
        "one-case margin insufficient evidence of a reliable improvement."
    )
    sections.append("## Inspect failures")
    for name, s in scores.items():
        failures = ", ".join(s["failures"]) or "none"
        sections.append(
            f"**{name.title()}**: {failures}. [Outputs, per-item scores and reasons]({name}.json)"
        )
    sections.append(
        "[All paired votes](comparison.json) · [Evaluation guideline](../docs/guideline.md)"
    )
    (DIR / "REPORT.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
