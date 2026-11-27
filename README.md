# LLM evaluation pipeline

Test a prompt or model change on a fixed set of examples before promoting it. The included task rewrites short operational notices while preserving their meaning. A changed number, reversed loan or missing exception counts as a substantive error. The harness scores free text with normalized exact match, embedding similarity and a rubric-based LLM judge. It also compares outputs head-to-head, with the judge blinded to system identity.

## Results

The faithful prompt won the declared absolute-score comparison by one case (32/32 versus 31/32). The result is too close to justify treating it as a dependable quality improvement. Phi agreed with **14/20 human meaning labels**, and reversing the order changed the pairwise verdict on **13/32** cases. Among stable comparisons the judge preferred concise eleven times and faithful eight times.

One false pass matters more than the headline: in `relations-4` the source says Pine Hall **closes** in winter. The faithful output says it **does not close**. Both its meaning and clarity flags passed. The regression gate can catch measured score drops, but it inherits this blind spot. Use the item-level evidence for release decisions involving negation. [Measured report](reports/REPORT.md) · [Verified benchmark run](https://github.com/SteamyCutie/llm-evaluation-pipeline/actions/runs/46074577253)

## What to inspect

- [Evaluation guideline](docs/guideline.md) and [32 golden examples](data/golden.jsonl)
- [Prompt comparison and judge validation](reports/REPORT.md), with scores, cost, latency and examples
- [Calibration manifest and provenance](data/SOURCES.md)
- [Pytest gate](tests/test_regression.py) and [live PR workflow](.github/workflows/live.yml)

## Run the checked-in regression test

Use Python 3.10+ from the repository root. The snapshot check validates the hashes and row IDs, recalculates exact scores and the pass rate, then applies the configured floor and allowable drop. It can run without a model server.

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
```

## Run live

The supplied Linux x86-64 launcher downloads checksum-verified generator and judge weights, starts two local llama.cpp endpoints and stops them after the command. The first run also downloads the MiniLM embedding model. Allow at least 6 GB of free disk space for weights, runtime, caches and dependencies. To regenerate and score a prompt in one command:

```sh
bash scripts/with_local_models.sh python -m pipeline.run_eval \
  --prompt prompts/faithful.txt --output runs/faithful.json --workers 4
```

For hosted inference, omit the launcher. Export `GEN_PROVIDER`, `GEN_MODEL`, `JUDGE_PROVIDER` and `JUDGE_MODEL` in your shell. Set each provider to `openai` or `anthropic`, using credentials for the chosen service. Leave the base URL unset to use that provider’s hosted endpoint. OpenAI-compatible servers must support Chat Completions; the judge uses a JSON schema. The Anthropic adapter requests a structured tool result. The local launcher uses llama.cpp’s native completion endpoint for Phi so the JSON constraint starts after the assistant prefix. Set both per-million-token rates for each role to estimate its cost. Unknown prices are reported as null. [Environment example](.env.example)

With endpoints configured, these commands run the complete experiment. Changing either role can change the result. Use distinct model families for generation and grading where possible.

```sh
python -m pipeline.run_eval --prompt prompts/concise.txt --output runs/concise.json
python -m pipeline.run_eval --prompt prompts/faithful.txt --output runs/faithful.json
python -m pipeline.compare runs/concise.json runs/faithful.json --output runs/comparison.json
python -m pip install polars==1.32.3
python -m scripts.prepare_calibration
python -m pipeline.calibrate --output runs/calibration-results.json
```

Set `EVAL_LIVE=1` to make pytest generate and score a new candidate before evaluating the gate. `EVAL_WORKERS` controls concurrency. GitHub Actions runs the saved-artifact checks and runs fresh local inference on pull requests that change prompts, task configuration, examples or evaluation logic. A genuinely changed dataset or rubric needs a fresh baseline; scores from mismatched datasets or judges are rejected.

## Evaluate another task

1. Supply JSONL rows with unique `id`, `input`, `expected` and optional `group`. The generator receives only the input. The optional group is for inspecting failures.
2. Copy [the task config](config/task.json), change the dataset path, write your rubric and name the judge's boolean criteria. Select any subset of `exact`, `similarity`, and `judge`. Set `judge_uses_reference` to true if the task needs a reference-aware judge.
3. Set `pass` to a scorer and a minimum value, for example `{"scorer":"exact","minimum":1}` for routing labels. Set the release metric, minimum and maximum drop in `gate`. The main task uses all judge criteria as its pass condition.
4. Run both prompts with `pipeline.run_eval --config your.json`, then `pipeline.compare --config your.json`. For two models, hold the prompt fixed and change the generator environment between runs. To score an existing app, supply `--outputs` instead of `--prompt`. The [published batch](reports/faithful-outputs.json) shows the required ID, output, provenance hash and usage fields.
5. Point the test at the new task with `EVAL_CONFIG`, `BASELINE_REPORT`, `CANDIDATE_REPORT` and `CANDIDATE_PROMPT`. In live mode the candidate is generated on demand. For judge validation, supply separate input/candidate pairs with binary `human` labels and pass the corresponding `--criterion`.

Every report retains the per-example outputs, score breakdown, short judge justifications, failures, usage and request latency. Metric means weight each case equally. The release gate uses the stored task thresholds. A judge agreement figure measures the particular model, rubric and calibration sample used here. Recalibrate when those change.

To regenerate the example’s Markdown tables from the measured scorecards, run `python -m pip install -r reports/requirements.txt` followed by `python -m scripts.report`. The renderer uses pandas to group passes by case type.
