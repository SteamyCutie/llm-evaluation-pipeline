# Measured prompt comparison

Generator: **qwen2.5-1.5b**. Final judge: **phi-3.5-mini**. The predeclared primary metric is pass_rate. Result: **faithful**. The faithful prompt scored +3.12 percentage points relative to concise.

## Absolute scores

| Prompt   | Passes   |   Exact |   Cosine |   Judge pass rate |   meaning |   clarity |
|:---------|:---------|--------:|---------:|------------------:|----------:|----------:|
| concise  | 31/32    |       0 |    0.889 |             0.969 |     0.969 |         1 |
| faithful | 32/32    |       0 |    0.867 |             1.000 |     1.000 |         1 |

| Group      |   concise |   faithful |
|:-----------|----------:|-----------:|
| quantities |         7 |          8 |
| relations  |         8 |          8 |
| routine    |         8 |          8 |
| scope      |         8 |          8 |

Each group has eight examples. The entries above are pass counts.

## Pairwise comparison

|   Concise wins |   Faithful wins |   Stable ties |   Order-sensitive |
|---------------:|----------------:|--------------:|------------------:|
|         11.000 |           8.000 |         0.000 |            13.000 |

Each of the 32 pairs received two blind votes in opposite orders. In 7 of 14 stable, decisive comparisons with unequal lengths, the longer answer won. This is a diagnostic for possible verbosity bias, not a causal estimate.

## Human-label calibration

| Judge        |   Agreement |   Cohen kappa |   True negative |   False positive |   False negative |   True positive |
|:-------------|------------:|--------------:|----------------:|-----------------:|-----------------:|----------------:|
| smollm2-1.7b |       0.500 |         0.000 |               1 |                9 |                1 |               9 |
| phi-3.5-mini |       0.700 |         0.400 |               5 |                5 |                1 |               9 |

Each row uses 20 balanced PAWS-Wiki cases. The initial judge's positive bias prompted a switch to Phi. The final judge was tested on a separate, preselected set. These are independent small samples, not a paired comparison between judges. Only meaning preservation was human-labeled. [Human-label provenance](../data/SOURCES.md) · [Per-pair validation](calibration.json)

## Inference accounting

| Stage                       |   Input tokens |   Output tokens |   Mean seconds/request |   Estimated API USD |
|:----------------------------|---------------:|----------------:|-----------------------:|--------------------:|
| concise generation          |           1461 |             396 |                  7.989 |               0.000 |
| faithful generation         |           2389 |             430 |                  5.969 |               0.000 |
| concise absolute judging    |           4832 |            1565 |                 12.802 |               0.000 |
| faithful absolute judging   |           4883 |            1593 |                 12.726 |               0.000 |
| Pairwise judging (64 calls) |          11700 |            2396 |                 10.992 |               0.000 |
| Final calibration           |           3667 |             998 |                 15.448 |               0.000 |
| Pilot calibration           |           3447 |             886 |                 13.868 |               0.000 |

Both prompts used the same Qwen weights, four concurrent requests, temperature zero and an 80-token output limit. Generation ran on a local Windows CPU. Final judging ran on a Linux GitHub-hosted CPU runner. Latency includes queue time at the endpoint. API fees were zero for self-hosted inference. Compute, model download, and embedding time are outside those fees and model-call timings.

## Interpretation

The absolute winner leads by one example. Stable pairwise votes favor the other prompt. On relations-4, the faithful rewrite reverses whether Pine Hall closes in winter, yet the judge passes it. Its calibration false positives and the rate of order reversals make the one-case margin insufficient evidence of a reliable improvement.

## Inspect failures

**Concise**: quantities-2. [Outputs, per-item scores and reasons](concise.json)

**Faithful**: none. [Outputs, per-item scores and reasons](faithful.json)

[All paired votes](comparison.json) · [Evaluation guideline](../docs/guideline.md)
