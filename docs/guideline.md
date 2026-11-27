# Paraphrase evaluation guideline

The system receives one statement and returns a standalone rewrite in English. The suite has 32 original input/reference pairs, evenly divided into routine restatements, quantities, logical scope and participant or temporal relations. Each reference is one valid rewrite. Multiple other wordings can be equally good.

| Criterion | Pass rule | Example of a failure |
|---|---|---|
| Meaning | The source and rewrite imply each other under an ordinary reading. All essential facts, units, participants and restrictions survive. | “At least eight” becomes “eight”; a permission becomes a guarantee; the borrower becomes the lender. |
| Clarity | The output is a readable standalone statement without discussion of the rewriting task. | “Here is what I think the author means” followed by competing possibilities. |

A copied sentence can pass the two quality criteria. Novelty is a preference in the prompt and has no separate grade. A longer answer earns no credit for detail unless that detail was present in the source. In particular, adding an explanation that changes causality fails meaning. A sample passes only when both judge labels are true.

**Exact match** normalizes Unicode, case and whitespace before comparing the canonical reference. It is a useful strict measure for classification tasks, and a low-recall diagnostic for this rewriting task. **Embedding similarity** reports cosine against the reference using MiniLM. Reversing two names can retain high cosine. **The absolute judge** labels both criteria and records a short justification. It sees the source and candidate; references and system names are hidden.

**Prompt choice.** The primary endpoint is pass rate on the same cases. Greater pass rate wins; equal scores yield a tie. Pairwise preferences are supplemental. For a prospective candidate the gate requires at least 65% passes and allows at most a 10-percentage-point drop from the comparison baseline. The thresholds were set before scoring. This small development set is unsuitable for narrow confidence claims.

**Calibration.** The meaning judge also receives previously human-labeled sentence pairs, with no label, model name or reference in the request. Compare only the meaning verdict to PAWS equivalence labels; that dataset provides no ground truth for the clarity rule used here. The sample has ten pairs per class. Pilot IDs are the first ten in each class; the final validation uses the next ten in each class after sorting by SHA-256 of `eval-2026:<source id>` in the pinned validation split. The equal class mix changes the expected agreement relative to a natural traffic sample. All original sentences in the main suite are separate from the PAWS calibration set.
