# Data provenance

The 32 golden cases and reference rewrites were authored for this project. They are evaluation fixtures, not records of real operations.

For independent human judgments, the calibration manifest identifies 20 records from the labeled-final validation split of PAWS-Wiki. Each row preserves the upstream record ID, binary human judgment and SHA-256 of the two source sentences separated by one newline. The preparation script verifies both the label and the fingerprint. It writes the source sentences to the ignored `runs/` folder. Candidate outputs played no role in sampling.

Yuan Zhang, Jason Baldridge, and Luheng He (2019), *PAWS: Paraphrase Adversaries from Word Scrambling*. [Dataset and annotation description](https://github.com/google-research-datasets/paws) · [Paper](https://aclanthology.org/N19-1131/) · [Pinned source split](https://huggingface.co/datasets/google-research-datasets/paws/tree/161ece9501cf0a11f3e48bd356eaa82de46d6a09/labeled_final).
