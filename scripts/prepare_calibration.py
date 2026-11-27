"""Materialize the pinned PAWS-Wiki human-labeled pairs referenced in the manifest."""

import hashlib
import json
import tempfile
import urllib.request
from pathlib import Path

import polars as pl
from pipeline.common import jsonl

URL = (
    "https://huggingface.co/datasets/google-research-datasets/paws/resolve/"
    "161ece9501cf0a11f3e48bd356eaa82de46d6a09/labeled_final/validation-00000-of-00001.parquet"
)


def prepare(source):
    records = {row["id"]: row for row in pl.read_parquet(source).iter_rows(named=True)}
    result = []
    for item in jsonl("data/calibration-manifest.jsonl"):
        row = records[item["source_id"]]
        fingerprint = hashlib.sha256(
            (row["sentence1"] + "\n" + row["sentence2"]).encode()
        ).hexdigest()
        if fingerprint != item["pair_hash"] or row["label"] != item["human"]:
            raise ValueError("Calibration source changed")
        result.append(
            dict(
                id=item["id"],
                input=row["sentence1"],
                candidate=row["sentence2"],
                human=row["label"],
            )
        )
    target = Path("runs/calibration.jsonl")
    target.parent.mkdir(exist_ok=True)
    target.write_text("".join(json.dumps(r) + "\n" for r in result), encoding="utf-8")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "validation.parquet"
        urllib.request.urlretrieve(URL, source)
        prepare(source)
