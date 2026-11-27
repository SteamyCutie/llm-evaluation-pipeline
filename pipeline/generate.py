import argparse
import json
from pathlib import Path
from pipeline.common import generate, jsonl, write


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/task.json")
    p.add_argument("--prompt", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    write(
        args.output,
        generate(
            cfg,
            jsonl(cfg["dataset"]),
            Path(args.prompt).read_text(encoding="utf-8"),
            args.workers,
        ),
    )


if __name__ == "__main__":
    main()
