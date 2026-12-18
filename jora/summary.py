"""Aggregate complete task files, never a pooled per-question average."""
import argparse
import json
import statistics
from pathlib import Path
from .evaluate import COUNTS


def summarize(results):
    scores = {}
    policy = None
    for result in results:
        task, gen = result["task"], result["generation"]
        config = {k: gen[k] for k in ("model", "method", "prefill", "pool", "row4",
                                      "seed", "batch", "length", "bank_sha256", "backend")}
        if policy is not None and policy != config:
            raise ValueError("mixed generation protocols")
        policy = config
        values = list(result["scores"].values())
        if (task in scores or len(values) != COUNTS[task] or result["n"] != len(values)
                or not all(0 <= v <= 1 for v in values)
                or abs(statistics.mean(values) - result["accuracy"]) > 1e-12):
            raise ValueError(f"inconsistent or duplicate task: {task}")
        scores[task] = statistics.mean(values)
    if scores.keys() != COUNTS.keys():
        raise ValueError("expected all ten tasks")
    return dict(config=policy, accuracy=scores, macro_accuracy=statistics.mean(scores.values()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path, nargs=10)
    print(json.dumps(summarize(json.loads(path.read_text()) for path in p.parse_args().scores),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
