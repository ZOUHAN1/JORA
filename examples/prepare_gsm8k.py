"""Standalone public example; not the historical prompt archive."""
import argparse
import json
from pathlib import Path


def main():
    from datasets import load_dataset
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = load_dataset("openai/gsm8k", "main", split="test")
    if len(rows) != 1319:
        raise RuntimeError("unexpected test split")
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "questions.jsonl").open("x") as prompts, \
            (args.out / "gold.jsonl").open("x") as gold, \
            (args.out / "speed.jsonl").open("x") as speed:
        for i, example in enumerate(rows):
            key = "gsm8k-%04d" % i
            user = example["question"] + "\nSolve the problem. End with #### followed by the final number."
            prompt = json.dumps(dict(id=key, messages=[dict(role="user", content=user)]))
            print(prompt, file=prompts)
            if i < 128:
                print(prompt, file=speed)
            answer = example["answer"].split("####")[-1].strip()
            print(json.dumps(dict(id=key, references=[answer],
                                  metadata=dict(dataset="gsm8k"))), file=gold)


if __name__ == "__main__":
    main()
