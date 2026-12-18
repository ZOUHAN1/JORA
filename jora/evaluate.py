"""One greedy prediction per ID. Never execute generated code here."""
import argparse
import copy
import hashlib
import inspect
import json
import random
import re
import statistics
from decimal import Decimal
from pathlib import Path

from .data import read_rows, digest

COUNTS = dict(mmlu_pro=12032, gpqa=198, commonsense_qa=1221, openbookqa=500,
              social_i_qa=1954, gsm8k=1319, math500=500, ifeval=541,
              humaneval_plus=164, mbpp_plus=378)
OC = ("mmlu_pro", "gpqa", "math500", "ifeval")
CODE = ("humaneval_plus", "mbpp_plus")


def numeric(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    number = r"([-+]?[$]?\d[\d,]*(?:\.\d+)?)"
    for prefix in (r"####\s*", r"(?:final answer|answer is|answer:)\s*[$]?\s*", ""):
        found = re.findall(prefix + number, text, re.I)
        if found:
            return Decimal(found[-1].replace(",", "").replace("$", ""))
    return None


def simple(task, gold, text):
    expected = gold["references"][0]
    if task == "gsm8k":
        answer = numeric(str(expected))
        if answer is None:
            raise ValueError("missing numeric reference")
        return numeric(text) == answer
    letters = gold["metadata"]["option_letters"]
    if expected not in letters or not re.fullmatch("[A-Z]+", letters):
        raise ValueError("invalid choice set")
    m = re.match(r"^\s*[\(\[]?([" + letters + r"])(?:[\.\)\]\s]|$)", text)
    return bool(m and m[1] == expected)


def opencompass(task, config):
    """Explicitly supplied trusted local OpenCompass configs only."""
    from mmengine.config import Config
    from opencompass.registry import TEXT_POSTPROCESSORS
    from opencompass.utils.text_postprocessors import extract_non_reasoning_content
    file, key = config.rsplit(":", 1)
    groups = Config.fromfile(file)[key]
    if not isinstance(groups, (tuple, list)):
        groups = [groups]

    def score(row, text):
        meta = row["metadata"]
        cfg = groups[meta["source_group"]]["eval_cfg"]
        if task == "ifeval":
            from langdetect import DetectorFactory
            DetectorFactory.seed = 17
            random.seed(int(digest([17, row["id"]])[:8], 16))
        pred = extract_non_reasoning_content(text)
        opts = copy.deepcopy(cfg.get("pred_postprocessor"))
        if opts:
            fn = opts.pop("type")
            if isinstance(fn, str):
                fn = TEXT_POSTPROCESSORS.get(fn)
            pred = fn(pred, **opts)
        options = copy.deepcopy(cfg["evaluator"])
        evaluator = options.pop("type")(**options)
        params = inspect.signature(evaluator.score).parameters
        kwargs = dict(predictions=[pred], references=copy.deepcopy(row["references"]),
                      test_set=None, origin_prompt=[meta["messages"]])
        result = evaluator.score(**{k: v for k, v in kwargs.items() if k in params})
        metric = "Prompt-level-strict-accuracy" if task == "ifeval" else "accuracy"
        return float(result[metric])/100
    return score


def align(gold, predictions):
    by_id = {r["id"]: r for r in predictions}
    if len(gold) != len(predictions) or set(by_id) != {r["id"] for r in gold}:
        raise ValueError("gold and prediction IDs differ")
    for row in gold:
        p = by_id[row["id"]]
        if row.get("prompt_sha256", p["prompt_sha256"]) != p["prompt_sha256"]:
            raise ValueError("prompt mismatch")
        yield row, p["text"]


def solution(row, text):
    code = re.search(r"\x60{3}(?:python|py)?[ \t]*\n(.*?)\x60{3}", text, re.S | re.I)
    return dict(task_id=row["task_id"], solution=code[1] if code else text)


def plus(results, rows):
    if set(results) != {r["task_id"] for r in rows} or len(results) != len(rows):
        raise ValueError("incomplete EvalPlus suite")
    for row in rows:
        entry, = results[row["task_id"]]
        if entry["base_status"] not in ("pass", "fail", "timeout") or entry["plus_status"] not in (
                "pass", "fail", "timeout", None):
            raise ValueError("unexpected EvalPlus result")
        if entry["base_status"] == "pass" and entry["plus_status"] is None:
            raise ValueError("base-only evaluation not supported")
        yield entry["base_status"] == entry["plus_status"] == "pass"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=COUNTS, required=True)
    p.add_argument("--gold", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--oc-config", help="trusted local OpenCompass Python config:variable")
    p.add_argument("--evalplus-results", type=Path, help="isolated evaluator's results JSON")
    p.add_argument("--full", action="store_true", help="require the full task denominator")
    args = p.parse_args()
    meta = json.loads(Path(str(args.predictions) + ".meta.json").read_text())
    if hashlib.sha256(args.predictions.read_bytes()).hexdigest() != meta["predictions_sha256"]:
        raise ValueError("predictions changed or incomplete")
    rows = read_rows(args.gold)
    if args.full and len(rows) != COUNTS[args.task]:
        raise ValueError("incomplete task")
    if any(r.get("metadata", {}).get("dataset", args.task) != args.task for r in rows):
        raise ValueError("mixed gold tasks")
    pairs = list(align(rows, read_rows(args.predictions)))
    if args.task in CODE:
        sols = [solution(row, text) for row, text in pairs]
        if not args.evalplus_results:
            with args.out.open("x") as f:
                for s in sols:
                    print(json.dumps(s), file=f)
            print("Export only. Run base+plus separately in an isolated sandbox.")
            return
        results = json.loads(args.evalplus_results.read_text())["eval"]
        for s in sols:
            if results[s["task_id"]][0]["solution"].strip() != s["solution"].strip():
                raise ValueError("EvalPlus result is for a different solution")
        values = list(plus(results, rows))
    elif args.task in OC:
        if not args.oc_config:
            p.error("this task requires --oc-config")
        scorer = opencompass(args.task, args.oc_config)
        values = [scorer(r, text) for r, text in pairs]
    else:
        values = [simple(args.task, r, text) for r, text in pairs]
    if not all(0 <= v <= 1 for v in values):
        raise ValueError("score outside [0,1]")
    result = dict(task=args.task, n=len(rows), accuracy=statistics.mean(values),
                  generation=meta, gold_sha256=hashlib.sha256(args.gold.read_bytes()).hexdigest())
    print(json.dumps(result, indent=2))
    result["scores"] = {r["id"]: float(v) for r, v in zip(rows, values)}
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
