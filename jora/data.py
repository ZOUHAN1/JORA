"""Public input formats and the WikiText-2 article calibration split."""
import hashlib
import json
import random
import re
from pathlib import Path


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def read_rows(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows or any(not isinstance(r.get("id"), str) or not r["id"] for r in rows):
        raise ValueError("expected nonempty JSONL with string ids")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate id")
    return rows


def encode(row, tokenizer):
    if sum(k in row for k in ("messages", "text", "prompt_token_ids")) != 1:
        raise ValueError("provide exactly one prompt representation")
    if "prompt_token_ids" in row:
        ids = row["prompt_token_ids"]
    elif "messages" in row:
        ids = tokenizer.apply_chat_template(row["messages"], tokenize=True, return_dict=False,
                                            add_generation_prompt=True, enable_thinking=False)
    else:
        ids = tokenizer.encode(row["text"], add_special_tokens=True)
    if not isinstance(ids, list) or not ids or any(type(i) != int or not 0 <= i < len(tokenizer) for i in ids):
        raise ValueError("invalid prompt tokens")
    return ids


def articles(lines):
    starts = [i for i, text in enumerate(lines)
              if re.fullmatch(r"\s*= [^=\n]+ =\s*", text)
              and (not i or not lines[i-1].strip())
              and (i+1 == len(lines) or not lines[i+1].strip())]
    for i, j in zip(starts, starts[1:] + [len(lines)]):
        text = "".join(lines[i:j])
        key = hashlib.sha256(text.encode()).hexdigest()
        yield key, lines[i].strip().strip("=").strip().casefold(), text


def wikitext(path, repeat=1):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1",
                      revision="b08601e04326c79dfdd32d625aee71d232d685c3")
    held = [(k, t) for split in ("validation", "test") for k, t, _ in articles(ds[split]["text"])]
    keys, titles = map(set, zip(*held))
    remaining = sorted((k, t, x) for k, t, x in articles(ds["train"]["text"])
                       if k not in keys and t not in titles and len(x) >= 2048)
    if len(remaining) < 320 or len(set(t for _, t, _ in remaining)) != len(remaining):
        raise ValueError("unexpected WikiText source")
    for seed in (17, 43)[:repeat]:
        random.Random(seed).shuffle(remaining)
        selected, remaining = remaining[:128], remaining[160:]
    with Path(path).open("x", encoding="utf-8") as out:
        for k, _, x in selected:
            print(json.dumps(dict(id="wikitext2_article_" + k, text=x)), file=out)
