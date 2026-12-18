"""Closed batches, fixed token counts, and streamed engine timestamps."""
import statistics
import time


def cohort(engine, rows, params, tag, length):
    if engine.has_unfinished_requests():
        raise RuntimeError("previous batch has not drained")
    events = {}
    for i, (key, tokens) in enumerate(rows):
        rid = f"{tag}-{i}"
        events[rid] = dict(id=key, input=len(tokens), output=0, first=None,
                           finish=None, submit=time.perf_counter())
        engine.add_request(rid, {"prompt_token_ids": tokens}, params)
    while engine.has_unfinished_requests():
        for response in engine.step():
            now = time.perf_counter()
            item = events[response.request_id]
            if item["finish"] is not None or len(response.outputs) != 1:
                raise RuntimeError("unexpected response")
            delta = response.outputs[0].token_ids
            if delta:
                item["output"] += len(delta)
                if item["first"] is None:
                    item["first"] = now
                item["last"] = now
            if response.finished:
                item["finish"] = now
    if not all(e["finish"] and e["output"] == length for e in events.values()):
        raise RuntimeError("incomplete fixed-output batch")
    return list(events.values())


def trace(engine, batches, params, tag, length):
    rows = []
    elapsed = 0.
    for i, batch in enumerate(batches):
        group = cohort(engine, batch, params, f"{tag}-{i}", length)
        elapsed += max(r["finish"] for r in group) - group[0]["submit"]
        rows.extend(group)
    return dict(seconds=elapsed, tokens_per_second=len(rows)*length/elapsed,
                mean_ttft_ms=1000*statistics.mean(r["first"]-r["submit"] for r in rows),
                mean_tpot_ms=1000*statistics.mean((r["last"]-r["first"])/(length-1)
                                                  for r in rows), requests=rows)
