"""python -m jora {wikitext,calibrate,generate,benchmark} --help"""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

from .data import digest, encode, read_rows, wikitext
from .bench import trace

METHODS = ("native", "drop", "exfold", "jora")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    data = modes.add_parser("wikitext")
    data.add_argument("--repeat", type=int, choices=(1, 2), default=1)
    data.add_argument("--out", type=Path, required=True)
    for mode in ("calibrate", "generate", "benchmark"):
        q = modes.add_parser(mode)
        q.add_argument("--model", required=True, help="HF model identifier or checkpoint directory")
        q.add_argument("--input", type=Path, required=True)
        q.add_argument("--out", type=Path, required=True)
        q.add_argument("--seed", type=int, default=17 if mode == "calibrate" else 20261107)
        q.add_argument("--memory", type=float, default=.88)
        if mode == "calibrate":
            continue
        q.add_argument("--bank", type=Path, required=True)
        q.add_argument("--prefill", type=int, choices=(4, 8), default=4)
        q.add_argument("--pool", type=int, choices=(32, 64, 128), default=32)
        q.add_argument("--batch", type=int, default=32)
        q.add_argument("--length", type=int, default=256 if mode == "benchmark" else 4096)
        q.add_argument("--row4", action="store_true", help="experimental JORA kernel")
        if mode == "generate":
            q.add_argument("--method", choices=METHODS, default="jora")
        else:
            q.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
            q.add_argument("--warmups", type=int, default=2)
            q.add_argument("--repeats", type=int, default=5)
    return p


def rpc(llm, name, *args):
    result, = llm.collective_rpc("jora_" + name, args=args)
    return result


def build_engine(args):
    import vllm
    if vllm.__version__ != "0.28.0":
        raise RuntimeError("private V1 hooks require vLLM 0.28.0")
    calibration = args.mode == "calibrate"
    llm = vllm.LLM(model=args.model, dtype="bfloat16", tensor_parallel_size=1,
                   max_num_seqs=1 if calibration else args.batch,
                   max_model_len=4096 if calibration else 32768,
                   max_num_batched_tokens=2048 if calibration else 32768,
                   gpu_memory_utilization=args.memory, seed=args.seed,
                   enforce_eager=True, async_scheduling=False, enable_prefix_caching=False,
                   enable_chunked_prefill=True, trust_remote_code=False, disable_log_stats=True,
                   generation_config="vllm", moe_backend="triton",
                   worker_cls="jora.worker.JoraWorker")
    if rpc(llm, "setup", calibration, None if calibration else str(args.bank.resolve())) != 48:
        raise RuntimeError("not all MoE hooks installed")
    return llm


def verify_status(llm, count_p, count_d):
    st = rpc(llm, "status")
    if st["tokens"] != {"P": count_p, "D": count_d}:
        raise RuntimeError(f"unexpected scheduler token totals (preemption?): {st}")
    return st


def calibrate(args, llm, pairs, params):
    if len(pairs) != 128 or len({tuple(ids[:2048]) for _, ids in pairs}) != 128:
        raise ValueError("need 128 unique calibration documents")
    prompts = [ids[:2048] for _, ids in pairs]
    if min(map(len, prompts)) < 16:
        raise ValueError("short calibration prompt")
    for tokens in prompts:
        llm.generate([dict(prompt_token_ids=tokens)], params, use_tqdm=False)
    verify_status(llm, sum(map(len, prompts)), 0)
    meta = dict(model=args.model, seed=args.seed, token_sha256=digest(prompts),
                states_per_layer=2048, positions=16)
    print("calibrated layers:", rpc(llm, "save", str(args.out.resolve()), meta))


def generate(args, llm, batches, params, meta):
    rpc(llm, "configure", args.method, args.prefill, args.pool, args.row4)
    p = d = 0
    with args.out.open("x", encoding="utf-8") as f:
        for batch in batches:
            replies = llm.generate([dict(prompt_token_ids=t) for _, t in batch], params,
                                   use_tqdm=False)
            if len(replies) != len(batch):
                raise RuntimeError("missing response")
            for (key, tokens), reply in zip(batch, replies):
                out, = reply.outputs
                if (not reply.finished or out.finish_reason not in ("stop", "length")
                        or list(reply.prompt_token_ids) != tokens or not len(out.token_ids)):
                    raise RuntimeError(f"invalid generation: {key}")
                p += len(tokens)
                d += len(out.token_ids)-1
                print(json.dumps(dict(id=key, prompt_sha256=digest(tokens), text=out.text,
                                      token_ids=list(out.token_ids), finish=out.finish_reason),
                                 ensure_ascii=False), file=f)
    meta["status"] = verify_status(llm, p, d)
    meta["predictions_sha256"] = hashlib.sha256(args.out.read_bytes()).hexdigest()
    with Path(str(args.out) + ".meta.json").open("x") as f:
        json.dump(meta, f, indent=2)


def benchmark(args, llm, batches, params, meta):
    methods = args.methods
    if (args.warmups < 1 or args.repeats < 1 or len(set(methods)) != len(methods)
            or len(batches[-1]) != args.batch):
        raise ValueError("need full batches, positive repeats/warmups, unique methods")
    p = sum(len(ids) for batch in batches for _, ids in batch)
    d = len(batches)*args.batch*(args.length-1)
    times = {m: [] for m in methods}
    with args.out.open("x") as f:
        print(json.dumps(dict(metadata=meta)), file=f)
        for i in range(-args.warmups, args.repeats):
            k = i % len(methods)
            for m in methods[k:] + methods[:k]:
                rpc(llm, "configure", m, args.prefill, args.pool, args.row4)
                obs = trace(llm.llm_engine, batches, params, f"{m}-{i}", args.length)
                obs.update(method=m, block=i, warmup=i < 0, status=verify_status(llm, p, d))
                print(json.dumps(obs), file=f, flush=True)
                if i >= 0:
                    times[m].append(obs["seconds"])
        means = {m: statistics.mean(v) for m, v in times.items()}
        summary = dict(seconds=times, mean_seconds=means)
        if "native" in means:
            summary["speedup_vs_native"] = {m: means["native"]/v for m, v in means.items()}
        print(json.dumps(dict(summary=summary)), file=f)
        print(json.dumps(summary, indent=2))


def main():
    args = parser().parse_args()
    if args.out.exists() or Path(str(args.out) + ".meta.json").exists():
        raise FileExistsError(args.out)
    if args.mode == "wikitext":
        return wikitext(args.out, args.repeat)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    pairs = [(r["id"], encode(r, tok)) for r in read_rows(args.input)]
    from vllm import SamplingParams
    if args.mode == "calibrate":
        return calibrate(args, build_engine(args), pairs,
                         SamplingParams(temperature=0, max_tokens=1, seed=args.seed))
    if (args.batch < 1 or args.length < 2 or
            max(len(ids) for _, ids in pairs) + args.length > 32768):
        raise ValueError("check batch size, output length and model context")
    batches = [pairs[i:i+args.batch] for i in range(0, len(pairs), args.batch)]
    from .calibration import load_bank
    bank = load_bank(args.bank)
    if bank.get("metadata", {}).get("model", args.model) != args.model:
        raise ValueError("use the same checkpoint as calibration")
    meta = {k: v for k, v in vars(args).items() if k not in ("out", "input", "bank")}
    meta.update(prompt_sha256=digest(pairs), bank_sha256=hashlib.sha256(args.bank.read_bytes()).hexdigest(),
                backend="vllm-0.28.0-eager-tp1-bf16")
    opts = dict(temperature=0, top_p=.95, max_tokens=args.length, seed=args.seed)
    if args.mode == "generate":
        return generate(args, build_engine(args), batches, SamplingParams(**opts), meta)
    from vllm.sampling_params import RequestOutputKind
    params = SamplingParams(**opts, min_tokens=args.length, ignore_eos=True,
                            output_kind=RequestOutputKind.DELTA, detokenize=True)
    benchmark(args, build_engine(args), batches, params, meta)


if __name__ == "__main__":
    main()
