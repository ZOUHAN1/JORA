# Reproducing the public Qwen3 path

This walkthrough builds a new bank and measures **your** checkpoint and
requests. It does not load a private run, simulate answers, or assert that
timings from this eager adapter reproduce a CUDA Graph/EP deployment.

## 1. Environment

Run from the repository root in an isolated Linux environment with NVCC,
a compatible CUDA PyTorch build and a GPU large enough for the BF16 model
and KV cache. The worker targets the private V1 APIs of vLLM 0.28.0
(the research environment used Python 3.10). Use the matching distribution,
not a similarly named older version. If unavailable, the solver, offline
statistics and CPU tests can still be used separately. Do not silently
substitute a different runner.

```sh
python -m pip install -r requirements-vllm.txt
make ARCH=90           # SM90; use the actual target architecture
make test
JORA_TEST_CUDA=1 make test
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_BATCH_INVARIANT=0
export MODEL=Qwen/Qwen3-30B-A3B
```

Use one visible GPU. The worker rejects unsupported layouts, including
quantization, shared experts, parallel sharding and speculative decoding.
The FP64 statistics use standard PyTorch batched matrix products; do not
install a batch-invariant override that disallows FP64. Pin a local checkpoint
snapshot for repeat experiments and use the same model path throughout.

## 2. Offline calibration

```sh
python -m jora wikitext --repeat 1 --out fit.jsonl
python -m jora calibrate --model "$MODEL" --input fit.jsonl --out bank.pt
JORA_MODEL="$MODEL" JORA_BANK=bank.pt JORA_TEST_VLLM=1 make test
```

The WikiText-2 raw split is pinned in [data.py](jora/data.py). Training
articles are separated by first-level headings. Validation/test content
hashes and titles are excluded. Shuffle the sorted training IDs with seed
17, select 128 articles, reserve 32 more outside fitting. For the alternate
split use `--repeat 2` and calibrate with `--seed 43`. Input is raw, not
a chat template. Use up to 2,048 tokens per article, no padding or repeats.
Choose 16 evenly spaced positions including the endpoints: **2,048 states
per layer**, not 2,048 articles. A replacement dataset must provide 128
distinct prompts; it produces a different bank.

At each sampled position the native model continues without modification.
Offline only, evaluate every expert separately with coefficient one. With
expert outputs as rows of F, accumulate mean(F Fᵀ) in FP64, divide by its
mean diagonal, and store the normalized Gram in FP32. Calibration is not
free; no omitted FFNs are evaluated during the online JORA solve.

The accompanying ExFold-style tables are a separate fit on the native eight:
mean output norm h per routed expert, unseen values imputed by the median
of observed experts. For each co-routed source u and destination v, accumulate
A = Σ‖u‖⟨u,v⟩, B = Σ‖u‖‖v‖², C = Σ‖u‖³. Fit s = clip(A/(B+0.001),−4,4)
and relative loss max(0,C−2sA+s²B)/C. Unseen transfers get zero weight
and sentinel loss. This scalar baseline is **not** the signed JORA solve.

A compatible existing `jora_speed_artifact_v3` can be supplied directly:
`rho=1e-5`, `layers` keyed by integers 0…47, each with `gram`, `loss`,
`coefficient` (128×128 FP32), and `h` (128 FP32). Use trusted banks from the
same checkpoint. The adapter validates tensors, not checkpoint provenance.

## 3. Methods and inputs

| Setting | Prefill | Decode |
|---|---|---|
| `--prefill 4 --pool 128` | four slots | native eight |
| `--prefill 8 --pool 32` | native eight | shared Pool32 |
| `--prefill 4 --pool 32` | four slots | shared Pool32 |
| `--pool 64` | as selected | shared Pool64 |

Native always bypasses compression. P4 JORA uses the top four by weight
(low expert ID breaks ties); scalar folding keeps the first four native
slots. Drop uses the first four in stable descending weight order. Do not
assume identical supports at ties. At decode, rank experts by summed native
weight times h over **decode rows only** (low ID breaks score ties).
Keep in-pool slots; otherwise use minimum directed loss in pool order.
Drop removes out-of-pool slots. Scalar transfer folds weights. JORA instead
solves on unique mapped IDs in first-occurrence order, with the original
zero-extended native anchor. Mixed and padded batches use scheduler offsets.
FP32 parallel accumulation can perturb near-ties. Free generation need not
maintain identical routes across methods.

Provide UTF-8 JSONL, one unique string ID and **one** input field per line:

```json
{"id":"a","messages":[{"role":"user","content":"What is 6 times 7?"}]}
{"id":"b","text":"The product of six and seven is"}
{"id":"c","prompt_token_ids":[42,73,84]}
```

Chat uses the tokenizer template with generation prompt and thinking disabled.
Raw text uses native encoding; token IDs are passed unchanged. No silent
truncation for evaluation. Preserve row order and cohort boundaries across
methods. New outputs are exclusive-create. Do not commit data or model files.

## 4. Accuracy

```sh
python examples/prepare_gsm8k.py --out data
python -m jora generate --model "$MODEL" --bank bank.pt --method jora \
  --prefill 4 --pool 32 --input data/questions.jsonl --out answers.jsonl
python -m jora.evaluate --task gsm8k --predictions answers.jsonl \
  --gold data/gold.jsonl --full --out gsm8k.score.json
```

The example uses a new public prompt, **not** the archived study prompts.
For comparisons repeat generation with `native`, `drop`, `exfold` and
`jora`, changing output filenames. Each invocation handles one task in
input order, greedy decoding, seed 20261107, initial batches of 32, no
backfill between batches, normal EOS, 4096 new tokens maximum. The final
batch may be smaller. The engine reads prompts, not answer references.
The scoring CLI requires the completed predictions and matching metadata
sidecar. It joins by ID and checks prompt hashes if provided in the gold file.

For the full protocol supply your licensed task inputs and a separate gold
JSONL using the same IDs. These adapters assume trusted, matching task
versions and prompt definitions; they do not reconstruct private manifests.

| Task | N | Gold/scorer |
|---|---:|---|
| commonsense_qa | 1221 | leading letter |
| openbookqa | 500 | leading letter |
| social_i_qa | 1954 | leading letter |
| gsm8k | 1319 | numeric answer |
| mmlu_pro | 12032 | OpenCompass |
| gpqa | 198 | OpenCompass, Diamond |
| math500 | 500 | OpenCompass |
| ifeval | 541 | OpenCompass strict, prompt-level |
| humaneval_plus | 164 | EvalPlus, base + plus |
| mbpp_plus | 378 | EvalPlus, base + plus |

Letter gold: `{"id":"a","references":["B"],"metadata":{"option_letters":"ABCDE"}}`.
GSM8K uses `references` with a numeric first answer. For OpenCompass pass
`--oc-config trusted_config.py:datasets` in the scoring environment
(study revision `4df8be67e3b3c67929f7730614c4e5444b62d6a3`). The config
must define the ordered evaluation groups with concrete evaluator classes.
Use each dataset's native `references` and `metadata` containing the original
`messages`, `dataset` name and zero-based `source_group`. Python configs
are executable: never accept them from untrusted predictions.

For code tasks use `{"id":"a","task_id":"HumanEval/0"}` with the correct
EvalPlus task ID. Use full-solution prompts. The first invocation of
`jora.evaluate` exports one solution per problem (first Python fence or
plain response), **not a score**. Run EvalPlus separately inside a disposable,
network-disabled sandbox with resource limits and no secrets or host mounts.
Use both base and plus tests, not base-only. Pass the resulting JSON back via
`--evalplus-results` with a new `--out`. Mismatched solutions are rejected.
The repository never runs model-generated code. After all ten tasks:

```sh
python -m jora.summary scores/*.score.json
```

Use a separate folder per method/configuration. The macro score is the
arithmetic mean of ten fractions, not pooled accuracy over 18,807 questions.

## 5. Fixed-output speed

```sh
python -m jora benchmark --model "$MODEL" --bank bank.pt \
  --input data/speed.jsonl --out speed.jsonl --prefill 4 --pool 32 \
  --batch 32 --length 256 --warmups 2 --repeats 5 \
  --methods native drop exfold jora
```

The example uses 128 variable-length prompts in four full B32 cohorts.
Provide your own identical-length token IDs if a fixed input length is
required. All methods use the same resident model. Each block rotates the
method order. Negative block indices are excluded warmups. Exactly 256
output tokens include the first token (255 decode steps per request);
EOS is ignored for timing only. Time starts immediately before the first
engine submission in each cohort and ends at the last client-visible
completion. Sum the four cohort spans, excluding engine load, configuration,
status RPCs and file writes. Streaming timestamps give mean TTFT and
mean per-request (last token − first token)/(output length − 1). Compare
mean elapsed times as Native/method; report every repetition. The output
includes request timings and per-phase counters. Do not treat this public
PyTorch selector, eager execution or freshly allocated buffers as equivalent
to optimized deployment latency.
