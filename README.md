# JORA: Joint Expert-Output Reweighting for Training-Free MoE Acceleration

JORA keeps a smaller set of MoE experts and jointly adjusts their weights to
approximate the original mixture, without retraining the model. An offline
Gram table makes the online solve independent of the hidden dimension.

**[Reproduction guide](REPRODUCE.md)** · [Calibration](jora/calibration.py) ·
[Selection and mapping](jora/policy.py) · [CUDA solver](jora/csrc/fastdiv.cu) ·
[vLLM adapter](jora/worker.py) · [Evaluation](jora/evaluate.py) ·
[Timing](jora/bench.py)

The CUDA fastdiv source is the optimized experimental implementation.
The surrounding Python code is a portable reconstruction for Qwen3-30B-A3B,
not a snapshot of the original cluster environment. The model adapter targets
vLLM 0.28.0, eager BF16, one GPU. It does not implement the original CUDA Graph
or expert-parallel benchmark stack. No weights, gold labels or benchmark
results are bundled. Check the optional GPU tests before using this adapter
for measurements.

## What is optimized?

For one token let `A` be its eight native experts, `w` the corresponding
weights, `R` the ordered, unique retained IDs, and `T = A \\ R` the omitted
experts. Each retained expert starts with its native weight (zero if absent
from A). Using the layer's precomputed expert-output Gram matrix G, JORA
solves for a joint correction:

```text
(G[R,R] + rho I) delta = G[R,T] w[T]
c = w_native_on_R + delta                 rho = 1e-5
```

The regularizer acts on the **correction**, not the final coefficients.
Do not clip signed coefficients or renormalize them. The kernel does not
evaluate omitted expert FFNs. Use the same Gram normalization at calibration
and inference: rescaling G without changing rho changes the solution.

- **Default — fastdiv** (`w1_fixed_final`): the optimized source used in the
  multi-workload study. Only decode with 32 active rows and pool cap 32 takes
  the fast-accept path. It uses register-level operations and FP32 fast
  division, with a residual check and full-refinement fallback. This is not
  a general bitwise-equivalence guarantee.
- **Experimental — row4** (`w1_fixed_exact_row4`): specializes the full
  refinement path for four unique retained experts. It preserves the default
  fast path. Kernel-level measurements are not end-to-end speedups.
  Select with `experimental_row4=True`.

## Build and test

Use a Linux environment with Python, NumPy, CUDA-enabled PyTorch and a
compatible NVCC/host compiler. The default build targets SM90 (Hopper).
From the repository root:

```sh
make
make test                    # includes PyTorch CPU tests
JORA_TEST_CUDA=1 make test
```

`make test` runs the CPU reference tests by default. The opt-in CUDA test
compares both dispatchers to FP64 on synthetic inputs, including repeated
destinations, partial batches, and both pool caps. To select a host compiler,
use `make HOST_FLAGS="-ccbin /path/to/g++"`. Do not turn on global fast math
or remove `--fmad=false`. Rebuild with `make -B` when changing flags.

## Example

```python
import torch
from jora import route

# Synthetic examples only. In a model, use real router outputs and layer G.
device = "cuda"
features = torch.randn(128, 64, device=device)
gram = (features @ features.T / 64).contiguous()
values, indices = torch.randn(32, 128, device=device).topk(8)
ids = indices.int().contiguous()
weights = values.softmax(-1).contiguous()

prefill = route(weights, ids, gram)  # native top-8 -> four experts
# Toy external selector: map each row to four destinations in a 32-expert pool.
mapped = (torch.arange(8, device=device, dtype=torch.int32) % 4).repeat(32, 1)
decode = route(weights, ids, gram, mapped=mapped, folded=weights, pool=32)
for result in (prefill, decode):
    assert (result.flags == 0).all().item()
    length = result.sizes[0].item()
    print(result.ids[0, :length], result.weights[0, :length])
```

## Integration contract

- Pass a homogeneous phase per call. Inputs are contiguous inference tensors
  on one GPU. `weights` is FP32 [N,8], nonnegative with positive row sums.
  `ids` is int32 [N,8], unique per row, in 0..127. `gram` is a finite
  symmetric positive semidefinite FP32 [128,128] matrix for this layer.
- **Prefill:** ties are resolved by smaller ID. The top four are emitted in
  ascending ID order. For native eight-expert prefill bypass the solver.
- **Decode:** provide both `mapped` (int32 destinations) and `folded`
  (FP32 per-slot fallback weights), each [N,8]. Construct the pool and
  mapping with [the selector](jora/policy.py). The caller of the low-level
  API must enforce the declared pool cap (32 or 64);
  the cap alone does not build a pool. Repeated destinations collapse in
  first-occurrence order. The solve uses the original weights, not the
  folded weights.
- Use only the first `sizes[t]` slots for each row. Padding has ID **128**,
  not an expert index. Mask it before gathering, or use an expert map with a
  non-executable sentinel. A flag of 0 means success including no-op; 2 or 3
  indicates fallback, 1 or 4 invalid input/selector. Reject invalid rows.
  Check flags before consuming outputs. `counts` is indexed by phase
  (prefill=0, decode=1) and `jora.COUNTERS`.
- The Python binding dispatches asynchronously on the current stream and
  allocates fresh output buffers. The C ABI also allows callers to reuse
  buffers. Only the two entry points above are supported here. In particular,
  decode requires width 8, not 4.

The default CUDA source is preserved byte-for-byte
(SHA-256 `439b07de6daded42fbfb4df28f48cf870c871d3fb7bb75c6eeca5ecec3c0b587`).
The experimental file uses a relative include. The standalone Python API is
new. The public eager benchmark is a separate caller of this API.
