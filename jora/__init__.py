"""JORA router-coefficient kernels. No CUDA initialization at import time."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

COUNTERS = ("tokens", "assignments", "attempts", "fallback", "noop", "zero_route",
            "negative", "invalid_route", "invalid_selector", "solve_bad", "coeff_bad")


class Routes(NamedTuple):
    weights: object
    ids: object
    sizes: object
    flags: object
    residual: object
    counts: object


@lru_cache(maxsize=1)
def _library():
    lib = ct.CDLL(str(Path(__file__).resolve().with_name("libjora.so")))
    for func in (lib.w1_fixed_final, lib.w1_fixed_exact_row4):
        func.argtypes = ([ct.c_void_p] * 11 + [ct.c_int] * 4 +
                         [ct.c_double, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p])
        func.restype = ct.c_int
    return lib


def route(weights, ids, gram, *, mapped=None, folded=None, pool=32,
          experimental_row4=False):
    """Run one homogeneous phase. Both mapped and folded select decode mode.

    Inputs must be contiguous CUDA tensors. This wrapper is inference-only.
    Use only the first sizes[t] entries of each result row. See README for flags.
    """
    if (mapped is None) != (folded is None):
        raise ValueError("decode requires both mapped and folded")
    return _dispatch(weights, ids, gram, mapped, folded, pool, experimental_row4, True)


def _dispatch(weights, ids, gram, mapped, folded, pool, experimental_row4, solve):
    import torch

    if pool not in (32, 64):
        raise ValueError("pool must be 32 or 64")
    if weights.ndim != 2 or weights.shape[1] != 8 or not 0 < len(weights) < 2**28:
        raise ValueError("weights must have shape [N,8] with 0 < N < 2**28")
    n, device = len(weights), weights.device
    decode = mapped is not None
    width = 8 if decode else 4
    if not decode:
        mapped = ids
        if solve:
            folded = weights  # unused in JORA prefill
    inputs = [(weights, torch.float32, (n, 8)), (ids, torch.int32, (n, 8)),
              (gram, torch.float32, (128, 128)), (mapped, torch.int32, (n, 8)),
              (folded, torch.float32, (n, 8 if solve else width))]
    for x, dtype, shape in inputs:
        if (not x.is_cuda or x.device != device or x.dtype != dtype or
                x.shape != shape or not x.is_contiguous() or x.requires_grad):
            raise ValueError(f"expected contiguous inference {dtype} {shape} on the same CUDA device")
    lib = _library()
    fn = lib.w1_fixed_exact_row4 if experimental_row4 else lib.w1_fixed_final
    with torch.cuda.device(device):
        out = torch.empty((n, width), device=device, dtype=torch.float32)
        retained = torch.empty_like(out, dtype=torch.int32)
        sizes = torch.empty(n, device=device, dtype=torch.int32)
        flags = torch.empty_like(sizes)
        residual = torch.zeros(n, device=device, dtype=torch.float32)
        counts = torch.zeros((2, len(COUNTERS)), device=device, dtype=torch.int64)
        stream = torch.cuda.current_stream(device)
        args = (weights, ids, gram, retained, sizes, mapped, folded, out, flags,
                residual, counts)
        for x, _, _ in inputs:
            x.record_stream(stream)
        rc = fn(*(x.data_ptr() for x in args), n, 128, 8, width, 1e-5, int(solve),
                2 if decode else 1, pool, stream.cuda_stream)
        if rc:
            raise RuntimeError(f"JORA launch failed (status {rc})")
    return Routes(out, retained, sizes, flags, residual, counts)
