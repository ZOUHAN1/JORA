"""Scheduler positions, not batch sizes, distinguish P from D."""
import numpy as np
import torch


def layout(counts, computed, prompts, device):
    n, start, end = (np.asarray(x, dtype=np.int64) for x in (counts, computed, prompts))
    if (n.ndim != 1 or not (n.shape == start.shape == end.shape) or n.sum() <= 0
            or min(n.min(), start.min(), end.min()) < 0):
        raise ValueError("invalid scheduler metadata")
    offset = np.arange(n.sum()) - np.repeat(n.cumsum() - n, n)
    p = offset < np.repeat(end - start, n)
    return {phase: torch.as_tensor(np.flatnonzero(mask), device=device)
            for phase, mask in (("P", p), ("D", ~p))}


def sample_indices(start, count, length, device):
    if length < 16:
        raise ValueError("calibration needs at least 16 real prompt tokens")
    pos = np.linspace(0, length-1, 16, dtype=np.int64)
    return torch.as_tensor(pos[(pos >= start) & (pos < start+count)] - start, device=device)


def combine(w, ids, indices, dispatch):
    """Preserve non-scheduled rows. Homogeneous calls keep the reduced width."""
    n = len(w)
    if sum(map(len, indices.values())) > n:
        raise RuntimeError("scheduled rows exceed available states")
    out, dest = None, None
    for phase, ix in indices.items():
        if len(ix) == n:
            return dispatch(phase, w, ids)
        if len(ix):
            if out is None:
                out, dest = w.clone(), ids.clone()
            a, r = dispatch(phase, w.index_select(0, ix), ids.index_select(0, ix))
            out[ix], dest[ix] = 0, 128
            out[ix, :a.shape[1]], dest[ix, :r.shape[1]] = a, r
    if out is None:
        raise RuntimeError("empty scheduled forward")
    return out, dest
