"""Matched JORA, ExFold-style scalar transfer and uncompensated Drop."""
import torch
from . import _dispatch


def decode_pool(weights, ids, h, cap):
    if cap not in (32, 64):
        raise ValueError("expected Pool32 or Pool64")
    # Caller passes just the decode rows of this scheduler step.
    index = ids.flatten().long()
    score = torch.zeros_like(h)
    score.index_add_(0, index, weights.flatten() * h[index])
    return torch.argsort(score, descending=True, stable=True)[:cap]


def transfer(weights, ids, table, pool=None):
    """Return folded weights and destinations. Rows of loss index the source."""
    a = ids.long()
    prefill = pool is None
    candidates = a[:, :4] if prefill else pool.expand(len(a), -1)
    losses = table["loss"][a[:, :, None], candidates[:, None, :]]
    matches = a[:, :, None] == candidates[:, None, :]
    slots = torch.where(matches, -1., losses).argmin(-1)
    dest = candidates.gather(1, slots)
    valid = table["loss"][a, dest] < 1e30
    scale = torch.where(valid, table["coefficient"][a, dest], 0.)
    folded = weights * torch.where(dest == a, 1., scale)
    if prefill:
        # Keep the native router's first four slots for scalar folding.
        merged = weights[:, :4].clone()
        for j in range(4, 8):
            merged.scatter_add_(1, slots[:, j:j+1], folded[:, j:j+1])
        return merged.contiguous(), None
    return folded.contiguous(), dest.int().contiguous()


def select(method, phase, weights, ids, table, prefill=4, pool=32, row4=False):
    """One unpadded, homogeneous phase. Return weights, IDs, optional counters."""
    if (phase not in ("P", "D") or prefill not in (4, 8) or pool not in (32, 64, 128)
            or method not in ("native", "drop", "exfold", "jora")):
        raise ValueError("unsupported routing configuration")
    if method == "native" or (phase == "P" and prefill == 8) or (phase == "D" and pool == 128):
        return weights, ids, None
    w, a = weights.contiguous(), ids.contiguous()
    subset = decode_pool(w, a, table["h"], pool) if phase == "D" else None
    if method == "drop":
        if phase == "P":
            order = w.argsort(dim=-1, descending=True, stable=True)[:, :4]
            return w.gather(1, order), a.gather(1, order), None
        keep = (a[..., None] == subset).any(-1)
        order = (~keep).int().argsort(dim=-1, stable=True)
        return (w.masked_fill(~keep, 0).gather(1, order),
                a.masked_fill(~keep, 128).gather(1, order), None)
    folded = mapped = None
    if method == "exfold" or phase == "D":
        folded, mapped = transfer(w, a, table, subset)
    result = _dispatch(w, a, table["gram"], mapped, folded, min(pool, 64),
                       row4, method == "jora")
    # Fail closed on malformed rows without a CPU sync on each MoE invocation.
    torch._assert_async(((result.flags != 1) & (result.flags != 4)).all(),
                        "invalid native route or selector")
    return result.weights, result.ids, result.counts
