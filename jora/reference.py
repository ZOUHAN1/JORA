"""NumPy oracle for a successful solve, not a model or a routing policy."""
import numpy as np


def solve(weights, ids, gram, mapped=None):
    """Compute one token's unique retained IDs and signed FP64 coefficients."""
    w = np.asarray(weights, dtype=np.float64)
    ids = np.asarray(ids)
    g = np.asarray(gram, dtype=np.float64)
    if (w.shape != (8,) or ids.shape != (8,) or g.shape != (128, 128) or
            not np.issubdtype(ids.dtype, np.integer) or len(set(ids)) != 8 or
            np.any((ids < 0) | (ids >= 128)) or not np.isfinite(w).all() or
            np.any(w < 0) or w.sum() <= 0):
        raise ValueError("expected a valid top-8 route and a 128x128 Gram matrix")
    if mapped is None:
        keep = np.sort(ids[np.lexsort((ids, -w))[:4]])
    else:
        m = np.asarray(mapped)
        if (m.shape != (8,) or not np.issubdtype(m.dtype, np.integer) or
                np.any((m < 0) | (m >= 128))):
            raise ValueError("invalid mapping")
        keep = np.array(list(dict.fromkeys(m)))
    anchor = np.array([w[ids == k].sum() for k in keep])
    removed = ~np.isin(ids, keep)
    if not removed.any():
        return keep, anchor
    h = g[np.ix_(keep, keep)] + 1e-5 * np.eye(len(keep))
    q = g[np.ix_(keep, ids[removed])] @ w[removed]
    return keep, anchor + np.linalg.solve(h, q)
