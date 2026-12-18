"""Streaming, offline layer statistics. No dependency on the serving engine."""
import torch


class Statistics:
    def __init__(self, device="cpu", experts=128):
        self.n = 0
        self.e = experts
        self.gram, self.dot, self.source, self.target = torch.zeros(
            4, experts, experts, dtype=torch.float64, device=device).unbind()
        self.norm, self.count = torch.zeros(2, experts, dtype=torch.float64,
                                            device=device).unbind()

    @torch.no_grad()
    def update(self, outputs, native_ids, routed_outputs=None):
        """outputs: unweighted [tokens, all experts, hidden], ids: [tokens, k]."""
        n, e, h = outputs.shape
        if n == 0 or e != self.e or native_ids.ndim != 2 or len(native_ids) != n:
            raise ValueError("inconsistent calibration dimensions")
        ids = native_ids.long()
        # The Gram uses *all* experts on each identical input, not just co-routes.
        y = outputs.double()
        self.gram.add_(torch.bmm(y, y.transpose(1, 2)).sum(0))
        self.n += n
        # Directed scalar-transfer statistics use co-routes only. Pair fitting
        # is weighted by the source norm, not the router probability.
        if routed_outputs is None:
            routed_outputs = outputs.gather(1, ids[..., None].expand(-1, -1, h))
        if routed_outputs.shape != (*ids.shape, h):
            raise ValueError("inconsistent native expert outputs")
        z = routed_outputs.float()
        sq = z.square().sum(-1)
        norm = sq.sqrt()
        self.norm.index_add_(0, ids.flatten(), norm.double().flatten())
        self.count.index_add_(0, ids.flatten(), torch.ones_like(norm, dtype=torch.double).flatten())
        pair = (ids[:, :, None] * e + ids[:, None, :]).flatten()
        cross = (z[:, :, None, :] * z[:, None, :, :]).sum(-1)
        for buf, value in ((self.dot, cross), (self.source, sq[:, :, None].expand_as(cross)),
                           (self.target, sq[:, None, :])):
            buf.view(-1).index_add_(0, pair, (norm[:, :, None] * value).double().flatten())

    def finish(self):
        if not self.n:
            raise ValueError("no calibration states")
        raw = self.gram.cpu() / self.n
        scale = raw.diag().mean()
        if not torch.isfinite(raw).all() or not scale > 0:
            raise ValueError("invalid expert outputs")
        h = self.norm.cpu() / self.count.cpu().clamp_min(1)
        seen = self.count.cpu() > 0
        h[~seen] = h[seen].median()
        source, target, dot = (v.cpu() for v in (self.source, self.target, self.dot))
        coef = (dot / (target + .001)).clamp(-4, 4)
        coef[source <= 0] = 0
        err = (source - 2 * coef * dot + coef.square() * target).clamp_min(0)
        loss = torch.where(source > 0, err / source, 1e30).clamp_max(1e30)
        loss.fill_diagonal_(1e30)
        coef.fill_diagonal_(1)
        return dict(gram=(raw / scale).float(), scale=scale, h=h.float(),
                    count=self.count.cpu(), coefficient=coef.float(), loss=loss.float())


def validate_layers(layers, expected=48):
    if set(layers) != set(range(expected)):
        raise ValueError("incomplete calibration bank")
    for i, t in layers.items():
        for key in ("gram", "coefficient", "loss", "h"):
            x = t[key]
            shape = (128,) if key == "h" else (128, 128)
            if x.dtype != torch.float32 or x.shape != shape or not torch.isfinite(x).all():
                raise ValueError(f"invalid {key} in layer {i}")
        g = t["gram"]
        if (not torch.all(t["h"] > 0) or (t["loss"] < 0).any() or
                not torch.allclose(g, g.T, atol=1e-6) or
                abs(g.diag().mean().item() - 1) > 1e-5 or
                torch.linalg.eigvalsh(g.double()).min() < -1e-5):
            raise ValueError(f"invalid layer statistics: {i}")


def load_bank(path):
    bank = torch.load(path, map_location="cpu", weights_only=True)
    if bank.get("schema") not in ("jora-public-v1", "jora_speed_artifact_v3") or bank["rho"] != 1e-5:
        raise ValueError("unsupported table schema or ridge")
    validate_layers(bank["layers"])
    return bank
