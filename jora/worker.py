"""vLLM 0.28.0 V1 adapter. Installed after engine warmup, eager TP=1 only."""
import re

import torch
from vllm.v1.worker.gpu_worker import Worker
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

from . import COUNTERS
from .calibration import Statistics, load_bank, validate_layers
from .policy import select
from .schedule import layout, sample_indices, combine


def expert_units(rr, x, ids):
    k = ids.shape[1]
    inputs = x.repeat_interleave(k, 0)
    outputs = []
    for offset, ii in enumerate(ids.reshape(-1, 1).int().contiguous().split(512)):
        part = inputs[offset*512:offset*512 + len(ii)]
        outputs.append(fused_experts(part, rr.w13_weight, rr.w2_weight,
                                     torch.ones_like(ii, dtype=torch.float32),
                                     ii, activation=rr.activation))
    return torch.cat(outputs).reshape(len(x), k, -1)


class JoraWorker(Worker):
    @torch.inference_mode()
    def jora_setup(self, calibration=False, bank=None):
        pc = self.parallel_config
        if (hasattr(self, "_jora_modules") or self.use_v2_model_runner or
                not self.model_config.enforce_eager or self.model_config.quantization or
                pc.tensor_parallel_size != 1 or pc.pipeline_parallel_size != 1 or
                pc.data_parallel_size != 1 or pc.enable_expert_parallel or pc.enable_dbo or
                pc.enable_eplb or pc.use_sequence_parallel_moe or
                self.model_config.hf_config.model_type != "qwen3_moe"):
            raise RuntimeError("requires a fresh, eager, unquantized Qwen3 MoE V1 worker (TP1)")
        self.calibrating = calibration
        self._jora_modules = {}
        runner = self.model_runner
        for name, m in runner.get_model().named_modules():
            if not isinstance(m, MoERunner):
                continue
            i = int(re.search(r"layers\.(\d+)", name).group(1))
            rr = m.routed_experts
            if (i in self._jora_modules or m.router.top_k != 8 or m._shared_experts is not None
                    or rr.routed_scaling_factor != 1 or rr.apply_router_weight_on_input
                    or rr.quant_method.is_monolithic or rr.w13_weight.shape[0] != 128
                    or rr.w13_weight.dtype != torch.bfloat16 or rr.w2_weight.dtype != torch.bfloat16
                    or m.routed_input_transform is not None or m.routed_output_transform is not None):
                raise RuntimeError("unsupported MoE layout at layer %d" % i)
            self._jora_modules[i] = (m, m._apply_quant_method)
        if set(self._jora_modules) != set(range(48)):
            raise RuntimeError("expected 48 Qwen3 MoE layers")
        if calibration:
            self.stats = [Statistics(self.device) for _ in range(48)]
        elif bank:
            self.tables = [{key: t[key].to(self.device).contiguous()
                            for key in ("gram", "h", "loss", "coefficient")}
                           for _, t in sorted(load_bank(bank)["layers"].items())]
        self.expert_map = torch.arange(129, device=self.device, dtype=torch.int32)
        self.expert_map[128] = -1
        self.active_step = False
        self.plan = None
        self.jora_configure("native", 8, 128)
        prepare, forward = runner._prepare_inputs, runner._model_forward

        def prep(scheduler_output, num_scheduled_tokens):
            if scheduler_output.scheduled_spec_decode_tokens or self.plan is not None:
                raise RuntimeError("speculative or overlapping schedule")
            batch = runner.input_batch
            n = batch.num_reqs
            starts = batch.num_computed_tokens_cpu[:n]
            ends = batch.num_prompt_tokens[:n]
            self.plan = layout(num_scheduled_tokens, starts, ends, self.device)
            if sum(map(len, self.plan.values())) != scheduler_output.total_num_scheduled_tokens:
                raise RuntimeError("scheduler count mismatch")
            if calibration:
                if n != 1:
                    raise RuntimeError("calibrate one document at a time")
                self.sample = sample_indices(int(starts[0]), int(num_scheduled_tokens[0]),
                                             int(ends[0]), self.device)
            return prepare(scheduler_output, num_scheduled_tokens)

        def step(*args, **kwargs):
            if self.plan is None or self.active_step:
                raise RuntimeError("missing or overlapping schedule")
            self.active_step = True
            try:
                result = forward(*args, **kwargs)
                self.steps += 1
                for p in self.tokens:
                    self.tokens[p] += len(self.plan[p])
                return result
            finally:
                self.active_step, self.plan = False, None

        runner._prepare_inputs, runner._model_forward = prep, step
        for i, (module, _) in self._jora_modules.items():
            def hook(hidden_states, router_logits, shared_experts_input, input_ids=None, layer=i):
                return self._route_layer(layer, hidden_states, router_logits,
                                         shared_experts_input, input_ids)
            module._apply_quant_method = hook
        return len(self._jora_modules)

    @torch.inference_mode()
    def jora_configure(self, method, prefill, pool, row4=False):
        if self.plan is not None or self.active_step:
            raise RuntimeError("configure only between drained batches")
        if method != "native" and not hasattr(self, "tables"):
            raise ValueError("missing layer tables")
        self.policy = method, prefill, pool, row4
        self.steps = 0
        self.calls = [0] * 48
        self.tokens = {"P": 0, "D": 0}
        self.counters = torch.zeros(2, len(COUNTERS), device=self.device, dtype=torch.int64)
        return self.policy

    def _route_layer(self, i, x, logits, shared, input_ids):
        m, native = self._jora_modules[i]
        if not self.active_step:
            return native(x, logits, shared, input_ids)
        self.calls[i] += 1
        method, prefill, pool, row4 = self.policy
        if not self.calibrating and (method == "native" or
                ((prefill == 8 or not len(self.plan["P"])) and
                 (pool == 128 or not len(self.plan["D"])))):
            return native(x, logits, shared, input_ids)
        w, ids = m.router.select_experts(hidden_states=x, router_logits=logits,
                                        topk_indices_dtype=torch.int32, input_ids=input_ids)
        rr = m.routed_experts
        if self.calibrating:
            if len(self.sample):
                states = x.index_select(0, self.sample)
                a = ids.index_select(0, self.sample)
                all_ids = torch.arange(128, device=x.device).expand(len(states), -1)
                self.stats[i].update(expert_units(rr, states, all_ids), a,
                                     expert_units(rr, states, a))
            return native(x, logits, shared, input_ids)

        def dispatch(phase, weights, indices):
            a, r, counts = select(method, phase, weights, indices, self.tables[i],
                                  prefill, pool, row4)
            if counts is not None:
                self.counters.add_(counts)
            return a, r

        a, r = combine(w, ids, self.plan, dispatch)
        y = fused_experts(x, rr.w13_weight, rr.w2_weight, a, r, activation=rr.activation,
                          global_num_experts=129, expert_map=self.expert_map)
        return None, y

    def jora_status(self):
        if not self.steps or self.calls != [self.steps] * 48:
            raise RuntimeError("model forwards did not visit every route hook exactly once")
        return dict(steps=self.steps, tokens=self.tokens,
                    counters=[dict(zip(COUNTERS, row)) for row in self.counters.tolist()])

    def jora_save(self, path, metadata):
        self.jora_status()
        if not self.calibrating or any(s.n != 2048 for s in self.stats):
            raise RuntimeError("expected 2048 sampled states at each layer")
        layers = {i: stats.finish() for i, stats in enumerate(self.stats)}
        validate_layers(layers)
        with open(path, "xb") as f:
            torch.save(dict(schema="jora-public-v1", rho=1e-5, layers=layers,
                            metadata=metadata), f)
        return len(layers)
