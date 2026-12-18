"""Optional, single-device integration test with an already calibrated bank."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest


@unittest.skipUnless(os.getenv("JORA_TEST_VLLM") == "1", "enable with JORA_TEST_VLLM=1")
class ModelTest(unittest.TestCase):
    def test_eager(self):
        from jora.__main__ import build_engine, rpc, verify_status
        from vllm import SamplingParams
        args = SimpleNamespace(model=os.environ["JORA_MODEL"], bank=Path(os.environ["JORA_BANK"]),
                               mode="generate", batch=2, seed=17, memory=.88)
        llm = build_engine(args)
        params = SamplingParams(temperature=0, min_tokens=4, max_tokens=4, ignore_eos=True)
        inputs = [dict(prompt_token_ids=llm.get_tokenizer().encode(text))
                  for text in ("What is one plus two?", "What is the capital of France?")]
        total = sum(len(x["prompt_token_ids"]) for x in inputs)
        baseline = None
        for method, prefill, pool in (("native", 8, 128), ("jora", 8, 128), ("jora", 4, 128),
                                      ("jora", 8, 32), ("jora", 4, 64), ("exfold", 4, 32),
                                      ("drop", 4, 32)):
            with self.subTest(method=method, prefill=prefill, pool=pool):
                rpc(llm, "configure", method, prefill, pool)
                replies = llm.generate(inputs, params, use_tqdm=False)
                ids = [list(r.outputs[0].token_ids) for r in replies]
                self.assertEqual(list(map(len, ids)), [4, 4])
                if method == "native":
                    baseline = ids
                elif prefill == 8 and pool == 128:
                    self.assertEqual(ids, baseline)
                st = verify_status(llm, total, 6)
                for i, expected in enumerate((total if prefill == 4 else 0, 6 if pool < 128 else 0)):
                    counts = st["counters"][i]
                    self.assertEqual(counts["tokens"], 0 if method == "drop" else expected*48)
                    self.assertEqual(counts["invalid_route"] + counts["invalid_selector"], 0)
                    self.assertEqual(counts["fallback"], 0)
