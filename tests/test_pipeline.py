import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import numpy as np

from jora.bench import trace
from jora.calibration import Statistics, validate_layers
from jora.schedule import layout, sample_indices, combine
from jora.policy import transfer, decode_pool, select
from jora.evaluate import align, plus, simple, solution, COUNTS
from jora.data import articles
from jora.summary import summarize


class StatisticsTest(unittest.TestCase):
    def test_dense_and_conditional(self):
        y = torch.zeros(2, 4, 2)
        y[0] = torch.tensor([[3., 4.], [0., 2.], [5., 0.], [6., 1.]])
        y[1] = torch.tensor([[1., 2.], [0., 8.], [3., 4.], [2., 3.]])
        a = torch.tensor([[0, 1], [1, 2]])
        s = Statistics(experts=4)
        for i in (0, 1):
            s.update(y[i:i+1], a[i:i+1])
        t = s.finish()
        g = sum(x @ x.T for x in y) / 2
        torch.testing.assert_close(t["gram"], g / g.diag().mean())
        torch.testing.assert_close(t["h"], torch.full((4,), 5.))
        self.assertEqual(t["count"].tolist(), [1, 2, 1, 0])
        self.assertAlmostEqual(float(t["coefficient"][0, 1]), 40 / 20.001, places=6)
        self.assertAlmostEqual(float(t["loss"][0, 1]), 9/25, places=6)
        self.assertEqual(float(t["coefficient"][0, 2]), 0)
        self.assertGreater(float(t["loss"][0, 2]), 1e29)
        self.assertGreater(float(t["gram"][0, 2]), 0)

    def test_bank_validation(self):
        s = Statistics()
        s.update(torch.eye(128)[None], torch.arange(8)[None])
        t = s.finish()
        validate_layers({0: t}, 1)
        t["gram"][0, 4] = 1
        with self.assertRaises(ValueError):
            validate_layers({0: t}, 1)


class SelectionTest(unittest.TestCase):
    def setUp(self):
        self.a = torch.arange(8, dtype=torch.int32)[None]
        self.w = torch.ones(1, 8)/8
        self.t = dict(loss=torch.ones(128, 128), coefficient=torch.full((128, 128), -.5))
        self.t["loss"][6, 1] = .25
        self.t["loss"][7] = 1e30

    def test_decoding(self):
        f, m = transfer(self.w, self.a, self.t, torch.tensor([0, 1, 4]))
        self.assertEqual(m.tolist(), [[0, 1, 0, 0, 4, 0, 1, 0]])
        self.assertEqual((8*f).tolist(), [[1, 1, -.5, -.5, 1, -.5, -.5, 0]])

    def test_prefill(self):
        f, m = transfer(self.w, self.a, self.t)
        self.assertIsNone(m)
        self.assertEqual((8*f).tolist(), [[0, .5, 1, 1]])

    def test_pool_drop(self):
        a = torch.arange(40, dtype=torch.int32).reshape(5, 8)
        w = self.w.expand(5, -1)
        h = torch.ones(128)
        h[39] = 2
        pool = decode_pool(w, a, h, 32)
        self.assertEqual(pool.tolist(), [39] + list(range(31)))
        co, r, _ = select("drop", "D", w, a, {"h": h})
        self.assertEqual(r[-1].tolist(), [39] + [128]*7)
        self.assertAlmostEqual(float(co[-1].sum()), .125)
        self.assertIs(select("jora", "D", w, a, {}, pool=128)[0], w)


class ScheduleTest(unittest.TestCase):
    def test_chunks(self):
        ix = [sample_indices(start, count, 55, "cpu")+start for start, count in [(0, 22), (22, 34)]]
        self.assertEqual(torch.cat(ix).tolist(), np.linspace(0, 54, 16, dtype=np.int64).tolist())
        self.assertEqual(len(sample_indices(55, 1, 55, "cpu")), 0)

    def test_mixed_padded(self):
        ix = layout([1, 3, 1], [15, 16, 17], [16, 18, 17], "cpu")
        self.assertEqual(ix["D"].tolist(), [3, 4])
        a = torch.arange(8).repeat(6, 1)
        w = torch.ones(6, 8)
        def dispatch(phase, x, y):
            return (2*x[:, :4], y[:, :4]) if phase == "P" else (-x, y)
        co, r = combine(w, a, ix, dispatch)
        self.assertEqual(r[0].tolist(), [0, 1, 2, 3] + [128]*4)
        self.assertEqual(co[:, 0].tolist(), [2, 2, 2, -1, -1, 1])
        self.assertEqual(r[-1].tolist(), list(range(8)))

    def test_documents(self):
        rows = [" = First = \n", "", "body", "", " = Second = \n", "", "tail"]
        self.assertEqual([x[1] for x in articles(rows)], ["first", "second"])


class EvaluationTest(unittest.TestCase):
    def test_macro_uses_tasks_not_questions(self):
        cfg = dict(model="toy", method="jora", prefill=4, pool=32, row4=False, seed=1,
                   batch=32, length=4096, bank_sha256="test", backend="test")
        groups = [dict(task=t, generation=cfg, n=n, accuracy=float(i == 0),
                       scores={j: float(i == 0) for j in range(n)})
                  for i, (t, n) in enumerate(COUNTS.items())]
        self.assertAlmostEqual(summarize(groups)["macro_accuracy"], .1)
        with self.assertRaises(ValueError):
            summarize(groups[:-1])
        groups[-1]["generation"] = dict(cfg, pool=64)
        with self.assertRaises(ValueError):
            summarize(groups)

    def test_scores(self):
        self.assertEqual(sum(COUNTS.values()), 18807)
        self.assertTrue(simple("gsm8k", dict(references=["1234"]), "3 then #### 1,234"))
        row = dict(references=["A"], metadata={"option_letters": "ABCDE"})
        self.assertTrue(simple("commonsense_qa", row, "(A)"))
        self.assertFalse(simple("commonsense_qa", row, "Actually B"))
        with self.assertRaises(ValueError):
            list(align([dict(id="1")], [dict(id="2")]))
        code = solution(dict(task_id="a"), "no execution")
        self.assertEqual(list(plus({"a": [dict(base_status="pass", plus_status="fail")]}, [code])), [False])

    def test_timing(self):
        class Engine:
            remaining = 0
            def has_unfinished_requests(self):
                return self.remaining
            def add_request(self, key, prompt, params):
                self.key, self.remaining = key, 2
            def step(self):
                self.remaining -= 1
                return [SimpleNamespace(request_id=self.key, finished=self.remaining == 0,
                                        outputs=[SimpleNamespace(token_ids=[4])])]
        with patch("jora.bench.time.perf_counter", side_effect=[1, 2, 4, 10, 11, 13]):
            out = trace(Engine(), [[("a", [1])], [("b", [2])]], None, "test", 2)
        self.assertEqual(out["seconds"], 6)
        self.assertEqual(out["mean_ttft_ms"], 1000)
        self.assertEqual(out["mean_tpot_ms"], 2000)
        with self.assertRaises(RuntimeError):
            trace(Engine(), [[("a", [1])]], None, "test", 3)
