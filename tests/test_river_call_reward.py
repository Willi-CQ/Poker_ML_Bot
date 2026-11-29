import csv
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml_scripts"))


@unittest.skipUnless(all(find_spec(m) for m in ("numpy", "torch", "scipy", "phevaluator")), "research dependencies")
class RiverRewardTests(unittest.TestCase):
    def test_public_weights_and_probability_support(self):
        import numpy as np
        from river_call_reward import calibrated, price_feature, reduction
        np.testing.assert_array_equal(1 + 3 * price_feature([0, 25, 50, 150]), [1, 2.5, 4, 4])
        p = calibrated([[0, 1, 0], [0, 0, 1], [.2, 0, .8]], [3, 20, 90], [.3, -.5])
        np.testing.assert_array_equal(p[:2], [[0, 1, 0], [0, 0, 1]])
        np.testing.assert_allclose(p.sum(axis=1), 1.)
        self.assertEqual(p[2, 1], 0.)
        self.assertEqual(reduction(p[0], 60., 20.), 0.)
        self.assertEqual(reduction(p[1], 60., 20.), .5)

    def test_fit_prioritizes_expensive_public_prices(self):
        import numpy as np
        from river_call_reward import calibrated, fit
        # Opposite conditional frequencies at cheap and expensive call prices.
        prior = np.tile([.5, 0., .5], (40, 1))
        target = np.eye(3)[[0] * 15 + [2] * 5 + [0] * 5 + [2] * 15]
        prices = np.repeat([1., 100.], 20)
        unit = calibrated(prior, prices, fit(prior, prices, target, 0))
        weighted = calibrated(prior, prices, fit(prior, prices, target))
        self.assertLess(abs(weighted[-1, 0] - .25), abs(unit[-1, 0] - .25))

    def test_deployed_forecast_replays_expensive_call_and_preserves_other_actions(self):
        import torch
        from decisions import ACTIONS
        from river_call_policy import load_river_policy
        from run_equity_observer import read_jsonl
        from slumbot import information_state, parse_action
        from train_river_call_reward import DIR, EVAL, HEAD, MODEL, PARENT, reference, sha
        if not HEAD.exists():
            self.skipTest("local river checkpoint missing")
        import json
        hand = json.loads((Path(__file__).with_name("fixtures") / "river-call-hand-149.json").read_bytes())
        head = load_river_policy(reference(), HEAD, sha(PARENT), MODEL)
        with (DIR / "cases.csv").open(encoding="utf8") as stream:
            rows = {int(r["step"]): r for r in csv.DictReader(stream) if int(r["seed"]) == hand["policy_seed"]}
        self.assertEqual(len(rows), 2)
        with torch.inference_mode():
            for d, f in zip(hand["decisions"], hand["server_frames"][:-1], strict=True):
                state = parse_action(f["action"])
                info = information_state(state, state.actor, f["hole_cards"], f["board"])
                parent = head.parent.action_logits(info)
                adjusted = head.action_logits(info)
                if d["step"] not in rows:
                    self.assertIsNone(head.last)
                    self.assertTrue(torch.equal(parent, adjusted))
                    continue
                row = rows[d["step"]]
                for outcome in ("win", "tie", "loss"):
                    self.assertAlmostEqual(head.last[outcome], float(row["calibrated_" + outcome]), places=8)
                self.assertAlmostEqual(head.last["candidate_call"], float(row["candidate_call"]), places=6)
                q = adjusted.softmax(0)
                self.assertAlmostEqual(float(q.sum()), 1., places=6)
                for move in ("raise", "bet", "check"):
                    self.assertAlmostEqual(float(q[ACTIONS.index(move)]), d["action_probabilities"][move], places=6)
                if d["action_kind"] == "call":
                    self.assertLess(head.last["candidate_call"], head.last["base_call"])
        with self.assertRaises(ValueError):
            load_river_policy(head.parent, HEAD, "wrong parent", MODEL)
