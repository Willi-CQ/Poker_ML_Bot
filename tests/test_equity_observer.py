import sys
import unittest
from importlib.util import find_spec
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml_scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@unittest.skipUnless(all(find_spec(m) for m in ("torch", "numpy", "phevaluator", "scipy")), "needs poker research dependencies")
class ForecastTests(unittest.TestCase):
    def observer(self, counts=None):
        from slumbot_equity_forecast import ACTION_TYPES, FORMAT, EquityForecast
        return EquityForecast({"action_types": list(ACTION_TYPES), "format": FORMAT, "counts": counts or {}})

    def test_public_royal_board_and_call_price(self):
        from slumbot import parse_action
        obs = self.observer().predict(parse_action("ck/kk/kk/b200"), ["2c", "3c"], ["As", "Ks", "Qs", "Js", "Ts"])
        for model in ("uniform", "slumbot"):
            self.assertAlmostEqual(obs[model]["win"], 0.)
            self.assertAlmostEqual(obs[model]["tie"], 1.)
            self.assertAlmostEqual(obs[model]["equity"], .5)
        self.assertEqual(obs["legal_combos"], 990)
        self.assertTrue(obs["closing_call"])
        self.assertAlmostEqual(obs["call_minus_fold_bb"], 1.)

    def test_open_turn_and_unopened_preflop(self):
        from slumbot import parse_action
        model = self.observer()
        opening = model.predict(parse_action(""), ["Ac", "Ad"], [])
        self.assertEqual(opening["opponent_actions"], 0)
        self.assertAlmostEqual(opening["uniform"]["win"], opening["slumbot"]["win"])
        turn = model.predict(parse_action("ck/kk/b200"), ["Ac", "Ad"], ["2s", "7d", "9c", "Ts"])
        self.assertIsNone(turn["call_minus_fold_bb"])
        self.assertFalse(turn["closing_call"])
        with self.assertRaises(ValueError):
            model.predict(parse_action("ck/kk/b200"), ["Ac", "Ad"], ["Ac", "7d", "9c", "Ts"])

    def test_full_line_likelihood_and_oracle_ties(self):
        from slumbot_equity_forecast import events, card_ids
        from slumbot import parse_action
        from audit_equity_observer import revealed_target
        history = parse_action("b300c/b500c/b1000").history
        self.assertEqual([v[0] for v in events(history, 0)], [0, 1, 2])
        p = revealed_target(1, card_ids(["2h", "3h"]), card_ids(["2d", "3d"]), card_ids(["As","Ks","Qs","Js","Ts"]))
        self.assertEqual(p["tie"], 1.)

    def test_reward_update_preserves_zero_support_and_unrelated_actions(self):
        from train_equity_rewards import adjusted_call
        self.assertEqual(adjusted_call(0., .4, [1.], [20.]), 0.)
        self.assertEqual(adjusted_call(.3, 0., [1.], [-20.]), .3)
        self.assertAlmostEqual(adjusted_call(.3, .4, [1.], [0.]), .3)
        self.assertTrue(.3 < adjusted_call(.3, .4, [1.], [4.]) < .7)
