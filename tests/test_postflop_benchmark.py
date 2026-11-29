import importlib.util
import json
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml_scripts"))

from evaluate_postflop import action_values, showdown_share
from slumbot import information_state, parse_action


@unittest.skipUnless(importlib.util.find_spec("phevaluator"), "requires the optional poker evaluator")
class PostflopBenchmarkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = json.loads((ROOT / "evaluations/postflop-200bb-fixed/spots.json").read_text())
        cls.spots = {spot["id"]: spot for spot in fixture["spots"]}

    def test_same_features_can_have_opposite_actions_under_specified_ranges(self):
        histories = []
        features = []
        values = []
        for name in ("river-fold-value-heavy", "river-call-bluff-heavy"):
            spot = self.spots[name]
            state = parse_action(spot["history"])
            info = information_state(state, state.actor, spot["hero"], spot["board"])
            histories.append(info.action_history)
            features.append(info.features)
            values.append(action_values(spot, state)[0])
        self.assertNotEqual(*histories)
        self.assertEqual(*features)
        self.assertEqual(values, [{"fold": 0, "call": -97}, {"fold": 0, "call": 103}])

    def test_river_check_ends_hand_and_ties_pay_half(self):
        spot = self.spots["river-check-pair-aces"]
        values, runouts = action_values(spot, parse_action(spot["history"]))
        self.assertEqual(runouts, 1)
        self.assertEqual(values["check"], 2)
        self.assertAlmostEqual(values["bet"], 5 / 3)

    def test_exact_legal_runouts_by_street(self):
        hero = ["As", "Kd"]
        opponent = ["Qc", "Jh"]
        board = ["2s", "7h", "Tc", "3d", "8s"]
        for cards, expected in ((3, 990), (4, 44), (5, 1)):
            _, runouts = showdown_share(hero, board[:cards], opponent)
            self.assertEqual(runouts, expected)


if __name__ == "__main__":
    unittest.main()
