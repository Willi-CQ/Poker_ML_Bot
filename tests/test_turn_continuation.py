import sys
from importlib.util import find_spec
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml_scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@unittest.skipUnless(all(find_spec(m) for m in ("torch", "numpy", "phevaluator", "scipy")), "needs poker research dependencies")
class TurnContinuationTests(unittest.TestCase):
    def test_one_open_wager_and_parent_support(self):
        from slumbot import parse_action
        from turn_continuation_policy import eligible
        self.assertTrue(eligible(parse_action("b300c/kk/b400"), .12, .5))
        self.assertTrue(eligible(parse_action("b300c/kk/kb600b1800"), .12, .5))
        self.assertFalse(eligible(parse_action("b300c/kk/b400b900b2000"), .2, .5))
        self.assertFalse(eligible(parse_action("b300c/kk/b19700"), .1, .5))
        self.assertFalse(eligible(parse_action("b300c/kk/b400"), .049, .5))

    def test_checkdown_price_and_symmetric_budget(self):
        from turn_continuation_policy import checkdown, shift
        s = {"equity": .4, "pot": 14, "price": 4, "raise_payment": 8}
        self.assertAlmostEqual(checkdown(s, "call"), .4 * 18 - 4)
        self.assertAlmostEqual(checkdown(s, "raise"), .4 * 26 - 8)
        q = {"call": -40, "raise": 50}
        self.assertTrue(0 < shift(.1, .8, q) <= .05)
        self.assertAlmostEqual(shift(.1, .8, q), -shift(.1, .8, {"raise": -40, "call": 50}))

    def test_dr_identifies_randomized_action_contrast_with_wrong_values(self):
        from run_turn_continuation import score
        from turn_continuation_policy import FEATURES, shift, values
        s = {"equity": .6, "uniform": .55, "pot": 25., "price": 6., "raise_payment": 12.,
             "sunk": 14., "opp_raise": 1, "button": 0, "base_call": .28, "base_raise": .52,
             "b_call": .4, "b_raise": .4}
        model = {"coef": {a: [0.] * len(FEATURES) for a in ("raise", "call")}}
        change = shift(.28, .52, values(s, model))
        cases = ((.2, "fold", 0.), (.4, "call", -7.), (.4, "raise", 18.))
        for name in ("dr_bb", "ipw_bb"):
            est = sum(p * score({**s, "move": a, "y": y}, model)[name] for p, a, y in cases)
            self.assertAlmostEqual(est, change * 25.)
