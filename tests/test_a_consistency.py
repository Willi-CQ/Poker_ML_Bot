from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"ml_scripts"))


@unittest.skipUnless(all(find_spec(m) for m in ("torch","numpy","scipy","phevaluator")), "research dependencies")
class ReferenceConsistencyTests(unittest.TestCase):
    def test_fold_rule_uses_call_price_and_chips_already_invested(self):
        from audit_a_consistency import fold_rule
        self.assertEqual(fold_rule("turn","raise",8,12),"turn_fold_raise")
        self.assertIsNone(fold_rule("turn","raise",7.5,12))
        self.assertIsNone(fold_rule("turn","bet",0,20))
        self.assertIsNone(fold_rule("turn","call",8,12))
        self.assertIsNone(fold_rule("river","call",49,55))
        self.assertEqual(fold_rule("river","call",50,8),"river_fold_call")

    def test_flop_contrast_recovers_known_policy_value(self):
        from audit_a_consistency import flop_shift
        p = {"check":.4,"bet":.6}
        observed = p["check"]*flop_shift("check",p,-3)+p["bet"]*flop_shift("bet",p,7)
        self.assertAlmostEqual(observed,.2*(7-(-3)))
        with self.assertRaises(ValueError):
            flop_shift("bet",{"check":.2,"bet":.5},7)

    def test_decision_rules_zero_fill_and_count_separately_on_same_deal(self):
        from audit_a_consistency import summarize
        rows = [dict(net_bb=0.,decisions=1,seat="button_sb",pot_band="<10",last_street="river",
                     crossing="under_40bb") for _ in range(1000)]
        rows[0]["net_bb"]=-8.
        rows[100]["net_bb"]=20.
        cases = [dict(hand=1,probe=name,gain_bb=8.) for name in ("river_fold_call","turn_fold_raise")]
        s = summarize(rows,cases)
        self.assertEqual(s["probes"]["flop_value_bet"]["mean"],0)
        for r in cases:
            self.assertAlmostEqual(s["probes"][r["probe"]]["mean"],.8)
        self.assertEqual(s["overlap"],{2:1})
        self.assertEqual(s["max_drawdown"],dict(bb=8.,from_hand=0,to_hand=1))
        self.assertAlmostEqual(s["breakdown"]["pot_band"]["<10"]["bb100_contribution"],1.2)
        with self.assertRaises(ValueError):
            summarize(rows,cases+[cases[0]])
