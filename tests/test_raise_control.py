import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"ml_scripts"))


@unittest.skipUnless(importlib.util.find_spec("scipy") and importlib.util.find_spec("phevaluator"),"requires Slumbot dependencies")
class RaiseControlTests(unittest.TestCase):
    board = ["2c","5d","7s","9h","Jc"]
    hole = ["3s","4h"]

    def info(self, line):
        from raise_control_policy import parse_action
        from slumbot import BOARD_COUNTS, information_state

        state = parse_action(line)
        return information_state(state,state.actor,self.hole,self.board[:BOARD_COUNTS[state.street]])

    def test_threshold_accounts_for_street_minimum_and_earlier_declined_opportunities(self):
        from raise_control_policy import crossing,features,parse_action

        self.assertFalse(crossing(parse_action("b500c/kk/kk/b2200")))
        self.assertTrue(crossing(parse_action("b500c/kk/kk/b2250")))
        self.assertIsNotNone(features(self.info("b500c/b2250")))
        self.assertIsNone(features(self.info("b500c/b2250c/b2400")))
        self.assertIsNone(features(self.info("b500c/kk/kk/b19500")))
        self.assertIsNone(features(self.info("b4500")))

    def test_bounded_call_mass_early_and_exact_river_replacement(self):
        import torch
        from evaluate_policy import PolicyAgent
        from decisions import ACTIONS
        from raise_control_policy import RaiseControlPolicy

        class Fixed(PolicyAgent):
            def action_logits(self, info):
                p={"raise":.8,"call":.05,"fold":.15}
                return torch.tensor([p.get(a,0) for a in ACTIONS]).log()
        base=Fixed(None)
        model=RaiseControlPolicy(base,[0.]*6)
        for line, shift in (("b500c/b2250",.375*.05),("b500c/kk/kk/b2250",.375*.8)):
            info=self.info(line)
            prob=model.action_logits(info).softmax(0)
            self.assertAlmostEqual(prob[ACTIONS.index("raise")].item(),.8-shift,places=6)
            self.assertAlmostEqual(prob[ACTIONS.index("call")].item(),.05+shift,places=6)
            self.assertAlmostEqual(prob[ACTIONS.index("fold")].item(),.15,places=6)

    def test_river_label_is_delta_of_a_closing_call_including_ties(self):
        from train_raise_control import opportunity
        from slumbot import parse_action

        line="b500c/kk/kk/b2250"
        state=parse_action(line)
        frame={"action":line,"hole_cards":["As","Ah"],"board":self.board}
        d={"step":0,"action_kind":"raise","action_probabilities":{"raise":.6,"call":.2,"fold":.2}}
        hand={"winnings_chips":3000,"server_frames":[frame,{"bot_hole_cards":["Ac","Ad"]}],"decisions":[d]}
        s=opportunity(hand)
        # Closing at equal cumulative investment splits the pot exactly.
        self.assertEqual(s["unit_delta_bb"],-30)
        self.assertEqual(s["invested_bb"],state.spent[state.actor]/100)
        d["action_kind"]="fold"
        self.assertEqual(opportunity(hand)["unit_delta_bb"],0)

    def test_fixed_block_contrast_preserves_the_sign(self):
        from train_raise_control import interval
        s=interval([2,-1]*5)
        self.assertEqual(s["bb100"],.5)
        self.assertLess(s["ci95"][0],0)
        self.assertGreater(s["ci95"][1],.5)

