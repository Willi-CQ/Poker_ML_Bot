from pathlib import Path
import sys
import unittest
from importlib.util import find_spec

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"ml_scripts"))


@unittest.skipUnless(find_spec("phevaluator") and find_spec("scipy") and find_spec("torch"), "needs poker training dependencies")
class TurnFoldTests(unittest.TestCase):
    def test_action_specific_transfer_only_at_the_first_eligible_turn(self):
        from evaluate_policy import PolicyAgent
        from decisions import ACTIONS
        from slumbot import BOARD_COUNTS, information_state, parse_action
        from turn_fold_policy import TurnFoldPolicy
        import torch

        class Fixed(PolicyAgent):
            def action_logits(self, info):
                p = {"fold":.2,"call":.3,"raise":.5}
                return torch.tensor([p.get(a,0.) for a in ACTIONS]).log()

        base = Fixed(None)
        policy = TurnFoldPolicy(base,[0.,0.,0.,0.,100.])
        def info(line):
            state = parse_action(line)
            board = ["2c","5d","7s","9h","Jc"][:BOARD_COUNTS[state.street]]
            return information_state(state,state.actor,["3s","4h"],board)
        eligible = info("b500c/kk/b2250")
        probs = policy.action_logits(eligible).softmax(0)
        for a,p in (("fold",.45),("call",.30),("raise",.25)):
            self.assertAlmostEqual(float(probs[ACTIONS.index(a)]),p,places=6)
        for line in ("b500c/b2250","b500c/kk/kk/b2250","b500c/b2250c/b2400","b500c/kk/b2200"):
            state = info(line)
            self.assertTrue(torch.equal(policy.action_logits(state),base.action_logits(state)))

    def test_paired_estimators_equal_the_true_value_on_both_playing_arms(self):
        from train_turn_fold import paired_score
        weights = [25.,0.,0.,0.,25.]
        spots = [{"move":a,"x":[1.,0.,0.,1.,0.,0.],"fold_gain_bb":gain}
                 for a,gain in (("fold",0.),("call",20.),("raise",-10.))]
        # q_call=.25, q_raise=.5; V(new)-V(parent)=.4*.25*20-.2*.5*10=1.
        for cand,probs in ((False,[.40,.40,.20]),(True,[.60,.30,.10])):
            self.assertAlmostEqual(sum(p*paired_score(s,weights,cand) for p,s in zip(probs,spots)),1.)
        self.assertEqual(paired_score(None,weights,True),0.)

    def test_exhaustive_rivers_only_after_irrevocable_turn_all_in(self):
        from train_turn_fold import turn_all_in_returns
        board = ["Ac","Ah","7d","2s"]
        hand = {"hole_cards":["As","Ad"], "server_frames":[{"action":"b500c/kk/b19500c/","bot_hole_cards":["Kd","Kc"]}]}
        self.assertEqual(turn_all_in_returns(hand,board),[200.]*44)
        hand["server_frames"][0]["action"]="b500c/kk/kk/b19500c"
        self.assertEqual(turn_all_in_returns(hand,board),[])

    def test_earlier_filter_uses_first_price_and_action_specific_cell(self):
        from evaluate_policy import PolicyAgent
        from decisions import ACTIONS
        from turn_pressure import SHAPE, TurnPressurePolicy, cell, effect, public_state
        from slumbot import information_state, parse_action
        import numpy as np
        import torch

        def state(line):
            native=parse_action(line)
            return information_state(native,native.actor,["3s","4h"],["2c","5d","7s","9h"])

        self.assertIsNone(public_state(state("b500c/kk/b100")))
        self.assertIsNone(public_state(state("b500c/kk/b100b200b400")))
        info=state("b500c/kk/b200")
        st=public_state(info)
        self.assertIsNotNone(st)
        self.assertEqual(cell([.35,.25,False],"call"),(1,1,0,0))
        class Fixed(PolicyAgent):
            def action_logits(self, info):
                return torch.tensor([{"fold":.3,"raise":.5,"call":.2}.get(a,0.) for a in ACTIONS]).log()
        rates=np.zeros(SHAPE)
        rates[cell(st,"raise")]=.4
        policy=TurnPressurePolicy(Fixed(None),rates)
        actual=policy.action_logits(info).softmax(0)
        self.assertAlmostEqual(float(actual[ACTIONS.index("fold")]),.5,places=6)
        d={"state":st,"p_call":.2,"p_raise":.5,"move":"raise","fold_gain_bb":-30.}
        self.assertEqual(effect(d,rates),(-12.,.2))
