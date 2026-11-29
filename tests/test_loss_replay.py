import importlib.util
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml_scripts"))


@unittest.skipUnless(importlib.util.find_spec("scipy") and importlib.util.find_spec("phevaluator"), "requires Slumbot dependencies")
class LossReplayTests(unittest.TestCase):
    def test_guard_calibrates_only_on_profitable_examples_in_supplied_split(self):
        from types import SimpleNamespace
        from loss_replay_policy import FEATURES, GuardedGate
        from train_loss_replay import MAX_REMOVED_PROFITABLE_CONTINUATION, set_protection

        model = GuardedGate()
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            model.net[-1].bias.fill_(8.)
        data = SimpleNamespace(gain=torch.tensor([[-25.,40.,-60.]]), x=torch.zeros(1,3,len(FEATURES)),
                               prior_fold=torch.tensor([[.1,.5,.8]]))
        set_protection(model,[data])
        actual = model(data.x).detach().sigmoid().mean().item()
        self.assertAlmostEqual(actual, MAX_REMOVED_PROFITABLE_CONTINUATION, places=5)

    def test_tail_rewards_pull_in_opposite_directions(self):
        from train_loss_replay import signed_reward_loss

        gain = torch.tensor([5.,30.,-5.,-30.])
        logits = torch.zeros(4,requires_grad=True)
        signed_reward_loss(logits,gain,torch.ones(4),4).backward()
        self.assertGreater(float(logits.grad[3]),0.)
        self.assertLess(float(logits.grad[1]),0.)
        self.assertAlmostEqual(float(logits.grad[3]/logits.grad[2]),24.,places=4)
        self.assertAlmostEqual(float(logits.grad[1]/logits.grad[0]),24.,places=4)

    def test_first_inserted_fold_ends_the_counterfactual(self):
        from train_loss_replay import stopped_probabilities

        q = torch.tensor([[.5, .25, .8], [1., 1., 1.]])
        mask = torch.tensor([[True, True, False], [True, True, True]])
        stop = stopped_probabilities(q, mask)
        torch.testing.assert_close(stop, torch.tensor([[.5,.125,0.], [1.,0.,0.]]))
        gain = torch.tensor([[80., 10., 700.], [-5., 80., 80.]])
        torch.testing.assert_close((gain*stop).sum(dim=1), torch.tensor([41.25, -5.]))

    def test_deployed_gate_rescales_legal_nonfold_actions_and_protects_strong_hands(self):
        from loss_replay_policy import FoldGate, LossReplayPolicy, decision
        from agent import PolicyAgent
        from decisions import ACTIONS
        from policy_network import PokerPolicyNetwork
        from slumbot import information_state, parse_action

        parent = PolicyAgent(PokerPolicyNetwork())
        model = LossReplayPolicy(parent, FoldGate())
        state = parse_action("b500c/kk/kk/b1500")
        board = ["2c","5d","7s","9h","Jc"]
        weak = information_state(state,state.actor,["3s","4h"],board)
        value = information_state(state,state.actor,["Js","Jh"],board)
        self.assertIsNone(decision(value))
        self.assertTrue(torch.equal(model.action_logits(value), parent.action_logits(value)))
        self.assertEqual(decision(weak)[4], 1.)
        old = parent.action_logits(weak).softmax(0)
        q = torch.sigmoid(torch.tensor(-2.))
        expected = old * (1-q)
        expected[ACTIONS.index("fold")] += q
        torch.testing.assert_close(model.action_logits(weak).softmax(0), expected)

    def test_new_runouts_only_after_last_betting_decision(self):
        import numpy as np
        from loss_replay_deals import resample
        from pot_control_policy import CARD_ID

        hand = {"server_frames":[{"action":"b200c/kk/b19800c", "bot_hole_cards":["3s","3c"]}],
                "hole_cards":["As","Ah"], "board":["2s","7d","8c","Jh","Ac"], "winnings_chips":20000}
        deck, outcomes, known, variable = resample(hand,np.random.default_rng(42),512)
        self.assertEqual((known,variable), (4,True))
        prefix = [CARD_ID[c] for c in ["As","Ah","3s","3c","2s","7d","8c","Jh"]]
        np.testing.assert_array_equal(deck[:,:8], np.tile(prefix,(512,1)))
        np.testing.assert_array_equal(np.sort(deck,axis=1),np.tile(np.arange(52),(512,1)))
        self.assertEqual(set(outcomes),{-200.,200.})
        hand["server_frames"][0]["action"] = "b200c/kk/b19800f"
        hand["winnings_chips"] = 200
        _, outcomes, _, variable = resample(hand,np.random.default_rng(8),16)
        self.assertFalse(variable)
        self.assertTrue((outcomes == 2).all())
