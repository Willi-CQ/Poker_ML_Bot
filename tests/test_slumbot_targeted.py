import importlib.util
from pathlib import Path
import sys
import unittest

import torch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml_scripts"))

from train_slumbot_targeted import SCOPES, TargetHead, TargetedPolicy, fit_head, scope
from agent import PolicyAgent
from policy_network import PokerPolicyNetwork
from slumbot import information_state, parse_action
from slumbot_call_fold import CALL, FOLD


class TargetedRewardTest(unittest.TestCase):
    def test_gates_match_the_intended_decisions(self):
        cards, board = ["As", "Kd"], ["2s", "7h", "Tc", "9s", "4d"]
        for wire, street_cards, expected in (
            ("b20000", [], "preflop_all_in"),
            ("b200", [], None),
            ("b200c/kk/kk/b999", board, None),
            ("b200c/kk/kk/b1000", board, "river_raise"),
            ("b200c/kk/kk/b19800", board, None),
        ):
            state = parse_action(wire)
            self.assertEqual(scope(information_state(state, state.actor, cards, street_cards)), expected)

    def test_multiplier_amplifies_both_reward_directions(self):
        torch.set_num_threads(1)
        for delta in (-150.0, 150.0):
            row = {"features": [0.0] * SCOPES["preflop_all_in"], "prior_log_odds": 0.0,
                   "positive_action_advantage_bb": delta}
            ordinary = fit_head([row], "preflop_all_in", 1)
            weighted = fit_head([row], "preflop_all_in", 3)
            point = torch.zeros(SCOPES["preflop_all_in"])
            self.assertGreater((weighted(point) * delta).item(), (ordinary(point) * delta).item())

    @unittest.skipUnless(importlib.util.find_spec("phevaluator"), "requires the optional poker evaluator")
    @torch.inference_mode()
    def test_river_head_preserves_call_or_fold_ratio(self):
        state = parse_action("b200c/kk/kk/b1000")
        info = information_state(state, state.actor, ["As", "Kd"], ["2s", "7h", "Tc", "9s", "4d"])
        base = PolicyAgent(PokerPolicyNetwork())
        head = TargetHead(SCOPES["river_raise"])
        head.output.bias.fill_(-2.0)
        candidate = TargetedPolicy(base, {"river_raise": head})
        prior, updated = base.action_logits(info), candidate.action_logits(info)
        torch.testing.assert_close(updated[[CALL, FOLD]].softmax(0), prior[[CALL, FOLD]].softmax(0))
        check = parse_action("b200c/kk/kk/")
        outside = information_state(check, check.actor, ["As", "Kd"], ["2s", "7h", "Tc", "9s", "4d"])
        self.assertTrue(torch.equal(base.action_logits(outside), candidate.action_logits(outside)))


if __name__ == "__main__":
    unittest.main()
