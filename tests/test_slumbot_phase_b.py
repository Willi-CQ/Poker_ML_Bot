from collections import defaultdict
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml_scripts"))

from slumbot_call_fold import CallFoldHead, CallFoldPolicy, CALL, FOLD, public_cards, uniform_equity
from decisions import ACTIONS
from agent import PolicyAgent
from policy_network import PokerPolicyNetwork
from slumbot import information_state, parse_action
from train_slumbot_phase_b import Example, split_examples


class PhaseBTest(unittest.TestCase):
    def test_split_keeps_every_decision_of_each_hand_together(self):
        records = [Example("fixture", seed, seed, decision, None, 1.0)
                   for seed in range(20) for decision in (0, 1)]
        with patch("train_slumbot_phase_b.read_examples", return_value=records):
            splits = split_examples([Path("fixture")], seed=44)
        assigned = defaultdict(set)
        for name, rows in splits.items():
            for row in rows:
                assigned[row.seed].add(name)
        self.assertEqual(len(assigned), 20)
        self.assertTrue(all(len(names) == 1 for names in assigned.values()))

    @unittest.skipUnless(importlib.util.find_spec("phevaluator"), "requires the optional poker evaluator")
    @torch.inference_mode()
    def test_head_changes_only_call_fold_odds_on_supported_decisions(self):
        base = PolicyAgent(PokerPolicyNetwork())
        head = CallFoldHead()
        head.linear.bias.fill_(2.0)
        candidate = CallFoldPolicy(base, head)
        hero = ["As", "Kd"]
        board = ["2c", "7h", "Tc", "9s", "4d"]
        river_state = parse_action("b300c/kk/kk/b900")
        river = information_state(river_state, river_state.actor, hero, board)
        self.assertEqual(public_cards(river), (tuple(hero), tuple(board)))
        self.assertIn("raise", river.legal_actions)
        start = base.action_logits(river).softmax(-1)
        adjusted = candidate.action_logits(river).softmax(-1)
        self.assertGreater(adjusted[CALL], start[CALL])
        self.assertLess(adjusted[FOLD], start[FOLD])
        torch.testing.assert_close(adjusted[ACTIONS.index("raise")], start[ACTIONS.index("raise")])
        for wire, visible in (("b300", []), ("b300c/b900", board[:3]), ("b300c/kk/kk/k", board)):
            state = parse_action(wire)
            info = information_state(state, state.actor, hero, visible)
            self.assertTrue(torch.equal(candidate.action_logits(info), base.action_logits(info)))

    @unittest.skipUnless(importlib.util.find_spec("phevaluator"), "requires the optional poker evaluator")
    def test_uniform_equity_counts_shared_royal_flush_as_tie(self):
        board = ("As", "Ks", "Qs", "Js", "Ts")
        self.assertEqual(uniform_equity(("2c", "3d"), board), 0.5)


if __name__ == "__main__":
    unittest.main()
