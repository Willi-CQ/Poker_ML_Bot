import importlib.util
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml_scripts"))
from synthetic_fold_policy import ActionValues, SyntheticFoldPolicy, decision_logits, scope
from agent import PolicyAgent
from policy_network import PokerPolicyNetwork
from slumbot import information_state, parse_action


class SyntheticPolicyTests(unittest.TestCase):
    def test_gate_preserves_normal_decisions_and_masks_shove_raises(self):
        base = PolicyAgent(PokerPolicyNetwork())
        policy = SyntheticFoldPolicy(base, ActionValues())
        for line in ("", "b200", "b300b900", "b200c/"):
            state = parse_action(line)
            board = ["Ah", "5d", "9s"] if state.street else []
            info = information_state(state, state.actor, ["7s", "2d"], board)
            self.assertEqual(scope(info), "ordinary")
            self.assertTrue(torch.equal(policy.action_logits(info), base.action_logits(info)))
        state = parse_action("b200b300b1800b3300b20000")
        info = information_state(state, state.actor, ["7s", "2d"], [])
        self.assertEqual(scope(info), "shove_33")
        self.assertEqual(torch.isfinite(policy.action_logits(info)).tolist(), [True, False, True, False, False])

    def test_fold_has_zero_forward_value_and_can_be_outscored_by_a_call_or_raise(self):
        for values, expected in (([-.2, -.3, -.1], 0), ([.2, -.4, .05], 1), ([-.3, -.2, .1], 2)):
            logits = decision_logits(torch.tensor(values), torch.tensor(True))
            self.assertEqual(logits.argmax().item(), expected)


@unittest.skipUnless(importlib.util.find_spec("phevaluator") and importlib.util.find_spec("numpy"),
                     "requires the synthetic-deck dependencies")
class SyntheticDealTests(unittest.TestCase):
    def test_expensive_river_fold_counterfactual_uses_call_price_and_contested_pot(self):
        from train_synthetic_folds import river_fold_review

        board = ["2c", "5d", "7s", "9h", "Jc"]
        def folded(hero, opponent, price):
            return {
                "position": "big_blind",
                "server_frames": [{"hole_cards": hero, "board": board}, {"bot_hole_cards": opponent}],
                "decisions": [{"information_state": {"street": "river"}, "action_kind": "fold",
                               "pot_chips": 2000 + price, "street_bets_chips": [0, price],
                               "stacks_chips": [19000, 19000-price]}],
            }
        review = river_fold_review([
            folded(["Ac", "Ad"], ["Kh", "Kc"], 1000),
            folded(["Kh", "Kc"], ["Ac", "Ad"], 1000),
            folded(["Ac", "Ad"], ["Kh", "Kc"], 500),
        ])
        self.assertEqual(review["expensive_folds"], 2)
        self.assertEqual(review["fold_earned_more_than_call"], 1)
        self.assertEqual(review["net_saved_bb"], -20)

    def test_forward_returns_after_fold_call_and_reraise(self):
        import numpy as np
        from synthetic_fold_deals import action_returns

        state = parse_action("b200c/kk/kk/b1000")
        share = np.array([0, .5, 1.])
        buckets = np.zeros(3, dtype=int)
        values = action_returns(state, np.array([0, 1, 2]), np.ones(3), share, buckets, buckets, np.zeros((2,2,5)))
        # Hero has 2 BB invested. Call adds 10 BB, minraise adds 20 BB.
        np.testing.assert_allclose(values[:,0], [-10, 2, 14])
        self.assertEqual(values[0,1], 14)  # opponent folds: recover the whole current pot
        self.assertEqual(values[1,1], 2)   # split pot, recover the sunk chips
        self.assertEqual(values[2,1], -20) # give up after putting in the minimum raise
        self.assertEqual(values[2,2], 68)  # opponent adds a pot-sized raise, hero calls and wins

    def test_no_betting_after_preflop_all_in_and_call(self):
        import numpy as np
        from synthetic_fold_deals import action_returns

        state = parse_action("b200b600b1000b5400b9800b20000")
        dummy = np.zeros(3, dtype=int)
        values = action_returns(state, dummy, dummy, np.array([0,.5,1]), dummy, dummy, np.ones((2,2,5)))
        np.testing.assert_allclose(values[:,0], [-102,98,298])
        self.assertTrue((values[:,1:] == 0).all())

    def test_board_percentiles_respect_blockers(self):
        import numpy as np
        from synthetic_fold_deals import BoardPool, PAIRS
        from slumbot_call_fold import DECK, uniform_equity

        pool = BoardPool(np.random.default_rng(23), 1, set())
        board = tuple(DECK[c] for c in pool.cards[0])
        for a,b in PAIRS[~np.isin(PAIRS,pool.cards[0]).any(axis=1)][::197]:
            self.assertAlmostEqual(pool.equity[0,a,b], uniform_equity((DECK[a],DECK[b]),board), places=6)

