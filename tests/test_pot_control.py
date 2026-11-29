import importlib.util
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml_scripts"))


@unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("phevaluator"),
                     "requires the synthetic deck dependencies")
class PotControlTests(unittest.TestCase):
    def test_audit_checks_both_live_and_serialized_histories(self):
        from audit_slumbot_pipeline import terminal_payout
        from slumbot import parse_action

        history = parse_action("b200f").history
        hand = {"position":"button_sb","server_frames":[{"action":"b200f"}]}
        for actions in (history, list(history)):
            self.assertEqual(terminal_payout({**hand, "action_history":actions}), 100)
        with self.assertRaises(ValueError):
            terminal_payout({**hand, "action_history":history[:-1]})

    def test_river_call_compares_with_fold_at_that_decision(self):
        from train_pot_control import river_calls

        history = "b500c/kk/kk/b1000"
        board = ["2c","5d","7s","9h","Jc"]
        def called(hero, villain):
            return {"server_frames":[{"action":history,"board":board,"hole_cards":hero},
                                     {"bot_hole_cards":villain}],
                    "decisions":[{"action_kind":"call"}]}
        result = river_calls([called(["Ac","Ad"],["Kh","Kd"]), called(["Kh","Kd"],["Ac","Ad"])])
        self.assertEqual(result["all"], {"calls":2, "better_than_fold":1, "worse_than_fold":1, "net_vs_fold_bb":10})

    def test_river_entry_uses_pot_before_river_bet_and_all_dealt_denominator(self):
        from train_pot_control import river_entry
        from slumbot import parse_action

        hands = []
        for history in ("b200c/b1800c/kk/b5000f", "b200f"):
            hands.append({"action_history":parse_action(history).history, "server_frames":[{"action":history}]})
        stats = river_entry(hands)
        self.assertEqual(stats["rivers_with_action"], 1)
        self.assertEqual(stats["mean_bb"], 40)
        self.assertEqual(stats["pot_at_least_40bb_per_100_dealt"], 50)

    def test_publish_run_preserves_completed_output_and_cleans_up_failure(self):
        from tempfile import TemporaryDirectory
        from synthetic_fold_policy import new_run_directory

        with TemporaryDirectory() as root:
            target = Path(root)/"model"
            with self.assertRaises(RuntimeError):
                with new_run_directory(target) as temporary:
                    (temporary/"head.pt").write_bytes(b"incomplete")
                    raise RuntimeError("interrupted")
            self.assertEqual(list(Path(root).iterdir()), [])
            with new_run_directory(target) as temporary:
                (temporary/"head.pt").write_bytes(b"complete")
            with self.assertRaises(FileExistsError):
                with new_run_directory(target):
                    self.fail("published run was reopened")
            self.assertEqual((target/"head.pt").read_bytes(), b"complete")

    def test_history_pair_has_identical_price_and_separate_inputs(self):
        from pot_control_deals import paired_history
        from pot_control_policy import amounts, group_index, inputs
        from slumbot import information_state, parse_action

        histories = paired_history("b300c/kk/kk/b19700")
        board = ["2c","5d","7s","9h","Jc"]
        states = [parse_action(h) for h in histories]
        infos = [information_state(s, s.actor, ["Ac","Kd"], board) for s in states]
        self.assertEqual(amounts(infos[0]), amounts(infos[1]))
        self.assertTrue(all(group_index(info) == 2 for info in infos))
        x, y = [inputs(info, 2) for info in infos]
        self.assertEqual(x[:11], y[:11])
        self.assertNotEqual(x[11:], y[11:])

    def test_conditional_action_mass_and_ordinary_preflop(self):
        from agent import PolicyAgent
        from decisions import ACTIONS
        from policy_network import PokerPolicyNetwork
        from pot_control_policy import Advantage, PotControlPolicy
        from slumbot import information_state, parse_action

        parent = PolicyAgent(PokerPolicyNetwork())
        model = PotControlPolicy(parent, Advantage())
        for history,board in (("b200b600", []), ("b500c/b400", ["Ah","7s","2d"])):
            state = parse_action(history)
            info = information_state(state, state.actor, ["Qs","Jd"], board)
            before, after = parent.action_logits(info), model.action_logits(info)
            if board:
                torch.testing.assert_close(before.softmax(0)[ACTIONS.index("fold")],
                                           after.softmax(0)[ACTIONS.index("fold")])
            else:
                self.assertTrue(torch.equal(before,after))

    def test_forward_chip_costs_and_complete_decks(self):
        import numpy as np
        from pot_control_deals import complete_decks, payoffs
        from slumbot import parse_action

        state = parse_action("b500c/b400")
        # At a 400-chip flop bet, the passive call risks 4 BB. A minraise to
        # 800 chips wins the present 14 BB if the other player folds.
        q = payoffs(state, 1, np.array([0,.5,1]), np.array([0,1,2]), np.ones(3))
        np.testing.assert_array_equal(q[:,0], [-4,5,14])
        np.testing.assert_array_equal(q[:,1], [14,5,-8])
        self.assertEqual(q[2,2], 44)
        d = complete_decks(np.random.default_rng(8), [1,2], [3,4,5], [[6,7],[8,9]])
        np.testing.assert_array_equal(np.sort(d,axis=1), np.tile(np.arange(52),(2,1)))
        self.assertTupleEqual(tuple(d[1,:7]), (1,2,8,9,3,4,5))
