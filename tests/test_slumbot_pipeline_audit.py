import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml_scripts"))

from audit_slumbot_pipeline import PROBES, alternatives, first_bet_sizes
from evaluate_slumbot_bb_defense import BigBlindDefense, teacher_counts
from slumbot import STARTING_STACK, information_state, parse_action


def decision_hand(history, cards, board, opponent):
    state = parse_action(history)
    info = information_state(state, state.actor, cards, board)
    return {"position": info.position, "action_history": list(state.history),
            "server_frames": [{"hole_cards": cards, "board": board}, {"bot_hole_cards": opponent}],
            "decisions": [{"pot_chips": state.pot, "stacks_chips": [STARTING_STACK - n for n in state.spent],
                           "street_bets_chips": state.bets, "action_probabilities": {"call": 0.2, "fold": 0.3},
                           "information_state": {"street": info.street, "history_length": info.history_length,
                                                 "legal_actions": info.legal_actions}}]}


class PipelineAuditTest(unittest.TestCase):
    def test_preflop_fold_uses_sunk_chips_and_the_first_eligible_point(self):
        hand = decision_hand("b200b600", ["7h", "2c"], [], [])
        later = decision_hand("b200b600b1000b1500", ["7h", "2c"], [], [])
        hand["action_history"] = later["action_history"]
        hand["decisions"] += later["decisions"]
        hand["server_frames"].insert(1, later["server_frames"][0])
        self.assertEqual(alternatives(hand), {PROBES[0]: -200})
        self.assertEqual(alternatives(decision_hand("b200b600", ["Ah", "2c"], [], [])), {})

    @unittest.skipUnless(importlib.util.find_spec("phevaluator"), "needs hand evaluator")
    def test_river_counterfactuals_settle_win_loss_and_split(self):
        board = ["2c", "3h", "6d", "8s", "9c"]
        for opponent, share in ((["Qc", "Qh"], 1), (["As", "Ad"], 0), (["Ks", "Kd"], 0.5)):
            with self.subTest(share=share):
                cards = ["Kh", "Kc"]
                checked = decision_hand("b200b600c/kk/kk/k", cards, board, opponent)
                self.assertEqual(alternatives(checked)[PROBES[2]], -600 + share * 1200)
                bet = decision_hand("b200b600c/kk/kk/b1200", cards, board, opponent)
                self.assertAlmostEqual(alternatives(bet)[PROBES[1]], -600 + 0.4 * (share * 3600 - 1200))

    def test_postflop_size_uses_the_pot_before_the_bet(self):
        hand = {"position": "button_sb", "action_history": parse_action("b200c/kb100c/b600f").history}
        sizes = first_bet_sizes([hand])
        self.assertEqual(sizes["hero_flop"]["median_fraction"], 0.25)
        self.assertEqual(sizes["slumbot_turn"]["median_fraction"], 1.0)

    def test_big_blind_experiment_changes_only_the_first_reply_to_a_minopen(self):
        ref = Mock()
        ref.action_logits.return_value = torch.arange(5, dtype=torch.float32)
        samples = [{"position": "button_sb", "hole_cards": ["Jc", "Js"],
                    "action_history": parse_action(history).history,
                    "server_frames": [{"bot_hole_cards": cards}]}
                   for history, cards in (("b200b700", ["Ac", "Ad"]), ("b200f", ["7c", "2s"]))]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "hands.jsonl"
            path.write_text("\n".join(json.dumps(hand) for hand in samples), encoding="utf8")
            counts = teacher_counts([path])
        self.assertEqual(counts[2]["AA"]["raise"], 1)
        policy = BigBlindDefense(ref, counts)

        def logits(history, cards):
            state = parse_action(history)
            return policy.action_logits(information_state(state, state.actor, cards, []))
        strong = logits("b200", ["Ah", "Ac"]).softmax(0)
        weak = logits("b200", ["7h", "2c"]).softmax(0)
        self.assertAlmostEqual(float(strong.sum()), 1, delta=1e-6)
        self.assertEqual(float(strong[1]), 0)
        self.assertGreater(float(strong[4]), float(weak[4]))
        for history in ("", "b250", "b200b600", "b20000"):
            self.assertIs(logits(history, ["Ah", "Ac"]), ref.action_logits.return_value)


if __name__ == "__main__":
    unittest.main()
