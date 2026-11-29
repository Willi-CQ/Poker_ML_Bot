import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml_scripts"))

from evaluate_slumbot import play
from agent import PolicyAgent
from decisions import make_information_state
from export_slumbot_labels import label_hand
from game import STARTING_STACK as LOCAL_STACK
from policy_network import PokerPolicyNetwork
from slumbot import STARTING_STACK as SLUMBOT_STACK, POSITIONS, decode_card, information_state, parse_action
from slumbot_postflop_policy import PilotPolicy, PostflopHead, postflop_features, postflop_probabilities
from train_slumbot_pilot import collect, compare_test, update_head


class SlumbotPilotTest(unittest.TestCase):
    def test_interleaved_holdout_keeps_assignment_on_resume(self):
        starting, continued = object(), object()
        payouts = [100, 200, 300, 400, 500, 100, 200, 400]

        def play_test_hand(client, policy, hand_number, policy_seed):
            expected_policy = continued if hand_number in (1, 4, 5, 8) else starting
            self.assertIs(policy, expected_policy)
            return {"hand": hand_number, "policy_seed": policy_seed, "winnings_chips": payouts[hand_number - 1]}

        with TemporaryDirectory() as directory, patch("train_slumbot_pilot.play", side_effect=play_test_hand) as play:
            path = Path(directory)
            prefix = collect(None, continued, path, 3, 1, 100, starting)
            hands = collect(None, continued, path, 8, 1, 100, starting)
            self.assertEqual(play.call_count, 8)
            self.assertEqual(hands[:3], prefix)
        self.assertEqual([hand["policy_variant"] for hand in hands], ["continued", "starting", "starting", "continued"] * 2)
        self.assertEqual(compare_test(hands)["continued_minus_starting_bb_per_100"], 150.0)

    def test_history_inputs_resolve_previous_feature_collision(self):
        a, b = [
            information_state(parse_action(line), 0, ["As", "Kd"], ["2s", "7h", "Tc"])
            for line in ("b300c/", "b200b300c/")
        ]
        self.assertEqual(a.features, b.features)
        self.assertNotEqual(postflop_features(a), postflop_features(b))

    def test_local_history_uses_local_chip_units_for_the_frozen_head(self):
        hero, board = ["As", "Kd"], ["2s", "7h", "Tc", "9s", "4d"]
        state = parse_action("b300c/kk/kk/b900")
        seat = state.actor
        native = information_state(state, seat, hero, board)
        scale = LOCAL_STACK / SLUMBOT_STACK
        players = [
            {"position": POSITIONS[index], "stack": int((SLUMBOT_STACK - state.spent[index]) * scale),
             "bet": int(state.bets[index] * scale)}
            for index in range(2)
        ]
        players[seat]["cards"] = list(map(decode_card, hero))
        history = [{**row, "bet_to": int(row["bet_to"] * scale)} for row in state.history]
        local = make_information_state(
            players[seat], players[1 - seat], int(state.pot * scale), list(map(decode_card, board)),
            "river", state.legal_actions(), history,
        )
        self.assertEqual(postflop_features(native), postflop_features(local, LOCAL_STACK))
        self.assertNotEqual(postflop_features(native), postflop_features(local))

    def test_exploration_only_gives_mass_to_legal_actions(self):
        logits = torch.tensor([0.0, float("-inf"), -100.0, float("-inf"), float("-inf")])
        probabilities = postflop_probabilities(logits, torch.zeros_like(logits), 0.1)
        self.assertEqual(probabilities[1::2].tolist(), [0.0, 0.0])
        self.assertEqual(probabilities[-1].item(), 0.0)
        self.assertGreater(probabilities[2].item(), 0.1)
        torch.testing.assert_close(probabilities.sum(), torch.tensor(1.0))

    def test_head_update_leaves_frozen_model_unchanged(self):
        class Client:
            def request(self, endpoint, **fields):
                frame = {
                    "client_pos": 1, "hole_cards": ["As", "9d"],
                    "board": ["Ad", "7c", "5h", "2s", "Kh"],
                    "action": "b300c/kk/kk/b19700",
                }
                if endpoint == "act":
                    action = fields["incr"]
                    frame["action"] += action
                    frame["winnings"] = -300 if action == "f" else -20000
                    frame["bot_hole_cards"] = ["Kc", "Kd"]
                return frame

        torch.set_num_threads(1)
        torch.manual_seed(4)
        base = PolicyAgent(PokerPolicyNetwork())
        pilot = PilotPolicy(base, PostflopHead(), 0.1)
        optimizer = torch.optim.Adam(pilot.head.parameters(), lr=0.003)
        hands = [play(Client(), pilot, index + 1, index) for index in range(24)]
        frozen = {key: value.clone() for key, value in base.policy_network.state_dict().items()}
        old_actor = pilot.head.actor.weight.detach().clone()
        self.assertEqual(update_head(pilot, optimizer, hands, seed=7), 24)
        self.assertFalse(torch.equal(old_actor, pilot.head.actor.weight))
        for key, value in base.policy_network.state_dict().items():
            self.assertTrue(torch.equal(frozen[key], value))

    @unittest.skipUnless(importlib.util.find_spec("phevaluator"), "requires the optional poker evaluator")
    def test_folded_river_still_yields_call_value_without_opponent_cards_in_observation(self):
        board = ["Ad", "7c", "5h", "2s", "Kh"]
        history = "b300c/kk/kk/b19700"
        hand = {
            "hand": 1,
            "policy_seed": 2,
            "action_history": list(parse_action(history + "f").history),
            "server_frames": [
                {"client_pos": 1, "hole_cards": ["As", "9d"], "board": board},
                {"bot_hole_cards": ["Kc", "Kd"]},
            ],
            "decisions": [{
                "step": 0, "information_state": {
                    "street": "river", "legal_actions": ["fold", "call"],
                    "history_length": len(parse_action(history).history),
                },
                "stacks_chips": [0, 19700], "street_bets_chips": [19700, 0], "pot_chips": 20300,
                "action_kind": "fold", "selected_action_probability": 0.2,
            }],
        }
        row = next(label_hand(hand, "fixture"))
        self.assertEqual(row["target"]["call_ev_vs_fold_bb"], -197)
        self.assertEqual(row["target"]["best_of_call_or_fold"], "fold")
        self.assertNotIn("revealed_opponent_cards", row["observation"])


if __name__ == "__main__":
    unittest.main()
