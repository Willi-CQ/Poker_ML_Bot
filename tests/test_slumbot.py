import unittest
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "ml_scripts")]

from agent import record_decision
from evaluate_slumbot import play, summarize
from preflop_all_in import breakeven_equity, is_all_in_decision
from slumbot import ProtocolError, information_state, parse_action, to_wire_action


class SlumbotRulesTest(unittest.TestCase):
    def test_blinds_and_initial_raise(self):
        state = parse_action("")
        self.assertEqual((state.actor, state.pot), (1, 150))
        self.assertEqual(state.legal_actions(), ("fold", "call", "raise"))
        self.assertEqual(state.raise_bounds(), (200, 20000))
        self.assertEqual(to_wire_action(state, "raise"), "b200")

    def test_limp_leaves_big_blind_option(self):
        state = parse_action("c")
        self.assertEqual((state.actor, state.bets, state.pot), (0, (100, 100), 200))
        self.assertEqual(state.legal_actions(), ("check", "bet"))
        self.assertEqual(to_wire_action(state, "bet"), "b200")

    def test_odd_native_raise_and_minimum_reraise(self):
        state = parse_action("b251")
        self.assertEqual(state.raise_bounds(), (402, 20000))
        self.assertEqual(to_wire_action(state, "raise"), "b402")
        self.assertEqual(parse_action("b251b402c/").pot, 804)

    def test_collect_each_street_in_the_pot(self):
        state = parse_action("b251c/kb234c/b700")
        self.assertEqual((state.actor, state.street, state.bets), (1, 2, (700, 0)))
        self.assertEqual((state.spent, state.pot), ((1185, 485), 1670))
        self.assertEqual(state.raise_bounds(), (1400, 19515))
        state = parse_action("b251c/kb234c/b700c")
        self.assertEqual((state.actor, state.street, state.bets, state.pot), (0, 3, (0, 0), 2370))

    def test_short_raise_all_in_respects_remaining_stack(self):
        state = parse_action("b19875c/b100")
        self.assertEqual(state.raise_bounds(), (125, 125))
        state = parse_action("b19875c/b100b125")
        self.assertEqual(state.legal_actions(), ("fold", "call"))
        self.assertEqual(parse_action("b19875c/b100b125c//").pot, 40000)

    def test_all_in_features_preserve_pot_odds_and_native_history(self):
        state = parse_action("b200b20000")
        info = information_state(state, 1, ["As", "Kd"], [])
        self.assertTrue(is_all_in_decision(info))
        self.assertEqual(info.starting_hand, "AKo")
        self.assertEqual(info.action_history[-1]["bet_to"], 20000)
        self.assertAlmostEqual(breakeven_equity(info), 19800 / 40000)
        self.assertIsNone(parse_action("b20000c///").actor)

    def test_reject_inconsistent_actions_and_cards(self):
        for action in ("k", "b199", "b251b401", "b200/kk", "b20000b20001", "ck/kf", "c//"):
            with self.subTest(action=action), self.assertRaises(ProtocolError):
                parse_action(action)
        with self.assertRaises(ProtocolError):
            information_state(parse_action(""), 1, ["As", "As"], [])
        with self.assertRaises(ProtocolError):
            information_state(parse_action("ck/"), 0, ["As", "Ks"], [])

    def test_entire_hand_with_server_frames_and_signed_winnings(self):
        class Client:
            def request(self, endpoint, **fields):
                if endpoint == "new_hand":
                    return {"client_pos": 0, "action": "b251", "hole_cards": ["5h", "4h"], "board": []}
                assert fields == {"incr": "f"}
                return {"action": "b251f", "board": [], "winnings": -100}

        class Policy:
            all_in_head = None

            def begin_episode(self, seed):
                self.seed = seed

            def __call__(self, info, decision_records):
                record_decision(info, "fold", decision_records)
                return "fold"

        hand = play(Client(), Policy(), 1, 1700000)
        self.assertEqual((hand["position"], hand["winnings_chips"]), ("big_blind", -100))
        self.assertEqual(hand["decisions"][0]["raise_to_bounds_chips"], (402, 20000))
        self.assertEqual(summarize([hand])["bb_per_100"], -100)


if __name__ == "__main__":
    unittest.main()
