import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml_scripts"))


@unittest.skipUnless(importlib.util.find_spec("scipy") and importlib.util.find_spec("phevaluator"), "needs Slumbot dependencies")
class ProspectiveTest(unittest.TestCase):
    @staticmethod
    def folded_hand(number, line="b500c/kk/kk/b1500", hero=("3s","4h"), board=("2c","5d","7s","9h","Jc")):
        from slumbot import POSITIONS, parse_action

        state = parse_action(line)
        chips = -state.spent[state.actor]
        cards = list(hero)
        board = list(board)
        first = {"hole_cards": cards, "board": board, "action": line}
        terminal = {**first, "action": line+"f", "bot_hole_cards": ["Ac","Ad"], "winnings": chips}
        return {"hand": number, "policy_seed": 3499999+number, "hole_cards": cards, "board": board,
                "winnings_chips": chips, "position": POSITIONS[state.actor], "server_frames": [first,terminal],
                "action_history": list(parse_action(line+"f").history),
                "decisions": [{"step": 0, "action_kind": "fold", "wire_action": "f",
                               "action_probabilities": {"fold": .78, "call": .20, "raise": .02}}]}

    def test_export_uses_played_propensity_and_keeps_zero_opportunity_hands_in_their_split(self):
        from run_guarded_5000 import finetuning_row

        for number, split in ((1,"train"), (3000,"train"), (3001,"validation"), (4000,"validation"), (4001,"test"), (5000,"test")):
            with self.subTest(number=number):
                row = finetuning_row(self.folded_hand(number))
                self.assertEqual(row["split"], split)
                spot, = row["spots"]
                self.assertEqual(spot["behavior_probabilities"]["fold"], spot["behavior_fold"])
                self.assertEqual(spot["behavior_fold"], .78)
                self.assertNotIn("parent_fold", spot)
                self.assertEqual(spot["fold_minus_played_bb"], 0)
        row = finetuning_row(self.folded_hand(5000, line="b200", board=()))
        self.assertEqual((row["split"], row["spots"]), ("test", []))

    def test_audit_rejects_revealed_cards_and_misreported_wire_amount(self):
        from run_guarded_5000 import finetuning_row
        from slumbot import parse_action

        hand = self.folded_hand(1)
        hand["server_frames"][0]["bot_hole_cards"] = ["Ac","Ad"]
        with self.assertRaisesRegex(ValueError, "public transcript"):
            finetuning_row(hand)
        hand = self.folded_hand(1, line="", board=())
        hand["decisions"][0].update(action_kind="raise", wire_action="b200")
        terminal = hand["server_frames"][-1]
        terminal.update(action="b2000f", winnings=100)
        hand.update(action_history=list(parse_action("b2000f").history), winnings_chips=100)
        with self.assertRaisesRegex(ValueError, "public transcript"):
            finetuning_row(hand)

    def test_existing_tensor_loader_reads_live_and_augmented_historical_labels(self):
        from run_guarded_5000 import finetuning_row
        from train_loss_replay import Trajectories

        row = finetuning_row(self.folded_hand(1))
        live = Trajectories([row], training=True)
        self.assertEqual(live.gain.item(), 0)
        self.assertAlmostEqual(live.prior_fold.item(), .78)
        row["spots"][0]["parent_fold"] = row["spots"][0].pop("behavior_fold")
        row["training_net_bb"] = -64
        old = Trajectories([row], training=True)
        self.assertEqual(old.gain.item(), 64-row["spots"][0]["spent_bb"])
        self.assertEqual(Trajectories([row]).gain.item(), 0)

    def test_opponent_cards_change_only_the_post_hand_river_label(self):
        from export_poker_research import first_river

        hand = self.folded_hand(17, hero=("Kh","Kc"))
        loss = first_river(hand, "archive", 17)
        hand["server_frames"][-1]["bot_hole_cards"] = ["Qh","Qd"]
        win = first_river(hand, "archive", 17)
        self.assertEqual((loss.pop("share"),win.pop("share")), (0,1))
        self.assertEqual(loss, win)
        self.assertEqual((loss["price"],loss["pot"],loss["line"]), (15,25,"bet"))

    def test_commitment_counts_chips_paid_by_hero_and_excludes_an_uncalled_opponent_bet(self):
        from export_poker_research import first_commitment

        hand = self.folded_hand(42, line="b500c/kk/kk/b6000")
        self.assertIsNone(first_commitment(hand))
        hand["decisions"][0].update(wire_action="c", action_kind="call", information_state={"street":"river"})
        hand["winnings_chips"] = -6500
        self.assertEqual(first_commitment(hand), {"hand":42,"street":"river","move":"call","net_bb":-65})

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "needs paper analysis dependencies")
    def test_first_stop_is_paired_and_scales_by_every_dealt_hand(self):
        module = importlib.util.spec_from_file_location("paper", ROOT / "paper/analysis/rebuild.py")
        paper = importlib.util.module_from_spec(module)
        module.loader.exec_module(paper)
        hands = [{"hand": i+1,"net_bb": -80 if i in (0,900) else 3} for i in range(1000)]
        spots = [{"hand": 1,"street": "flop","gain_bb": 75}, {"hand": 512,"street": "turn","gain_bb": -25}]
        result = paper.first_stop_replay(hands,spots)
        self.assertEqual((result["severe_reached"],result["severe_missed"]), (1,1))
        self.assertEqual((result["better"],result["worse"],result["equal"]), (1,1,0))
        self.assertEqual(result["rate"],1)
        self.assertAlmostEqual(result["streets"]["flop"]["saved"],1.5)
        self.assertAlmostEqual(result["streets"]["turn"]["forgone"],-.5)
        with self.assertRaisesRegex(ValueError, "repeated"):
            paper.first_stop_replay(hands,spots+spots[:1])


if __name__ == "__main__":
    unittest.main()
