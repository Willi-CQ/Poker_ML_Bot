import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"ml_scripts"))


@unittest.skipUnless(importlib.util.find_spec("scipy") and importlib.util.find_spec("phevaluator"),
                     "requires the Slumbot analysis dependencies")
class BatchErrorTests(unittest.TestCase):
    def test_first_commitment_uses_the_public_price_and_all_held_out_hands(self):
        from slumbot import parse_action
        from slumbot_commitment_analysis import can_cross, evaluate

        for line, expected in (("b500c/b1500", True), ("b500c/b1499", False),
                               ("b2000c/b100", False), ("b2000", False)):
            state = parse_action(line)
            price = max(state.bets) - min(state.bets)
            self.assertEqual(can_cross(state, state.actor, price), expected)
        rows = [{"commitment": None} for _ in range(1000)]
        for i, equity, gain in ((0, .2, -3000), (500, .5, 1000), (501, .51, -1000), (502, .1, 0)):
            rows[i] = {"commitment": {"street": "flop", "move": "fold" if gain == 0 else "call",
                                       "uniform_equity": equity, "fold_minus_played": gain}}
        design = {"design": {"holdout_from_hand": 501, "hands": 1000}}
        result = evaluate(rows, design, 250)
        self.assertEqual(result["earlier"]["bb100"], -6)
        self.assertEqual(result["holdout"]["bb100"], 2)
        self.assertEqual(result["holdout"]["all_crossing_opportunities"], 3)
        self.assertEqual(result["holdout"]["target_spots"], 2)
        self.assertEqual(result["holdout"]["breakdown"]["move"]["call"]["fold_minus_played_bb"], 10)

    def test_public_rule_is_selected_on_first_half_even_when_second_half_reverses(self):
        from slumbot_river_subgroups import evaluate

        rows = []
        for i in range(2000):
            button = i%2 == 0
            delta = 100 if button else -100
            if i >= 1000:
                delta = -delta
            spot = {"move":"raise","delta":delta,"tags":{"button" if button else "big_blind"}}
            rows.append({"first_raises":{"lt10bb":spot}})
        result = evaluate(rows,500,None)
        self.assertEqual(result["selected"],"button")
        self.assertEqual(result["holdout_included_raises"],500)
        self.assertEqual(result["holdout_vs_blanket_call"]["bb100"],-50.)
        self.assertEqual(result["holdout_vs_played"]["bb100"],-50.)

    def test_interrupted_collection_resumes_hand_sequence_and_checks_manifest(self):
        import json
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch
        import slumbot_error_batch as batch

        played = []
        def play(client, policy, number, seed):
            if number == 3 and len(played) == 2:
                played.append("interrupted")
                raise ConnectionError("test interruption")
            played.append(number)
            return {"hand":number,"policy_seed":seed}
        with TemporaryDirectory() as tmp, patch.object(batch,"BLOCK",2), patch.object(batch,"sha",return_value="frozen"), \
             patch.object(batch,"frozen_parent"), patch.object(batch,"load_pot_policy"), \
             patch.object(batch,"SlumbotClient"), patch("train_slumbot_pilot.play", side_effect=play):
            args = SimpleNamespace(output=Path(tmp),hands=4,seed=17)
            with self.assertRaises(ConnectionError):
                batch.run(args)
            batch.run(args)
            batch.run(args)
            self.assertEqual(played,[1,2,"interrupted",3,4])
            with (args.output/"block-02/hands.jsonl").open(encoding="utf8") as file:
                self.assertEqual(list(map(json.loads,file)),[{"hand":3,"policy_seed":19},{"hand":4,"policy_seed":20}])
            args.seed += 1
            with self.assertRaises(ValueError):
                batch.run(args)

    def test_odds_tilt_preserves_other_actions_and_prices_the_policy_difference(self):
        from slumbot_error_report import tilt

        probs = {"call":.2,"raise":.5,"fold":.3}
        profit = {"call":200,"raise":-100,"fold":-1000}
        target_call = .7*(4*.2)/(4*.2+.5)
        expected = (target_call-.2)*(profit["call"]-profit["raise"])
        estimates = {m:tilt(probs,m,"call","raise",v) for m,v in profit.items()}
        self.assertAlmostEqual(sum(probs[m]*v[0] for m,v in estimates.items()),expected)
        self.assertEqual(estimates["fold"][0],0)
        self.assertAlmostEqual(estimates["call"][1],target_call-.2)
        self.assertEqual(tilt({"call":0,"raise":0,"fold":1},"fold","call","raise",500),(0,0))

    def test_cheap_river_raise_counterfactual_uses_prior_chips_and_the_real_reply(self):
        from slumbot import parse_action
        from slumbot_error_report import record_hand, price_diagnostics, SMALL_FLAT

        first = "b500c/kk/kk/b400"
        again = first+"b800b5000"
        board = ["2c","5d","7s","9h","Jc"]
        hero = ["Ac","Ad"]
        frames = [{"action":h,"board":board,"hole_cards":hero} for h in (first,again,again+"f")]
        frames[-1]["bot_hole_cards"] = ["Kh","Kd"]
        probabilities = {"call":.25,"raise":.25,"fold":.5}
        hand = {"winnings_chips":-1300, "position":"button_sb", "hole_cards":hero, "board":board,
                "hand":1, "policy_seed":1, "server_frames":frames,
                "action_history":list(parse_action(again+"f").history),
                "decisions":[{"action_kind":"raise","wire_action":"b800","action_probabilities":probabilities},
                             {"action_kind":"fold","wire_action":"f","action_probabilities":probabilities}]}
        row = record_hand(hand)
        self.assertEqual(row["probes"][SMALL_FLAT][0],2200)
        self.assertEqual(row["labels"]["first_matched_40bb"],"under_40bb")
        facts = price_diagnostics([row])
        self.assertEqual(facts["first_raise_opportunity_played_as_raise"]["lt10bb/reply_raise"]["call_minus_raise_net_bb"],22)
        self.assertEqual(facts["first_faced_bet_by_price"]["lt10bb"]["mean_call_vs_fold_bb"],14)

    def test_block_effect_counts_every_dealt_hand(self):
        from slumbot_error_report import probe_stats

        rows = [{"probes":{}} for _ in range(1000)]
        rows[0]["probes"]["experiment"] = (100.,"raise",0.,"")
        result = probe_stats(rows,"experiment",6)
        self.assertEqual(result["reached"],1)
        self.assertAlmostEqual(result["bb100"],.1)
        self.assertEqual(result["halves_bb100"],[.2,0.])

    def test_matched_pot_crossing_keeps_prior_street_payments(self):
        from slumbot import parse_action
        from slumbot_error_report import first_large_pot

        history = parse_action("b200c/b1800c/kk/b2000f").history
        self.assertEqual(first_large_pot(history,"button_sb"),"flop/hero_call")
