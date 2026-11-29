import sys
import unittest
from importlib.util import find_spec
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml_scripts"))


@unittest.skipUnless(all(find_spec(m) for m in ("numpy", "torch", "phevaluator", "scipy")), "needs research dependencies")
class TurnCallCalibrationTests(unittest.TestCase):
    def test_pilot_contrast_recovers_action_gap_at_unequal_sampling_rates(self):
        from audit_small_pot_pilot import contrast_unit
        probs = {"fold": .2, "call": .1, "raise": .7}
        outcomes = {"fold": 0., "call": 8., "raise": -3.}
        forecasts = {"q_call": -2., "q_raise": 4.}
        expected = sum(p * contrast_unit({"move": a, "y": outcomes[a], "b_call": .1, "b_raise": .7}, forecasts)
                       for a, p in probs.items())
        self.assertAlmostEqual(expected, outcomes["raise"] - outcomes["call"])

    def test_only_training_calls_can_change_the_intercept(self):
        from run_call_calibration import offset
        rows = [dict(split=split, move=action, y=y, q_call=2) for split, action, y in
                (("train", "call", 15), ("train", "fold", 0), ("validation", "call", 200), ("test", "call", -200))]
        self.assertEqual(offset(rows), (1., 1))

    def test_call_weighted_error_and_hand_blocks(self):
        from audit_call_calibration import paired_stats
        from scipy.stats import t
        import math
        rows = [dict(move="call", hand=i, old_call_bb=0, q_call=1, y=y) for i, y in ((1,2),(2,4),(101,0))]
        stats = paired_stats(rows, "q_call", 1, 200)
        self.assertAlmostEqual(stats["mse_gain_bb2"], 3.)
        # The block sums of centred call-level scores [3,7,-1] are +4 and -4.
        self.assertAlmostEqual(stats["ci95"][1] - 3., t.ppf(.975, 1) * math.sqrt(2 * 32) / 3)
        self.assertEqual(paired_stats([], "q_call", 501, 2000), {"calls": 0})
        self.assertIsNone(paired_stats(rows[:1], "q_call", 1, 200)["ci95"])
        with self.assertRaises(ValueError):
            paired_stats(rows, "q_call", 501, 2000)

    def test_small_pot_head_uses_native_chips_and_matches_the_standard_cli(self):
        import json
        import torch
        from register_small_turn import SPEC
        from run_call_calibration import MODEL, ORIGINAL, PARENT, SOURCE, read_rows
        from slumbot import information_state, parse_action
        from small_pot_turn import load_continuation_head
        from train_turn_fold import reference, sha
        from turn_continuation_policy import CALL, RAISE
        if not SPEC.is_file():
            self.skipTest("no local experiment checkpoint")
        spec = json.loads(SPEC.read_bytes())
        parent = reference()
        base = load_continuation_head(parent, ORIGINAL, sha(PARENT), MODEL)
        policy = load_continuation_head(parent, SPEC, sha(PARENT), MODEL)
        groups = set()
        for row in read_rows(SOURCE / "cases.csv"):
            small = float(row["pot"]) < 20
            if small in groups:
                continue
            state = parse_action(row["history"])
            info = information_state(state, state.actor, row["hero"].split(), row["board"].split())
            with torch.inference_mode():
                before, after = (p.action_logits(info).softmax(0) for p in (base, policy))
            self.assertAlmostEqual(policy.last["q_call"] - base.last["q_call"], spec["offset_bb"] if small else 0)
            self.assertAlmostEqual(policy.last["q_raise"], base.last["q_raise"])
            self.assertAlmostEqual(float(before[CALL] + before[RAISE]), float(after[CALL] + after[RAISE]), places=6)
            if not small:
                self.assertTrue(torch.equal(before, after))
            groups.add(small)
            if len(groups) == 2:
                break
        self.assertEqual(groups, {True, False})

    def test_forecast_only_preserves_reference_draws_and_settlement(self):
        from evaluate_slumbot import play
        from run_call_calibration import HEAD, MODEL, ORIGINAL, PARENT, read_rows
        from run_equity_observer import TRIAL as previous, read_jsonl
        from small_pot_turn import load_continuation_head
        from train_turn_fold import reference, sha
        if not HEAD.is_file():
            self.skipTest("no fitted call head")
        row = next(r for r in read_rows(ORIGINAL.parent / "historical-cases.csv") if r["split"] == "validation")
        import json
        hand = json.loads((Path(__file__).with_name("fixtures") / "turn-forecast-hand.json").read_bytes())
        self.assertEqual(hand["policy_seed"], int(row["seed"]))

        class RecordedServer:
            def __init__(self):
                self.frames = iter(hand["server_frames"])

            def request(self, endpoint, **payload):
                return next(self.frames)

        parent = reference()
        observer = load_continuation_head(parent, HEAD, sha(PARENT), MODEL)
        replay = play(RecordedServer(), parent, hand["hand"], hand["policy_seed"], turn_observer=observer)
        self.assertEqual(replay["winnings_chips"], hand["winnings_chips"])
        for new, old in zip(replay["decisions"], hand["decisions"], strict=True):
            self.assertEqual(new["action_probabilities"], old["action_probabilities"])
            self.assertEqual(new["wire_action"], old["wire_action"])
        self.assertIn("open_turn_forecast_only", replay["decisions"][int(row["step"])])
