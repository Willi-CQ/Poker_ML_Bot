import gzip
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml_scripts"))


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "scipy", "torch", "phevaluator")), "research dependencies")
class FlopOpeningAuditTests(unittest.TestCase):
    def test_known_chip_difference_and_unsupported_block(self):
        from audit_flop_opening import audit
        from slumbot import parse_action

        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with gzip.open(directory / "hands-1.jsonl.gz", "wt", encoding="utf8") as output:
                for index in range(200):
                    # 20/100 checks in the supported block and 5/100 in the unsupported block.
                    check_count = 20 if index < 100 else 5
                    p_check = check_count / 100
                    checked = index % 100 < check_count
                    action = "b200c/kb200f" if checked else "b200c/b100f"
                    decision = {
                        "information_state": {"street": "flop", "history_length": 2, "legal_actions": ["check", "bet"]},
                        "pot_chips": 400, "action_kind": "check" if checked else "bet",
                        "wire_action": "k" if checked else "b100", "raise_to_bounds_chips": [100, 19800],
                        "action_probabilities": {"check": p_check, "bet": 1 - p_check},
                    }
                    hand = {"hand": index + 1, "policy_seed": index, "position": "big_blind",
                            "server_frames": [{"action": action}], "decisions": [decision],
                            "action_history": parse_action(action).history, "winnings_chips": -200 if checked else 200}
                    output.write(json.dumps(hand) + "\n")
            report = audit(directory, 0, 200)
            self.assertEqual(report["opening_opportunities"], 200)
            self.assertEqual(report["flop_minimum_wagers"], 175)
            self.assertEqual(report["supported_opportunities"], 100)
            # In the first block p(check) rises by 0.2 at a cost of 4 BB/check. The second contributes zero.
            self.assertAlmostEqual(report["check_change_bb100"], -40.0)
