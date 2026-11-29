import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest
from importlib.util import find_spec
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml_scripts"))


@unittest.skipUnless(all(find_spec(m) for m in ("numpy", "scipy", "torch", "phevaluator")), "research dependencies")
class ConsistencyTests(unittest.TestCase):
    def test_resume_continues_at_next_unsettled_seed(self):
        import run_river_consistency as run
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            first = {"hand": 1, "policy_seed": run.SEED, "winnings_chips": 100}
            with gzip.open(directory/"hands-00001.jsonl.gz", "wt", encoding="utf8") as stream:
                stream.write(json.dumps(first)+"\n")
            with (patch.object(run, "reference"), patch.object(run, "load_river_policy"),
                  patch.object(run, "SlumbotClient"), patch.object(run, "terminal_payout", return_value=100),
                  patch.object(run, "play", side_effect=lambda _, __, number, seed:
                               dict(first, hand=number, policy_seed=seed)) as play):
                run.collect(directory, 1, 3)
                run.collect(directory, 1, 3)
            self.assertEqual(play.call_count, 2)
            self.assertEqual([(h["hand"], h["policy_seed"]) for h in run.records(directory)],
                             [(i, run.SEED+i-1) for i in (1, 2, 3)])

    def test_block_rates_zero_hands_and_peak_to_trough(self):
        from audit_river_consistency import statistics
        cash = [0.] * 200
        cash[0], cash[99], cash[-1] = 20., -12., -5.
        hands = [{"net_bb": x, "seat": ("big_blind", "button_sb")[i%2], "decisions": 1} for i,x in enumerate(cash)]
        summary, blocks = statistics(hands, [])
        self.assertEqual([b["bb100"] for b in blocks], [8., -5.])
        self.assertEqual(summary["rate"]["bb100"], 1.5)
        self.assertEqual(summary["max_drawdown_bb"], 17.)
        self.assertEqual(summary["drawdown_peak_hand"], 1)
        self.assertEqual(summary["drawdown_trough_hand"], 200)
        self.assertEqual(summary["river"]["matched_vs_parent"]["bb100"], 0.)
