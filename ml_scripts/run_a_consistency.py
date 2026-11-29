"""Collect 10,000 new anonymous Slumbot deals with the frozen supervised reference A."""

from pathlib import Path

from filelock import FileLock
import torch

from run_river_consistency import HEAD, MODEL, collect_fixed, sha
from run_supervised_confirmation import FIT, policy


N, SEED, BLOCK = 10_000, 6_500_000, 100
OUT = FIT.parent/"slumbot-a-consistency-6500000"
PROBES = {
    "river_flat": "Replace the first sampled own river raise with a closing call.",
    "river_checkback": "Check behind instead of making an in-position opening river bet after a check.",
    "turn_fold_raise": "Fold at the first sampled own turn raise facing a wager whose call would bring hero's total investment to at least 20 BB.",
    "river_fold_call": "Fold at the first sampled own river call costing at least 50 BB.",
    "flop_value_bet": "At b200c/ as BB, in frozen opening equity bucket 4 and base check probability in [0.1,0.9], "
                      "move half the check probability to the 1 BB bet; importance-weight terminal net profit, zero elsewhere.",
}


def manifest():
    code = Path(__file__).parent
    return {"hands":N,"seed":SEED,"block":BLOCK,"model":"A, supervised river reference, 200 BB, fixed throughout",
            "checkpoint":sha(FIT/"supervised.json"),"parent":sha(HEAD),"range":sha(MODEL),
            "flop_equity_model":sha(OUT.parent/"flop-opening-6000000"/"model.json"),
            "code":{p:sha(code/p) for p in ("run_a_consistency.py","run_river_consistency.py","run_supervised_confirmation.py",
                    "evaluate_slumbot.py","overnight_policy.py","overnight_diagnostics.py","flop_opening_model.py","../src/slumbot.py")},
            "primary":"Observed total net BB / 100 hands; two-sided t99 95% CI using 100 consecutive blocks of 100. "
                      "Fixed sample, no interim selection or parameter updates. Portfolio margin: lower bound > -10. "
                      "Winning claim: lower bound > 0.",
            "stability":"Record ten consecutive 1000-hand rates, first/second halves, seat counts and rates, win/loss/tie, "
                        "positive 100-hand blocks, maximum peak-to-trough drawdown from a zero bankroll.",
            "loss_attribution":"Disjoint matched final pots (<10, 10-<40, 40-<100, >=100 BB), last betting street, seats, and "
                               "street and action first taking both players to >=20 BB invested. Descriptive whole-hand attribution.",
            "counterfactuals":PROBES,"inference":"Each probe stands alone against A with unchanged upstream/downstream strategy. "
                   "Average over all 10000 deals; 99% two-sided t99 block interval for each of five probes (Bonferroni family 95%). "
                   "Use as an improvement candidate only if its lower limit is positive. Never add overlapping effects.",
            "history":"Keep previous 5000-hand supervised deployment and 3000-hand fixed-parent confirmation descriptive and separate."}


if __name__=="__main__":
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    with FileLock(str(OUT/"workflow.lock"),timeout=0):
        collect_fixed(OUT,1,N,N,SEED,manifest(),policy)
