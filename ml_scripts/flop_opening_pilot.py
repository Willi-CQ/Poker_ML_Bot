"""Randomize the first BB flop action after a 2 BB button open and a call."""

from pathlib import Path
from random import Random

from filelock import FileLock
import torch

from run_supervised_confirmation import FIT, HEAD, MODEL, policy
from run_river_consistency import collect_fixed, sha
from agent import record_decision
from decisions import ACTIONS
from evaluate_slumbot_bb_defense import is_min_open


OUT = FIT.parent / "flop-opening-6000000"
PILOT = FIT.parent / "flop-opening-pilot-6100000"
SIZE = (0, 100, 267)
PILOT_N = 600
PILOT_SEED = 6_100_000


def target(info):
    history = info.action_history
    return (info.street == "flop" and info.position == "big_blind" and len(history) == 2
            and is_min_open(history[:1]) and history[1]["position"] == "big_blind"
            and history[1]["action_kind"] == "call" and set(info.legal_actions) == {"check", "bet"})


class OpeningPolicy:
    def __init__(self, strategy=None):
        self.parent = policy()
        self.all_in_head = self.parent.all_in_head
        self.strategy = strategy

    def begin_episode(self, seed):
        self.seed = seed
        self.parent.begin_episode(seed)
        self.draw = Random(f"flop-opening-action/{seed}")

    def __call__(self, info, decision_records=None):
        if not target(info):
            return self.parent(info, decision_records=decision_records)
        original = []
        base_action = self.parent(info, decision_records=original)
        base = original[0]["action_probabilities"]
        probs, mode = (([1/3]*3, "pilot") if self.strategy is None
                       else self.strategy(info, base, self.seed))
        if mode == "A":
            index = int(base_action == "bet")
        else:
            index = self.draw.choices(range(3), weights=probs)[0]
        move = "bet" if index else "check"
        kinds = dict.fromkeys(ACTIONS, 0.)
        kinds.update(check=probs[0], bet=sum(probs[1:]))
        record_decision(info, move, decision_records, kinds)
        if decision_records is not None:
            decision_records[-1]["flop_opening"] = {
                "mode": mode, "base_check": base["check"], "action": index, "probabilities": list(probs),
            }
            if index:
                decision_records[-1]["raise_to_chips"] = SIZE[index]
        return move


def manifest():
    return {"hands": PILOT_N, "first_seed": PILOT_SEED, "parent": sha(FIT/"supervised.json"),
            "parent_input": sha(HEAD), "range": sha(MODEL), "runner": sha(Path(__file__)),
            "design": "Development only. Randomize check, 100 and 267 chips equally at b200c/ in BB. "
                      "Use the frozen supervised reference at every other node. Capture opponent responses, "
                      "terminal chips, assignment and pilot variance. Fresh prospective confirmation has disjoint deals."}


if __name__ == "__main__":
    torch.set_num_threads(1)
    PILOT.mkdir(exist_ok=True)
    with FileLock(str(PILOT/"workflow.lock"), timeout=0):
        collect_fixed(PILOT, 1, PILOT_N, PILOT_N, PILOT_SEED, manifest(), OpeningPolicy)
