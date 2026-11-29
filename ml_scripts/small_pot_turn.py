"""An opt-in call calibration restricted to supported small, open turn pots."""

import json
from copy import deepcopy
from math import isfinite

from turn_continuation_policy import TurnContinuation, load_turn_continuation, native
from slumbot import BIG_BLIND

FORMAT = "small-pot-turn-call-v1"
POT_LIMIT = 20.


class SmallPotTurn(TurnContinuation):
    def __init__(self, base, offset):
        super().__init__(base.parent, base.model, base.observer)
        self.baseline_model = base.model
        self.small_model = deepcopy(base.model)
        self.small_model["coef"]["call"][0] += offset

    def action_logits(self, info):
        small = (info.street == "turn" and "raise" in info.legal_actions
                 and native(info).pot < POT_LIMIT * BIG_BLIND)
        self.model = self.small_model if small else self.baseline_model
        return super().action_logits(info)


def load_continuation_head(parent, path, parent_sha, range_path):
    from train_turn_fold import sha
    spec = json.loads(path.read_bytes())
    if spec["format"] != FORMAT:
        return load_turn_continuation(parent, path, parent_sha, range_path)
    baseline = path.parent / spec["baseline_filename"]
    if (baseline.parent.resolve() != path.parent.resolve() or sha(baseline) != spec["baseline_sha256"]
            or spec["pot_below_bb"] != POT_LIMIT or not isfinite(spec["offset_bb"])):
        raise ValueError("Invalid small-pot calibration or baseline")
    return SmallPotTurn(load_turn_continuation(parent, baseline, parent_sha, range_path), spec["offset_bb"])
