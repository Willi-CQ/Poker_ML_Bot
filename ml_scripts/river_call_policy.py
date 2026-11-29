"""Apply the river calibration only when hero has called on the turn."""

import json

import numpy as np

from decisions import ACTIONS
from evaluate_policy import PolicyAgent
from river_call_reward import CALL_REDUCTION_CAP, FORMAT, OUTCOMES, PRICE_SCALE_BB, calibrated, reduction
from slumbot_call_fold import public_cards
from slumbot_equity_forecast import EquityForecast
from train_slumbot_targeted import sha
from turn_continuation_policy import native
from turn_fold_policy import transfer_to_fold


def called_turn(history, position):
    return any(a["street"] == "turn" and a["position"] == position and a["action_kind"] == "call"
               for a in history)


class RiverCallPolicy(PolicyAgent):
    def __init__(self, parent, observer, coef):
        super().__init__(parent.policy_network, parent.all_in_head)
        self.parent, self.observer, self.coef = parent, observer, coef
        self.last = None

    def action_logits(self, info):
        original = self.parent.action_logits(info)
        self.last = None
        if info.street != "river" or "call" not in info.legal_actions or not called_turn(info.action_history, info.position):
            return original
        forecast = self.observer.predict(native(info), *public_cards(info))
        prior = [forecast["slumbot"][name] for name in OUTCOMES]
        price, pot = forecast["call_bb"], forecast["pot_bb"]
        probs = calibrated(prior, price, self.coef)
        fraction = float(reduction(probs, pot, price))
        adjusted = transfer_to_fold(original, fraction, 0.)
        call_index = ACTIONS.index("call")
        self.last = {**dict(zip(OUTCOMES, probs.tolist())), "base_equity": forecast["slumbot"]["equity"],
                     "equity": float(probs[0] + .5 * probs[1]), "break_even_equity": price / (pot + price),
                     "base_call": float(original.softmax(0)[call_index]),
                     "candidate_call": float(adjusted.softmax(0)[call_index])}
        return adjusted

    def __call__(self, information_state, rng=None, decision_records=None):
        move = super().__call__(information_state, rng=rng, decision_records=decision_records)
        if self.last is not None and decision_records is not None:
            decision_records[-1]["river_call_forecast"] = self.last.copy()
        return move


def load_river_policy(parent, path, parent_sha, range_path):
    data = json.loads(path.read_bytes())
    coef = np.asarray(data["coef"], dtype=float)
    if (data["format"] != FORMAT or data["parent_sha256"] != parent_sha or data["range_sha256"] != sha(range_path)
            or data["price_scale_bb"] != PRICE_SCALE_BB or data["call_reduction_cap"] != CALL_REDUCTION_CAP
            or coef.shape != (2,) or not np.isfinite(coef).all() or (np.abs(coef) > 6.).any()):
        raise ValueError("River head or frozen dependencies differ")
    return RiverCallPolicy(parent, EquityForecast(json.loads(range_path.read_bytes())), coef)
