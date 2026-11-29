"""Two frozen river repairs with a common public-state and action interface."""

import json
import numpy as np
from overnight_math import FEATURES, OUTCOMES, predict

from evaluate_policy import PolicyAgent
from decisions import ACTIONS
from river_call_policy import called_turn
from river_call_reward import calibrated
from slumbot import POSITIONS
from slumbot_call_fold import public_cards
from turn_continuation_policy import native


FORMAT = "river-closing-repair-v1"
CALL, FOLD = ACTIONS.index("call"), ACTIONS.index("fold")


def public_row(state, hero, board, parent, pc, pf):
    forecast = parent.observer.predict(state, hero, board)
    pot, price = forecast["pot_bb"], forecast["call_bb"]
    prior = np.array([forecast["slumbot"][k] for k in OUTCOMES])
    turn = called_turn(state.history, POSITIONS[state.actor])
    if turn:
        prior = calibrated(prior, price, parent.coef)
    return {"pot": pot, "price": price, "threshold": price/(pot+price), "base_call": pc, "base_fold": pf,
            "facing_raise": int(state.history[-1]["action_kind"] == "raise"), "button": int(state.actor == 1),
            "turn_call": int(turn), "uniform": forecast["uniform"]["equity"], **dict(zip(OUTCOMES, prior.tolist()))}


class OvernightPolicy(PolicyAgent):
    def __init__(self, parent, model):
        super().__init__(parent.policy_network, parent.all_in_head)
        self.parent, self.model, self.last = parent, model, None

    def action_logits(self, info):
        logits = self.parent.action_logits(info)
        self.last = None
        if info.street != "river" or "call" not in info.legal_actions or "fold" not in info.legal_actions:
            return logits
        probs = logits.softmax(0)
        row = public_row(native(info), *public_cards(info), self.parent, float(probs[CALL]), float(probs[FOLD]))
        calls, forecast = predict([row], self.model)
        mass = row["base_call"]+row["base_fold"]
        call = float(np.clip(calls[0], 0., mass))
        self.last = {**row, "candidate_call": call, "kind": self.model["kind"]}
        if forecast is not None:
            self.last["supervised"] = dict(zip(OUTCOMES, forecast[0].tolist()))
        out = probs.clone()
        out[CALL], out[FOLD] = call, mass-call
        return out.log()

    def __call__(self, information_state, rng=None, decision_records=None):
        move = super().__call__(information_state, rng=rng, decision_records=decision_records)
        if self.last is not None and decision_records is not None:
            decision_records[-1]["overnight_repair"] = self.last.copy()
        return move


def load_repair(parent, path, parent_sha, range_sha):
    model = json.loads(path.read_bytes())
    kind = model["kind"]
    coef = np.array(model["coef"])
    expected = (len(FEATURES), 2) if kind == "supervised" else (len(FEATURES),)
    if (model["format"] != FORMAT or model["features"] != list(FEATURES) or model["parent_sha256"] != parent_sha
            or model["range_sha256"] != range_sha
            or kind not in ("penalty", "supervised") or coef.shape != expected or not np.isfinite(coef).all()
            or not 0 < model["strength"] <= 1 or (kind == "supervised" and model["temperature_equity"] <= 0)):
        raise ValueError("Unexpected river repair or parent")
    return OvernightPolicy(parent, model)
