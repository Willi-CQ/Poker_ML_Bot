"""One open-turn intervention: redistribute call and minimum-raise mass at the first wager."""

import json
from math import log1p, tanh

import numpy as np
import torch

from evaluate_policy import PolicyAgent
from decisions import ACTIONS, STREETS
from slumbot import BIG_BLIND, POSITIONS, STARTING_STACK, parse_action
from slumbot_call_fold import public_cards
from slumbot_equity_forecast import EquityForecast

FORMAT = "open-turn-continuation-v1"
FEATURES = ("intercept", "range_equity_centered", "log_pot", "equity_log_pot", "price_fraction",
            "opponent_raise", "button", "range_minus_uniform")
RIDGE = 32.
MIN_PROB = .05
CAP, TEMPERATURE = .5, 10.
CALL, RAISE = ACTIONS.index("call"), ACTIONS.index("raise")


def native(info):
    rounds = [""] * (STREETS.index(info.street) + 1)
    for action in info.action_history:
        move = action["action_kind"]
        token = ("b" + str(action["bet_to"]) if move in ("raise", "bet")
                 else {"call": "c", "check": "k", "fold": "f"}[move])
        rounds[STREETS.index(action["street"])] += token
    return parse_action("/".join(rounds))


def eligible(state, pc, pr):
    if state.street != 2 or state.actor is None or min(pc, pr) < MIN_PROB:
        return False
    bounds = state.raise_bounds()
    if not bounds or bounds[0] == bounds[1] or max(state.bets) - state.bets[state.actor] < 2 * BIG_BLIND:
        return False
    return not any(a["position"] == POSITIONS[state.actor] and a["street"] == "turn"
                   and a["action_kind"] in ("fold", "call", "raise") for a in state.history)


def context(state, forecast):
    seat = state.actor
    price = (max(state.bets) - state.bets[seat]) / BIG_BLIND
    extra = (state.raise_bounds()[0] - state.bets[seat]) / BIG_BLIND
    return {"pot": state.pot / BIG_BLIND, "price": price, "raise_payment": extra,
            "sunk": state.spent[seat] / BIG_BLIND, "equity": forecast["slumbot"]["equity"],
            "uniform": forecast["uniform"]["equity"], "opp_raise": int(state.history[-1]["action_kind"] == "raise"),
            "button": seat}


def design(s):
    eq = 2 * s["equity"] - 1
    log_pot = log1p(s["pot"] / 10.)
    return [1., eq, log_pot, eq * log_pot, s["price"] / (s["pot"] + s["price"]),
            s["opp_raise"], s["button"], s["equity"] - s["uniform"]]


def checkdown(s, action):
    pay = s["price"] if action == "call" else s["raise_payment"]
    return s["equity"] * (s["pot"] + 2 * pay - s["price"]) - pay


def values(s, model):
    x = design(s)
    stack = STARTING_STACK / BIG_BLIND
    return {a: float(np.clip(checkdown(s, a) + np.dot(x, model["coef"][a]),
                             s["sunk"] - stack, s["sunk"] + stack)) for a in ("call", "raise")}


def shift(pc, pr, q):
    return CAP * min(pc, pr) * tanh((q["raise"] - q["call"]) / TEMPERATURE)


class TurnContinuation(PolicyAgent):
    def __init__(self, parent, model, observer, exploration=False):
        super().__init__(parent.policy_network, parent.all_in_head)
        self.parent, self.model, self.observer = parent, model, observer
        self.exploration = exploration
        self.last = None

    def action_logits(self, info):
        self.last = None
        logits = self.parent.action_logits(info)
        if info.street != "turn" or "raise" not in info.legal_actions:
            return logits
        state = native(info)
        p = logits.softmax(0)
        pc, pr = float(p[CALL]), float(p[RAISE])
        if not eligible(state, pc, pr):
            return logits
        hero, board = public_cards(info)
        s = context(state, self.observer.predict(state, hero, board))
        q = values(s, self.model)
        delta = shift(pc, pr, q)
        self.last = {**s, "base_call": pc, "base_raise": pr, "q_call": q["call"], "q_raise": q["raise"],
                     "candidate_call": pc - delta, "candidate_raise": pr + delta}
        p[CALL], p[RAISE] = ((pc + pr) / 2, (pc + pr) / 2) if self.exploration else (pc - delta, pr + delta)
        return p.log()

    def __call__(self, information_state, rng=None, decision_records=None):
        move = super().__call__(information_state, rng=rng, decision_records=decision_records)
        if self.last is not None and decision_records is not None:
            decision_records[-1]["open_turn_values"] = self.last.copy()
        return move


def load_turn_continuation(parent, path, parent_sha, range_path, exploration=False):
    from train_slumbot_targeted import sha
    model = json.loads(path.read_bytes())
    if (model["format"] != FORMAT or model["parent_sha256"] != parent_sha or
            model["range_sha256"] != sha(range_path) or model["features"] != list(FEATURES)
            or (model["min_probability"], model["cap"], model["temperature_bb"]) != (MIN_PROB, CAP, TEMPERATURE)
            or any(np.shape(model["coef"][a]) != (len(FEATURES),) or not np.isfinite(model["coef"][a]).all()
                   for a in ("call", "raise"))):
        raise ValueError("Incompatible continuation model or behavioural reference")
    return TurnContinuation(parent, model, EquityForecast(json.loads(range_path.read_bytes())), exploration)
