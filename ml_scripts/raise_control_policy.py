"""Public first-opportunity substitution of a flat call for a large minimum raise."""

import torch

from evaluate_policy import PolicyAgent
from decisions import ACTIONS
from slumbot import BIG_BLIND, STREETS, parse_action
from slumbot_call_fold import public_cards, uniform_equity

FEATURES = ("intercept", "equity_centered", "is_river", "is_turn", "price_fraction_centered", "facing_raise")
CALL, RAISE = ACTIONS.index("call"), ACTIONS.index("raise")
FORMAT = "first-50bb-raise-to-call-v1"
CAP = .75
TEMPERATURE_BB = 15.


def crossing(state):
    seat = state.actor
    if seat is None or state.street == 0 or "raise" not in state.legal_actions():
        return False
    lo, _ = state.raise_bounds()
    return state.spent[seat] < 50 * BIG_BLIND <= state.spent[seat] + lo - state.bets[seat]


def features(info):
    if info.street == "preflop" or "raise" not in info.legal_actions:
        return None
    rounds = [""] * (STREETS.index(info.street) + 1)
    earlier = []
    for a in info.action_history:
        street = STREETS.index(a["street"])
        move = a["action_kind"]
        if street and a["position"] == info.position and move in ("fold","call","raise"):
            earlier.append("/".join(rounds[:street+1]))
        token = "b" + str(a["bet_to"]) if move in ("bet","raise") else {"check":"k","call":"c","fold":"f"}[move]
        rounds[street] += token
    state = parse_action("/".join(rounds))
    if not crossing(state) or any(crossing(parse_action(line)) for line in earlier):
        return None
    price = max(state.bets) - min(state.bets)
    hero, board = public_cards(info)
    return [1., 2*uniform_equity(hero,board)-1, float(info.street=="river"), float(info.street=="turn"),
            2*price/(state.pot+price)-1, float(info.action_history[-1]["action_kind"]=="raise")]


class RaiseControlPolicy(PolicyAgent):
    def __init__(self, parent, coefficients):
        super().__init__(parent.policy_network, parent.all_in_head)
        self.reference = parent
        self.coefficients = torch.as_tensor(coefficients, dtype=torch.float32)
        if self.coefficients.shape != (len(FEATURES),) or not self.coefficients.isfinite().all():
            raise ValueError("Invalid raise-control coefficients")

    def fraction(self, x):
        return CAP * torch.sigmoid(self.coefficients.dot(self.coefficients.new_tensor(x)) / TEMPERATURE_BB)

    def action_logits(self, info):
        original = self.reference.action_logits(info)
        x = features(info)
        if x is None:
            return original
        logits = original.log_softmax(0)
        probs = logits.exp()
        available = probs[RAISE] if info.street=="river" else torch.minimum(probs[CALL],probs[RAISE])
        delta = available * self.fraction(x)
        if delta == 0:
            return original
        out = logits.clone()
        out[CALL] = (probs[CALL]+delta).log()
        out[RAISE] = (probs[RAISE]-delta).log()
        return out


def load_raise_control(parent, path, parent_sha):
    data = torch.load(path, map_location="cpu",weights_only=True)
    if (data["format"],data["features"],data["parent_sha256"],data["cap"],data["temperature_bb"]) != (
            FORMAT,list(FEATURES),parent_sha,CAP,TEMPERATURE_BB):
        raise ValueError("Raise-control checkpoint or parent differs from the study")
    return RaiseControlPolicy(parent,data["coefficients"])

