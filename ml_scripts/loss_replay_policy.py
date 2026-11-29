"""A learned chance to fold before the frozen 200-BB policy continues."""

from math import log1p

import torch
from torch import nn
from torch.nn.functional import logsigmoid

from pot_control_policy import amounts
from agent import PolicyAgent
from decisions import ACTIONS
from slumbot_call_fold import public_cards, uniform_equity


FORMAT = "slumbot-loss-replay-v1"
FEATURES = ("equity", "pot_odds", "log_price", "log_invested", "crosses_40bb", "turn", "river",
            "facing_raise", "button", "flush_cards", "straight_cards", "price_vs_pot")


def decision(info):
    if info.street == "preflop" or "fold" not in info.legal_actions:
        return None
    pot, price = (round(v, 4) for v in amounts(info))
    invested = (pot - price) / 2
    crossing = invested < 20 <= invested + price
    early_pressure = info.street in ("flop", "turn") and price >= 2
    if price <= 0 or not (crossing or early_pressure):
        return None
    hero, board = public_cards(info)
    equity = uniform_equity(hero, board)
    if not ((crossing and equity <= .50) or (early_pressure and equity <= .35)):
        return None
    cards = hero + board
    ranks = {"23456789TJQKA".index(c[0]) + 2 for c in cards}
    if 14 in ranks:
        ranks.add(1)
    max_suit = max(sum(c[1] == suit for c in cards) for suit in "cdhs")
    straight = max(len(ranks.intersection(range(start, start + 5))) for start in range(1, 11))
    return [equity, price / (pot + price), log1p(price) / 5, log1p(invested) / 5,
            float(crossing), float(info.street == "turn"), float(info.street == "river"),
            float(info.action_history[-1]["action_kind"] == "raise"), float(info.position == "button_sb"),
            max_suit / 5, straight / 5, min(4., price / max(.01, pot-price)) / 4]


class FoldGate(nn.Linear):
    def __init__(self):
        super().__init__(len(FEATURES), 1)
        nn.init.zeros_(self.weight)
        nn.init.constant_(self.bias, -2.)


class GuardedGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(len(FEATURES), 12), nn.Tanh(), nn.Linear(12,1))
        self.register_buffer("offset", torch.tensor(0.))

    def forward(self, x):
        return self.net(x) + self.offset


class LossReplayPolicy(PolicyAgent):
    def __init__(self, parent, gate):
        super().__init__(parent.policy_network, parent.all_in_head)
        self.reference, self.gate = parent, gate

    def action_logits(self, info):
        prior = self.reference.action_logits(info)
        x = decision(info)
        if x is None:
            return prior
        log_odds = self.gate(prior.new_tensor(x)).squeeze()
        mixed = prior.log_softmax(0) + logsigmoid(-log_odds)
        fold = ACTIONS.index("fold")
        result = mixed.clone()
        result[fold] = torch.logaddexp(mixed[fold], logsigmoid(log_odds))
        return result


def load_loss_replay(parent, path, parent_sha):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["format"] != FORMAT or saved["parent_sha256"] != parent_sha or saved["features"] != list(FEATURES):
        raise ValueError("Loss-replay head requires its original pot-control checkpoint and feature schema")
    gate = GuardedGate() if saved.get("gate_type") == "guarded" else FoldGate()
    gate.load_state_dict(saved["state_dict"])
    return LossReplayPolicy(parent, gate.eval())
