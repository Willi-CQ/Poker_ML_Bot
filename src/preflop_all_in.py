"""Outcome model for the fold-or-call decision against a preflop shove."""

import torch
from torch import nn

from decisions import ACTIONS, CARD_SLOT_COUNT, RANKS, SUITS


CALL_INDEX = ACTIONS.index("call")
FOLD_INDEX = ACTIONS.index("fold")
CARD_FEATURES = len(SUITS) + len(RANKS)
CONTEXT_INDEX = CARD_SLOT_COUNT * CARD_FEATURES


def is_all_in_decision(information):
    if (
        information.street != "preflop"
        or set(information.legal_actions) != {"fold", "call"}
        or not information.action_history
    ):
        return False
    last_action = information.action_history[-1]
    return (
        last_action["position"] != information.position
        and last_action["action_kind"] in ("bet", "raise")
        and information.features[CONTEXT_INDEX + 2] == 0
    )


def history_key(information):
    parts = [information.position]
    parts.extend(
        f"{action['position']},{action['action_kind']},{action['bet_to']}"
        for action in information.action_history
    )
    return "|".join(parts)


def breakeven_equity(information):
    pot, stack, _, committed, opponent_bet = information.features[CONTEXT_INDEX:CONTEXT_INDEX + 5]
    owed = opponent_bet - committed
    call = min(stack, owed)
    # Pot uses two starting stacks as its unit. Individual bets use one.
    return call / (2 * pot + call - (owed - call))


def outcome_features(information):
    encoded = information.features
    first, second = encoded[:CARD_FEATURES], encoded[CARD_FEATURES:2 * CARD_FEATURES]
    ranks = [card[len(SUITS):].index(1) + 1 for card in (first, second)]
    high, low = sorted((14 if rank == 1 else rank for rank in ranks), reverse=True)
    suited = first[:len(SUITS)] == second[:len(SUITS)]
    actions = information.action_history
    return (
        high / 14,
        low / 14,
        float(high == low),
        float(suited),
        (high - low) / 12,
        breakeven_equity(information),
        float(information.position == "button_sb"),
        float(actions[0]["action_kind"] == "call"),
        min(len(actions), 20) / 20,
    )


class AllInOutcomeHead(nn.Module):
    def __init__(self, history_counts):
        super().__init__()
        self.history_counts = history_counts
        self.layers = nn.Sequential(nn.Linear(9, 24), nn.Tanh(), nn.Linear(24, 1))

    def forward(self, features):
        return self.layers(features).squeeze(-1)

    def adjust_logits(self, information, base_logits):
        if not is_all_in_decision(information):
            return base_logits
        observations = self.history_counts.get(history_key(information), 0)
        if observations == 0:
            return base_logits

        features = base_logits.new_tensor(outcome_features(information))
        estimated_equity = self(features).sigmoid()
        call_probability = ((estimated_equity - breakeven_equity(information)) / 0.025).sigmoid()
        # Sparse public lines retain more of the frozen policy.
        weight = observations / (observations + 8)
        base_call = base_logits.softmax(dim=-1)[CALL_INDEX]
        call_probability = weight * call_probability + (1 - weight) * base_call
        logits = torch.full_like(base_logits, float("-inf"))
        logits[CALL_INDEX] = call_probability.log()
        logits[FOLD_INDEX] = (-call_probability).log1p()
        return logits
