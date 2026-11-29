"""200 BB decision values for early reraises, preflop shoves and expensive rivers."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from math import log1p
from shutil import rmtree
from uuid import uuid4

import torch
from torch import nn

from evaluate_slumbot_bb_defense import BigBlindDefense
from agent import PolicyAgent
from decisions import ACTIONS
from preflop_all_in import CONTEXT_INDEX
from slumbot import BIG_BLIND, STARTING_STACK
from slumbot_call_fold import public_cards, uniform_equity


# Native raise-to amounts. Restrict preflop intervention to the measured lines.
LINES = {(200, 600): "three_bet", (200, 300, 1800): "four_bet",
         (200, 600, 1000, 5400): "five_bet", (200, 300, 1800, 3300, 20000): "shove_33",
         (200, 600, 1000, 5400, 9800, 20000): "shove_98"}
GROUPS = (*LINES.values(), "river", "ordinary")
STACK_BB = STARTING_STACK / BIG_BLIND
RANKS = "23456789TJQKA"
FORMAT = "synthetic-fold-values-v1"
WIDTH = 13 + len(GROUPS)


@contextmanager
def new_run_directory(destination):
    """Publish all parts together; a failed build can be retried at the same destination."""
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name(destination.name + "-" + uuid4().hex)
    # A normal directory inherits the project's ACL when the finished run is published.
    staging.mkdir()
    try:
        yield staging
        staging.rename(destination)
    finally:
        if staging.exists():
            rmtree(staging)


def scope(info):
    if "fold" in info.legal_actions and "call" in info.legal_actions:
        if info.street == "preflop" and all(a["action_kind"] == "raise" for a in info.action_history):
            return LINES.get(tuple(a["bet_to"] for a in info.action_history), "ordinary")
        if info.street == "river":
            _, stack, _, bet, opponent_bet = info.features[CONTEXT_INDEX:CONTEXT_INDEX + 5]
            if min(stack, opponent_bet - bet) * STACK_BB >= 10 - 1e-6:
                return "river"
    return "ordinary"


def features(info, group, river_equity=None):
    hero, board = public_cards(info)
    hi, lo = sorted([RANKS.index(c[0]) + 2 for c in hero], reverse=True)
    pot_half, stack, other, bet, opp_bet = info.features[CONTEXT_INDEX:CONTEXT_INDEX + 5]
    pot = 2 * pot_half * STACK_BB
    price = min(stack, max(0, opp_bet - bet)) * STACK_BB
    if group == "river" and river_equity is None:
        river_equity = uniform_equity(hero, board)
    return [hi/14, lo/14, float(hi == lo), float(hero[0][1] == hero[1][1]), (hi-lo)/12,
            float(info.position == "button_sb"), log1p(pot)/6, log1p(price)/6,
            price/(pot+price), stack, other, float("raise" in info.legal_actions),
            float(river_equity or 0), *[float(group == g) for g in GROUPS]]


class ActionValues(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(WIDTH, 64), nn.SiLU(), nn.Linear(64, 48),
                                    nn.SiLU(), nn.Linear(48, 3))

    def forward(self, inputs):
        return self.layers(inputs)


def decision_logits(values, can_raise):
    # Each raise plan commits before seeing the opponent's hidden cards.
    best_raise = values[..., 1:].amax(dim=-1).masked_fill(~can_raise, -torch.inf)
    return torch.stack((torch.zeros_like(best_raise), values[..., 0], best_raise), dim=-1) / 0.027


class SyntheticFoldPolicy(PolicyAgent):
    def __init__(self, reference, head):
        super().__init__(reference.policy_network, reference.all_in_head)
        self.reference, self.head = reference, head

    def action_logits(self, info):
        group = scope(info)
        if group == "ordinary":
            return self.reference.action_logits(info)
        inputs = torch.tensor(features(info, group), dtype=torch.float32)
        values = self.head(inputs)
        moves = decision_logits(values, inputs[11].bool())
        logits = values.new_full((len(ACTIONS),), -torch.inf)
        logits[[ACTIONS.index(a) for a in ("fold", "call", "raise")]] = moves
        return logits


def pack_counts(counts):
    line, buckets, classes = counts
    return [dict(line), {k: dict(v) for k, v in buckets.items()}, {k: dict(v) for k, v in classes.items()}]


def load_synthetic_policy(targeted, path, targeted_hash):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["format"] != FORMAT or saved["targeted_sha256"] != targeted_hash:
        raise ValueError("Synthetic head requires the original 200 BB targeted checkpoint")
    line, buckets, classes = saved["bb_counts"]
    reference = BigBlindDefense(targeted, (Counter(line), defaultdict(Counter, {k: Counter(v) for k,v in buckets.items()}),
                                           defaultdict(Counter, {k: Counter(v) for k,v in classes.items()})))
    head = ActionValues()
    head.load_state_dict(saved["state_dict"])
    return SyntheticFoldPolicy(reference, head.eval())
