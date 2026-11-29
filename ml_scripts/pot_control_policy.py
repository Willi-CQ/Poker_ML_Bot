"""Public history and conditional action values at native 200 BB."""

from functools import lru_cache
from itertools import combinations
from math import log1p

import numpy as np
import torch
from torch import nn

from evaluate_policy import PROJECT_ROOT
from agent import PolicyAgent
from decisions import ACTIONS
from preflop_all_in import CONTEXT_INDEX
from slumbot_call_fold import DECK, public_cards
from synthetic_fold_policy import STACK_BB


PARENT = PROJECT_ROOT / "evaluations/synthetic-folds-2600010/weighted.pt"
FORMAT = "slumbot-pot-control-v1"
GROUPS = ("check_back", "flat_call", "river_call", "ordinary")
PAIRED_ACTIONS = (("check", "bet"), ("call", "raise"), ("call", "fold"))
CARD_ID = {c: i for i, c in enumerate(DECK)}
PAIRS = np.asarray(list(combinations(range(52), 2)), dtype=np.uint8)


def amounts(info):
    pot, stack, _, bet, opposing = info.features[CONTEXT_INDEX:CONTEXT_INDEX + 5]
    return 2 * pot * STACK_BB, min(stack, max(0, opposing - bet)) * STACK_BB


def group_index(info):
    pot, price = amounts(info)
    if info.street == "river" and price >= 10 - 1e-6 and "call" in info.legal_actions:
        return 2
    if info.street in ("flop", "turn") and pot >= 10 - 1e-6:
        if info.position == "button_sb" and "check" in info.legal_actions and "bet" in info.legal_actions:
            return 0
        if "raise" in info.legal_actions:
            return 1
    return 3


def history_key(info):
    """Line descriptors in the acting player's perspective."""
    pre, last, previous, current = 0, 0, [0, 0], [0, 0]
    for action in info.action_history:
        if action["action_kind"] not in ("raise", "bet"):
            continue
        opponent = int(action["position"] != info.position)
        if action["street"] == "preflop":
            pre += 1
            last = 1 + opponent
        elif action["street"] == info.street:
            current[opponent] += 1
        else:
            previous[opponent] += 1
    pot, price = amounts(info)
    fraction = price / max(pot - price, 1)
    return (min(pre, 3), last, *[min(v, 2) for v in previous + current],
            int(info.position == "button_sb"), int(np.searchsorted((.25, .65, 1.15), fraction)))


@lru_cache(maxsize=128)
def board_table(board):
    """Made-hand percentiles against all legal pairs on this board, before hero blockers."""
    from phevaluator import evaluate_cards

    pairs = PAIRS[~np.isin(PAIRS, board).any(axis=1)]
    visible = [DECK[c] for c in board]
    ranks = np.array([evaluate_cards(DECK[a], DECK[b], *visible) for a, b in pairs])
    sorted_ranks = np.sort(ranks)
    percent = 1 - (sorted_ranks.searchsorted(ranks) + sorted_ranks.searchsorted(ranks, "right")) / (2 * len(ranks))
    lookup = np.zeros((52, 52), dtype=np.float32)
    a, b = pairs.T
    lookup[a,b] = lookup[b,a] = percent
    return pairs, ranks, lookup


def inputs(info, group):
    hero, board = public_cards(info)
    ids = tuple(CARD_ID[c] for c in board)
    strength = board_table(ids)[2][CARD_ID[hero[0]], CARD_ID[hero[1]]]
    pot, price = amounts(info)
    suits = [c[1] for c in hero + board]
    ranks = {("23456789TJQKA".index(c[0]) + 2) for c in hero + board}
    if 14 in ranks:
        ranks.add(1)
    straight = max(len(ranks.intersection(range(start, start + 5))) for start in range(1, 11))
    return [float(strength), price/(pot+price), log1p(pot)/6, log1p(price)/6,
            max(suits.count(s) for s in set(suits))/5, straight/5,
            float(info.street == "turn"), float(info.street == "river"),
            *[float(group == i) for i in range(3)], *history_key(info)]


class Advantage(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(19, 64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 1))


TEMPERATURE = .045


class PotControlPolicy(PolicyAgent):
    def __init__(self, parent, head):
        super().__init__(parent.policy_network, parent.all_in_head)
        self.reference, self.head = parent, head

    def action_logits(self, info):
        prior = self.reference.action_logits(info)
        group = group_index(info)
        if group == 3:
            return prior
        ix = [ACTIONS.index(a) for a in PAIRED_ACTIONS[group]]
        mass = torch.logsumexp(prior[ix], 0)
        advantage = self.head(torch.tensor(inputs(info, group), dtype=torch.float32)).squeeze() / TEMPERATURE
        result = prior.clone()
        result[ix] = mass + torch.stack((advantage, torch.zeros_like(advantage))).log_softmax(0)
        return result


def load_pot_policy(parent, path, parent_hash):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["format"] != FORMAT or saved["parent_sha256"] != parent_hash:
        raise ValueError("Pot-control head requires its frozen synthetic-fold parent")
    model = Advantage()
    model.load_state_dict(saved["state_dict"])
    return PotControlPolicy(parent, model.eval())
