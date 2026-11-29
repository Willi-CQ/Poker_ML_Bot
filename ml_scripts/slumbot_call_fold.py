"""A supervised Call-or-Fold adjustment for terminal postflop calls."""

from functools import lru_cache
import hashlib
from itertools import combinations
from random import Random

import torch
from torch import nn
from torch.nn import functional as F

from slumbot_postflop_policy import load_pilot_policy
from agent import PolicyAgent
from decisions import ACTIONS, CARD_SLOT_COUNT, RANKS, SUITS
from preflop_all_in import CONTEXT_INDEX
from slumbot import STARTING_STACK


SUIT_CODES = tuple(suit[0].lower() for suit in SUITS)
CARD_RANKS = "A23456789TJQK"
DECK = tuple(rank + suit for rank in CARD_RANKS for suit in SUIT_CODES)
CALL, FOLD = ACTIONS.index("call"), ACTIONS.index("fold")
FEATURES = (
    "uniform_equity", "pot_odds", "call_price", "river", "shove", "button",
    "opponent_bets_this_street", "opponent_bets_earlier", "hero_bets_this_street",
    "opponent_raised",
)


def applies(info):
    return (
        "call" in info.legal_actions and "fold" in info.legal_actions
        and (info.street == "river" or (
            info.street in ("flop", "turn") and info.features[CONTEXT_INDEX + 2] == 0
        ))
    )


def public_cards(info):
    width = len(SUITS) + len(RANKS)
    cards = []
    for offset in range(0, CARD_SLOT_COUNT * width, width):
        suit_bits = info.features[offset:offset + len(SUITS)]
        ranks = info.features[offset + len(SUITS):offset + width]
        if 1 in suit_bits and 1 in ranks:
            cards.append(CARD_RANKS[ranks.index(1)] + SUIT_CODES[suit_bits.index(1)])
    return tuple(cards[:2]), tuple(cards[2:])


@lru_cache(maxsize=8192)
def uniform_equity(hero, board):
    """Use only public blockers, exact on the river and sampled on earlier streets."""
    from phevaluator import evaluate_cards

    remaining = [card for card in DECK if card not in hero + board]
    if len(board) == 5:
        hero_rank = evaluate_cards(*hero, *board)
        scores = [evaluate_cards(*opponent, *board) for opponent in combinations(remaining, 2)]
        return sum((hero_rank < rank) + 0.5 * (hero_rank == rank) for rank in scores) / len(scores)

    rng = Random(0)
    total = 0.0
    for _ in range(384):
        first, second, *runout = rng.sample(remaining, 7 - len(board))
        hero_rank = evaluate_cards(*hero, *board, *runout)
        other_rank = evaluate_cards(first, second, *board, *runout)
        total += (hero_rank < other_rank) + 0.5 * (hero_rank == other_rank)
    return total / 384


def call_fold_features(info):
    hero, board = public_cards(info)
    suits = {}
    cards = []
    for rank, suit in board + hero:
        if suit not in suits:
            suits[suit] = SUIT_CODES[len(suits)]
        cards.append(rank + suits[suit])
    pot, stack, opponent_stack, bet, opponent_bet = info.features[CONTEXT_INDEX:CONTEXT_INDEX + 5]
    price = min(stack, opponent_bet - bet)
    opponent_current = opponent_earlier = hero_current = 0
    for action in info.action_history:
        if action["action_kind"] not in ("bet", "raise"):
            continue
        if action["position"] == info.position:
            hero_current += action["street"] == info.street
        elif action["street"] == info.street:
            opponent_current += 1
        else:
            opponent_earlier += 1
    return (
        uniform_equity(tuple(sorted(cards[-2:])), tuple(cards[:-2])),
        price / (2 * pot + price),
        price,
        float(info.street == "river"),
        float(opponent_stack == 0),
        float(info.position == "button_sb"),
        min(opponent_current, 8),
        min(opponent_earlier, 8),
        min(hero_current, 8),
        float(info.action_history[-1]["action_kind"] == "raise"),
    )


class CallFoldHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(len(FEATURES)))
        self.register_buffer("scale", torch.ones(len(FEATURES)))
        self.linear = nn.Linear(len(FEATURES), 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, features):
        return self.linear((features - self.center) / self.scale).squeeze(-1)


class CallFoldPolicy(PolicyAgent):
    def __init__(self, base, head):
        super().__init__(base.policy_network, base.all_in_head)
        self.base = base
        self.head = head

    def action_logits(self, info):
        logits = self.base.action_logits(info)
        if not applies(info):
            return logits
        combined = torch.logaddexp(logits[CALL], logits[FOLD])
        odds = logits[CALL] - logits[FOLD] + self.head(logits.new_tensor(call_fold_features(info)))
        result = logits.clone()
        result[CALL] = combined + F.logsigmoid(odds)
        result[FOLD] = combined + F.logsigmoid(-odds)
        return result


def load_call_fold_policy(base_path, postflop_path, call_fold_path, *, history_starting_stack=STARTING_STACK):
    base, metadata = load_pilot_policy(base_path, postflop_path, history_starting_stack=history_starting_stack)
    checkpoint = torch.load(call_fold_path, weights_only=True, map_location="cpu")
    if (
        checkpoint["base_sha256"] != metadata["sha256"]
        or checkpoint["postflop_sha256"] != hashlib.sha256(postflop_path.read_bytes()).hexdigest()
        or checkpoint["features"] != list(FEATURES)
    ):
        raise ValueError("Call-or-Fold head requires its original base, postflop checkpoint and features")
    head = CallFoldHead()
    head.load_state_dict(checkpoint["call_fold_state_dict"])
    head.eval()
    return CallFoldPolicy(base, head), metadata
