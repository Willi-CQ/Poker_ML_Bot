"""Public flop information sets and a two-player restricted opening-game solver."""

from collections import Counter
from functools import lru_cache
from itertools import combinations
from random import Random

import numpy as np
from phevaluator import evaluate_cards

from flop_opening_pilot import SIZE
from slumbot_call_fold import public_cards
from slumbot_equity_forecast import card_ids


DECK = tuple(range(52))
CARDS = tuple(rank + suit for rank in "23456789TJQKA" for suit in "cdhs")
PAIRS = tuple(combinations(DECK, 2))
BUCKETS = 5
BLEND = 0.50


def preflop_class(pair):
    a, b = sorted(pair, reverse=True)
    return (a // 4) * 13 + b // 4 if a // 4 == b // 4 or a % 4 == b % 4 else (b // 4)*13 + a // 4


CLASSES = tuple(map(preflop_class, PAIRS))


def texture(board):
    ranks = {c // 4 for c in board}
    paired = len(ranks) < 3
    connected = min(max(ranks)-min(ranks), max((r+1)%13 for r in ranks)-min((r+1)%13 for r in ranks)) <= 4
    return f"{int(paired)}-{int(connected)}-{len({c%4 for c in board})}"


def sample_pair(rng, cumulative, excluded):
    while True:
        pair = rng.choices(PAIRS, cum_weights=cumulative, k=1)[0]
        if pair[0] not in excluded and pair[1] not in excluded:
            return pair


def canonical(hero, board):
    # Enumerate all suit relabelings implicitly by sorting suit signatures.
    signatures = [(tuple(sorted(c//4 for c in board if c%4 == s)),
                   tuple(sorted(c//4 for c in hero if c%4 == s)), s) for s in range(4)]
    perm = {entry[-1]: i for i, entry in enumerate(sorted(signatures))}
    def encode(cards):
        return tuple(sorted(c//4*4 + perm[c%4] for c in cards))
    return encode(hero), encode(board)


class FlopFeatures:
    def __init__(self, ranges):
        self.ranges = [np.cumsum([weights[k] for k in CLASSES]).tolist() for weights in ranges]
        self.cached_bucket = lru_cache(maxsize=30000)(self._bucket)

    def bucket(self, seat, hand, board):
        return self.cached_bucket(seat, *canonical(hand, board))

    def _bucket(self, seat, hero, board):
        rng = Random(f"flop-equity-v1/{seat}/{hero}/{board}")
        shown = set(hero + board)
        points = 0
        for _ in range(96):
            villain = sample_pair(rng, self.ranges[1-seat], shown)
            pool = [c for c in DECK if c not in shown and c not in villain]
            runout = board + tuple(rng.sample(pool, 2))
            h = evaluate_cards(*hero, *runout)
            v = evaluate_cards(*villain, *runout)
            points += 2*(h < v) + (h == v)
        return min(BUCKETS-1, points * BUCKETS // 192)


def regret_strategy(regret, legal):
    clipped = np.maximum(regret, 0) * legal
    mass = clipped.sum(axis=-1, keepdims=True)
    fallback = legal / legal.sum(axis=-1, keepdims=True)
    return np.divide(clipped, mass, out=np.broadcast_to(fallback, clipped.shape).copy(), where=mass > 0)


def solve(payoffs, response_mass, action_count, iterations=200):
    """Chance-weighted payoffs [BB type, BTN type, BB action, BTN reply].

    BTN follows the fitted action distribution 75% of the time and can adapt on
    the remaining 25%. Later decisions are already included in each terminal value.
    """
    value = payoffs[:, :, :action_count, :]
    legal = np.ones((action_count, 3))
    legal[0, 2] = 0  # after check: check back or bet
    empirical = response_mass[:, :action_count, :] + 0.5 * legal
    empirical /= empirical.sum(axis=-1, keepdims=True)
    hero_regret = np.zeros((BUCKETS, action_count))
    villain_regret = np.zeros((BUCKETS, action_count, 3))
    average = np.zeros_like(hero_regret)
    for t in range(1, iterations + 1):
        hero = regret_strategy(hero_regret, np.ones(action_count))
        rival = 0.75*empirical + 0.25*regret_strategy(villain_regret, legal)
        hero_values = np.einsum("hvab,vab->ha", value, rival)
        opponent_values = -np.einsum("ha,hvab->vab", hero, value)
        hero_regret = np.maximum(0, hero_regret + hero_values - (hero_values*hero).sum(axis=-1, keepdims=True))
        free = regret_strategy(villain_regret, legal)
        villain_regret = np.maximum(0, villain_regret + opponent_values - (opponent_values*free).sum(axis=-1, keepdims=True))
        average += t*hero
    return average / average.sum(axis=-1, keepdims=True)


class Candidates:
    def __init__(self, model):
        self.features = FlopFeatures(model["ranges"])
        self.tables = model["tables"]

    def probabilities(self, variant, seat, hero, board, base_check):
        base = np.array([base_check, 1-base_check, 0.])
        if variant == "A":
            return base
        bucket = self.features.bucket(seat, hero, board)
        by_texture = self.tables[variant]
        table = by_texture.get(texture(board), by_texture["all"])
        learned = np.zeros(len(SIZE))
        learned[:len(table[bucket])] = table[bucket]
        return (1-BLEND)*base + BLEND*learned

    def for_info(self, variant, info, base_check):
        hero, board = map(card_ids, public_cards(info))
        return self.probabilities(variant, 0, hero, board, base_check)
