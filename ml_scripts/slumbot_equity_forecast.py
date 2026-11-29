"""Forecast a checkdown from public information; action likelihoods use historical reveals."""

from bisect import bisect_left
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
from random import Random

import numpy as np
from phevaluator import evaluate_cards
from phevaluator.card import Card

from slumbot import BIG_BLIND, BOARD_COUNTS, POSITIONS, STARTING_STACK
from decisions import STREETS

FORMAT = "slumbot-action-range-v1"
OUTCOMES = ("win", "tie", "loss")
ACTION_TYPES = ("fold", "check", "call", "small", "medium", "large", "shove")
SHRINK = 24
SAMPLES_PER_PAIR = 2


def card_ids(cards):
    return tuple(Card.to_id(c) for c in cards)


@lru_cache(maxsize=100000)
def strength(pair, board):
    """Bucket of a candidate opponent holding at the time of an observed action."""
    a, b = pair
    hi, lo = sorted((a // 4, b // 4), reverse=True)
    if not board:
        if hi == lo:
            return hi // 3
        high_band = 3 if hi == 12 else 2 if hi >= 9 else 1 if hi >= 6 else 0
        return 5 + 4 * high_band + 2 * (a % 4 == b % 4) + int(lo >= 8 or hi - lo <= 2)
    rank = evaluate_cards(a, b, *board)
    group = bisect_left((166, 322, 1599, 1609, 2467, 3325, 4270, 5250, 6185, 6700, 7100), rank)
    draw = len(board) < 5 and max(Counter(c % 4 for c in (*pair, *board)).values()) == 4
    return group * 2 + int(draw)


def events(history, seat):
    """Replay public chip movements and yield opponent action contexts in order."""
    spent = [BIG_BLIND, BIG_BLIND // 2]
    bets = spent.copy()
    previous = 0
    for action in history:
        street = STREETS.index(action["street"])
        if street != previous:
            bets = [0, 0]
            previous = street
        actor = POSITIONS.index(action["position"])
        price = max(bets) - bets[actor]
        pot = sum(spent)
        increase = action["bet_to"] - bets[actor]
        if actor == seat:
            band = ("shove" if spent[1 - actor] == STARTING_STACK else
                    "free" if price == 0 else "low" if price / (pot + price) < .25 else "high")
            kind = action["action_kind"]
            if kind in ("bet", "raise"):
                size = (increase - price) / (pot + price)
                kind = ("shove" if spent[actor] + increase == STARTING_STACK else
                        "small" if size < .55 else "medium" if size <= 1.1 else "large")
            yield street, f"{street}/{actor}/{band}", ACTION_TYPES.index(kind)
        spent[actor] += increase
        bets[actor] += increase


def add_observations(counts, hand):
    other = 1 - POSITIONS.index(hand["position"])
    terminal = hand["server_frames"][-1]
    pair = tuple(sorted(card_ids(terminal["bot_hole_cards"])))
    board = card_ids(terminal["board"])
    if len(pair) != 2 or len(set((*pair, *board, *card_ids(hand["hole_cards"])))) != 4 + len(board):
        raise ValueError("Invalid historical reveal")
    for street, context, action in events(hand["action_history"], other):
        bucket = strength(pair, board[:BOARD_COUNTS[street]])
        counts[context].setdefault(str(bucket), [0] * len(ACTION_TYPES))[action] += 1


def lookup(model):
    if model["format"] != FORMAT or model["action_types"] != list(ACTION_TYPES):
        raise ValueError("Incompatible range model")
    table = {}
    for context, entries in model["counts"].items():
        totals = np.sum(list(entries.values()), axis=0) + .5
        prior = totals / totals.sum()
        table[context] = defaultdict(lambda p=prior: p)
        for bucket, counts in entries.items():
            table[context][int(bucket)] = (np.array(counts) + SHRINK * prior) / (sum(counts) + SHRINK)
    return table


def rng_for(*parts):
    msg = json.dumps(parts, separators=(",", ":")).encode()
    return Random(int.from_bytes(sha256(msg).digest()[:8], "big"))


def result(hero, other, board):
    first = evaluate_cards(*hero, *board)
    second = evaluate_cards(*other, *board)
    return 0 if first < second else 2 if first > second else 1


@lru_cache(maxsize=32)
def fields(hero, board):
    remaining = sorted(set(range(52)) - set(hero) - set(board))
    pairs = tuple(combinations(remaining, 2))
    outcomes = np.zeros((len(pairs), 3))
    samples = 1 if len(board) == 5 else SAMPLES_PER_PAIR
    rng = rng_for("public-runouts", hero, board)
    for i, pair in enumerate(pairs):
        if len(board) == 5:
            outcomes[i, result(hero, pair, board)] = 1
        else:
            pool = [v for v in remaining if v not in pair]
            for _ in range(samples):
                runout = (*board, *rng.sample(pool, 5 - len(board)))
                outcomes[i, result(hero, pair, runout)] += 1 / samples
    return pairs, outcomes


@lru_cache(maxsize=96)
def bucket_vector(hero, full_board, street):
    pairs, _ = fields(hero, full_board)
    board = full_board[:BOARD_COUNTS[street]]
    return np.fromiter((strength(pair, board) for pair in pairs), dtype=int, count=len(pairs))


def as_probs(values):
    win, tie, loss = map(float, values)
    return {"win": win, "tie": tie, "loss": loss, "equity": win + .5 * tie}


class EquityForecast:
    def __init__(self, model):
        self.table = lookup(model)

    def predict(self, state, hole_cards, board):
        hero = tuple(sorted(card_ids(hole_cards)))
        board = card_ids(board)
        if (state.actor is None or len(hero) != 2 or len(board) != BOARD_COUNTS[state.street]
                or len(set((*hero, *board))) != len(board) + 2):
            raise ValueError("Expected an active public decision and distinct visible cards")
        pairs, values = fields(hero, board)
        weights = np.ones(len(pairs))
        n = 0
        for street, context, action in events(state.history, 1 - state.actor):
            bucket = bucket_vector(hero, board, street)
            if context in self.table:
                probs = np.array([self.table[context][b][action] for b in range(int(bucket.max()) + 1)])
                weights *= probs[bucket]
            n += 1
        weights /= weights.sum()
        prior = as_probs(values.mean(axis=0))
        forecast = as_probs(weights @ values)
        price = (max(state.bets) - state.bets[state.actor]) / BIG_BLIND
        pot = state.pot / BIG_BLIND
        closing = price > 0 and (state.street == 3 or STARTING_STACK in state.spent)
        ev = forecast["equity"] * (pot + price) - price if closing else None
        return {"uniform": prior, "slumbot": forecast, "opponent_actions": n,
                "effective_combos": float(1 / (weights @ weights)), "legal_combos": len(pairs),
                "pot_bb": pot, "call_bb": price, "break_even_equity": price / (pot + price) if price else None,
                "closing_call": closing, "call_minus_fold_bb": ev}
