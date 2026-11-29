"""Adapter for the frozen heads-up CFR policy from Gongsta/Poker-AI."""

from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import random
import sys
import threading

from game import BIG_BLIND, SMALL_BLIND


PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPSTREAM_ROOT = PROJECT_ROOT / "third_party" / "gongsta_poker_ai"
UPSTREAM_SOURCE = UPSTREAM_ROOT / "src"
_ABSTRACTION_RANDOM_LOCK = threading.Lock()

_PINNED_FILES = {
    "src/preflop_infoSets_batch_19.joblib":
        "5a8e37c17fdbf3551fa4d593c42c1ac45259255221fc497d8153df9728e11427",
    "src/postflop_infoSets_batch_19.joblib":
        "657704677709a2ada38e33fd88af1424f222060b61ef5cb6d5aa50141e79c01b",
    "kmeans_data/kmeans/flop/kmeans_1719903872_samples=10000_bins=10.joblib":
        "102d8453794c550fd5ea517315ff6a70c408752920fdc29fd0ea9b93c13f6622",
    "kmeans_data/kmeans/turn/kmeans_1719904417_samples=10000_bins=10.joblib":
        "cc2d37eaaff3162392117d37097ca2ddaff6a686b7109a0ac0df4c64a013b82d",
}

_RANK_CODES = {
    1: "A",
    2: "2",
    3: "3",
    4: "4",
    5: "5",
    6: "6",
    7: "7",
    8: "8",
    9: "9",
    10: "T",
    11: "J",
    12: "Q",
    13: "K",
}
_SUIT_CODES = {
    "Hearts": "h",
    "Spades": "s",
    "Diamonds": "d",
    "Clubs": "c",
}
_STREETS = ("preflop", "flop", "turn", "river")
_STREET_BOARD_COUNTS = {"flop": 3, "turn": 1, "river": 1}
_POSTFLOP_EQUITY_BUCKETS = 10


def _verify_pinned_files():
    for relative_path, expected_hash in _PINNED_FILES.items():
        path = UPSTREAM_ROOT / relative_path
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing frozen CFR artifact: {path}. "
                "Restore the pinned third_party/gongsta_poker_ai checkout."
            )

        digest = hashlib.sha256()
        with path.open("rb") as artifact:
            for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected_hash:
            raise RuntimeError(
                f"CFR artifact hash mismatch for {path}; refusing to load it."
            )


class _FrozenGongstaPolicy:
    """Read-only CFR lookup tables plus the upstream history abstraction."""

    def __init__(self):
        if not UPSTREAM_SOURCE.is_dir():
            raise FileNotFoundError(
                f"Missing opponent source at {UPSTREAM_SOURCE}. "
                "Restore the pinned third_party/gongsta_poker_ai checkout."
            )

        # These are pickle-based files. Check the exact upstream artifacts before
        # importing the module that loads the K-Means files or loading the tables.
        _verify_pinned_files()
        source_path = str(UPSTREAM_SOURCE)
        if source_path not in sys.path:
            sys.path.insert(0, source_path)

        previous_directory = Path.cwd()
        try:
            # The upstream abstraction loader uses paths relative to its src dir.
            os.chdir(UPSTREAM_SOURCE)
            try:
                import abstraction
                from aiplayer import CFRAIPlayer
                from joblib import load
                from postflop_holdem import (
                    PostflopHoldemHistory,
                    PostflopHoldemInfoSet,
                )
                from preflop_holdem import (
                    PreflopHoldemHistory,
                    PreflopHoldemInfoSet,
                )
            except ModuleNotFoundError as error:
                raise RuntimeError(
                    "The Gongsta CFR opponent needs its optional packages. "
                    "Install them with: python -m pip install -r requirements-gongsta.txt"
                ) from error

            self._cf_player = object.__new__(CFRAIPlayer)
            # These frozen tables were serialized by an upstream script that
            # defined the infoset classes under __main__. Rebind those legacy
            # pickle names to the pinned source classes only while loading.
            main_module = sys.modules["__main__"]
            legacy_classes = (PreflopHoldemInfoSet, PostflopHoldemInfoSet)
            missing = object()
            previous_aliases = {
                info_set.__name__: getattr(main_module, info_set.__name__, missing)
                for info_set in legacy_classes
            }
            try:
                for info_set in legacy_classes:
                    setattr(main_module, info_set.__name__, info_set)
                self._cf_player.preflop_infosets = load(
                    UPSTREAM_ROOT / "src" / "preflop_infoSets_batch_19.joblib"
                )
                self._cf_player.postflop_infosets = load(
                    UPSTREAM_ROOT / "src" / "postflop_infoSets_batch_19.joblib"
                )
            finally:
                for name, previous in previous_aliases.items():
                    if previous is missing:
                        delattr(main_module, name)
                    else:
                        setattr(main_module, name, previous)
            self._preflop_history = PreflopHoldemHistory
            self._postflop_history = PostflopHoldemHistory
            self._episode_decisions = 0
            self._episode_missing_infosets = 0

            # Postflop keys revisit the same board on later streets. Reuse the
            # original Monte-Carlo cluster for cards already seen in this run.
            postflop_module = sys.modules["postflop_holdem"]

            @lru_cache(maxsize=25_000)
            def cached_predict_cluster(cards):
                # The same cards must get the same cluster on a cache miss,
                # regardless of which checkpoint saw them first.
                with _ABSTRACTION_RANDOM_LOCK:
                    random_state = random.getstate()
                    try:
                        random.seed("".join(cards))
                        # The batch-19 table was trained on ten equity buckets
                        # per street. The upstream runtime defaults to 50
                        # K-means clusters on the flop and turn instead.
                        return abstraction.predict_cluster_fast(
                            list(cards), total_clusters=_POSTFLOP_EQUITY_BUCKETS
                        )
                    finally:
                        random.setstate(random_state)

            postflop_module.predict_cluster = lambda cards: cached_predict_cluster(
                tuple(cards)
            )
        finally:
            os.chdir(previous_directory)

    def _preflop_infoset(self, history):
        abstracted = self._cf_player.perform_preflop_abstraction(
            history, BIG_BLIND=BIG_BLIND,
        )
        key = "".join(self._preflop_history(abstracted).get_infoSet_key())
        return self._cf_player.preflop_infosets.get(key)

    def preflop_action_probability(self, player, opponent, pot, legal, history, action):
        infoset = self._preflop_infoset(_make_upstream_history(player, (), "preflop", history))
        if infoset is None:
            return float(_safe_fallback(legal) == action)

        actions, weights = _strategy_weights(infoset.get_average_strategy())
        # Multiple abstract actions can translate to the same legal chip amount.
        matching_weight = sum(
            weight for abstracted, weight in zip(actions, weights)
            if _translate_action(abstracted, player, opponent, pot, "preflop", legal, history) == action
        )
        return matching_weight / sum(weights)

    def choose(self, player, opponent, pot, board, street, legal, rng, action_history):
        self._episode_decisions += 1
        if rng is None:
            rng = random

        history = _make_upstream_history(player, board, street, action_history)

        if street == "preflop":
            infoset = self._preflop_infoset(history)
        else:
            abstracted = self._cf_player.perform_postflop_abstraction(
                history,
                BIG_BLIND=BIG_BLIND,
            )
            key = self._postflop_history(abstracted).get_infoSet_key_online()
            infoset = self._cf_player.postflop_infosets.get(key)

        if infoset is None:
            self._episode_missing_infosets += 1
            return _safe_fallback(legal)

        strategy = infoset.get_average_strategy()
        abstracted_action = _sample_average_strategy(strategy, rng)
        return _translate_action(
            abstracted_action,
            player,
            opponent,
            pot,
            street,
            legal,
            action_history,
        )

    def begin_hand(self):
        self._episode_decisions = 0
        self._episode_missing_infosets = 0

    def hand_diagnostics(self):
        decisions = self._episode_decisions
        missing = self._episode_missing_infosets
        return {
            "decisions": decisions,
            "missing_infosets": missing,
            "missing_rate": missing / decisions if decisions else 0.0,
        }


@lru_cache(maxsize=1)
def _frozen_policy():
    return _FrozenGongstaPolicy()


def gongsta_cfr_opponent(
    player,
    opponent,
    pot,
    board,
    street,
    legal,
    rng=None,
    action_history=(),
):
    """Play the fixed CFR policy as Player 2; the training agent stays separate."""
    return _frozen_policy().choose(
        player,
        opponent,
        pot,
        board,
        street,
        legal,
        rng,
        action_history,
    )


def begin_gongsta_hand():
    """Reset per-hand lookup counters before a CFR training hand."""
    _frozen_policy().begin_hand()


def gongsta_hand_diagnostics():
    """Return lookup and fallback counts for the hand that just finished."""
    return _frozen_policy().hand_diagnostics()


def gongsta_preflop_action_probability(player, opponent, pot, legal, history, action):
    """Return the chance of a concrete preflop action for a given hole-card pair."""
    return _frozen_policy().preflop_action_probability(
        player, opponent, pot, legal, history, action,
    )


def _make_upstream_history(player, board, street, action_history):
    own_hand = "".join(card_code(card) for card in player["cards"])
    if len(own_hand) != 4:
        raise ValueError("The CFR adapter needs the opponent's two hole cards.")

    # Gongsta numbers the big blind/non-dealer as player 0 and the button as 1.
    history = ["2s2h", "2s2h"]
    own_index = 0 if player["position"] == "big_blind" else 1
    history[own_index] = own_hand

    current_street_index = 0
    for item in action_history:
        item_street_index = _STREETS.index(item["street"])
        while current_street_index < item_street_index:
            current_street_index += 1
            next_street = _STREETS[current_street_index]
            history.extend(
                ("/", _board_segment(board, next_street))
            )
        if item_street_index != current_street_index:
            raise ValueError("Action history streets are out of order.")
        history.append(_upstream_action(item))

    target_street_index = _STREETS.index(street)
    while current_street_index < target_street_index:
        current_street_index += 1
        next_street = _STREETS[current_street_index]
        history.extend(("/", _board_segment(board, next_street)))
    if current_street_index != target_street_index:
        raise ValueError("Current street precedes the action history.")
    return history


def card_code(card):
    suit, rank = card
    try:
        return _RANK_CODES[rank] + _SUIT_CODES[suit]
    except KeyError as error:
        raise ValueError(f"Unsupported card: {card}") from error


def _board_segment(board, street):
    if street == "flop":
        cards = board[:3]
    elif street == "turn":
        cards = board[3:4]
    elif street == "river":
        cards = board[4:5]
    else:
        raise ValueError(f"No public board segment for {street}.")
    expected_count = _STREET_BOARD_COUNTS[street]
    if len(cards) != expected_count:
        raise ValueError(f"Board is incomplete for {street}.")
    return "".join(card_code(card) for card in cards)


def _upstream_action(item):
    kind = item["action_kind"]
    if kind == "check":
        return "k"
    if kind == "call":
        return "c"
    if kind == "fold":
        return "f"
    if kind in ("bet", "raise"):
        return f"b{item['bet_to']}"
    raise ValueError(f"Unsupported action in history: {kind}")


def _strategy_weights(strategy):
    actions = list(strategy)
    weights = [float(strategy[action]) for action in actions]
    if not actions or any(not math.isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError("CFR infoset contains an invalid average strategy.")
    if sum(weights) <= 0:
        raise ValueError("CFR infoset has no average strategy probability mass.")
    return actions, weights


def _sample_average_strategy(strategy, rng):
    actions, weights = _strategy_weights(strategy)
    return rng.choices(actions, weights=weights, k=1)[0]


def _translate_action(abstracted_action, player, opponent, pot, street, legal, history):
    if abstracted_action == "k":
        return ("check",) if "check" in legal else _safe_fallback(legal)
    if abstracted_action == "c":
        return ("call",) if "call" in legal else _safe_fallback(legal)
    if abstracted_action == "f":
        return ("fold",) if "fold" in legal else _safe_fallback(legal)
    if abstracted_action not in ("bMIN", "bMID", "bMAX"):
        raise ValueError(f"Unsupported CFR action: {abstracted_action}")

    bet_kinds = [kind for kind in ("bet", "raise") if kind in legal]
    if not bet_kinds:
        return _safe_fallback(legal)

    street_pot = pot if street == "preflop" else pot - player["bet"] - opponent["bet"]
    player_balance = player["stack"] + player["bet"]
    target = _preferred_bet_target(
        abstracted_action,
        street,
        street_pot,
        player_balance,
    )

    min_raise = _minimum_raise_size(history, street)
    if player["bet"] == opponent["bet"]:
        min_target = player["bet"] + min_raise
    else:
        min_target = opponent["bet"] + min_raise
    max_target = player["bet"] + player["stack"]
    target = min(max(target, min_target), max_target)

    return (bet_kinds[0], target)


def _preferred_bet_target(action, street, street_pot, player_balance):
    if street == "preflop":
        if action == "bMIN":
            return max(BIG_BLIND, int(street_pot))
        if action == "bMID":
            return max(BIG_BLIND, 2 * int(street_pot))
        return player_balance

    prior_streets_pot = max(0, street_pot)
    if action == "bMIN":
        smallest_bet = max(1, int(BIG_BLIND / 2))
        return max(
            BIG_BLIND,
            int((prior_streets_pot / 3) / smallest_bet) * smallest_bet,
        )
    if action == "bMAX":
        return min(prior_streets_pot, player_balance)
    # The upstream postflop strategy has no bMID action.
    return min(prior_streets_pot, player_balance)


def _minimum_raise_size(history, street):
    min_raise = BIG_BLIND
    if street == "preflop":
        street_bets = {"button_sb": SMALL_BLIND, "big_blind": BIG_BLIND}
    else:
        street_bets = {"button_sb": 0, "big_blind": 0}

    for item in history:
        if item["street"] != street:
            continue
        position = item["position"]
        other_position = "big_blind" if position == "button_sb" else "button_sb"
        kind = item["action_kind"]
        bet_to = item["bet_to"]
        if kind in ("bet", "raise"):
            raise_size = bet_to - street_bets[other_position]
            if raise_size > 0:
                min_raise = max(min_raise, raise_size)
        if kind in ("bet", "raise", "call"):
            street_bets[position] = bet_to
    return min_raise


def _safe_fallback(legal):
    for kind in ("check", "call", "fold"):
        if kind in legal:
            return (kind,)
    raise ValueError(f"No safe fallback action for legal actions: {legal}")
