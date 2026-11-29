"""Account for chip results and commitments in blocks of completed hands."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import math

from decisions import POSITIONS, STREETS
from game import BIG_BLIND, SMALL_BLIND, STARTING_STACK


SESSION_HANDS = 256
BETTING_ACTIONS = ("bet", "call", "raise")
BLINDS = {"button_sb": SMALL_BLIND, "big_blind": BIG_BLIND}


@dataclass
class ChipTotals:
    hands: int = 0
    net_chips: int = 0
    won_chips: int = 0
    lost_chips: int = 0
    wins: int = 0
    losses: int = 0
    even: int = 0
    full_stack_losses: int = 0
    full_stack_lost_chips: int = 0

    def add(self, chips):
        self.hands += 1
        self.net_chips += chips
        if chips > 0:
            self.wins += 1
            self.won_chips += chips
        elif chips < 0:
            self.losses += 1
            self.lost_chips -= chips
            if chips == -STARTING_STACK:
                self.full_stack_losses += 1
                self.full_stack_lost_chips -= chips
        else:
            self.even += 1


def lost_chips_by_street(chips, position, history, complete_history):
    """Reconstruct the agent's payments from cumulative street bet targets."""
    if not complete_history or position not in BLINDS:
        return {"unknown": -chips}, None

    paid = {"preflop": BLINDS[position]}
    largest = {"street": "preflop", "action_kind": "blind", "chips": BLINDS[position]}
    for action in history:
        if action.get("position") != position or action.get("action_kind") not in BETTING_ACTIONS:
            continue
        street = action.get("street")
        target = action.get("bet_to")
        if street not in STREETS or type(target) is not int or target < paid.get(street, 0):
            return {"unknown": -chips}, None
        increment = target - paid.get(street, 0)
        paid[street] = target
        if increment > largest["chips"]:
            largest = {"street": street, "action_kind": action["action_kind"], "chips": increment}

    # Never guess how to assign chips if an old or incomplete trace does not reconcile.
    if sum(paid.values()) != -chips:
        return {"unknown": -chips}, None
    return paid, largest


def group_rows(groups):
    return [
        {"label": label, **asdict(totals)}
        for label, totals in sorted(groups.items(), key=lambda pair: (pair[1].net_chips, pair[0]))
    ]


def commitment_pattern(position, history, complete_history):
    if not complete_history or position not in POSITIONS:
        return "unknown"
    last = history[-1] if history else {}
    if (
        last.get("street") == "preflop" and last.get("position") == position
        and last.get("action_kind") == "call" and last.get("bet_to") == STARTING_STACK
    ):
        return "preflop_all_in_call"
    return "other_hands"


class HandSession:
    def __init__(self, number, start_hand):
        self.number = number
        self.start_hand = start_hand
        self.seed_start = None
        self.seed_end = None
        self.totals = ChipTotals()
        self.paid_on_losses = Counter()
        self.breakdown = {
            dimension: defaultdict(ChipTotals)
            for dimension in ("position", "outcome", "betting_street", "starting_hand_bucket", "pattern")
        }
        self.worst_hands = []

    def add(self, seed, chips, position, hand, bucket, history, complete_history, pattern, paid, largest):
        if not self.totals.hands:
            self.seed_start = seed
        self.seed_end = seed
        self.totals.add(chips)
        last = history[-1] if history else {}

        if complete_history and last.get("action_kind") == "fold":
            folding_seat = last.get("position")
            if position in POSITIONS and folding_seat in POSITIONS:
                outcome = "agent_fold" if position == folding_seat else "opponent_fold"
            else:
                outcome = "fold_unknown"
            terminal_street = last.get("street")
            if terminal_street not in STREETS:
                terminal_street = "unknown"
        elif complete_history:
            outcome, terminal_street = "showdown", "river"
        else:
            outcome, terminal_street = "unknown", "unknown"

        betting_street = "unknown"
        if complete_history:
            betting_street = next(
                (action.get("street") for action in reversed(history)
                 if action.get("action_kind") in BETTING_ACTIONS),
                "blinds_only",
            )
            if betting_street not in (*STREETS, "blinds_only"):
                betting_street = "unknown"
        for dimension, label in (
            ("position", position), ("outcome", outcome), ("betting_street", betting_street),
            ("starting_hand_bucket", bucket), ("pattern", pattern),
        ):
            self.breakdown[dimension][label].add(chips)

        if chips < 0:
            self.paid_on_losses.update(paid)
            self.worst_hands.append({
                "seed": seed,
                "position": position,
                "hand": hand,
                "street": terminal_street,
                "outcome": outcome,
                "net_chips": chips,
                "largest_payment": largest,
                "actions": history[-6:],
            })
            self.worst_hands.sort(key=lambda item: item["net_chips"])
            del self.worst_hands[3:]

    def snapshot(self, include_details=True):
        result = {
            **asdict(self.totals),
            "number": self.number,
            "start_hand": self.start_hand,
            "end_hand": self.start_hand + self.totals.hands - 1,
            "seed_start": self.seed_start,
            "seed_end": self.seed_end,
            "paid_on_losses": dict(self.paid_on_losses),
        }
        if include_details:
            result["breakdown"] = {dimension: group_rows(groups) for dimension, groups in self.breakdown.items()}
            result["worst_hands"] = self.worst_hands
        return result


class LossSessions:
    def __init__(self, session_hands=SESSION_HANDS):
        if session_hands < 1:
            raise ValueError("A session needs at least one hand.")
        self.session_hands = session_hands
        self.totals = ChipTotals()
        self.paid_on_losses = Counter()
        self.pattern = defaultdict(ChipTotals)
        self.sessions = []

    def add(self, seed, chips, position, hand, bucket, history, complete_history=True):
        if self.totals.hands % self.session_hands == 0:
            self.sessions.append(HandSession(len(self.sessions) + 1, self.totals.hands + 1))
        paid, largest = ({}, None)
        if chips < 0:
            paid, largest = lost_chips_by_street(chips, position, history, complete_history)
            self.paid_on_losses.update(paid)
        pattern = commitment_pattern(position, history, complete_history)
        self.pattern[pattern].add(chips)
        self.sessions[-1].add(seed, chips, position, hand, bucket, history, complete_history, pattern, paid, largest)
        self.totals.add(chips)

    def add_rollout(self, episode):
        reward = episode.get("reward")
        if type(reward) not in (int, float) or not math.isfinite(reward):
            return
        raw_history = episode.get("action_history")
        history = [item for item in raw_history if isinstance(item, dict)] if isinstance(raw_history, list) else []
        complete_history = (
            bool(history) and len(history) == len(raw_history) and episode.get("schema_version") in (1, 2, 3)
        )
        decisions = episode.get("decisions")
        decision = next((item for item in decisions if isinstance(item, dict)), {}) if isinstance(decisions, list) else {}
        state = decision.get("information_state")
        if not isinstance(state, dict):
            state = {}
        position = state.get("position")
        if position not in POSITIONS and complete_history:
            # v1 stored the trace offset but did not store the seat in the decision.
            offset = state.get("history_length")
            if type(offset) is int and 0 <= offset < len(history):
                action = history[offset]
                if action.get("action_kind") == decision.get("action_kind"):
                    position = action.get("position")
            # An opening opponent fold can end the hand before the agent acts.
            if decisions == [] and len(history) == 1 and reward > 0:
                action = history[0]
                if action.get("action_kind") == "fold" and action.get("position") in POSITIONS:
                    position = next(seat for seat in POSITIONS if seat != action["position"])
        if position not in POSITIONS:
            position = "unknown"
        hand = state.get("starting_hand")
        bucket = state.get("starting_hand_bucket")
        self.add(episode.get("seed"), round(reward * STARTING_STACK), position,
                 hand if isinstance(hand, str) and hand else "unknown",
                 bucket if isinstance(bucket, str) and bucket else "unknown", history, complete_history)

    def summary(self):
        return {
            **asdict(self.totals),
            "paid_on_losses": dict(self.paid_on_losses),
            "pattern": group_rows(self.pattern),
        }

    def snapshot(self):
        return {"summary": self.summary(), "sessions": [session.snapshot() for session in self.sessions]}
