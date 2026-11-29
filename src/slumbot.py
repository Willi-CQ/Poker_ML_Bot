"""Translate Slumbot's 200 BB protocol without changing the local 100 BB game."""

from dataclasses import dataclass
import re

from decisions import STREETS, make_information_state
from game import STARTING_STACK as MODEL_STACK


SMALL_BLIND = 50
BIG_BLIND = 100
STARTING_STACK = 20_000
POSITIONS = ("big_blind", "button_sb")
BOARD_COUNTS = (0, 3, 4, 5)
SUITS = {"h": "Hearts", "s": "Spades", "d": "Diamonds", "c": "Clubs"}
ACTION_TOKEN = re.compile(r"[kcf]|b[1-9][0-9]*")


class ProtocolError(ValueError):
    pass


@dataclass(frozen=True)
class SlumbotState:
    street: int
    actor: int | None
    bets: tuple
    spent: tuple
    min_raise: int
    history: tuple
    folded: int | None = None

    @property
    def pot(self):
        return sum(self.spent)

    def raise_bounds(self):
        if self.actor is None or STARTING_STACK in self.spent:
            return None
        maximum = self.bets[self.actor] + STARTING_STACK - self.spent[self.actor]
        if maximum <= max(self.bets):
            return None
        return min(maximum, max(self.bets) + self.min_raise), maximum

    def legal_actions(self):
        if self.actor is None:
            return ()
        facing_bet = self.bets[self.actor] < max(self.bets)
        actions = ("fold", "call") if facing_bet else ("check",)
        if self.raise_bounds() is not None:
            actions += ("raise" if facing_bet else "bet",)
        return actions


def parse_action(action):
    """Rebuild the chip ledger and acting seat from a full server action string."""
    rounds = action.split("/")
    if len(rounds) > len(STREETS):
        raise ProtocolError("Too many streets in Slumbot action history")

    spent = [BIG_BLIND, SMALL_BLIND]
    history = []
    all_in_called = False
    for street, text in enumerate(rounds):
        if all_in_called:
            if text:
                raise ProtocolError("Betting continued after an all-in call")
            continue

        bets = spent.copy() if street == 0 else [0, 0]
        actor = 1 if street == 0 else 0
        min_raise = BIG_BLIND
        pending = 2
        offset = 0
        while offset < len(text):
            token = ACTION_TOKEN.match(text, offset)
            if token is None or pending == 0:
                raise ProtocolError(f"Unexpected action on {STREETS[street]} at {offset}")
            offset = token.end()
            code = token.group()
            high = max(bets)
            to_call = high - bets[actor]
            target = bets[actor]
            if code == "f":
                if to_call == 0 or offset != len(text) or street != len(rounds) - 1:
                    raise ProtocolError("Illegal fold or trailing actions after a fold")
                history.append(action_record(street, actor, "fold", target))
                return SlumbotState(street, None, tuple(bets), tuple(spent), min_raise,
                                    tuple(history), folded=actor)
            if code in ("k", "c"):
                if (code == "c") != (to_call > 0):
                    raise ProtocolError("Check or call disagrees with the amount owed")
                kind = "call" if to_call else "check"
                target = high
                pending -= 1
            else:
                kind = "raise" if to_call else "bet"
                target = int(code[1:])
                maximum = bets[actor] + STARTING_STACK - spent[actor]
                minimum = min(maximum, high + min_raise)
                if STARTING_STACK in spent or not max(high + 1, minimum) <= target <= maximum:
                    raise ProtocolError(f"Illegal raise-to amount {target}")
                min_raise = max(min_raise, target - high)
                pending = 1

            spent[actor] += target - bets[actor]
            bets[actor] = target
            history.append(action_record(street, actor, kind, target))
            actor = 1 - actor
            if spent == [STARTING_STACK, STARTING_STACK]:
                all_in_called = True
                pending = 0

        if street < len(rounds) - 1 and pending:
            raise ProtocolError("Street ended with a decision still pending")

    if all_in_called or (street == len(STREETS) - 1 and pending == 0):
        return SlumbotState(street, None, tuple(bets), tuple(spent), min_raise, tuple(history))
    if pending == 0:
        # The final street delimiter can be omitted immediately after a call or check.
        street, actor, bets, min_raise = street + 1, 0, [0, 0], BIG_BLIND
    return SlumbotState(street, actor, tuple(bets), tuple(spent), min_raise, tuple(history))


def action_record(street, actor, kind, target):
    return {
        "street": STREETS[street],
        "position": POSITIONS[actor],
        "action_kind": kind,
        "bet_to": target,
    }


def decode_card(card):
    if len(card) != 2 or card[0] not in "A23456789TJQK" or card[1] not in SUITS:
        raise ProtocolError("Invalid Slumbot card")
    return SUITS[card[1]], "A23456789TJQK".index(card[0]) + 1


def information_state(state, position, hole_cards, board):
    if state.actor is None or state.actor != position:
        raise ProtocolError("Slumbot response is not an active decision for the bot")
    if len(hole_cards) != 2 or len(board) != BOARD_COUNTS[state.street]:
        raise ProtocolError("Card count disagrees with the current street")
    if len(set(hole_cards + board)) != len(hole_cards + board):
        raise ProtocolError("Slumbot dealt duplicate cards")
    cards = [decode_card(card) for card in hole_cards]
    community = [decode_card(card) for card in board]
    scale = MODEL_STACK / STARTING_STACK
    players = [
        {"position": POSITIONS[seat], "stack": (STARTING_STACK - state.spent[seat]) * scale,
         "bet": state.bets[seat] * scale}
        for seat in range(len(POSITIONS))
    ]
    player = {**players[position], "cards": cards}
    return make_information_state(
        player, players[1 - position], state.pot * scale, community, STREETS[state.street],
        state.legal_actions(), state.history,
    )


def to_wire_action(state, action_kind, raise_to=None):
    if action_kind not in state.legal_actions():
        raise ProtocolError(f"Policy returned an illegal action: {action_kind}")
    if action_kind in ("bet", "raise"):
        minimum, maximum = state.raise_bounds()
        target = minimum if raise_to is None else raise_to
        if type(target) is not int or not minimum <= target <= maximum:
            raise ProtocolError("Selected raise-to amount is outside legal bounds")
        return f"b{target}"
    if raise_to is not None:
        raise ProtocolError("Only a bet or raise has a raise-to amount")
    return {"fold": "f", "check": "k", "call": "c"}[action_kind]
