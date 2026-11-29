from dataclasses import dataclass
import random

from game import BIG_BLIND, STARTING_STACK

SUITS = ("Hearts", "Spades", "Diamonds", "Clubs")
RANKS = tuple(range(1,14))

def encode_card(card):
    suit, rank = card

    suit_bits = [int(suit == known_suit) for known_suit in SUITS]
    rank_bits = [int(rank == known_rank) for known_rank in RANKS]

    return suit_bits + rank_bits

def encode_cards(player, board):
    slots = player["cards"] + board + [None] * (5 - len(board))
    features = []

    for card in slots:
        if card is None:
            features.extend([0] * 17)
        else:
            features.extend(encode_card(card))

    return features

STREETS = ("preflop", "flop", "turn", "river")
ACTIONS = ("fold", "check", "call", "bet", "raise")


@dataclass(frozen=True)
class InformationState:
    features: tuple
    legal_actions: tuple
    action_history: tuple
    history_length: int
    street: str
    position: str
    starting_hand: str
    starting_hand_bucket: str

def encode_context(player, opponent, pot):
    return [
        pot / (2 * STARTING_STACK),
        player["stack"] / STARTING_STACK,
        opponent["stack"] / STARTING_STACK,
        player["bet"] / STARTING_STACK,
        opponent["bet"] / STARTING_STACK,
    ]

def encode_street(street):
    return [int(street == known_street) for known_street in STREETS]


def encode_legal_actions(legal):
    return [int(action in legal) for action in ACTIONS]

POSITIONS = ("button_sb", "big_blind")

CARD_SLOT_COUNT = 7
CONTEXT_FEATURE_COUNT = 5
FEATURE_COUNT = (
    CARD_SLOT_COUNT * (len(SUITS) + len(RANKS))
    + CONTEXT_FEATURE_COUNT
    + len(STREETS)
    + len(ACTIONS)
    + len(POSITIONS)
)

RANK_NAMES = {
    14: "A",
    13: "K",
    12: "Q",
    11: "J",
    10: "T",
    9: "9",
    8: "8",
    7: "7",
    6: "6",
    5: "5",
    4: "4",
    3: "3",
    2: "2",
}


def starting_hand_details(cards):
    first_rank = 14 if cards[0][1] == 1 else cards[0][1]
    second_rank = 14 if cards[1][1] == 1 else cards[1][1]
    high_rank, low_rank = sorted((first_rank, second_rank), reverse=True)

    if high_rank == low_rank:
        hand_class = RANK_NAMES[high_rank] * 2
        if high_rank >= 11:
            bucket = "premium_pair"
        elif high_rank >= 6:
            bucket = "middle_pair"
        else:
            bucket = "low_pair"
        return hand_class, bucket

    suited = cards[0][0] == cards[1][0]
    suffix = "s" if suited else "o"
    hand_class = RANK_NAMES[high_rank] + RANK_NAMES[low_rank] + suffix
    broadway = high_rank >= 10 and low_rank >= 10
    connected = high_rank - low_rank == 1 or (
        high_rank == 14 and low_rank <= 5
    )

    if suited and broadway:
        bucket = "suited_broadway"
    elif suited and connected:
        bucket = "suited_connector"
    elif suited:
        bucket = "suited_other"
    elif broadway:
        bucket = "offsuit_broadway"
    else:
        bucket = "offsuit_other"

    return hand_class, bucket

def encode_position(player):
    return [
        int(player["position"] == known_position)
        for known_position in POSITIONS
    ]

def encode_state(player, opponent, pot, board, street, legal):
    features = (
        encode_cards(player, board) + encode_context(player, opponent, pot) + encode_street(street) + encode_legal_actions(legal) + encode_position(player))

    if len(features) != FEATURE_COUNT:
        raise ValueError(
            f"encoded state has {len(features)} features; expected {FEATURE_COUNT}"
        )

    return features

def make_information_state(
    player,
    opponent,
    pot,
    board,
    street,
    legal,
    action_history=(),
):
    starting_hand, starting_hand_bucket = starting_hand_details(player["cards"])
    return InformationState(
        features=tuple(encode_state(player, opponent, pot, board, street, legal)),
        legal_actions=tuple(legal),
        action_history=tuple(action_history),
        history_length=len(action_history),
        street=street,
        position=player["position"],
        starting_hand=starting_hand,
        starting_hand_bucket=starting_hand_bucket,
    )

def action_from_kind(kind, player, opponent, legal):
    if kind not in legal:
        raise ValueError(f"{kind} is not allowed: {legal}")

    if kind in ("fold", "check", "call"):
        return (kind,)

    max_bet = player["bet"] + player["stack"]
    min_bet = opponent["bet"] + max(BIG_BLIND, opponent["bet"] - player["bet"])

    new_bet = min(min_bet, max_bet)
    return (kind, new_bet)

def randomized_bot(
    player, opponent, pot, board, street, legal, rng=None, action_history=()
):
    if rng is None:
        rng = random

    kind = rng.choice(legal)

    if kind in ("fold", "check", "call"):
        return (kind,)

    # Bet and raise amounts are the total contribution for this betting round.
    max_bet = player["bet"] + player["stack"]
    min_bet = opponent["bet"] + max(BIG_BLIND, opponent["bet"] - player["bet"])

    # If the stack cannot reach the minimum bet or raise, use an all-in.
    if min_bet > max_bet:
        new_bet = max_bet
    else:
        new_bet = rng.randint(min_bet, max_bet)

    return (kind, new_bet)


def check_or_call(player, opponent, pot, board, street, legal):
    """Temporary decision. The model later replaces this function.

    The arguments are the situation the model will see. This placeholder
    only looks at the legal actions and always stays in the hand.
    """
    if "check" in legal:
        return ("check",)
    if "call" in legal:
        return ("call",)
    return ("fold",)
