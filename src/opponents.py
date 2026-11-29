"""Simple opponent policies used for controlled training runs."""

from decisions import action_from_kind, randomized_bot
from gongsta_cfr import gongsta_cfr_opponent


def calling_opponent(
    player, opponent, pot, board, street, legal, rng=None, action_history=()
):
    """Checks or calls whenever possible; otherwise takes a legal fallback."""
    for kind in ("check", "call", "fold"):
        if kind in legal:
            return (kind,)

    for kind in ("bet", "raise"):
        if kind in legal:
            return action_from_kind(kind, player, opponent, legal)

    raise ValueError(f"No supported legal action: {legal}")


def folding_opponent(
    player, opponent, pot, board, street, legal, rng=None, action_history=()
):
    """Folds whenever possible; otherwise checks or takes a legal fallback."""
    for kind in ("fold", "check", "call"):
        if kind in legal:
            return (kind,)

    for kind in ("bet", "raise"):
        if kind in legal:
            return action_from_kind(kind, player, opponent, legal)

    raise ValueError(f"No supported legal action: {legal}")


def aggressive_opponent(
    player, opponent, pot, board, street, legal, rng=None, action_history=()
):
    """Bets or raises whenever the game rules allow it."""
    for kind in ("raise", "bet"):
        if kind in legal:
            return action_from_kind(kind, player, opponent, legal)

    for kind in ("call", "check", "fold"):
        if kind in legal:
            return (kind,)

    raise ValueError(f"No supported legal action: {legal}")


OPPONENTS = {
    "random": randomized_bot,
    "calling": calling_opponent,
    "folding": folding_opponent,
    "aggressive": aggressive_opponent,
    "gongsta_cfr": gongsta_cfr_opponent,
}
