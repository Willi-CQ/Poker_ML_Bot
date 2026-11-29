from dataclasses import dataclass

from dealer import Card_distribution, deal_community
from game import BIG_BLIND, SMALL_BLIND
from hand_value import best_hand, hand_name
from player_actions import Bet, Call, Check, Fold, Raise


@dataclass
class BettingState:
    first_player: dict
    second_player: dict
    pot: int
    min_raise: int
    actor_index: int = 0


@dataclass
class HandState:
    betting: BettingState
    deck: list
    board: list
    street: str
    action_history: list


def play_hand(combination, small_blind_player, big_blind_player, decide):
    log = []
    prepare(small_blind_player)
    prepare(big_blind_player)

    pot = 0
    pot = post_blind(small_blind_player, SMALL_BLIND, pot)
    pot = post_blind(big_blind_player, BIG_BLIND, pot)
    state = HandState(
        betting=BettingState(
            first_player=small_blind_player,
            second_player=big_blind_player,
            pot=pot,
            min_raise=BIG_BLIND,
        ),
        deck=combination,
        board=[],
        street="preflop",
        action_history=[],
    )
    log.append("blinds posted, pot " + str(state.betting.pot))

    big_cards, small_cards = Card_distribution(
        small_blind_player["name"],
        big_blind_player["name"],
        state.deck,
    )
    big_blind_player["cards"] = big_cards
    small_blind_player["cards"] = small_cards
    log.append(small_blind_player["name"] + " holds " + format_cards(small_cards))
    log.append(big_blind_player["name"] + " holds " + format_cards(big_cards))

    # preflop the small blind acts first
    state, winner = betting_round(state, decide, log)
    if winner is not None:
        state.betting.pot = award(winner, state.betting.pot, log)
        return result(
            state.betting.first_player,
            state.betting.second_player,
            state.board,
            state.betting.pot,
            winner["name"],
            log,
            state.action_history,
        )

    for street, count in (("flop", 3), ("turn", 1), ("river", 1)):
        reset_bets(
            state.betting.first_player,
            state.betting.second_player,
        )
        state.board.extend(deal_community(state.deck, count))
        state.street = street
        log.append(state.street + " " + format_cards(state.board))
        # a player who is all-in cannot be bet into; the rest of the board is dealt
        if (
            state.betting.first_player["stack"] == 0
            or state.betting.second_player["stack"] == 0
        ):
            log.append(street + " no more betting")
            continue
        # from the flop onward the big blind acts first
        state.betting.actor_index = 1
        state, winner = betting_round(state, decide, log)
        if winner is not None:
            state.betting.pot = award(winner, state.betting.pot, log)
            return result(
                state.betting.first_player,
                state.betting.second_player,
                state.board,
                state.betting.pot,
                winner["name"],
                log,
                state.action_history,
            )

    state.betting.pot, winner_name = showdown(
        state.betting.first_player,
        state.betting.second_player,
        state.board,
        state.betting.pot,
        log,
    )
    return result(
        state.betting.first_player,
        state.betting.second_player,
        state.board,
        state.betting.pot,
        winner_name,
        log,
        state.action_history,
    )

def prepare(player):
    player["bet"] = 0
    player["cards"] = []
    player["folded"] = False
    player["waiting"] = False

def post_blind(player, amount, pot):
    paid = amount
    if paid > player["stack"]:
        paid = player["stack"]
    player["stack"] = player["stack"] - paid
    player["bet"] = player["bet"] + paid
    pot = pot + paid
    return pot

def reset_bets(first, second):
    first["bet"] = 0
    second["bet"] = 0

def betting_round(state, decide, log):
    """Run one betting round using the hand's active state."""
    betting = state.betting
    street = state.street

    betting.min_raise = BIG_BLIND
    betting.first_player["waiting"] = True
    betting.second_player["waiting"] = True

    while betting.first_player["waiting"] or betting.second_player["waiting"]:
        actor_index = betting.actor_index
        if actor_index == 0:
            player = betting.first_player
            opponent = betting.second_player
        else:
            player = betting.second_player
            opponent = betting.first_player

        if player["folded"]:
            return state, opponent
        if opponent["stack"] == 0 and player["bet"] >= opponent["bet"]:
            player["waiting"] = False
            opponent["waiting"] = False
            continue
        if not player["waiting"] or player["stack"] == 0:
            player["waiting"] = False
            betting.actor_index = (betting.actor_index + 1) % 2
            continue

        legal = legal_actions(player, opponent)
        action = decide(
            player,
            opponent,
            betting.pot,
            state.board,
            street,
            legal,
            state.action_history,
        )
        if isinstance(action, str):
            action = (action,)
        if not action_is_legal(player, opponent, action, betting.min_raise):
            raise ValueError(street + ": " + player["name"] + " cannot " + action[0])

        betting = apply_decision(betting, action)
        state.betting = betting

        if actor_index == 0:
            player = betting.first_player
            opponent = betting.second_player
        else:
            player = betting.second_player
            opponent = betting.first_player

        state.action_history.append(
            {
                "street": street,
                "position": player["position"],
                "action_kind": action[0],
                "bet_to": player["bet"],
            }
        )
        log.append(
            street
            + " "
            + player["name"]
            + " "
            + describe(action)
            + ", stack "
            + str(player["stack"])
            + ", bet "
            + str(player["bet"])
            + ", pot "
            + str(betting.pot)
        )
        if player["folded"]:
            opponent = betting.second_player if actor_index == 0 else betting.first_player
            return state, opponent

    betting.pot = return_uncalled(
        betting.first_player,
        betting.second_player,
        betting.pot,
        log,
    )
    state.betting = betting
    return state, None

def legal_actions(player, opponent):
    if player["stack"] == 0:
        return []
    if player["bet"] == opponent["bet"]:
        if opponent["stack"] == 0:
            return ["check"]
        return ["fold", "check", "bet"]
    if opponent["stack"] == 0:
        return ["fold", "call"]

    max_bet = player["bet"] + player["stack"]
    if max_bet <= opponent["bet"]:
        return ["fold", "call"]

    return ["fold", "call", "raise"]

def action_is_legal(player, opponent, action, min_raise):
    kind = action[0]
    if kind not in legal_actions(player, opponent):
        return False
    if kind in ("bet", "raise"):
        new_bet = action[1]
        paid = new_bet - player["bet"]
        all_in = paid == player["stack"]
        if paid <= 0 or paid > player["stack"]:
            return False
        raise_size = new_bet - opponent["bet"]
        return raise_size >= min_raise or all_in
    return True

def apply_decision(state, action):
    """Return a new betting state without changing the supplied state."""
    next_first = state.first_player.copy()
    next_second = state.second_player.copy()

    if state.actor_index == 0:
        next_player = next_first
        next_opponent = next_second
    else:
        next_player = next_second
        next_opponent = next_first

    pot = state.pot
    min_raise = state.min_raise
    kind = action[0]
    if kind == "fold":
        next_pot = Fold(next_player, pot)
        next_min_raise = min_raise
    elif kind == "check":
        next_pot = Check(next_player, pot)
        next_min_raise = min_raise
    elif kind == "call":
        target = next_opponent["bet"]
        if target - next_player["bet"] > next_player["stack"]:
            target = next_player["bet"] + next_player["stack"]
        next_pot = Call(next_player, target, pot)
        next_min_raise = min_raise
    elif kind == "bet":
        new_bet = action[1]
        next_pot = Bet(next_player, new_bet, pot)
        next_min_raise = new_bet - next_opponent["bet"]
    else:
        new_bet = action[1]
        raise_size = new_bet - next_opponent["bet"]
        next_pot = Raise(next_player, new_bet, pot)
        next_min_raise = max(min_raise, raise_size)

    next_player["waiting"] = False
    if kind in ("bet", "raise"):
        next_opponent["waiting"] = True

    return BettingState(
        first_player=next_first,
        second_player=next_second,
        pot=next_pot,
        min_raise=next_min_raise,
        actor_index=(state.actor_index + 1) % 2,
    )

def return_uncalled(first, second, pot, log):
    if first["bet"] == second["bet"]:
        return pot
    if first["bet"] > second["bet"]:
        higher = first
        lower = second
    else:
        higher = second
        lower = first
    extra = higher["bet"] - lower["bet"]
    higher["stack"] = higher["stack"] + extra
    higher["bet"] = lower["bet"]
    pot = pot - extra
    log.append(higher["name"] + " takes back " + str(extra) + ", pot " + str(pot))
    return pot

def showdown(small_blind_player, big_blind_player, board, pot, log):
    small_score = best_hand(small_blind_player["cards"] + board)
    big_score = best_hand(big_blind_player["cards"] + board)
    log.append(small_blind_player["name"] + " shows " + hand_name(small_score))
    log.append(big_blind_player["name"] + " shows " + hand_name(big_score))

    if small_score > big_score:
        pot = award(small_blind_player, pot, log)
        winner = small_blind_player["name"]
    elif big_score > small_score:
        pot = award(big_blind_player, pot, log)
        winner = big_blind_player["name"]
    else:
        # the button is the small blind and receives the leftover chip of an odd pot
        small_share = pot // 2 + pot % 2
        big_share = pot // 2
        small_blind_player["stack"] = small_blind_player["stack"] + small_share
        big_blind_player["stack"] = big_blind_player["stack"] + big_share
        log.append("split pot")
        pot = 0
        winner = "split"
    small_blind_player["bet"] = 0
    big_blind_player["bet"] = 0
    return pot, winner

def award(player, pot, log):
    player["stack"] = player["stack"] + pot
    log.append(player["name"] + " wins " + str(pot))
    player["bet"] = 0
    return 0

def result(small_blind_player, big_blind_player, board, pot, winner, log, action_history):
    return {
        "small_blind": small_blind_player,
        "big_blind": big_blind_player,
        "board": board,
        "pot": pot,
        "winner": winner,
        "log": log,
        "action_history": action_history,
    }

def format_cards(cards):
    names = []
    for card in cards:
        names.append(card[0] + " " + str(card[1]))
    return ", ".join(names)

def describe(action):
    words = {
        "fold": "folds",
        "check": "checks",
        "call": "calls",
    }
    if action[0] in words:
        return words[action[0]]
    if action[0] == "bet":
        return "bets " + str(action[1])
    return "raises to " + str(action[1])
