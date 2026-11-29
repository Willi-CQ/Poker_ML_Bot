def Fold(player, pot):
    player["folded"] = True
    return pot

def Check(player, pot):
    return pot

def Call(player, bet_to_match, pot):
    to_call = bet_to_match - player["bet"]
    player["stack"] = player["stack"] - to_call
    player["bet"] = player["bet"] + to_call
    pot = pot + to_call
    return pot

def Bet(player, new_bet, pot):
    paid = new_bet - player["bet"]
    player["stack"] = player["stack"] - paid
    player["bet"] = new_bet
    pot = pot + paid
    return pot

def Raise(player, new_bet, pot):
    paid = new_bet - player["bet"]
    player["stack"] = player["stack"] - paid
    player["bet"] = new_bet
    pot = pot + paid
    return pot
