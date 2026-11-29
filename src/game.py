# We define the game rules for a heads-up round of two players.

SMALL_BLIND = 1
BIG_BLIND = 2
STARTING_STACK = 200

def player_count():
    players = ["Player 1", "Player 2"]
    return players

def Button(players, rng):
    start_player = rng.choice(players)
    index = players.index(start_player)
    player_order = players[index:] + players[:index]
    return player_order

def Small_Blind(player_order):
    small_blind = player_order[0]
    return small_blind


def Big_Blind(player_order):
    big_blind = player_order[1]
    return big_blind
