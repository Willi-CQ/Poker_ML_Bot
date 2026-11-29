def Mix(combination, rng):
    rng.shuffle(combination)
    return combination

def Card_distribution(small_blind, big_blind, combination):
    cards_small_blind = []
    cards_big_blind = []
    while len(cards_big_blind) < 2:
        chosen = combination.pop(0)
        cards_big_blind.append(chosen)
        chosen = combination.pop(0)
        cards_small_blind.append(chosen)

    return cards_big_blind, cards_small_blind


def deal_community(combination, count):
    # the first card is burned: it leaves the deck and does not enter the board
    combination.pop(0)
    community = []
    while len(community) < count:
        community.append(combination.pop(0))
    return community


