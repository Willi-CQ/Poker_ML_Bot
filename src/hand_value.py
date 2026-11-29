from itertools import combinations


HAND_NAMES = [
    "high card",
    "pair",
    "two pair",
    "three of a kind",
    "straight",
    "flush",
    "full house",
    "four of a kind",
    "straight flush",
    "royal flush",
]


def ace_high(rank):
    if rank == 1:
        return 14
    return rank


def straight_high(ranks):
    unique = sorted(set(ranks))
    if len(unique) != 5:
        return None
    if unique[-1] - unique[0] == 4:
        return unique[-1]
    # ace can close A-2-3-4-5 at the bottom; the straight then ranks as 5-high
    if unique == [2, 3, 4, 5, 14]:
        return 5
    return None


def evaluate_five(cards):
    ranks = sorted([ace_high(card[1]) for card in cards], reverse=True)
    flush = len(set(card[0] for card in cards)) == 1
    high = straight_high(ranks)
    counts = {}
    for rank in ranks:
        counts[rank] = counts.get(rank, 0) + 1
    grouped = sorted(counts.items(), key=lambda item: (item[1], item[0]), reverse=True)

    if flush and high == 14:
        return (9,)
    if flush and high is not None:
        return (8, high)
    if grouped[0][1] == 4:
        return (7, grouped[0][0], grouped[1][0])
    if grouped[0][1] == 3 and grouped[1][1] == 2:
        return (6, grouped[0][0], grouped[1][0])
    if flush:
        return (5,) + tuple(ranks)
    if high is not None:
        return (4, high)
    if grouped[0][1] == 3:
        kickers = [rank for rank, count in grouped[1:]]
        return (3, grouped[0][0]) + tuple(kickers)
    if grouped[0][1] == 2 and grouped[1][1] == 2:
        return (2, grouped[0][0], grouped[1][0], grouped[2][0])
    if grouped[0][1] == 2:
        kickers = [rank for rank, count in grouped[1:]]
        return (1, grouped[0][0]) + tuple(kickers)
    return (0,) + tuple(ranks)


def best_hand(cards):
    best = None
    for five in combinations(cards, 5):
        score = evaluate_five(five)
        if best is None or score > best:
            best = score
    return best


def hand_name(score):
    return HAND_NAMES[score[0]]
