# create the full deck of cards
card_volume = 52
card_types = ["Hearts", "Spades", "Diamonds", "Clubs"]
# 1 is A, 11 is J, 12 is D, 13 is K
card_numbers = [1,2,3,4,5,6,7,8,9,10,11,12,13]

def deck(card_types, card_numbers):
    combination = []
    for i in card_types:
        for j in card_numbers:
            combination.append((i, j))
    return combination

combination = deck(card_types, card_numbers)
