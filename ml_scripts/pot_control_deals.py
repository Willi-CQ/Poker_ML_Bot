"""Draw full decks from line-conditioned opponents and price two postflop decisions."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from phevaluator import evaluate_cards

from evaluate_policy import PROJECT_ROOT
from pot_control_policy import CARD_ID, GROUPS, PAIRS, board_table, group_index, history_key, inputs
from slumbot import BIG_BLIND, BOARD_COUNTS, information_state
from slumbot_call_fold import DECK
from synthetic_fold_deals import parsed, source_split
from synthetic_fold_policy import new_run_directory, STACK_BB
from train_slumbot_targeted import sha


def fitted_ranges(paths):
    templates, rows = defaultdict(list), defaultdict(list)
    for path in paths:
        for line in path.read_text(encoding="utf8").splitlines():
            hand = json.loads(line)
            villain = [CARD_ID[c] for c in hand["server_frames"][-1]["bot_hole_cards"]]
            for frame, move in zip(hand["server_frames"][:-1], hand["decisions"], strict=True):
                if move["information_state"]["street"] == "preflop":
                    continue
                state = parsed(frame["action"])
                info = information_state(state, state.actor, frame["hole_cards"], frame["board"])
                group = group_index(info)
                if group == 3:
                    continue
                templates[group].append(frame["action"])
                response, fraction, weight = 1, 0, 1
                if group < 2:
                    if move["action_kind"] != ("bet", "raise")[group]:
                        continue
                    reply = hand["action_history"][info.history_length + 1]
                    response = {"fold": 0, "call": 1, "raise": 2}[reply["action_kind"]]
                    if response == 2:
                        raised = parsed(frame["action"] + move["wire_action"])
                        fraction = (reply["bet_to"] - max(raised.bets)) / (raised.pot + max(raised.bets) - min(raised.bets))
                    weight = 1 / move["selected_action_probability"]
                board = tuple(CARD_ID[c] for c in frame["board"])
                strength = board_table(board)[2][tuple(villain)]
                rows[group, state.street].append((*history_key(info), min(9, int(10*strength)), response, fraction, weight))
    return templates, {key: np.array(value) for key, value in rows.items()}


def opponent_weights(table, key):
    distance = np.abs(table[:, :8] - key) @ np.array([1.1,.9,.7,.7,.9,.9,.4,.7])
    local = np.exp(-distance) * table[:, 11]
    base = table[:, 11] / table[:, 11].sum()
    return (local + 8 * base) / (local.sum() + 8)


def paired_history(history):
    preflop, suffix = history.split("/", 1)
    matched = parsed(preflop).spent[0]
    if matched < 300:
        return None
    return (f"b{matched}c/{suffix}", f"b200b{matched}c/{suffix}")


def complete_decks(rng, hero, board, opponents):
    count = len(opponents)
    prefix = np.column_stack((np.tile(hero, (count, 1)), opponents, np.tile(board, (count, 1))))
    keys = rng.random((count, 52))
    np.put_along_axis(keys, prefix, 2., axis=1)
    remainder = np.argsort(keys, axis=1)[:, :52-prefix.shape[1]]
    return np.column_stack((prefix, remainder)).astype(np.uint8)


def payoffs(state, group, share, response, fraction):
    """Columns are the first action and the alternative, folding/calling any further raise."""
    seat = state.actor
    sunk = state.spent[seat]/BIG_BLIND
    matched = state.spent[1-seat]/BIG_BLIND
    passive = sunk + (2*share - 1)*matched
    if group == 2:
        return np.column_stack((passive, np.zeros(len(share)), np.zeros(len(share))))
    target = state.raise_bounds()[0]
    raised = sunk + (target - state.bets[seat])/BIG_BLIND
    increment = max(target - max(state.bets), BIG_BLIND)/BIG_BLIND
    reraised = np.minimum(STACK_BB, raised + np.maximum(increment, np.rint(fraction*2*raised*BIG_BLIND)/BIG_BLIND))
    called = sunk + (2*share - 1)*raised
    after = np.where(response == 0, state.pot/BIG_BLIND, called)
    facing = (response == 2) & (raised < STACK_BB)
    return np.column_stack((passive, np.where(facing, sunk-raised, after),
                            np.where(facing, sunk + (2*share-1)*reraised, after)))


def split(path, ranges, n, k, seed, used):
    rng = np.random.default_rng(seed)
    templates, donor_tables = ranges
    pairable = [h for h in templates[2] if paired_history(h) is not None]
    deck = np.empty((n,k,52), dtype=np.uint8)
    values = np.zeros((n,k,3), dtype=np.float32)
    x = np.zeros((n,19), dtype=np.float32)
    scale = np.ones(n, dtype=np.float32)
    groups, lines, pair_ids = [], [], []
    i = 0
    while i < n:
        group = rng.choice(4, p=[.22,.26,.40,.12])
        paired = group == 2 and i+1 < n and rng.random() < .60
        options = pairable if paired else (("", "b200", "b200c/k") if group == 3 else templates[group])
        history = options[rng.integers(len(options))]
        histories = paired_history(history) if paired else (history,)
        first = parsed(histories[0])
        visible = BOARD_COUNTS[first.street]
        while True:
            board = tuple(map(int, rng.choice(52, visible, replace=False)))
            key = tuple(sorted(board))
            if not visible or key not in used:
                used.add(key)
                break
        possible = np.setdiff1d(np.arange(52), board)
        hero = rng.choice(possible, 2, replace=False).astype(int)
        if visible >= 3:
            pairs, _, strengths = board_table(board)
        else:
            pairs = PAIRS
        allowed = pairs[~np.isin(pairs, hero).any(axis=1)]
        if group != 3:
            buckets = np.minimum(9, (10*strengths[allowed[:,0],allowed[:,1]]).astype(int))
        pair_id = i if paired else -1
        for history in histories:
            state = parsed(history)
            info = information_state(state, state.actor, [DECK[c] for c in hero], [DECK[c] for c in board])
            if group_index(info) != group:
                raise ValueError(f"Wrong decision group at {history}")
            if group == 3:
                opp = allowed[rng.integers(len(allowed), size=k)]
            else:
                table = donor_tables[group, state.street]
                prob = opponent_weights(table, history_key(info))
                draws = table[rng.choice(len(table), size=k, p=prob)]
                opp = np.empty((k,2), dtype=int)
                for bucket in np.unique(draws[:,8]):
                    mask = draws[:,8] == bucket
                    distances = np.abs(buckets - bucket)
                    choices = allowed[distances == distances.min()]
                    opp[mask] = choices[rng.integers(len(choices), size=mask.sum())]
            deals = complete_decks(rng, hero, np.array(board,dtype=int), opp)
            deck[i] = deals
            if group != 3:
                x[i] = inputs(info, group)
                scale[i] = (state.pot + max(state.bets) - min(state.bets))/BIG_BLIND
                if visible == 5:
                    from_ranks = {tuple(p): r for p,r in zip(pairs, board_table(board)[1])}
                    mine = from_ranks[tuple(sorted(hero))]
                    theirs = np.array([from_ranks[tuple(p)] for p in opp])
                else:
                    mine = np.empty(k, dtype=int)
                    theirs = np.empty(k, dtype=int)
                    for j, cards in enumerate(deals[:, :9]):
                        public = [DECK[c] for c in cards[4:]]
                        mine[j] = evaluate_cards(DECK[hero[0]], DECK[hero[1]], *public)
                        theirs[j] = evaluate_cards(DECK[opp[j,0]], DECK[opp[j,1]], *public)
                share = (mine < theirs).astype(float) + .5*(mine == theirs)
                values[i] = payoffs(state, group, share, draws[:,9], draws[:,10])
            groups.append(group)
            lines.append(history)
            pair_ids.append(pair_id)
            i += 1
    np.savez_compressed(path, deck=deck, group=groups, history=lines, pair_id=pair_ids,
                        inputs=x, returns_bb=values, scale=scale)
    return {"spots": n, "decks": n*k, "matched_river_pairs": sum(p >= 0 for p in pair_ids)//2, "sha256": sha(path)}


def generate(destination, seed):
    sources = source_split()
    fitted = [fitted_ranges(paths) for paths in sources]
    report = {"seed": seed, "groups": GROUPS, "card_codes": DECK, "layout": "hero 2, opponent 2, board 5, remaining 43",
              "columns": ["check/call", "bet/raise then fold or river fold", "bet/raise then call or river fold"],
              "sources": [{p.relative_to(PROJECT_ROOT).as_posix(): sha(p) for p in paths} for paths in sources],
              "donors": [{f"{GROUPS[g]}_{s}": len(rows) for (g,s), rows in tables.items()} for _,tables in fitted],
              "splits": {}}
    used = set()
    for ix, (name, n, k) in enumerate((("train",8192,64), ("validation",1536,96), ("test",2048,128))):
        opponents = fitted[1] if name == "test" else fitted[0]
        report["splits"][name] = split(destination/(name+".npz"), opponents, n, k, seed+ix, used)
        print(name, n*k, "decks complete", flush=True)
    (destination/"manifest.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", default=2900000, type=int)
    args = parser.parse_args()
    with new_run_directory(args.output) as directory:
        generate(directory, args.seed)
