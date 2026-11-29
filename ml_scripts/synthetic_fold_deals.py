"""Build complete counterfactual decks from public lines and training-only response samples."""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations, permutations
import json

import numpy as np
from phevaluator import evaluate_cards

from evaluate_slumbot_bb_defense import training_ledgers
from slumbot import BIG_BLIND, POSITIONS, STARTING_STACK, information_state, parse_action
from slumbot_call_fold import DECK, uniform_equity
from synthetic_fold_policy import GROUPS, STACK_BB, features, new_run_directory, scope


IDS = {c: i for i, c in enumerate(DECK)}
CARDS = np.arange(52, dtype=np.uint8)
PAIRS = np.array(list(combinations(range(52), 2)), dtype=np.uint8)
SUIT_PERMS = np.array(list(permutations(range(4))))
ORDINARY = ("", "b200", "b200c/", "b200c/kk/", "b200c/kk/kk/k", "b200c/kk/kk/b100")
MIX = (.22, .18, .12, .09, .09, .18, .12)


@lru_cache(maxsize=8192)
def parsed(history):
    return parse_action(history)


def profiles(paths):
    # Counts by actor, facing a bet, and public-board strength quintile.
    counts = np.zeros((2, 2, 5, 2))
    templates = defaultdict(list)
    donors = defaultdict(list)
    for path in paths:
        for line in path.read_text(encoding="utf8").splitlines():
            h = json.loads(line)
            opponent = tuple(h["server_frames"][-1]["bot_hole_cards"])
            for f, d in zip(h["server_frames"][:-1], h["decisions"], strict=True):
                state = parsed(f["action"])
                info = information_state(state, state.actor, f["hole_cards"], f["board"])
                group = scope(info)
                if group == "ordinary":
                    continue
                templates[group].append(f["action"])
                bounds = state.raise_bounds()
                if bounds and d["action_kind"] != "raise":
                    continue
                response, fraction = 1, 0.0  # call
                weight = 1.0
                if bounds:
                    reply = h["action_history"][info.history_length + 1]
                    response = {"fold": 0, "call": 1, "raise": 2}[reply["action_kind"]]
                    if response == 2:
                        raised = parsed(f["action"] + d["wire_action"])
                        pot_if_called = raised.pot + max(raised.bets) - min(raised.bets)
                        fraction = (reply["bet_to"] - max(raised.bets)) / pot_if_called
                    weight = 1 / d["selected_action_probability"]
                bucket = 0
                if group == "river":
                    bucket = min(4, int(5 * uniform_equity(opponent, tuple(f["board"]))))
                key = (group, bounds is not None, state.actor if group == "river" else -1)
                donors[key].append([IDS[opponent[0]], IDS[opponent[1]], response, fraction, bucket, weight])
            river_bets = [0, 0]
            for a in h["action_history"]:
                if a["street"] != "river":
                    continue
                seat = POSITIONS.index(a["position"])
                facing = int(river_bets[seat] < max(river_bets))
                villain = int(a["position"] != h["position"])
                hole = opponent if villain else tuple(h["hole_cards"])
                strength = min(4, int(5 * uniform_equity(hole, tuple(h["board"]))))
                event = a["action_kind"] == ("fold" if facing else "bet")
                counts[villain, facing, strength, int(event)] += 1
                river_bets[seat] = a["bet_to"]
    rates = (counts[..., 1] + 1) / (counts.sum(axis=-1) + 2)
    return templates, {k: np.asarray(v) for k, v in donors.items()}, rates


def source_split():
    # Whole collection blocks. The held-out sources never supply training responses.
    paths = training_ledgers()
    hold = {4, 9, 14, 15}
    return [p for i,p in enumerate(paths) if i not in hold], [p for i,p in enumerate(paths) if i in hold]


class BoardPool:
    def __init__(self, rng, size, used):
        self.cards = np.empty((size, 5), dtype=np.uint8)
        self.rank = np.zeros((size, 52, 52), dtype=np.int16)
        self.equity = np.zeros_like(self.rank, dtype=np.float32)
        for i in range(size):
            while True:
                board = rng.choice(52, 5, replace=False)
                key = tuple(sorted(board))
                if key not in used:
                    used.add(key)
                    break
            self.cards[i] = board
            pairs = PAIRS[~np.isin(PAIRS, board).any(axis=1)]
            board_codes = [DECK[c] for c in board]
            ranks = np.array([evaluate_cards(DECK[a], DECK[b], *board_codes) for a,b in pairs])
            def shares(r, population):
                ordered = np.sort(population)
                return len(ordered) - (np.searchsorted(ordered, r, "left") + np.searchsorted(ordered, r, "right")) / 2
            # Exclude both hero blockers. The identical pair was subtracted twice.
            equity = shares(ranks, ranks) + .5
            for card in np.unique(pairs):
                mask = (pairs == card).any(axis=1)
                equity[mask] -= shares(ranks[mask], ranks[mask])
            a,b = pairs.T
            self.rank[i,a,b] = self.rank[i,b,a] = ranks
            self.equity[i,a,b] = self.equity[i,b,a] = equity / 990


def matched_value(total_bb, sunk, share, hero_bucket, opponent_bucket, seat, rates, preflop):
    """Forward return following a call with matched total contributions, equal starting stacks."""
    sign = 2 * share - 1
    checked = total_bb * sign
    if not preflop:
        return checked + sunk
    size = np.minimum(total_bb, STACK_BB - total_bb)  # half pot, capped at the remaining stack
    called = (total_bb + size) * sign
    opponent_fold = rates[1, 1, opponent_bucket]
    hero_fold = rates[0, 1, hero_bucket]
    hero_bet = opponent_fold * total_bb + (1 - opponent_fold) * called
    opp_bet = hero_fold * -total_bb + (1 - hero_fold) * called
    p_hero = rates[0, 0, hero_bucket]
    p_opp = rates[1, 0, opponent_bucket]
    if seat == 0:
        future = p_hero * hero_bet + (1 - p_hero) * (p_opp * opp_bet + (1 - p_opp) * checked)
    else:
        future = p_opp * opp_bet + (1 - p_opp) * (p_hero * hero_bet + (1 - p_hero) * checked)
    # No betting after both players put in their whole stacks.
    return sunk + np.where(total_bb >= STACK_BB, checked, future)


def draw_opponents(rng, source, hero, count):
    prob = source[:,5] / source[:,5].sum()
    rows, cards = [], []
    remaining = count
    while remaining:
        selected = source[rng.choice(len(source), remaining + 6, p=prob)]
        pair = selected[:,:2].astype(int)
        suits = SUIT_PERMS[rng.integers(len(SUIT_PERMS), size=len(pair))]
        pair = 4*(pair//4) + np.take_along_axis(suits, pair%4, axis=1)
        legal = ~np.isin(pair, hero).any(axis=1)
        # When hero blocks all possible suit realizations of a particular donor,
        # rejection assigns zero probability to that donor.
        rows.extend(selected[legal][:remaining])
        cards.extend(pair[legal][:remaining])
        remaining = count - len(rows)
    return np.asarray(rows), np.asarray(cards)


def preflop_boards(rng, pool, hero, opponents):
    ix = rng.integers(len(pool.cards), size=len(opponents))
    while True:
        boards = pool.cards[ix]
        bad = (np.isin(boards, hero).any(axis=1)
               | (boards == opponents[:,0,None]).any(axis=1) | (boards == opponents[:,1,None]).any(axis=1))
        if not bad.any():
            return ix
        ix[bad] = rng.integers(len(pool.cards), size=int(bad.sum()))


def river_opponents(rng, source, hero, pool, board, count):
    selected = source[rng.choice(len(source), count, p=source[:,5]/source[:,5].sum())]
    a,b = PAIRS.T
    allowed = (pool.rank[board,a,b] > 0) & ~np.isin(PAIRS, hero).any(axis=1)
    buckets = np.minimum(4, (pool.equity[board,a,b] * 5).astype(int))
    opponents = np.empty((count, 2), dtype=np.uint8)
    for bucket in np.unique(selected[:,4]):
        dist = np.abs(buckets[allowed]-bucket)
        possible = PAIRS[allowed][dist == dist.min()]
        mask = selected[:,4] == bucket
        opponents[mask] = possible[rng.integers(len(possible), size=int(mask.sum()))]
    return selected, opponents


def action_returns(state, response, fraction, share, hero_bucket, opponent_bucket, rates):
    seat = state.actor
    sunk = state.spent[seat] / BIG_BLIND

    def matched(total):
        return matched_value(total, sunk, share, hero_bucket, opponent_bucket, seat, rates, state.street == 0)

    call = matched(state.spent[1 - seat] / BIG_BLIND)
    if state.raise_bounds() is None:
        return np.column_stack((call, 0 * call, 0 * call))
    target = state.raise_bounds()[0]
    new_total = sunk + (target - state.bets[seat]) / BIG_BLIND
    min_increment = (target - max(state.bets)) / BIG_BLIND
    sampled_increment = np.rint(fraction * 2 * new_total * BIG_BLIND) / BIG_BLIND
    next_total = np.minimum(STACK_BB, new_total + np.maximum(min_increment, sampled_increment))
    reraised = (response == 2) & (new_total < STACK_BB)
    after = np.where(response == 0, state.pot / BIG_BLIND, matched(new_total))
    return np.column_stack((call, np.where(reraised, sunk - new_total, after),
                            np.where(reraised, matched(next_total), after)))


def build_split(path, simulator, n, k, board_count, seed, used_boards):
    rng = np.random.default_rng(seed)
    pool = BoardPool(rng, board_count, used_boards)
    templates, donors, rates = simulator
    histories = sorted(set(ORDINARY).union(*(set(v) for v in templates.values())))
    indices = {h:i for i,h in enumerate(histories)}
    deck = np.empty((n,k,52), dtype=np.uint8)
    rewards = np.zeros((n,k,3), dtype=np.float32)
    inputs, cases, history_ids, scales = [], [], [], []
    for i, category in enumerate(rng.choice(len(GROUPS), n, p=MIX)):
        group = GROUPS[category]
        options = ORDINARY if group == "ordinary" else templates[group]
        history = options[rng.integers(len(options))]
        state = parsed(history)
        board_id = rng.integers(len(pool.cards))
        visible = (0,3,4,5)[state.street]
        blocked = pool.cards[board_id] if group == "ordinary" else pool.cards[board_id][:visible]
        hero = rng.choice(np.setdiff1d(CARDS, blocked), 2, replace=False)
        if group == "ordinary":
            board_ids = np.full(k, board_id)
            possible = PAIRS[~np.isin(PAIRS, [*hero, *pool.cards[board_id]]).any(axis=1)]
            opponents = possible[rng.integers(len(possible), size=k)]
        else:
            key = (group, state.raise_bounds() is not None, state.actor if group == "river" else -1)
            source = donors[key]
            if group == "river":
                rows, opponents = river_opponents(rng, source, hero, pool, board_id, k)
                board_ids = np.full(k, board_id)
            else:
                rows, opponents = draw_opponents(rng, source, hero, k)
                board_ids = preflop_boards(rng, pool, hero, opponents)
            a,b = opponents.T
            hr, vr = pool.rank[board_ids,hero[0],hero[1]], pool.rank[board_ids,a,b]
            share = (hr < vr).astype(float) + .5*(hr == vr)
            hi = np.minimum(4, (pool.equity[board_ids,hero[0],hero[1]]*5).astype(int))
            vi = np.minimum(4, (pool.equity[board_ids,a,b]*5).astype(int))
            rewards[i] = action_returns(state, rows[:,2], rows[:,3], share, hi, vi, rates)
        deck[i,:,:2], deck[i,:,2:4], deck[i,:,4:9] = hero, opponents, pool.cards[board_ids]
        keys = rng.random((k,52))
        np.put_along_axis(keys, deck[i,:,:9].astype(int), 2, axis=1)
        deck[i,:,9:] = np.argsort(keys, axis=1)[:,:43]
        info = information_state(state, state.actor, [DECK[c] for c in hero],
                                 [DECK[c] for c in deck[i,0,4:4+visible]])
        if scope(info) != group:
            raise ValueError(f"Unexpected scope for {history}")
        strength = pool.equity[board_id, hero[0], hero[1]] if group == "river" else None
        inputs.append(features(info, group, strength))
        cases.append(category)
        history_ids.append(indices[history])
        scales.append((state.pot + max(state.bets)-min(state.bets))/BIG_BLIND)
    np.savez_compressed(path, deck=deck, returns_bb=rewards, inputs=np.asarray(inputs,dtype=np.float32),
                        group=np.asarray(cases), history_id=np.asarray(history_ids), histories=np.asarray(histories),
                        scale=np.asarray(scales,dtype=np.float32), card_codes=np.asarray(DECK))


def generate(directory, seed):
    from evaluate_policy import PROJECT_ROOT
    from train_slumbot_targeted import sha

    train, held = source_split()
    simulation = profiles(train)
    held_simulation = profiles(held)
    manifest = {"seed": seed, "group_names": GROUPS, "mixture": MIX,
                "deck_layout": "hero 2, opponent 2, board 5, uniformly shuffled remaining 43",
                "reward_columns_bb": ["call", "minimum_raise_then_fold_to_reraise", "minimum_raise_then_call_reraise"],
                "fold_forward_bb": 0, "ordinary_rows": "frozen controls without action-value labels",
                "sources": {k: {p.relative_to(PROJECT_ROOT).as_posix(): sha(p) for p in paths}
                            for k, paths in (("fit", train), ("independent_test", held))}, "splits": {}}
    used = set()
    for i,(name,n,k,boards) in enumerate((("train",8192,64,1536), ("validation",1536,96,384), ("test",2048,128,768))):
        path = directory / (name + ".npz")
        build_split(path, held_simulation if name == "test" else simulation, n, k, boards, seed+i, used)
        manifest["splits"][name] = {"spots": n, "rollouts_per_spot": k, "boards": boards, "sha256": sha(path)}
        print(name, n*k, "decks", flush=True)
    (directory/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf8")


def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", default=2600000, type=int)
    args = parser.parse_args()
    with new_run_directory(args.output) as directory:
        generate(directory, args.seed)


if __name__ == "__main__":
    main()
