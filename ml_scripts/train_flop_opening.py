"""Generate matched terminal rollouts, fit B/C, and evaluate them on disjoint flop ranks."""

from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
from random import Random

import numpy as np
from phevaluator import evaluate_cards
import torch

from flop_opening_model import BUCKETS, CARDS, CLASSES, DECK, Candidates, FlopFeatures, preflop_class, sample_pair, solve, texture
from flop_opening_pilot import FIT, MODEL, OUT, SIZE, is_min_open, policy, sha
from run_equity_observer import freeze
from run_river_consistency import records
from decisions import ACTIONS
from slumbot import BIG_BLIND, BOARD_COUNTS, information_state, parse_action, to_wire_action
from slumbot_equity_forecast import ACTION_TYPES, card_ids, lookup, strength


SOURCE = OUT.parent / "slumbot-river-consistency-5100000"
FIRST = "b200c/"
OPEN = ("k", "b100", "b267")
FIT_DEALS, TEST_DEALS = 24, 24
PROFILES = ("historical", "aggressive")
DESIGN = {"fit_flops": 48, "test_flops": 24, "deals_per_fit_flop": FIT_DEALS, "deals_per_test_flop": TEST_DEALS,
          "seed": 6000000, "target": FIRST, "profiles": list(PROFILES), "parent": sha(FIT/"supervised.json"),
          "range_model": sha(MODEL), "size_chips": list(SIZE), "texture_shrinkage_deals": 48,
          "unseen_opponent_context": "Same street and price band on the other seat; for unseen shoves use high-price frequencies, with legal filtering.",
          "range_source": sha(SOURCE/"hands-00001.jsonl.gz"), "reach": 0.319,
          "selection": "Select B or C maximizing the smaller of the two frequency-weighted validation gains over A; ties select B.",
          "main_gate": "All-dealt net difference >=5 BB/100 with a lower two-sided 95% limit above zero."}


def register():
    OUT.mkdir(exist_ok=True)
    freeze(OUT/"design.json", {**DESIGN, "code": {n:sha(Path(__file__).with_name(n)) for n in
          ("train_flop_opening.py","flop_opening_model.py","flop_opening_pilot.py")}})


def archive():
    counts = np.zeros((2,169))
    boards = defaultdict(set)
    textures = Counter()
    for hand in records(SOURCE):
        history = hand["action_history"]
        if hand["position"] != "big_blind" or len(history) < 3 or not is_min_open(history[:1]) or history[1]["action_kind"] != "call":
            continue
        flop = tuple(sorted(card_ids(hand["board"][:3])))
        if len(flop) != 3:
            raise ValueError("Missing reached flop")
        for seat, cards in enumerate((hand["hole_cards"], hand["server_frames"][-1]["bot_hole_cards"])):
            counts[seat, preflop_class(card_ids(cards))] += 1
        boards[texture(flop)].add(flop)
        textures[texture(flop)] += 1
    ranges = (counts / np.bincount(CLASSES, minlength=169) + .5).tolist()
    rng = Random(DESIGN["seed"])
    for key in boards:
        boards[key] = sorted(boards[key])
        rng.shuffle(boards[key])
    # Reserve disjoint rank triples, including all suit permutations, across both splits.
    seen = set()
    selected = []
    while len(selected) < 72:
        before = len(selected)
        for key in sorted(boards):
            while boards[key]:
                board = boards[key].pop()
                ranks = tuple(sorted(c//4 for c in board))
                if ranks not in seen:
                    seen.add(ranks)
                    selected.append(board)
                    break
            if len(selected) == 72:
                break
        if len(selected) == before:
            raise ValueError("Insufficient distinct flop rank triples")
    return ranges, selected, textures


class Table:
    def __init__(self):
        self.parent = policy()
        self.lookup = lookup(json.loads(MODEL.read_bytes()))
        self.probs = lru_cache(maxsize=18000)(self.parent_probs)

    def parent_probs(self, history, seat, hero, visible):
        state = parse_action(history)
        obs = information_state(state, seat, [CARDS[x] for x in hero], [CARDS[x] for x in visible])
        return self.parent.action_logits(obs).softmax(0).tolist()

    def opponent(self, state, hand, visible, profile):
        seat = state.actor
        price = max(state.bets)-state.bets[seat]
        band = ("shove" if state.spent[1-seat] == 20000 else "free" if not price else
                "low" if price/(state.pot+price) < .25 else "high")
        contexts = [(seat,band),(1-seat,band),(seat,"high"),(1-seat,"high")]
        prior = next(self.lookup[key] for pos,price_band in contexts
                     if (key := f"{state.street}/{pos}/{price_band}") in self.lookup)
        weights = prior[strength(hand, visible)]
        moves = Counter()
        legal = state.legal_actions()
        for kind, w in zip(ACTION_TYPES, weights):
            if kind in ("fold","check","call"):
                if kind in legal:
                    moves[to_wire_action(state,kind)] += w
            elif state.raise_bounds():
                lo, hi = state.raise_bounds()
                fraction = {"small":.33, "medium":.75, "large":1.5, "shove":200}[kind]
                amount = min(hi, max(lo, max(state.bets) + round(fraction*(state.pot+price))))
                moves[f"b{amount}"] += w * (1.35 if profile == "aggressive" else 1)
        total = sum(moves.values())
        return {k:float(v/total) for k,v in moves.items()}

    def finish(self, history, holes, board, hero_seat, profile, seed):
        rng = Random(seed)
        while True:
            state = parse_action(history)
            seat = state.actor
            if seat is None:
                if state.folded is not None:
                    chips = -state.spent[hero_seat] if state.folded == hero_seat else state.spent[1-hero_seat]
                else:
                    ranks = [evaluate_cards(*h,*board) for h in holes]
                    chips = ((ranks[hero_seat]<ranks[1-hero_seat]) - (ranks[hero_seat]>ranks[1-hero_seat])) * min(state.spent)
                return chips/BIG_BLIND
            visible = board[:BOARD_COUNTS[state.street]]
            if seat == hero_seat:
                probs = self.probs(history,seat,holes[seat],visible)
                action = rng.choices(ACTIONS,weights=probs)[0]
                wire = to_wire_action(state,action)
            else:
                probs = self.opponent(state,holes[seat],visible,profile)
                wire = rng.choices(list(probs),weights=list(probs.values()))[0]
            if history.count("/") < state.street:
                history += "/"
            history += wire


def deal(features, flop, rng, profile):
    # Reject both independently drawn pairs together to retain their joint reach distribution.
    while True:
        hero = sample_pair(rng, features.ranges[0], flop)
        other = sample_pair(rng, features.ranges[1], flop)
        if set(hero).isdisjoint(other):
            if profile != "aggressive" or max(other)//4 >= 8 or rng.random() < .75:
                break
    pool = sorted(set(DECK)-set(flop)-set(hero)-set(other))
    return (hero,other), flop+tuple(rng.sample(pool,2))


def reply_tree(table, root, hand, flop):
    state = parse_action(FIRST + root)
    probs = table.opponent(state,hand,flop,"historical")
    if root == "k":
        return ("k","b267"), [probs["k"], 1-probs["k"]]
    return ("f","c",f"b{state.raise_bounds()[0]}"), [probs["f"],probs["c"],1-probs["f"]-probs["c"]]


def samples(table, features, boards):
    rows = []
    for idx, flop in enumerate(boards):
        for n in range(FIT_DEALS):
            rng = Random(6_000_000 + 100*idx+n)
            holes, board = deal(features,flop,rng,"historical")
            seed = rng.getrandbits(50)
            values, replies = np.zeros((3,3)), np.zeros((3,3))
            for a, root in enumerate(OPEN):
                wires, probs = reply_tree(table,root,holes[1],flop)
                for b, wire in enumerate(wires):
                    values[a,b] = table.finish(FIRST+root+wire,holes,board,0,"historical",seed)
                    replies[a,b] = probs[b]
            rows.append({"board":idx,"texture":texture(flop),"hero":features.bucket(0,holes[0],flop),
                         "villain":features.bucket(1,holes[1],flop),"cards":[*holes[0],*holes[1],*board],
                         "values":values.tolist(),"responses":replies.tolist()})
    return rows


def fit(rows):
    keys = sorted({r["texture"] for r in rows})
    tables = {"B":{}, "C":{}}
    for key in ["all",*keys]:
        values = np.zeros((BUCKETS, BUCKETS, 3, 3))
        mass = np.zeros((BUCKETS,3,3))
        for r in rows:
            w = 1. if key == "all" else float(r["texture"] == key) + 48/len(rows)
            values[r["hero"],r["villain"]] += w*np.asarray(r["values"])
            mass[r["villain"]] += w*np.asarray(r["responses"])
        for variant, actions in (("B",2),("C",3)):
            tables[variant][key] = solve(values,mass,actions).tolist()
    return tables


def validate(table, model, boards, textures):
    candidates = Candidates(model)
    rows = []
    for i, flop in enumerate(boards):
        for profile in PROFILES:
            for n in range(TEST_DEALS):
                rng = Random(6_040_000 + i*100+n)
                holes, board = deal(candidates.features,flop,rng,profile)
                seed = rng.getrandbits(50)
                q = [table.finish(FIRST+w,holes,board,0,profile,seed) for w in OPEN]
                base = table.probs(FIRST,0,holes[0],flop)[ACTIONS.index("check")]
                expected = {v:float(candidates.probabilities(v,0,holes[0],flop,base) @ q) for v in ("A","B","C")}
                # With our bot on the button the target cannot occur. All three use the same continuation.
                button = table.finish(FIRST,(holes[1],holes[0]),board,1,profile,seed)
                rows.append({"board":i,"texture":texture(flop),"profile":profile,"button_common":button,
                             "cards":[*holes[0],*holes[1],*board],"action_returns":q,**expected})
    summary = {}
    for profile in PROFILES:
        subset = [r for r in rows if r["profile"] == profile]
        counts = Counter(r["texture"] for r in subset)
        weights = np.array([textures[r["texture"]]/counts[r["texture"]] for r in subset])
        weights /= weights.sum()
        summary[profile] = {v:float(100*DESIGN["reach"]*np.dot(weights,[r[v]-r["A"] for r in subset]))
                            for v in ("B","C")}
        summary[profile]["covered_texture_mass"] = sum(textures[k] for k in counts)/sum(textures.values())
    selected = max(("B","C"),key=lambda v:min(summary[p][v] for p in PROFILES))
    return rows, summary, selected


@torch.inference_mode()
def train():
    torch.set_num_threads(1)
    register()
    ranges, boards, textures = archive()
    table = Table()
    features = FlopFeatures(ranges)
    training = samples(table,features,boards[:48])
    model = {"ranges":ranges,"tables":fit(training),"design":sha(OUT/"design.json")}
    validation, scores, selected = validate(table,model,boards[48:],textures)
    for name, data in (("training",training),("validation",validation),("model",model)):
        freeze(OUT/(name+".json"),data)
    report = {"fit_flops":boards[:48],"test_flops":boards[48:],"texture_frequency":dict(textures),
              "fit_deals":len(training),"test_rows":len(validation),"scores_bb100":scores,"selected":selected,
              "sha256":{n:sha(OUT/(n+".json")) for n in ("design","model","training","validation")}}
    # JSON round trip normalizes the tuple form of boards for the immutable receipt.
    freeze(OUT/"selection.json",json.loads(json.dumps(report)))
    print(json.dumps({"selected":selected,"scores":scores}),flush=True)


if __name__ == "__main__":
    train()
