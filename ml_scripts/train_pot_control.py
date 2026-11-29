"""Train matched heads for pot control and bluff catches, then benchmark frozen policies."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from audit_slumbot_pipeline import plot_consistency, river_share, terminal_payout, verify_policy
from decisions import ACTIONS
from evaluate_slumbot import SlumbotClient, chip_stats, write_json
from pot_control_policy import (Advantage, FORMAT, GROUPS, PAIRED_ACTIONS, PARENT, TEMPERATURE,
                                group_index, inputs, load_pot_policy)
from slumbot import BIG_BLIND, BOARD_COUNTS, information_state, parse_action
from slumbot_call_fold import DECK
from synthetic_fold_policy import load_synthetic_policy, new_run_directory
from train_slumbot_pilot import collect, compare_test, measure_fixed, read_hands, test_variant
from train_slumbot_targeted import sha
from train_synthetic_folds import EVAL, interval, parent_policy, river_fold_review


def frozen_parent():
    targeted, digest = parent_policy()
    return load_synthetic_policy(targeted, PARENT, digest)


class Split:
    def __init__(self, directory, name, manifest):
        path = directory/(name + ".npz")
        if sha(path) != manifest["splits"][name]["sha256"]:
            raise ValueError(f"Deck checksum mismatch at {path}")
        with np.load(path, allow_pickle=False) as data:
            self.x = torch.from_numpy(data["inputs"])
            self.group = torch.from_numpy(data["group"])
            self.active = self.group != 3
            self.scale = torch.from_numpy(data["scale"])
            self.pair = data["pair_id"]
            self.history = data["history"]
            self.cards = data["deck"][:,0,:9].copy()
            first, second = torch.from_numpy(data["returns_bb"]).chunk(2, dim=1)
        # Select the better publicly committed response to a future raise on independent deals.
        plan = first[:,:,1:].mean(1).argmax(1) + 1
        def advantage(values):
            other = values.gather(2, plan[:,None,None].expand(-1,values.shape[1],1)).squeeze(2)
            return values[:,:,0] - other
        deltas = advantage(first)
        mean = deltas.mean(1)
        margin = 1.96 * deltas.std(1) / deltas.shape[1]**.5
        self.gain = advantage(second).mean(1)
        self.clear_positive = self.active & (mean > margin)
        self.clear_negative = self.active & (mean < -margin)
        self.catcher = (self.group == 2) & (self.x[:,0] >= .2) & (self.x[:,0] <= .8)
        self.priority = self.clear_positive & ((self.group < 2) | self.catcher)

    def info(self, i):
        state = parse_action(self.history[i])
        hand = self.cards[i]
        return information_state(state, state.actor, [DECK[c] for c in hand[:2]],
                                 [DECK[c] for c in hand[4:4+BOARD_COUNTS[state.street]]])


def fit(train, val, weight, seed):
    torch.manual_seed(seed)
    model = Advantage()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015)
    gold = train.gain / train.scale
    weights = 1 + (weight-1)*train.priority.float()
    active = train.active.nonzero().flatten()
    best = -float("inf")
    for epoch in range(1, 101):
        for batch in active[torch.randperm(len(active))].split(256):
            pred = model(train.x[batch]).flatten()
            reward = (pred/TEMPERATURE).sigmoid() * gold[batch]
            loss = ((pred-gold[batch]).square() - .15*reward) * weights[batch]
            optimizer.zero_grad()
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
            optimizer.step()
        with torch.no_grad():
            p = (model(val.x).flatten()/TEMPERATURE).sigmoid()
            score = (p*val.gain/val.scale)[val.active].mean().item()
        if score > best:
            best, best_epoch, state = score, epoch, deepcopy(model.state_dict())
    model.load_state_dict(state)
    return model.eval(), {"selected_epoch": best_epoch, "validation_normalized_gain": best}


def clustered_difference(values, mask, pairs):
    values = values[mask].double().numpy()
    ids = np.flatnonzero(mask.numpy())
    clusters = np.where(pairs[ids] >= 0, pairs[ids], ids)
    mean = values.mean()
    _, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=values-mean)
    margin = 1.96 * np.linalg.norm(sums) * (len(sums)/(len(sums)-1))**.5 / len(values) if len(sums)>1 else None
    return {"bb_per_spot": mean, "ci95": [mean-margin, mean+margin] if margin is not None else None}


@torch.inference_mode()
def score(test, parent, flat, weighted):
    policies = {"parent":parent, "unweighted":flat, "weighted":weighted}
    selected = {name:torch.zeros(len(test.x)) for name in policies}
    ordinary = 0
    for i, group in enumerate(test.group.tolist()):
        info = test.info(i)
        logits = {name: model.action_logits(info) for name, model in policies.items()}
        if group_index(info) != group:
            raise ValueError("Synthetic and deployed action scopes disagree")
        if group == 3:
            if any(not torch.equal(x, logits["parent"]) for x in logits.values()):
                raise ValueError("An ordinary decision changed")
            ordinary += 1
            continue
        torch.testing.assert_close(test.x[i], torch.tensor(inputs(info,group), dtype=torch.float32))
        first, second = [ACTIONS.index(a) for a in PAIRED_ACTIONS[group]]
        for name, value in logits.items():
            probs = value.softmax(0)
            selected[name][i] = probs[first]
            outside = [j for j in range(len(ACTIONS)) if j not in (first, second)]
            torch.testing.assert_close(probs[outside], logits["parent"].softmax(0)[outside], atol=2e-6, rtol=1e-5)
    masks = {"all":test.active, "priority":test.priority, "profitable_catch":test.catcher & test.clear_positive,
             "losing_river_call":(test.group == 2) & test.clear_negative,
             "value_bet_or_raise":(test.group < 2) & test.clear_negative}
    masks.update({name:test.group == g for g,name in enumerate(GROUPS[:3])})
    report = {"ordinary_identical":ordinary,"groups":{}}
    for label, mask in masks.items():
        if not mask.any():
            report["groups"][label] = {"spots":0}
            continue
        row = {"spots":int(mask.sum()), "first_action_probability":{n: float(p[mask].mean()) for n,p in selected.items()}}
        for other in ("parent","unweighted"):
            row["weighted_minus_"+other] = clustered_difference((selected["weighted"]-selected[other])*test.gain, mask, test.pair)
        report["groups"][label] = row
    first = np.flatnonzero(test.pair == np.arange(len(test.pair)))
    report["matched_river_pairs"] = {"pairs":len(first), "mean_absolute_call_probability_gap":{
        n:float((p[first]-p[first+1]).abs().mean()) for n,p in selected.items()}}
    return report


@torch.inference_mode()
def recorded_rivers(candidate, hands):
    """Change the Call/Fold split at the first qualifying river, with actual settlement cards."""
    gains = []
    spots = 0
    for hand in hands:
        gain = 0
        for frame in hand["server_frames"][:-1]:
            if len(frame["board"]) != 5:
                continue
            state = parse_action(frame["action"])
            info = information_state(state, state.actor, frame["hole_cards"], frame["board"])
            if group_index(info) != 2:
                continue
            idx = ACTIONS.index("call")
            change = (candidate.action_logits(info).softmax(0)[idx] -
                      candidate.reference.action_logits(info).softmax(0)[idx]).item()
            price = max(state.bets)-min(state.bets)
            gain = change*(river_share(hand, frame)*(state.pot+price)-price)/BIG_BLIND
            spots += 1
            break
        gains.append(100*gain)
    tensor = torch.tensor(gains, dtype=torch.float64)
    return {"hands":len(hands),"spots":spots,"paired_bb100":float(tensor.mean()),"ci95":interval(tensor)}


def read(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def train(args):
    with new_run_directory(args.output) as dest:
        manifest = json.loads((args.deck/"manifest.json").read_bytes())
        tr, val, test = [Split(args.deck, name, manifest) for name in ("train","validation","test")]
        parent = frozen_parent()
        report = {"seed":args.seed, "priority_training": int(tr.priority.sum()), "active_training":int(tr.active.sum()),
                  "parent_sha256":sha(PARENT), "deck_manifest_sha256":sha(args.deck/"manifest.json"), "models":{}}
        heads = []
        for name, mult in (("unweighted",1), ("weighted",4)):
            model, details = fit(tr,val,mult,args.seed)
            path = dest/(name+".pt")
            torch.save({"format":FORMAT,"parent_sha256":sha(PARENT),"multiplier":mult,
                        "deck_sha256":report["deck_manifest_sha256"],"state_dict":model.state_dict()}, path)
            heads.append(load_pot_policy(parent,path,sha(PARENT)))
            report["models"][name] = {**details,"sha256":sha(path)}
        report["test"] = score(test,parent,*heads)
        fixture = json.loads((EVAL/"postflop-200bb-fixed/spots.json").read_bytes())
        report["fixed_postflop"] = {n:measure_fixed(fixture,p)[0] for n,p in (("parent",parent),("weighted",heads[1]))}
        past = [h for h in read(EVAL/"slumbot-synthetic-folds-2700000/hands.jsonl") if h["policy_variant"]=="continued"]
        past += read(EVAL/"slumbot-synthetic-folds-1500-2800000/hands.jsonl")
        report["previous_frozen_rivers"] = recorded_rivers(heads[1],past)
        write_json(dest/"summary.json",report,"x")
        print(json.dumps(report["test"]["groups"]["all"]), flush=True)


def action_counts(hands):
    counts = defaultdict(Counter)
    for hand in hands:
        for frame,d in zip(hand["server_frames"][:-1],hand["decisions"],strict=True):
            state = parse_action(frame["action"])
            info = information_state(state,state.actor,frame["hole_cards"],frame["board"])
            counts[GROUPS[group_index(info)]][d["action_kind"]] += 1
    return counts


def river_entry(hands):
    """Size of the pot before anyone acts on the river, conditional on reaching a river action."""
    sizes = []
    for hand in hands:
        if not any(a["street"] == "river" for a in hand["action_history"]):
            continue
        streets = hand["server_frames"][-1]["action"].split("/")
        entry = parse_action("/".join(streets[:3]) + "/")
        sizes.append(entry.pot / BIG_BLIND)
    return {"rivers_with_action":len(sizes), "mean_bb":float(np.mean(sizes)) if sizes else None,
            "median_bb":float(np.median(sizes)) if sizes else None,
            "p90_bb":float(np.quantile(sizes,.9)) if sizes else None,
            "pot_at_least_40bb_per_100_dealt":100*sum(p >= 40 for p in sizes)/len(hands)}


def river_calls(hands):
    """Value of each actual expensive river call versus folding that same deal."""
    gains = {"all":[], "middle_strength":[]}
    for hand in hands:
        for frame, decision in zip(hand["server_frames"][:-1], hand["decisions"], strict=True):
            if decision["action_kind"] != "call" or len(frame["board"]) != 5:
                continue
            state = parse_action(frame["action"])
            info = information_state(state,state.actor,frame["hole_cards"],frame["board"])
            if group_index(info) != 2:
                continue
            price = max(state.bets) - min(state.bets)
            net = (river_share(hand,frame)*(state.pot+price) - price)/BIG_BLIND
            gains["all"].append(net)
            if .2 <= inputs(info,2)[0] <= .8:
                gains["middle_strength"].append(net)
    return {name:{"calls":len(values), "better_than_fold":sum(v > 0 for v in values),
                  "worse_than_fold":sum(v < 0 for v in values), "net_vs_fold_bb":sum(values)}
            for name,values in gains.items()}


@torch.inference_mode()
def same_spots(candidate, hands):
    observations = defaultdict(list)
    for hand in hands:
        for frame in hand["server_frames"][:-1]:
            state = parse_action(frame["action"])
            info = information_state(state,state.actor,frame["hole_cards"],frame["board"])
            group = group_index(info)
            if group == 3:
                continue
            move = ACTIONS.index(PAIRED_ACTIONS[group][0])
            observations[GROUPS[group]].append([
                model.action_logits(info).softmax(0)[move].item() for model in (candidate.reference,candidate)])
    return {group:{"spots":len(values), "parent_probability":float(np.mean(values,axis=0)[0]),
                   "candidate_probability":float(np.mean(values,axis=0)[1])} for group,values in observations.items()}


def live(args):
    parent = frozen_parent()
    candidate = load_pot_policy(parent,args.head,sha(PARENT))
    dest = args.output
    if args.command == "live":
        dest.mkdir(parents=True, exist_ok=True)
    manifest = {"parent_sha256":sha(PARENT),"candidate_sha256":sha(args.head),"seed":args.seed,
                "abba_hands_per_arm":500,"additional_candidate_hands":1500,"primary":"raw bb/100"}
    path = dest/"manifest.json"
    if path.exists():
        if json.loads(path.read_bytes()) != manifest:
            raise ValueError("Existing live run has different weights or seeds")
    elif args.command == "live":
        write_json(path,manifest,"x")
    else:
        raise FileNotFoundError(path)
    if args.command == "live":
        client = SlumbotClient(.20)
        try:
            abba = collect(client,candidate,dest/"abba",1000,1,args.seed,parent)
            extra = collect(client,candidate,dest/"continuation",1500,1,args.seed+1000)
        finally:
            client.close()
    else:
        abba = read_hands(dest/"abba/hands.jsonl",1000,1,args.seed)
        extra = read_hands(dest/"continuation/hands.jsonl",1500,1,args.seed+1000)
    if len(abba) != 1000 or len(extra) != 1500 or any(h["policy_variant"] != test_variant(i) for i,h in enumerate(abba)):
        raise ValueError("Incomplete run or invalid ABBA assignment")
    baseline = [h for h in abba if h["policy_variant"] == "starting"]
    new = [h for h in abba if h["policy_variant"] == "continued"]
    full = new + extra
    if any(terminal_payout(h) != h["winnings_chips"] for h in abba+extra):
        raise ValueError("Terminal payout mismatch")
    replay = {"parent":verify_policy(baseline,parent),"candidate":verify_policy(full,candidate)}
    blocks = [chip_stats(full[i:i+100])["bb_per_100"] for i in range(0,len(full),100)]
    def summary(rows):
        return {**chip_stats(rows),"seats":Counter(h["position"] for h in rows),
                "actions_by_scope":action_counts(rows), "river_entry":river_entry(rows),
                "expensive_river_calls":river_calls(rows)}
    report = {**manifest,"comparison":compare_test(abba),"parent":summary(baseline),"candidate_abba":summary(new),
              "candidate_full":summary(full),"replayed_decisions":replay,"hundred_hand_blocks":blocks,
              "halves":[chip_stats(full[:1000]),chip_stats(full[1000:])],"candidate_river_folds":river_fold_review(full),
              "first_action_probability_on_fresh_control":same_spots(candidate,baseline),
              "river_call_counterfactual_on_fresh_control":recorded_rivers(candidate,baseline)}
    plot_consistency([h["winnings_chips"] for h in full],blocks,dest/"verlauf.png",
                     title="Potkontrolle und Bluff-Catches gegen Slumbot · 2.000 Hände")
    write_json(dest/"summary.json",report,"w")
    print(json.dumps(report["comparison"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    training = sub.add_parser("train")
    training.add_argument("deck",type=Path)
    training.add_argument("output",type=Path)
    training.add_argument("--seed",default=2900010,type=int)
    for command in ("live","report"):
        run = sub.add_parser(command)
        run.add_argument("head",type=Path)
        run.add_argument("output",type=Path)
        run.add_argument("--seed",default=3000000,type=int)
    args = parser.parse_args()
    last_offset = 0 if args.command == "train" else 2499
    if not 0 <= args.seed <= 2**64-1-last_offset:
        parser.error("The requested policy seeds must fit in unsigned 64 bits")
    torch.set_num_threads(1)
    {"train":train,"live":live,"report":live}[args.command](args)
