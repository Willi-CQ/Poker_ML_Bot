"""Train a reward-weighted 200 BB policy and its matched unweighted control on saved decks."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_slumbot_bb_defense import BASE, EVAL, PHASE_B, PILOT, TARGETED, teacher_counts, training_ledgers
from decisions import ACTIONS
from evaluate_slumbot import SlumbotClient, chip_stats, write_json
from slumbot import BIG_BLIND, POSITIONS, STARTING_STACK, information_state, parse_action
from slumbot_call_fold import DECK
from slumbot_postflop_policy import load_slumbot_policy
from synthetic_fold_policy import (
    ActionValues, FORMAT, GROUPS, LINES, decision_logits, features, load_synthetic_policy,
    new_run_directory, pack_counts, scope,
)
from train_slumbot_pilot import collect, compare_test
from train_slumbot_targeted import load_targeted_policy, sha


MOVES = [ACTIONS.index(a) for a in ("fold", "call", "raise")]
ORDINARY = GROUPS.index("ordinary")


def parent_policy():
    paths = {"base": BASE, "postflop": EVAL/PILOT/"train-05/head.pt", "phase_b": EVAL/PHASE_B/"call-fold.pt"}
    base, _ = load_slumbot_policy(paths["base"], paths["postflop"], paths["phase_b"])
    path = EVAL/TARGETED/"train-06/targeted.pt"
    return load_targeted_policy(base, path, {k:sha(p) for k,p in paths.items()}), sha(path)


class Split:
    def __init__(self, directory, name, manifest):
        path = directory/(name+".npz")
        if sha(path) != manifest["splits"][name]["sha256"]:
            raise ValueError(f"Changed synthetic split: {path}")
        with np.load(path, allow_pickle=False) as data:
            self.deck = data["deck"][:,0,:9].copy()
            self.histories = data["histories"][data["history_id"]]
            self.x = torch.from_numpy(data["inputs"])
            self.groups = torch.from_numpy(data["group"])
            self.scale = torch.from_numpy(data["scale"])
            first, second = torch.from_numpy(data["returns_bb"]).chunk(2, dim=1)
        # Independent random continuations choose priority and score the reward.
        a, self.q = first.mean(1), second.mean(1)
        lower = a - 1.96*first.std(1)/first.size(1)**.5
        upper = a + 1.96*first.std(1)/first.size(1)**.5
        self.legal = torch.stack((torch.ones_like(self.x[:,11]), self.x[:,11], self.x[:,11]), 1).bool()
        self.active = self.groups != ORDINARY
        self.fold_spot = self.active & (upper.masked_fill(~self.legal, -torch.inf).amax(1) < 0)
        self.value_spot = self.active & (lower.masked_fill(~self.legal, -torch.inf).amax(1) > 0)
        # Score all policies with the same public-state raise plan, selected on the other half.
        raise_col = a[:,1:].argmax(1, keepdim=True) + 1
        self.move_q = torch.cat((torch.zeros_like(a[:,:1]), self.q[:,:1], self.q.gather(1, raise_col)), 1)

    def info(self, i):
        state = parse_action(self.histories[i])
        cards = self.deck[i]
        return information_state(state, state.actor, [DECK[c] for c in cards[:2]],
                                 [DECK[c] for c in cards[4:4+(0,3,4,5)[state.street]]])


def fit(train, val, multiplier, seed):
    torch.manual_seed(seed)
    model = ActionValues()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    active = train.active.nonzero().flatten()
    q = train.q / train.scale[:,None]
    weights = 1 + (multiplier-1)*train.fold_spot.float()
    best_score = -float("inf")
    for epoch in range(1, 101):
        for ix in active[torch.randperm(len(active))].split(256):
            pred = model(train.x[ix])
            legal = train.legal[ix]
            loss_value = ((pred-q[ix]).square() * legal).sum(1)/legal.sum(1)
            probs = decision_logits(pred, legal[:,1]).softmax(1)
            plan = pred[:,1:].argmax(1, keepdim=True) + 1
            # Fold has forward return zero. Moving mass from a losing continuation
            # to Fold earns its avoided loss. Profitable continuations retain their value.
            reward = probs[:,1]*q[ix,0] + probs[:,2]*q[ix].gather(1,plan).flatten()
            loss = ((loss_value - .15*reward)*weights[ix]).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        with torch.no_grad():
            p = decision_logits(model(val.x), val.legal[:,1]).softmax(1)
            score = ((p*val.move_q).sum(1) / val.scale)[val.active].mean().item()
        if score > best_score:
            best_score, best_epoch, best_state = score, epoch, deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval(), {"epochs": 100, "selected_epoch": best_epoch, "validation_normalized_reward": best_score}


def interval(v):
    delta = v.mean().item()
    margin = 1.96*v.std().item()/len(v)**.5
    return [delta-margin, delta+margin]


@torch.inference_mode()
def score(test, candidate, flat):
    probabilities = {k:[] for k in ("reference","unweighted","weighted")}
    unchanged = 0
    for i in range(len(test.x)):
        info = test.info(i)
        base = candidate.reference.action_logits(info)
        new = candidate.action_logits(info)
        ctrl = flat.action_logits(info)
        if not test.active[i]:
            if not torch.equal(new,base) or not torch.equal(ctrl,base):
                raise ValueError("Ordinary control changed")
            unchanged += 1
        else:
            torch.testing.assert_close(test.x[i], torch.tensor(features(info,scope(info))), atol=2e-6, rtol=1e-6)
        for key,logits in (("reference",base),("unweighted",ctrl),("weighted",new)):
            probabilities[key].append(logits.softmax(0)[MOVES])
    ps = {k: torch.stack(v) for k,v in probabilities.items()}
    ev = {k:(v*test.move_q).sum(1) for k,v in ps.items()}
    masks = {"all_targeted":test.active, "clear_fold":test.fold_spot, "clear_continue":test.value_spot,
             "early_clear_fold":test.fold_spot & (test.groups < 3),
             "early_clear_continue":test.value_spot & (test.groups < 3)}
    for i, group in enumerate(GROUPS[:-1]):
        group_mask = test.groups == i
        masks[group] = group_mask
        masks[group + "_clear_fold"] = group_mask & test.fold_spot
        masks[group + "_clear_continue"] = group_mask & test.value_spot
    report = {}
    for name, mask in masks.items():
        row = {"spots":int(mask.sum())}
        if row["spots"]:
            row["policies"] = {k:{"mean_forward_bb":v[mask].mean().item(),
                                   "fold_probability":ps[k][mask,0].mean().item(),
                                   "raise_probability":ps[k][mask,2].mean().item()} for k,v in ev.items()}
            for other in ("reference", "unweighted"):
                diff = (ev["weighted"]-ev[other])[mask]
                row["weighted_minus_"+other] = {"bb_per_decision":diff.mean().item(),
                                                "ci95":interval(diff) if len(diff)>1 else None}
        report[name] = row
    return {"ordinary_identical":unchanged, "groups":report}


def train(args):
    with new_run_directory(args.output) as directory:
        train_to(args.deck, directory, args.seed)


def train_to(deck, directory, seed):
    manifest = json.loads((deck/"manifest.json").read_bytes())
    if list(GROUPS) != manifest["group_names"]:
        raise ValueError("Unknown deck schema")
    parent, digest = parent_policy()
    counts = pack_counts(teacher_counts(training_ledgers()))
    tr, val = (Split(deck,name,manifest) for name in ("train","validation"))
    saved = {"format":FORMAT,"targeted_sha256":digest,"bb_counts":counts,
             "deck_manifest_sha256":sha(deck/"manifest.json"),"seed":seed}
    report = {"training_priority_spots":int(tr.fold_spot.sum()), "training_active":int(tr.active.sum()),
              "deck_manifest_sha256":saved["deck_manifest_sha256"],"models":{}}
    policies = {}
    for name,multiplier in (("unweighted",1),("weighted",4)):
        model, meta = fit(tr,val,multiplier,seed)
        path = directory/(name+".pt")
        torch.save({**saved,"state_dict":model.state_dict(),"fold_multiplier":multiplier},path)
        policies[name] = load_synthetic_policy(parent,path,digest)
        report["models"][name] = {**meta,"fold_multiplier":multiplier,"sha256":sha(path)}
    test = Split(deck,"test",manifest)
    report["test"] = score(test,policies["weighted"],policies["unweighted"])
    write_json(directory/"summary.json",report,"x")
    print(json.dumps(report["test"]["groups"]["all_targeted"],indent=2))


@torch.inference_mode()
def earlier_fold_replay(policy, hands):
    """On the first early reraise, force Fold with candidate probability, else keep the recorded policy."""
    deltas = []
    reached = Counter()
    for hand in hands:
        delta = 0.0
        for frame, decision in zip(hand["server_frames"][:-1], hand["decisions"], strict=True):
            if decision["information_state"]["street"] != "preflop":
                break
            state = parse_action(frame["action"])
            info = information_state(state, state.actor, frame["hole_cards"], [])
            group = scope(info)
            if group not in ("three_bet", "four_bet", "five_bet"):
                continue
            reached[group] += 1
            invested = STARTING_STACK - decision["stacks_chips"][state.actor]
            fold_p = policy.action_logits(info).softmax(0)[MOVES[0]].item()
            delta = fold_p * (-invested - hand["winnings_chips"]) / BIG_BLIND
            break
        deltas.append(100 * delta)
    values = torch.tensor(deltas, dtype=torch.float64)
    return {"hands": len(hands), "first_spots": reached, "paired_delta_bb100": values.mean().item(),
            "approx_ci95": interval(values)}


def river_fold_review(hands):
    """Price calling the observed expensive river folds using the cards revealed at settlement."""
    from audit_slumbot_pipeline import rate, river_share

    gains = []
    per_hand = []
    for hand in hands:
        saved = 0
        for frame, d in zip(hand["server_frames"][:-1], hand["decisions"], strict=True):
            if d["information_state"]["street"] != "river" or d["action_kind"] != "fold":
                continue
            seat = POSITIONS.index(hand["position"])
            bets = d["street_bets_chips"]
            price = min(d["stacks_chips"][seat], bets[1-seat] - bets[seat])
            if price >= 10 * BIG_BLIND:
                saved = price - river_share(hand, frame) * (d["pot_chips"] + price)
                gains.append(saved / BIG_BLIND)
            break
        per_hand.append(saved)
    return {"expensive_folds": len(gains), "fold_earned_more_than_call": sum(v > 0 for v in gains),
            "call_earned_more_than_fold": sum(v < 0 for v in gains), "net_saved_bb": sum(gains),
            "fold_minus_call_over_all_dealt_hands": rate(per_hand)}


def by_first_target(hands):
    """Disjoint groups. Net includes every payment before and after the first target."""
    buckets = defaultdict(list)
    for hand in hands:
        group, move = "ordinary", "all"
        for frame, decision in zip(hand["server_frames"][:-1], hand["decisions"], strict=True):
            state = parse_action(frame["action"])
            info = information_state(state, state.actor, frame["hole_cards"], frame["board"])
            group = scope(info)
            if group != "ordinary":
                move = decision["action_kind"]
                break
        buckets[group, move].append(hand)
    result = defaultdict(dict)
    for (group, move), rows in buckets.items():
        net = sum(h["winnings_chips"] for h in rows) / BIG_BLIND
        result[group][move] = {"hands": len(rows), "net_bb": net, "bb100_over_all_hands": 100*net/len(hands)}
    return result


@torch.inference_mode()
def transfer(args):
    from audit_slumbot_pipeline import decisions_by_line, rate, terminal_payout, verify_policy
    from train_slumbot_pilot import measure_fixed

    parent, digest = parent_policy()
    policy = load_synthetic_policy(parent, args.head, digest)
    report = {"checkpoint_sha256": sha(args.head), "first_preflop_fold_only": {}}
    fixture = json.loads((EVAL/"postflop-200bb-fixed/spots.json").read_bytes())
    report["fixed_postflop"] = {name: measure_fixed(fixture, actor)[0]
                                for name, actor in (("reference", policy.reference), ("weighted", policy))}
    card_probes = {}
    for amounts, group in LINES.items():
        state = parse_action("".join(f"b{v}" for v in amounts))
        card_probes[group] = {}
        for cards in (["7s","2d"], ["Qd","Qh"], ["As","Ks"], ["Ac","Ah"]):
            info = information_state(state, state.actor, cards, [])
            probs = policy.action_logits(info).softmax(0)[MOVES].tolist()
            card_probes[group][info.starting_hand] = dict(zip(("fold","call","raise"), probs, strict=True))
    report["fixed_preflop_probes"] = card_probes
    history = EVAL / "slumbot-audit-2000-2400000" / "hands.jsonl"
    hands = [json.loads(line) for line in history.read_text(encoding="utf8").splitlines()]
    report["first_preflop_fold_only"]["historical_targeted"] = earlier_fold_replay(policy, hands)
    historical = json.loads((EVAL/"slumbot-pipeline-audit.json").read_bytes())
    losses = defaultdict(list)
    for row in historical["fresh_shove_review"]:
        hand = hands[row["hand"] - 1]
        if hand["hand"] != row["hand"]:
            raise ValueError("Historical shove ledger order changed")
        ev = row["call_ev_vs_revealed_bb"]
        if row["exact_if_within_10bb"]:
            ev = row["exact_if_within_10bb"]["call_ev_bb"]
        frame = next(f for f,d in zip(hand["server_frames"][:-1], hand["decisions"], strict=True)
                     if d["facing_preflop_all_in"])
        state = parse_action(frame["action"])
        info = information_state(state, state.actor, frame["hole_cards"], [])
        for name, actor in (("reference", policy.reference), ("weighted", policy)):
            p = actor.action_logits(info).softmax(0)[MOVES[1]].item()
            losses[name].append(max(ev, 0) - p*ev)
    report["historical_shoves_vs_revealed"] = {
        name: {"spots": len(values), "mean_regret_bb": sum(values)/len(values)} for name, values in losses.items()}
    bb_test = EVAL/"slumbot-bb-defense-2500000"/"hands.jsonl"
    for name, path, variant in (("historical_bb_defense",bb_test,"continued"),
                                ("fresh_control",args.live/"hands.jsonl","starting")):
        with path.open(encoding="utf8") as ledger:
            arm = [h for h in map(json.loads, ledger) if h["policy_variant"] == variant]
        if name == "fresh_control":
            live_manifest = json.loads((args.live/"manifest.json").read_bytes())
            if len(arm) != live_manifest["hands_per_arm"] or live_manifest["checkpoint_sha256"] != sha(args.head):
                raise ValueError("Expected the completed live comparison for this checkpoint")
        report["first_preflop_fold_only"][name] = earlier_fold_replay(policy, arm)
    with (args.live/"hands.jsonl").open(encoding="utf8") as stream:
        live_hands = list(map(json.loads, stream))
    if any(terminal_payout(h) != h["winnings_chips"] for h in live_hands):
        raise ValueError("Live payout mismatch")
    report["live_replay"] = {
        v: verify_policy([h for h in live_hands if h["policy_variant"] == v], actor)
        for v, actor in (("starting", policy.reference), ("continued", policy))
    }
    report["river_fold_review"] = {
        v: river_fold_review([h for h in live_hands if h["policy_variant"] == v])
        for v in ("starting", "continued")
    }
    if args.continuation:
        continued = json.loads((args.continuation/"summary.json").read_bytes())
        if not continued["complete"] or continued["checkpoint"]["synthetic_fold_head"]["sha256"] != sha(args.head):
            raise ValueError("Continuation requires a completed run of the frozen candidate")
        with (args.continuation/"hands.jsonl").open(encoding="utf8") as ledger:
            extra = list(map(json.loads, ledger))
        first_seed = continued["policy_seed_start"]
        if ([h["policy_seed"] for h in extra] != list(range(first_seed, first_seed + continued["requested_hands"]))
                or {h["policy_seed"] for h in extra}.intersection(h["policy_seed"] for h in live_hands)
                or any(terminal_payout(h) != h["winnings_chips"] for h in extra)):
            raise ValueError("Continuation ledger or payouts disagree with the run")
        report["live_replay"]["continuation"] = verify_policy(extra, policy)
        full = [h for h in live_hands if h["policy_variant"] == "continued"] + extra
        blocks = [chip_stats(full[i:i+100]) for i in range(0, len(full), 100)]
        midpoint = len(full)//2
        report["frozen_candidate_consistency"] = {
            **chip_stats(full),
            "by_position": {s: chip_stats([h for h in full if h["position"] == s]) for s in POSITIONS},
            "halves": [chip_stats(full[:midpoint]), chip_stats(full[midpoint:])],
            "blocks": blocks, "decision_counts": decisions_by_line(full),
            "river_fold_review": river_fold_review(full), "by_first_target_and_action": by_first_target(full),
        }
        if all(isinstance(h["baseline_winnings_chips"], int) for h in full):
            report["frozen_candidate_consistency"]["server_baseline"] = rate([h["baseline_winnings_chips"] for h in full])
        if args.plot:
            from audit_slumbot_pipeline import plot_consistency

            if any(b["hands"] != 100 for b in blocks):
                raise ValueError("The consistency plot requires complete 100-hand blocks")
            plot_consistency([h["winnings_chips"] for h in full], [b["bb_per_100"] for b in blocks], args.plot,
                             title=f"Frühe Folds gegen Slumbot · {len(full):,} Hände".replace(",", "."))
    write_json(args.output,report,"w")


def live(args):
    parent, digest = parent_policy()
    candidate = load_synthetic_policy(parent,args.head,digest)
    manifest = {"checkpoint_sha256":sha(args.head),"parent_targeted_sha256":digest,"hands_per_arm":args.hands_per_arm,
                "starting_policy":"targeted + measured BB defense","continued_policy":"synthetic fold head",
                "seed":args.seed,"assignment":"ABBA","endpoint":"raw bb/100 difference over groups of four"}
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output/"manifest.json"
    if path.exists():
        if json.loads(path.read_bytes()) != manifest:
            raise ValueError("Live run configuration changed")
    else:
        write_json(path,manifest,"x")
    client = SlumbotClient(.20)
    try:
        hands = collect(client,candidate,args.output,args.hands_per_arm*2,1,args.seed,candidate.reference)
    finally:
        client.close()
    report = {"comparison":compare_test(hands)}
    for variant in ("starting","continued"):
        arm = [h for h in hands if h["policy_variant"]==variant]
        actions = defaultdict(Counter)
        for h in arm:
            for f,d in zip(h["server_frames"][:-1],h["decisions"],strict=True):
                state = parse_action(f["action"])
                info = information_state(state,state.actor,f["hole_cards"],f["board"])
                actions[scope(info)][d["action_kind"]] += 1
        report[variant] = {**chip_stats(arm),"actions_by_scope":actions,
                           "seats":Counter(h["position"] for h in arm)}
    write_json(args.output/"summary.json",report,"w")
    print(json.dumps(report["comparison"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode",required=True)
    tr = sub.add_parser("train")
    tr.add_argument("deck",type=Path)
    tr.add_argument("output",type=Path)
    tr.add_argument("--seed",type=int,default=2600010)
    run = sub.add_parser("live")
    run.add_argument("head",type=Path)
    run.add_argument("output",type=Path)
    run.add_argument("--hands-per-arm",default=500,type=int)
    run.add_argument("--seed",type=int,default=2700000)
    audit = sub.add_parser("transfer")
    audit.add_argument("head", type=Path)
    audit.add_argument("live", type=Path)
    audit.add_argument("output", type=Path)
    audit.add_argument("--continuation", type=Path, help="Additional frozen candidate run from evaluate_slumbot.py")
    audit.add_argument("--plot", type=Path, help="Plot cumulative winnings and 100-hand blocks of the combined run")
    args = parser.parse_args()
    if args.mode == "transfer" and args.plot and not args.continuation:
        parser.error("--plot requires --continuation")
    if args.mode=="live" and (args.hands_per_arm<4 or args.hands_per_arm%2 or not 0<=args.seed<=2**64-2*args.hands_per_arm):
        parser.error("Expected an even number of hands per arm and valid policy seeds")
    torch.set_num_threads(1)
    {"train": train, "live": live, "transfer": transfer}[args.mode](args)


if __name__=="__main__":
    main()
