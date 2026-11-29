"""Fit and compare early-fold corrections on complete logged trajectories."""

import argparse
from collections import Counter
from copy import deepcopy
import json
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.stats import t
import torch

from audit_slumbot_pipeline import terminal_payout, verify_policy
from evaluate_slumbot import SlumbotClient, chip_stats, write_json
from loss_replay_policy import FEATURES, FORMAT, FoldGate, GuardedGate, load_loss_replay
from pot_control_policy import PARENT, load_pot_policy
from slumbot_error_batch import HEAD
from synthetic_fold_policy import new_run_directory
from train_pot_control import frozen_parent
from train_slumbot_pilot import collect, compare_test, test_variant
from train_slumbot_targeted import sha


TAIL_BB = 20.
MULTIPLIER = 4
LIVE_HANDS = 2000
LIVE_SEED = 3300000
MAX_REMOVED_PROFITABLE_CONTINUATION = .35


def baseline():
    return load_pot_policy(frozen_parent(), HEAD, sha(PARENT))


class Trajectories:
    def __init__(self, rows, training=False):
        self.rows = rows
        n = len(rows)
        steps = max(1, max(len(row["spots"]) for row in rows))
        self.x = torch.zeros(n, steps, len(FEATURES))
        self.mask = torch.zeros(n, steps, dtype=torch.bool)
        self.gain = torch.zeros(n, steps)
        self.prior_fold = torch.zeros(n, steps)
        for i, row in enumerate(rows):
            for j, spot in enumerate(row["spots"]):
                self.mask[i,j] = True
                self.x[i,j] = torch.tensor(spot["features"])
                self.prior_fold[i,j] = spot["behavior_fold"] if "behavior_fold" in spot else spot["parent_fold"]
                # Deck augmentation may supply a mean over unseen runouts. A live ledger uses its settled outcome.
                if training and "training_net_bb" in row:
                    self.gain[i,j] = -spot["spent_bb"] - row["training_net_bb"]
                else:
                    self.gain[i,j] = spot["fold_minus_played_bb"]


def stopped_probabilities(gate_prob, mask):
    """An earlier inserted fold terminates the trajectory."""
    q = gate_prob * mask
    survival = torch.cat((torch.ones_like(q[:, :1]), (1-q[:, :-1]).cumprod(dim=1)), dim=1)
    return survival*q


def probabilities(model, data):
    q = model(data.x).squeeze(-1).sigmoid()
    return q, stopped_probabilities(q, data.mask)


def terminal_examples(directory, replay_digest):
    manifest = json.loads((directory/"manifest.json").read_bytes())
    file = directory/"terminal.npz"
    if manifest["source_replay_sha256"] != replay_digest or manifest["file_sha256"] != sha(file):
        raise ValueError("Terminal simulation or training donors changed")
    with np.load(file, allow_pickle=False) as archive:
        active = archive["eligible"]
        if np.any(archive["source_hand"] > 6000):
            raise ValueError("A held-out hand entered the simulation")
        x = torch.from_numpy(archive["features"][active])
        call = torch.from_numpy(archive["parent_call"][active])
        gain = torch.from_numpy(archive["fold_minus_call_bb"][active]).mean(dim=1)
    return x, call, gain


def fit(data, val, multiplier, synthetic=None):
    model = FoldGate()
    optimizer = torch.optim.Adam(model.parameters(), lr=.08)
    weights = torch.where(data.gain.abs() >= TAIL_BB, multiplier, 1)
    if synthetic is not None:
        synthetic_x, parent_call, fold_minus_call = synthetic
        simulation_weights = torch.where(fold_minus_call.abs() >= TAIL_BB, multiplier, 1)
    best_score = -float("inf")
    for epoch in range(1, 401):
        _, stop = probabilities(model, data)
        reward = (stop * data.gain * weights).sum(dim=1).mean()
        if synthetic is not None:
            q = model(synthetic_x).squeeze(-1).sigmoid()
            # Only Fold versus Call is legal here. The parent already folds with probability 1-p(call).
            simulated_reward = (q*parent_call*fold_minus_call*simulation_weights).mean()
            reward = .90*reward + .10*simulated_reward
        loss = -reward/25 + .003*model.weight.square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 5 == 0:
            with torch.no_grad():
                _, val_stop = probabilities(model, val)
                score = float((val_stop*val.gain).sum(dim=1).mean()*100)
            if score > best_score:
                best_score, selected_epoch, state = score, epoch, deepcopy(model.state_dict())
    model.load_state_dict(state)
    return model.eval(), {"epoch": selected_epoch, "validation_delta_bb100": best_score}


def signed_reward_loss(logits, gain, exposure, multiplier):
    """Each reward sign has equal total weight. The chip magnitude and tail multiplier act within each sign."""
    weights = exposure * gain.abs() * torch.where(gain.abs() >= TAIL_BB, multiplier, 1)
    positive = weights * (gain > 0)
    negative = weights * (gain < 0)
    return .5 * ((torch.nn.functional.softplus(-logits)*positive).sum()/positive.sum().clamp_min(1.e-9)
                 + (torch.nn.functional.softplus(logits)*negative).sum()/negative.sum().clamp_min(1.e-9))


@torch.no_grad()
def set_protection(model, data_sets):
    # Calibrate the additional fold chance using the parent's remaining continuation mass.
    offsets = [0.]
    model.offset.zero_()
    for data in data_sets:
        mask = data.gain <= -TAIL_BB
        if not mask.any():
            continue
        logits = model(data.x[mask]).flatten()
        mass = 1-data.prior_fold[mask]
        if mass.sum() <= 0:
            continue
        lo, hi = -50., 0.
        if (logits.sigmoid()*mass).sum() <= MAX_REMOVED_PROFITABLE_CONTINUATION*mass.sum():
            continue
        for _ in range(35):
            mid = (lo+hi)/2
            if ((logits+mid).sigmoid()*mass).sum() > MAX_REMOVED_PROFITABLE_CONTINUATION*mass.sum():
                hi = mid
            else:
                lo = mid
        offsets.append(lo)
    model.offset.fill_(min(offsets))


def fit_guarded(data, val, multiplier, synthetic):
    torch.manual_seed(3210011)
    model = GuardedGate()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.015, weight_decay=.02)
    mask = data.mask & (data.gain != 0)
    x, gain = data.x[mask], data.gain[mask]
    best_score = -float("inf")
    for epoch in range(1, 251):
        model.offset.zero_()
        loss = signed_reward_loss(model(x).flatten(),gain,torch.ones_like(gain),multiplier)
        if synthetic is not None:
            syn_x, call, delta = synthetic
            loss = .9*loss + .1*signed_reward_loss(model(syn_x).flatten(),delta,call,multiplier)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 5 == 0:
            set_protection(model, (data,val))
            with torch.no_grad():
                _, stop = probabilities(model, val)
                score = float((stop * val.gain).sum(dim=1).mean()*100)
            if score > best_score:
                best_score, selected_epoch, state = score, epoch, deepcopy(model.state_dict())
    model.load_state_dict(state)
    return model.eval(), {"epoch": selected_epoch, "validation_delta_bb100":best_score,
                          "logit_offset":float(model.offset)}


def rate_bb(values):
    values = np.asarray(values, dtype=float)
    blocks = values.reshape(-1,500).mean(axis=1)*100
    value = float(values.mean()*100)
    margin = float(t.ppf(.975,len(blocks)-1)*blocks.std(ddof=1)/sqrt(len(blocks))) if len(blocks)>1 else None
    hand_margin = 1.96*float(values.std(ddof=1))*100/sqrt(len(values)) if len(values)>1 else None
    return {"hands": len(values), "bb100": value, "blocks_bb100": blocks.tolist(),
            "hand_ci95": [value-hand_margin,value+hand_margin] if hand_margin is not None else None,
            "block_ci95": [value-margin, value+margin] if margin is not None else None}


@torch.inference_mode()
def compare(data, models):
    raw = np.array([row["net_bb"] for row in data.rows])
    results = {"parent": rate_bb(raw), "models": {}}
    deltas = {}
    for name, model in models.items():
        q, stopped = probabilities(model, data)
        effect = stopped * data.gain
        delta = effect.sum(dim=1).double().numpy()
        deltas[name] = delta
        conditions = {"eligible": data.mask, "costly_continuation": data.gain >= TAIL_BB,
                      "profitable_continuation": data.gain <= -TAIL_BB}
        controls = {}
        for label, mask in conditions.items():
            if mask.any():
                new_fold = data.prior_fold + q*(1-data.prior_fold)
                controls[label] = {"spots": int(mask.sum()), "parent_fold": float(data.prior_fold[mask].mean()),
                                   "new_fold": float(new_fold[mask].mean()), "net_change_bb": float(effect[mask].sum())}
        streets = Counter()
        for i,row in enumerate(data.rows):
            for j,spot in enumerate(row["spots"]):
                streets[spot["street"]] += float(effect[i,j])
        results["models"][name] = {"delta": rate_bb(delta), "estimated_winrate": rate_bb(raw+delta),
                                   "controls": controls, "gain_bb_by_street": streets}
    results["weighted_minus_unweighted"] = rate_bb(deltas["weighted"]-deltas["unweighted"])
    return results


def train(deck, output, terminal_deck=None, guarded=False):
    manifest = json.loads((deck/"manifest.json").read_bytes())
    if manifest["parent_sha256"] != sha(HEAD) or manifest["spots_sha256"] != sha(deck/"spots.jsonl"):
        raise ValueError("Training data or parent weights changed")
    with (deck/"spots.jsonl").open(encoding="utf8") as stream:
        rows = list(map(json.loads,stream))
    split = {k:[r for r in rows if r["split"] == k] for k in ("train","validation","test")}
    if [len(v) for v in split.values()] != [6000,1000,3000] or [r["hand"] for r in rows] != list(range(1,10001)):
        raise ValueError("Unexpected or incomplete chronological splits")
    train_set = Trajectories([r for r in split["train"] if r["spots"]], training=True)
    val = Trajectories(split["validation"])
    models = {}
    digest = sha(deck/"manifest.json")
    synthetic = terminal_examples(terminal_deck,digest) if terminal_deck else None
    with new_run_directory(output) as dest:
        summary = {"deck_sha256": digest, "parent_sha256": sha(HEAD), "tail_threshold_bb": TAIL_BB,
                   "fit_spots": int(train_set.mask.sum()), "fit_hands_with_spots":len(train_set.rows),
                   "upweighted_loss_spots":int((train_set.gain>=TAIL_BB).sum()),
                   "upweighted_win_spots":int((train_set.gain<=-TAIL_BB).sum()), "fits":{}}
        if synthetic is not None:
            summary["terminal_deck_sha256"] = sha(terminal_deck/"manifest.json")
            summary["terminal_objective_fraction"] = .10
        if guarded:
            summary["max_removed_profitable_continuation_train_and_validation"] = MAX_REMOVED_PROFITABLE_CONTINUATION
        for name, multiplier in (("unweighted",1), ("weighted",MULTIPLIER)):
            fitter = fit_guarded if guarded else fit
            model, selection = fitter(train_set, val, multiplier, synthetic)
            path = dest/(name+".pt")
            torch.save({"format": FORMAT, "gate_type":"guarded" if guarded else "linear",
                        "features": list(FEATURES), "state_dict": model.state_dict(),
                        "multiplier": multiplier, "tail_threshold_bb": TAIL_BB, "parent_sha256":sha(HEAD),
                        "deck_sha256":digest, "terminal_deck_sha256":summary.get("terminal_deck_sha256")}, path)
            models[name] = load_loss_replay(baseline(), path, sha(HEAD)).gate
            summary["fits"][name] = {**selection, "sha256": sha(path)}
        summary["test"] = compare(Trajectories(split["test"]), models)
        write_json(dest/"summary.json", summary, "x")
        print(json.dumps(summary["test"]["models"]["weighted"]["delta"]), flush=True)


def live(head, output, seed=LIVE_SEED):
    parent = baseline()
    candidate = load_loss_replay(parent, head, sha(HEAD))
    output.mkdir(parents=True, exist_ok=True)
    plan = {"hands": LIVE_HANDS, "seed": seed, "order": "ABBA, candidate first",
            "parent_sha256": sha(HEAD), "candidate_sha256": sha(head), "primary": "raw net bb/100"}
    path = output/"manifest.json"
    if path.exists():
        if json.loads(path.read_bytes()) != plan:
            raise ValueError("Live run manifest mismatch")
    else:
        write_json(path, plan, "x")
    client = SlumbotClient(.20)
    try:
        hands = collect(client, candidate, output, LIVE_HANDS, 1, seed, parent)
    finally:
        client.close()
    if any(h["policy_variant"] != test_variant(i) or terminal_payout(h) != h["winnings_chips"] for i,h in enumerate(hands)):
        raise ValueError("Invalid live assignment or settlement")
    report = {"comparison": compare_test(hands), "manifest": plan, "ledger_sha256": sha(output/"hands.jsonl")}
    from loss_replay_deals import extract

    for name, variant, policy in (("weighted","continued",candidate), ("parent","starting",parent)):
        subset = [h for h in hands if h["policy_variant"] == variant]
        extracted = [extract(h) for h in subset]
        spots = [spot for row in extracted for spot in row["spots"]]
        report[name] = {**chip_stats(subset), "seats": Counter(h["position"] for h in subset),
                        "replayed_decisions": verify_policy(subset, policy),
                        "hands_losing_50bb":sum(row["net_bb"] <= -50 for row in extracted),
                        "target_actions":Counter(s["move"] for s in spots),
                        "costly_continuations": sum(s["fold_minus_played_bb"] >= TAIL_BB for s in spots),
                        "profitable_continuations": sum(s["fold_minus_played_bb"] <= -TAIL_BB for s in spots)}
        if variant == "starting":
            data = Trajectories(extracted)
            with torch.inference_mode():
                _, stop = probabilities(candidate.gate, data)
                report["paired_on_fresh_parent_hands"] = rate_bb((stop*data.gain).sum(dim=1).numpy())
    write_json(output/"summary.json", report, "w")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=["train", "live"])
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--terminal-deck", type=Path)
    cli.add_argument("--guarded", action="store_true")
    cli.add_argument("--live-seed", type=int, default=LIVE_SEED)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.command == "train":
        train(args.input, args.output, args.terminal_deck, args.guarded)
    else:
        if args.terminal_deck is not None or args.guarded:
            cli.error("--terminal-deck and --guarded apply to train")
        if not 0 <= args.live_seed <= 2**64 - LIVE_HANDS:
            cli.error("Live seeds must fit in 64 bits")
        live(args.input, args.output, args.live_seed)
