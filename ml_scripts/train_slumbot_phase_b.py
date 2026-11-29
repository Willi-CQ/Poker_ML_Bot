"""Fit and benchmark the supervised Slumbot Call-or-Fold head."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import mean

import torch
from torch.nn import functional as F

from evaluate_slumbot import SlumbotClient, write_json
from decisions import InformationState
from slumbot_call_fold import (
    CALL, FOLD, FEATURES, CallFoldHead, CallFoldPolicy, applies, call_fold_features,
    load_call_fold_policy, public_cards,
)
from slumbot_postflop_policy import load_pilot_policy
from train_slumbot_pilot import block_report, collect, compare_test, measure_fixed


PENALTIES = (0.001, 0.01, 0.1, 1.0)


@dataclass(frozen=True)
class Example:
    source: str
    hand: int
    seed: int
    decision: int
    info: InformationState
    call_ev: float


def read_examples(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            obs = row["observation"]
            state = obs["information_state"]
            info = InformationState(**{
                **state, "features": tuple(state["features"]),
                "legal_actions": tuple(state["legal_actions"]), "action_history": tuple(obs["action_history"]),
            })
            ev = float(row["target"]["call_ev_vs_fold_bb"])
            if not applies(info) or public_cards(info) != (tuple(obs["hero_cards"]), tuple(obs["board"])):
                raise ValueError(f"Invalid terminal Call-or-Fold observation in {path}")
            yield Example(row["source"], row["hand"], row["policy_seed"], row["decision"], info, ev)


def split_examples(paths, seed):
    rng = Random(seed)
    splits = {name: [] for name in ("train", "validation", "test")}
    seen_groups = set()
    for path in paths:
        groups = defaultdict(list)
        for example in read_examples(path):
            groups[example.seed].append(example)
        if len(groups) < 7 or seen_groups.intersection(groups):
            raise ValueError(f"Expected at least seven distinct, previously unused hands in {path}")
        seen_groups.update(groups)
        ids = sorted(groups)
        rng.shuffle(ids)
        holdout_size = round(0.15 * len(ids))
        for name, selected in zip(splits, (ids[2 * holdout_size:], ids[:holdout_size], ids[holdout_size:2 * holdout_size:])):
            for group in selected:
                examples = groups[group]
                if len({(item.source, item.hand) for item in examples}) != 1 or len({item.decision for item in examples}) != len(examples):
                    raise ValueError(f"Duplicate decision or ambiguous hand for seed {group}")
                splits[name].extend(examples)
    return splits


@torch.inference_mode()
def frozen_log_odds(policy, info):
    logits = policy.action_logits(info)
    return (logits[CALL] - logits[FOLD]).item()


def make_tensors(examples, policy):
    return (
        torch.tensor([call_fold_features(example.info) for example in examples]),
        torch.tensor([frozen_log_odds(policy, example.info) for example in examples]),
        torch.tensor([example.call_ev for example in examples]),
    )


def fit(tensors, penalty):
    inputs, prior, ev = tensors
    head = CallFoldHead()
    head.center.copy_(inputs.mean(dim=0))
    head.scale.copy_(inputs.std(dim=0, unbiased=False).clamp_min(0.05))
    target = (ev > 0).to(ev.dtype)
    weights = ev.abs() / ev.abs().mean()
    optimizer = torch.optim.LBFGS(head.parameters(), max_iter=120, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        logits = prior + head(inputs)
        loss = F.binary_cross_entropy_with_logits(logits, target, weight=weights)
        regularization = head.linear.weight.square().sum() + head.linear.bias.square().sum()
        objective = loss + penalty * regularization / 2
        objective.backward()
        return objective

    optimizer.step(closure)
    return head.eval()


def regret(ev, call_prob):
    return ev.clamp_min(0) * (1 - call_prob) + (-ev).clamp_min(0) * call_prob


def label_metrics(ev, call_prob):
    positive, negative = ev > 0, ev < 0
    return {
        "labels": len(ev),
        "call_targets": int(positive.sum()),
        "fold_targets": int(negative.sum()),
        "mean_expected_regret_bb": regret(ev, call_prob).mean().item(),
        "call_probability_on_call_targets": call_prob[positive].mean().item() if positive.any() else None,
        "call_probability_on_fold_targets": call_prob[negative].mean().item() if negative.any() else None,
        "most_likely_correct": int(((call_prob > 0.5) & positive).sum() + ((call_prob < 0.5) & negative).sum()),
    }


def regret_interval(examples, differences, seed):
    groups = defaultdict(list)
    for example, difference in zip(examples, differences.tolist(), strict=True):
        groups[example.seed].append(difference)
    totals = [(sum(group), len(group)) for group in groups.values()]
    rng = Random(seed)
    samples = []
    for _ in range(2000):
        sample = rng.choices(totals, k=len(totals))
        samples.append(sum(value for value, _ in sample) / sum(n for _, n in sample))
    samples.sort()
    return [samples[50], samples[1949]]


def run_fit(args):
    start, metadata = load_pilot_policy(args.base, args.postflop)
    splits = split_examples(args.labels, args.seed)
    training = make_tensors(splits["train"], start)
    val_features, val_prior, val_ev = make_tensors(splits["validation"], start)
    trials = [(penalty, fit(training, penalty)) for penalty in PENALTIES]
    with torch.no_grad():
        validation = {
            penalty: label_metrics(val_ev, (val_prior + head(val_features)).sigmoid()) for penalty, head in trials
        }
    penalty, best = min(trials, key=lambda trial: validation[trial[0]]["mean_expected_regret_bb"])
    manifest = {
        "base_sha256": metadata["sha256"],
        "postflop_sha256": hashlib.sha256(args.postflop.read_bytes()).hexdigest(),
        "features": list(FEATURES),
        "seed": args.seed,
        "labels": [{"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in args.labels],
        "split_by_policy_seed": {name: sorted({e.seed for e in rows}) for name, rows in splits.items()},
        "selected_penalty": penalty,
    }
    test = splits["test"]
    inputs, prior, ev = make_tensors(test, start)
    with torch.inference_mode():
        p_start, p_phase_b = prior.sigmoid(), (prior + best(inputs)).sigmoid()
    differences = regret(ev, p_phase_b) - regret(ev, p_start)
    fixture = json.loads(args.fixture.read_text(encoding="utf-8"))
    start_score, _, _ = measure_fixed(fixture, start)
    phase_b_score, fixed_rows, _ = measure_fixed(fixture, CallFoldPolicy(start, best))
    report = {
        **manifest,
        "split_counts": {name: {"hands": len(manifest["split_by_policy_seed"][name]), "labels": len(rows)} for name, rows in splits.items()},
        "validation": validation,
        "offline_test": {
            "starting": label_metrics(ev, p_start),
            "phase_b": label_metrics(ev, p_phase_b),
            "always_fold_bb": ev.clamp_min(0).mean().item(),
            "always_call_bb": (-ev).clamp_min(0).mean().item(),
            "regret_difference_bb": differences.mean().item(),
            "approx_ci95_bb": regret_interval(test, differences, args.seed),
        },
        "fixed_cases": {"starting": start_score, "phase_b": phase_b_score, "phase_b_cases": fixed_rows},
    }
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save({**manifest, "call_fold_state_dict": best.state_dict()}, args.output / "call-fold.pt")
    with (args.output / "test-predictions.jsonl").open("x", encoding="utf-8") as stream:
        for i, example in enumerate(test):
            stream.write(json.dumps({
                "source": example.source, "hand": example.hand, "decision": example.decision,
                "policy_seed": example.seed, "street": example.info.street, "call_ev_bb": example.call_ev,
                "starting_conditional_call_probability": p_start[i].item(),
                "phase_b_conditional_call_probability": p_phase_b[i].item(),
            }) + "\n")
    write_json(args.output / "summary.json", report, "x")
    print(json.dumps({"split_counts": report["split_counts"], "offline_test": report["offline_test"]}, indent=2))


def run_live(args):
    checkpoint = args.output / "call-fold.pt"
    phase_b, _ = load_call_fold_policy(args.base, args.postflop, checkpoint)
    directory = args.output / "live"
    directory.mkdir(exist_ok=True)
    manifest_path = directory / "manifest.json"
    comparison = directory / "summary.json"
    manifest = {
        "policy_seed_start": args.seed, "hands_per_policy": args.hands,
        "call_fold_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "test_assignment": "ABBA with Phase B as continued and frozen Pilot as starting",
    }
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Resume requires the original live comparison configuration")
    else:
        write_json(manifest_path, manifest, "x")
    if comparison.exists():
        raise ValueError(f"Comparison already complete: {comparison}")
    client = SlumbotClient(0.20)
    try:
        hands = collect(client, phase_b, directory, 2 * args.hands, 1, args.seed, phase_b.base)
    finally:
        client.close()
    report = {
        **manifest,
        "starting": block_report([h for h in hands if h["policy_variant"] == "starting"]),
        "phase_b": block_report([h for h in hands if h["policy_variant"] == "continued"]),
        "comparison": compare_test(hands),
    }
    write_json(comparison, report, "x")
    print(json.dumps({k: report[k]["results"]["bb_per_100"] for k in ("starting", "phase_b")} | report["comparison"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    offline = sub.add_parser("fit")
    live = sub.add_parser("live")
    for command in (offline, live):
        command.add_argument("base", type=Path)
        command.add_argument("postflop", type=Path)
        command.add_argument("output", type=Path)
        command.add_argument("--seed", type=int, default=2000000)
    offline.add_argument("fixture", type=Path)
    offline.add_argument("labels", nargs="+", type=Path)
    live.add_argument("--hands", type=int, default=200, help="hands per policy")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "fit":
        run_fit(args)
    else:
        if args.hands < 4 or args.hands % 2 or not 0 <= args.seed <= 2**64 - 2 * args.hands:
            parser.error("expect an even test hand count per policy (at least four) and valid seeds")
        run_live(args)


if __name__ == "__main__":
    main()
