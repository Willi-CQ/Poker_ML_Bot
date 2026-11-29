"""Export the frozen Slumbot census, cell statistics and prospective research tables."""

from collections import Counter, defaultdict
import csv
import itertools
import json

from audit_slumbot_pipeline import terminal_payout
from export_poker_research import PAPER
from slumbot import BIG_BLIND
from slumbot_turn_archive import FIT, TRIAL, STREET_NAMES, write_atomic
from train_turn_priority import N, SEED, sha

DATA = PAPER / "data"
SPLITS = ("train", "validation", "test")
EQUITY_RANGES = ("under_35pct", "35_to_under_60pct", "at_least_60pct")


def read_jsonl(path):
    with path.open(encoding="utf8") as stream:
        yield from map(json.loads, stream)


def write_table(path, fields, rows):
    temporary = path.with_suffix(".partial")
    with temporary.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def add_hand(group, hand):
    net = float(hand["net_bb"])
    group["n"] += 1
    group["wins"] += net > 0
    group["losses"] += net < 0
    group["ties"] += net == 0
    group["won_bb"] += max(0., net)
    group["lost_bb"] += min(0., net)
    group["net_bb"] += net
    for street in STREET_NAMES:
        group[street] += float(hand[street])


def collect_hands():
    groups = defaultdict(Counter)
    parent_hands, seeds = [], set()
    with (FIT / "hands.csv").open(encoding="utf8") as stream:
        for hand in csv.DictReader(stream):
            seed = int(hand["seed"])
            if seed in seeds:
                raise ValueError("Duplicate catalog row")
            seeds.add(seed)
            add_hand(groups["all", "all"], hand)
            for field in ("run", "turn_category", "pot_band", "seat", "last_betting_street", "split"):
                add_hand(groups[field, hand[field]], hand)
            if hand["parent"] == "1":
                parent_hands.append((seed, *[float(hand[k]) for k in (*STREET_NAMES, "net_bb")]))
                stage = "preflop_last" if hand["last_betting_street"] == "preflop" else "later_betting"
                add_hand(groups["parent_last_betting", stage], hand)
    parent_hands.sort()
    if len(parent_hands) != 5000:
        raise ValueError("Unexpected number of hands played by the exact parent")
    blocks = {k: [sum(r[j] for r in parent_hands[i:i + 250]) * 100 / 250 for i in range(0, 5000, 250)]
              for j, k in enumerate((*STREET_NAMES, "net_bb"), 1)}
    fields = ["dimension", "group", *groups["all", "all"]]
    write_table(FIT / "categories.csv", fields,
                ({"dimension": field, "group": name, **v} for (field, name), v in sorted(groups.items())))
    return seeds, blocks, groups


def collect_decisions():
    counts, signs, fit_cells = Counter(), defaultdict(Counter), defaultdict(Counter)
    all_cells = defaultdict(Counter)
    for decision in read_jsonl(FIT / "turn-decisions.jsonl"):
        if not decision["fit_action"]:
            continue
        weight, split = decision["multiplier"], decision["split"]
        key = tuple(decision["cell"])
        counts[split, weight] += 1
        gain = decision["fold_gain_bb"]
        value = decision["training_gain_bb"]
        bucket = all_cells[split, key]
        bucket["continuations"] += 1
        bucket["parent_continuations"] += decision["parent"]
        bucket["positive_folds"] += gain > 0
        bucket["negative_folds"] += gain < 0
        bucket["equal_folds"] += gain == 0
        bucket["gross_saved_bb"] += max(0., gain)
        bucket["gross_sacrificed_bb"] += max(0., -gain)
        bucket["net_fold_advantage_bb"] += gain
        bucket["training_label_sum_bb"] += value
        if split == "train":
            signs[weight]["fold_better"] += value > 0
            signs[weight]["continue_better"] += value < 0
            signs[weight]["equal"] += value == 0
            group = fit_cells["parent" if decision["parent"] else "historical", key]
            group["n"] += 1
            group["label_sum"] += value
    fields = ("split", "equity", "price_fraction", "opponent", "move", "multiplier", "continuations",
              "parent_continuations", "positive_folds", "negative_folds", "equal_folds", "gross_saved_bb",
              "gross_sacrificed_bb", "net_fold_advantage_bb", "training_label_sum_bb")
    rows = []
    for split in SPLITS:
        for key in itertools.product(range(3), range(2), range(2), range(2)):
            e, p, raised, action = key
            group = all_cells[split, key]
            rows.append(dict(zip(fields[:6], (split, EQUITY_RANGES[e], "at_least_25pct" if p else "under_25pct",
                              "raise" if raised else "bet", "raise" if action else "call",
                              4 if key == (1, 1, 1, 1) else 2 if raised else 1), strict=True),
                              **{k: group[k] for k in fields[6:]}))
    write_table(FIT / "turn-cells.csv", fields, rows)
    write_table(DATA / "priority_cells.csv", fields, rows)
    return {"cells": [{"population": pop, "cell": key, **v} for (pop, key), v in sorted(fit_cells.items())],
            "example_counts": [{"split": s, "weight": w, "n": n} for (s, w), n in sorted(counts.items())],
            "training_signs": signs}


def fresh_rows(seeds):
    ledgers = zip(read_jsonl(TRIAL / "finetuning.jsonl"), read_jsonl(TRIAL / "hands.jsonl"), strict=True)
    for number, (hand, raw) in enumerate(ledgers, 1):
        seed = hand["seed"]
        if seed != SEED + number - 1 or seed != raw["policy_seed"] or number != hand["hand"] or seed in seeds:
            raise ValueError("Unexpected prospective seed")
        if terminal_payout(raw) != BIG_BLIND * hand["net_bb"] or raw["winnings_chips"] != BIG_BLIND * hand["net_bb"]:
            raise ValueError(f"Independently reconstructed payout differs on hand {number}")
        seeds.add(seed)
        row = {k: hand[k] for k in ("hand", "seed", "split", "net_bb", "turn_category")}
        row["last_betting_street"] = raw["action_history"][-1]["street"]
        row.update(hand["street_net"])
        row["seat"] = hand["position"]
        target = next((d for d in hand["turn_decisions"] if d["eligible"]), None)
        if target:
            equity, price, raised = target["state"]
            row.update(equity=equity, odds=price, vs_raise=int(raised), move=target["move"],
                       p_call=target["probabilities"]["call"], p_raise=target["probabilities"]["raise"],
                       fold_gain_bb=target["fold_gain_bb"])
        for name, vals in hand["scores"].items():
            row[name + "_gain_bb"] = vals["gain_bb"]
            row[name + "_mass"] = vals["mass"]
        yield row


def focal_cases(inventory):
    """Keep profitable and costly observed re-raises together for the next training round."""
    historic = {d["seed"]: d for d in read_jsonl(FIT / "turn-decisions.jsonl") if d["multiplier"] == 4}
    fields = ("phase", "run", "ledger", "line", "seed", "hand", "step", "split", "used_in_current_fit",
              "hero", "board", "seat", "pot_bb", "call_price_bb", "sunk_bb", "equity", "price_fraction",
              "net_bb", "fold_net_bb", "fold_gain_bb", "training_gain_bb", "fold_reward", "continue_reward")
    full = []
    def record(phase, run, path, line, hand, decision):
        frame = hand["server_frames"][decision["step"]]
        row = {"phase": phase, "run": run, "ledger": path, "line": line, "seed": hand["policy_seed"],
               "hand": hand["hand"], "step": decision["step"], "split": decision["split"],
               "used_in_current_fit": int(phase == "archive" and decision["split"] == "train"),
               "hero": " ".join(frame["hole_cards"]), "board": " ".join(frame["board"]), "seat": hand["position"],
               "equity": decision["state"][0], "price_fraction": decision["state"][1],
               "net_bb": hand["winnings_chips"] / BIG_BLIND, "fold_net_bb": -decision["sunk_bb"]}
        row.update({k: decision[k] for k in ("pot_bb", "call_price_bb", "sunk_bb", "fold_gain_bb",
                                              "training_gain_bb", "fold_reward", "continue_reward")})
        if row["fold_net_bb"] - row["net_bb"] != row["fold_gain_bb"]:
            raise ValueError("Focal case settlement mismatch")
        full.append(row)
    root = PAPER.parent
    for source in inventory["sources"]:
        for i, raw in enumerate(read_jsonl(root / source["path"]), 1):
            decision = historic.pop(raw["policy_seed"], None)
            if decision is not None:
                record("archive", source["run"], source["path"], i, raw, decision)
    if historic:
        raise ValueError("Focal archive rows missing their source hand")
    write_table(FIT / "focal-cases.csv", fields, full)
    cutoff = len(full)
    path = (TRIAL / "hands.jsonl").relative_to(root).as_posix()
    for i, (raw, scored_hand) in enumerate(zip(read_jsonl(TRIAL / "hands.jsonl"), read_jsonl(TRIAL / "finetuning.jsonl"), strict=True), 1):
        for d in scored_hand["turn_decisions"]:
            if d["multiplier"] == 4:
                record("confirmation", TRIAL.name, path, i, raw, dict(d, split=scored_hand["split"]))
    write_table(TRIAL / "focal-cases.csv", fields, full[cutoff:])
    write_table(DATA / "priority_focus.csv", fields, full)


def export():
    inventory = json.loads((FIT / "inventory.json").read_bytes())
    training = json.loads((FIT / "training.json").read_bytes())
    if sha(FIT / "inventory.json") != training["inventory_sha256"]:
        raise ValueError("Inventory does not match the trained model")
    for name, digest in inventory["outputs"].items():
        if sha(FIT / name) != digest:
            raise ValueError(f"Changed archive output {name}")
    for name, model in training["models"].items():
        if sha(FIT / (name + ".pt")) != model["sha256"]:
            raise ValueError(f"Changed checkpoint {name}")
    seeds, blocks, groups = collect_hands()
    if len(seeds) != inventory["hands"]:
        raise ValueError("Unexpected archive size")
    report = {"inventory": inventory, "training": training, "incumbent_blocks": blocks,
              "by_run": {k: dict(groups["run", k]) for k in inventory["by_run"]},
              "by_hand_category": {k: dict(groups["turn_category", k]) for k in inventory["categories"]},
              "parent_last_betting": {k: groups["parent_last_betting", k] for k in ("preflop_last", "later_betting")},
              "archive": dict(groups["all", "all"]), **collect_decisions()}
    write_atomic(DATA / "priority_archive.json", report)
    if not (TRIAL / "summary.json").exists():
        return
    outcome = json.loads((TRIAL / "summary.json").read_bytes())
    design = json.loads((TRIAL / "manifest.json").read_bytes())
    if (outcome["hands"] != N or design["training_sha256"] != sha(FIT / "training.json")
            or any(sha(TRIAL / n) != v for n, v in outcome["sha256"].items())):
        raise ValueError("Prospective files or frozen model lineage differ")
    fields = ["hand", "seed", "split", "seat", "net_bb", *STREET_NAMES, "last_betting_street", "turn_category", "equity",
              "odds", "vs_raise", "move", "p_call", "p_raise", "fold_gain_bb", "weighted_gain_bb",
              "uniform_gain_bb", "weighted_mass", "uniform_mass"]
    write_table(DATA / "priority_hands.csv", fields, fresh_rows(seeds))
    if len(seeds) != inventory["hands"] + N:
        raise ValueError("Incomplete forward series")
    write_atomic(DATA / "priority_trial.json", {"design": design, "result": outcome})
    focal_cases(inventory)
    path = DATA / "provenance.json"
    provenance = json.loads(path.read_bytes())
    provenance["full_slumbot_archive"] = {"hands_before_fit": inventory["hands"], "new_confirmation_hands": N,
                                          "unique_hands_total": len(seeds), "older_paper_hands_included": 34500}
    files = [FIT / n for n in ("inventory.json", "hands.csv", "turn-decisions.jsonl", "categories.csv",
                               "turn-cells.csv", "focal-cases.csv", "training.json", "weighted.pt", "uniform.pt")]
    files.extend(TRIAL / n for n in (*outcome["sha256"], "summary.json", "focal-cases.csv"))
    provenance["sha256"].update({v.relative_to(PAPER.parent).as_posix(): sha(v) for v in files})
    write_atomic(path, provenance)
    print(f"Archived {inventory['hands']} and confirmed {N} new deals", flush=True)


if __name__ == "__main__":
    export()
