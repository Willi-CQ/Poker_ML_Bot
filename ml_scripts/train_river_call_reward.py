"""Fine-tune river forecasts on settled Slumbot hands and evaluate the frozen candidate."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import torch

from audit_equity_observer import csv_table
from evaluate_slumbot import SlumbotClient, summarize
from export_poker_research import PAPER
from river_call_policy import called_turn, load_river_policy
from river_call_reward import (CALL_REDUCTION_CAP, EXTRA_REWARD, FORMAT, OUTCOMES, PRICE_SCALE_BB,
                               RIDGE, arrays, compare, fit, leave_one_run_out, score_cases)
from run_equity_observer import MODEL, freeze, read_jsonl
from slumbot import BIG_BLIND, POSITIONS, parse_action
from slumbot_equity_forecast import card_ids, result
from slumbot_turn_archive import write_atomic
from train_slumbot_pilot import collect
from train_turn_fold import EVAL, PARENT, reference, sha


DIR = EVAL / "river-call-reward-4900000"
HEAD = DIR / "candidate.json"
SOURCES = (
    ("equity-observer-4300000", 4300000, 1000, "train"),
    ("turn-continuation-trial-4500000", 4500000, 2000, "train"),
    ("turn-call-calibration-trial-4700000", 4700000, 2000, "validation"),
    ("slumbot-small-pot-500-4800000", 4800000, 500, "test"),
)


def river_cases(hand):
    for d, frame in zip(hand["decisions"], hand["server_frames"][:-1], strict=True):
        info = d["information_state"]
        if info["street"] != "river" or "call" not in info["legal_actions"]:
            continue
        state = parse_action(frame["action"])
        if not called_turn(state.history, info["position"]):
            continue
        if frame.get("bot_hole_cards") or POSITIONS[state.actor] != info["position"] or state.street != 3:
            raise ValueError("Invalid public river frame")
        forecast = d["showdown_forecast"]
        pot, price = state.pot / BIG_BLIND, (max(state.bets) - state.bets[state.actor]) / BIG_BLIND
        if (pot, price, True) != (forecast["pot_bb"], forecast["call_bb"], forecast["closing_call"]):
            raise ValueError("River forecast and chip ledger disagree")
        final = hand["server_frames"][-1]
        hero, board, other = map(card_ids, (frame["hole_cards"], frame["board"], final["bot_hole_cards"]))
        if len(set(hero + board + other)) != 9 or final["board"] != frame["board"]:
            raise ValueError("Invalid revealed cards for river label")
        outcome = result(hero, other, board)
        value = (1. - .5 * outcome) * (pot + price) - price
        if d["action_kind"] == "call" and abs(value - (hand["winnings_chips"] + state.spent[state.actor]) / BIG_BLIND) > 1e-8:
            raise ValueError("Revealed call payoff and settlement disagree")
        yield {"seed": hand["policy_seed"], "hand": hand["hand"], "step": d["step"], "history": frame["action"],
               "move": d["action_kind"], "pot_bb": pot, "price_bb": price, "base_call": d["action_probabilities"]["call"],
               **{k: forecast["slumbot"][k] for k in OUTCOMES}, "target": OUTCOMES[outcome], "call_vs_fold_bb": value}


def train():
    DIR.mkdir(exist_ok=True)
    rows, files, deals = [], {}, Counter()
    for name, seed, count, split in SOURCES:
        directory = EVAL / name
        manifest = json.loads((directory / "manifest.json").read_bytes())
        ledger = directory / "hands.jsonl"
        expected = json.loads((directory / "summary.json").read_bytes())["sha256"]
        if (sha(ledger) != expected["hands.jsonl"] or sha(directory / "manifest.json") != expected["manifest.json"]
                or manifest.get("range_sha256", manifest.get("range")) != sha(MODEL)
                or manifest.get("parent_sha256", manifest.get("raise_control")) != sha(PARENT)):
            raise ValueError(f"Unknown source lineage: {name}")
        files[name] = {"sha256": expected["hands.jsonl"], "split": split, "deals": count}
        n = 0
        for n, hand in enumerate(read_jsonl(ledger), 1):
            if hand["hand"] != n or hand["policy_seed"] != seed + n - 1 or n > count:
                raise ValueError(f"Unexpected hand in {name}")
            rows.extend({"source": name, "split": split, "hand_index": deals[split] + n, **r} for r in river_cases(hand))
        if n != count:
            raise ValueError(f"Incomplete source: {name}")
        deals[split] += n
    by_split = {split: [r for r in rows if r["split"] == split] for split in deals}
    inputs = arrays(by_split["train"])
    coef = {"unit": fit(*inputs, extra_reward=0.), "weighted": fit(*inputs)}
    for row, scored in zip(rows, score_cases(rows, coef["weighted"]), strict=True):
        row.update(scored)
    csv_table(DIR / "cases.csv", list(rows[0]), rows)
    freeze(HEAD, {"format": FORMAT, "parent_sha256": sha(PARENT), "range_sha256": sha(MODEL), "coef": coef["weighted"],
                  "training_ledgers": {k: v["sha256"] for k, v in files.items() if v["split"] == "train"},
                  "extra_reward": EXTRA_REWARD, "ridge": RIDGE, "price_scale_bb": PRICE_SCALE_BB,
                  "call_reduction_cap": CALL_REDUCTION_CAP})
    report = {"source_ledgers": files, "cases_sha256": sha(DIR / "cases.csv"), "head_sha256": sha(HEAD),
              "coef": coef, "splits": {s: compare(by_split[s], n, coef) for s, n in deals.items()},
              "leave_one_run_out": leave_one_run_out(rows, files)}
    write_atomic(DIR / "summary.json", report)
    print(json.dumps(report["splits"]["test"], indent=2))


def export():
    report = json.loads((DIR / "summary.json").read_bytes())
    if report["cases_sha256"] != sha(DIR / "cases.csv") or report["head_sha256"] != sha(HEAD):
        raise ValueError("Train and verify river head before exporting")
    shutil.copyfile(DIR / "cases.csv", PAPER / "data/river_reward_cases.csv")
    shutil.copyfile(DIR / "summary.json", PAPER / "data/river_reward.json")
    shutil.copyfile(Path(__file__).with_name("river_call_reward.py"), PAPER / "analysis/river_call_reward.py")
    path = PAPER / "data/provenance.json"
    provenance = json.loads(path.read_bytes())
    provenance["river_call_reward"] = {"archived_deals_reused": sum(s["deals"] for s in report["splits"].values()),
                                       "fresh": 0, "unique_total": provenance["small_pot_pilot"]["unique_total"]}
    for filename in ("cases.csv", "summary.json", "candidate.json"):
        artifact = DIR / filename
        provenance["sha256"][artifact.relative_to(EVAL.parent).as_posix()] = sha(artifact)
    write_atomic(path, provenance)


def evaluate(args):
    if args.hands <= 0 or not 0 <= args.policy_seed <= 2**64 - args.hands:
        raise ValueError("Expected positive hands and 64-bit policy seeds")
    policy = load_river_policy(reference(), HEAD, sha(PARENT), MODEL)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()) and not (args.output / "manifest.json").is_file():
        raise ValueError("Select a new output directory or an existing registered river evaluation")
    freeze(args.output / "manifest.json", {"candidate_sha256": sha(HEAD), "parent_sha256": sha(PARENT),
                                           "range_sha256": sha(MODEL), "hands": args.hands, "first_seed": args.policy_seed})
    client = SlumbotClient(.20)
    try:
        hands = collect(client, policy, args.output, args.hands, 1, args.policy_seed)
    finally:
        client.close()
    write_atomic(args.output / "summary.json", summarize(hands))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train")
    sub.add_parser("export")
    live = sub.add_parser("evaluate")
    live.add_argument("output", type=Path)
    live.add_argument("--hands", required=True, type=int)
    live.add_argument("--policy-seed", required=True, type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "train":
        train()
    elif args.command == "export":
        export()
    else:
        evaluate(args)
