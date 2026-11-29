"""Prospective single-policy Slumbot evaluation and chronological fine-tuning export."""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from audit_slumbot_pipeline import verify_policy
from evaluate_slumbot import SlumbotClient, summarize, write_json
from loss_replay_deals import extract
from loss_replay_policy import FEATURES, load_loss_replay
from slumbot import BIG_BLIND, parse_action, to_wire_action
from slumbot_error_batch import HEAD
from train_loss_replay import baseline, rate_bb
from train_pot_control import EVAL
from train_slumbot_pilot import collect, read_hands
from train_slumbot_targeted import sha


COUNT = 5000
SEED = 3500000
MODEL = EVAL / "loss-replay-guarded-3210011/weighted.pt"


def run_manifest():
    return {"hands": COUNT, "seed": SEED, "stack_bb": 200, "model": MODEL.relative_to(EVAL).as_posix(),
            "candidate_sha256": sha(MODEL), "parent_sha256": sha(HEAD), "request_interval_seconds": .20,
            "primary": "raw net bb/100, ten chronological blocks of 500, two-sided 95% block t interval",
            "design": "all hands played by the same frozen candidate, server-assigned cards",
            "future_finetuning_split": {"train": [1,3000], "validation": [3001,4000], "test": [4001,5000]},
            "public_spot_features": list(FEATURES)}


def finetuning_row(hand):
    row = extract(hand)
    terminal = hand["server_frames"][-1]
    opponent = terminal.get("bot_hole_cards", [])
    cards = [*hand["hole_cards"], *opponent, *hand["board"]]
    if (len(opponent) != 2 or len(cards) != len(set(cards))
            or terminal["winnings"] != hand["winnings_chips"]):
        raise ValueError(f"Inconsistent terminal data in hand {row['hand']}")
    row["split"] = "train" if row["hand"] <= 3000 else "validation" if row["hand"] <= 4000 else "test"
    row["position"] = hand["position"]
    frames = hand["server_frames"]
    for step, (frame, log, reply) in enumerate(zip(frames[:-1], hand["decisions"], frames[1:], strict=True)):
        wire = to_wire_action(parse_action(frame["action"]), log["action_kind"])
        prefix = frame["action"] + wire
        history = reply["action"]
        if (frame.get("bot_hole_cards") or log["step"] != step or wire != log["wire_action"]
                or not history.startswith(prefix) or history[len(prefix):len(prefix) + 1].isdigit()):
            raise ValueError(f"Inconsistent public transcript in hand {row['hand']}, step {step}")
    for spot in row["spots"]:
        log = hand["decisions"][spot["step"]]
        spot["behavior_fold"] = spot.pop("parent_fold")
        spot["behavior_probabilities"] = log["action_probabilities"]
    return row


@torch.inference_mode()
def audit(directory, hands, policy):
    if len(hands) != COUNT:
        raise ValueError("Incomplete live run")
    replayed = verify_policy(hands, policy)
    ledger = directory/"hands.jsonl"
    export = directory/"finetuning.jsonl"
    staging = directory/"finetuning.partial"
    actions, split_hands, split_spots = Counter(), Counter(), Counter()
    with staging.open("w",encoding="utf8") as stream:
        for hand in hands:
            row = finetuning_row(hand)
            split = row["split"]
            split_hands[split] += 1
            split_spots[split] += len(row["spots"])
            for spot in row["spots"]:
                actions[spot["move"]] += 1
            stream.write(json.dumps(row)+"\n")
    staging.replace(export)
    values = [hand["winnings_chips"]/BIG_BLIND for hand in hands]
    result = {"primary": rate_bb(values), "net_bb": sum(values), "game": summarize(hands),
              "target_actions": actions, "split_hands": split_hands, "split_spots": split_spots,
              "replayed_decisions": replayed, "ledger_sha256": sha(ledger), "finetuning_sha256": sha(export),
              "manifest_sha256": sha(directory/"manifest.json")}
    tmp = directory/"summary.partial"
    write_json(tmp,result,"w")
    tmp.replace(directory/"summary.json")
    print(json.dumps(result["primary"]),flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command",choices=("collect","audit"))
    cli.add_argument("directory",type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    plan = run_manifest()
    root = args.directory
    root.mkdir(parents=True,exist_ok=True)
    path = root/"manifest.json"
    if not path.exists() and args.command == "collect":
        write_json(path,plan,"x")
    if json.loads(path.read_bytes()) != plan:
        raise ValueError("Existing run uses a different checkpoint or protocol")
    policy = load_loss_replay(baseline(),MODEL,plan["parent_sha256"])
    if args.command == "collect":
        client = SlumbotClient(plan["request_interval_seconds"])
        try:
            hands = collect(client,policy,root,COUNT,1,SEED)
        finally:
            client.close()
    else:
        hands = read_hands(root/"hands.jsonl",COUNT,1,SEED)
    audit(root,hands,policy)


if __name__ == "__main__":
    main()
