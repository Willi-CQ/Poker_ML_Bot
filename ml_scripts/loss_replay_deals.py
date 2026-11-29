"""Extract losing live runs and resample only cards unseen when betting ended."""

import argparse
from collections import Counter
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
from phevaluator import evaluate_cards

from audit_slumbot_pipeline import terminal_payout
from evaluate_slumbot import write_json
from loss_replay_policy import FEATURES, decision
from pot_control_deals import complete_decks
from pot_control_policy import CARD_ID
from slumbot import BIG_BLIND, BOARD_COUNTS, STARTING_STACK, STREETS, information_state, parse_action
from slumbot_call_fold import DECK
from slumbot_error_batch import HEAD
from synthetic_fold_policy import new_run_directory
from train_slumbot_pilot import read_hands
from train_slumbot_targeted import sha


RUN_LOSS_BB100 = -150.
HAND_LOSS_BB = -50.
ROLLOUTS = 512
SEED = 3200000


def split_for(block):
    return "train" if block <= 12 else "validation" if block <= 14 else "test"


def resample(hand, rng, count):
    state = parse_action(hand["server_frames"][-1]["action"])
    known = BOARD_COUNTS[STREETS.index(state.history[-1]["street"])]
    hero = np.array([CARD_ID[c] for c in hand["hole_cards"]])
    villain = np.array([CARD_ID[c] for c in hand["server_frames"][-1]["bot_hole_cards"]])
    board = np.array([CARD_ID[c] for c in hand["board"][:known]], dtype=int)
    decks = complete_decks(rng, hero, board, np.tile(villain, (count, 1)))
    values = np.full(count, hand["winnings_chips"] / BIG_BLIND, dtype=np.float32)
    variable = state.folded is None and known < 5
    if variable:
        if min(state.spent) != STARTING_STACK:
            raise ValueError("Unfinished betting before showdown")
        for j, cards in enumerate(decks):
            runout = [DECK[c] for c in cards[4:9]]
            ours = evaluate_cards(*hand["hole_cards"], *runout)
            theirs = evaluate_cards(*hand["server_frames"][-1]["bot_hole_cards"], *runout)
            values[j] = ((ours < theirs) - (ours > theirs)) * STARTING_STACK / BIG_BLIND
    return decks, values, known, variable


def extract(hand):
    if terminal_payout(hand) != hand["winnings_chips"]:
        raise ValueError(f"Invalid settlement in hand {hand['hand']}")
    net = hand["winnings_chips"] / BIG_BLIND
    spots = []
    for frame, move in zip(hand["server_frames"][:-1], hand["decisions"], strict=True):
        state = parse_action(frame["action"])
        info = information_state(state, state.actor, frame["hole_cards"], frame["board"])
        x = decision(info)
        if x is None:
            continue
        spent = state.spent[state.actor] / BIG_BLIND
        spots.append({"step": move["step"], "street": info.street, "line": frame["action"], "board": frame["board"],
                      "features": x, "spent_bb": spent, "move": move["action_kind"],
                      "parent_fold": move["action_probabilities"]["fold"], "fold_minus_played_bb": -spent-net})
    return {"hand": hand["hand"], "seed": hand["policy_seed"], "cards": hand["hole_cards"],
            "net_bb": net, "decisions": len(hand["decisions"]), "spots": spots}


def generate(source, output):
    audit = json.loads((source/"summary.json").read_bytes())
    if audit["candidate_sha256"] != sha(HEAD) or audit["hands"] != 10000 or audit["block_hands"] != 500:
        raise ValueError("Expected the audited 10,000-hand pot-control batch")
    rng = np.random.default_rng(SEED)
    with new_run_directory(output) as dest:
        (dest/"deck").mkdir()
        (dest/"loss-runs").mkdir()
        blocks, hashes = [], {}
        counts = Counter()
        with (dest/"spots.jsonl").open("x", encoding="utf8") as ledger, (dest/"loss-hands.jsonl").open("x", encoding="utf8") as losses:
            for index, name in enumerate(sorted(audit["ledger_sha256"]), 1):
                file = source/name/"hands.jsonl"
                digest = sha(file)
                if digest != audit["ledger_sha256"][name]:
                    raise ValueError(f"Source ledger changed at {file}")
                hands = read_hands(file, 500, 500*(index-1)+1, audit["seed"]+500*(index-1))
                if len(hands) != 500:
                    raise ValueError(f"Incomplete block at {file}")
                bb100 = sum(h["winnings_chips"] for h in hands) / (5*BIG_BLIND)
                severe = bb100 <= RUN_LOSS_BB100
                if severe:
                    target = dest/"loss-runs"/name
                    target.mkdir()
                    copyfile(file, target/"hands.jsonl")
                split = split_for(index)
                blocks.append({"block": index, "split": split, "bb100": bb100, "severe": severe, "sha256": digest})
                cards, rewards, ids, prefix = [], [], [], []
                for hand in hands:
                    row = extract(hand)
                    row.update(block=index, split=split, training_net_bb=row["net_bb"])
                    # Mix ordinary play and expensive off-scope hands into the physical deck as controls.
                    if split == "train" and (row["spots"] or row["net_bb"] <= HAND_LOSS_BB or row["hand"] % 20 == 0):
                        deck, outcomes, known, variable = resample(hand, rng, ROLLOUTS)
                        cards.append(deck)
                        rewards.append(outcomes)
                        ids.append(row["hand"])
                        prefix.append(known)
                        row["training_net_bb"] = float(outcomes.mean())
                        counts["sampled_training_hands"] += 1
                        counts["sampled_with_open_allin_runout"] += int(variable)
                        counts["sampled_target_hands_with_open_allin_runout"] += int(variable and bool(row["spots"]))
                    ledger.write(json.dumps(row)+"\n")
                    if row["net_bb"] <= HAND_LOSS_BB:
                        losses.write(json.dumps({"block": index, "hand": row["hand"], "split": split, "net_bb": row["net_bb"],
                                                 "position": hand["position"], "cards": row["cards"], "spots": row["spots"]})+"\n")
                        counts["loss_hands"] += 1
                    counts[split+"_spots"] += len(row["spots"])
                if cards:
                    path = dest/"deck"/(name+".npz")
                    np.savez_compressed(path, hand=ids, known_board_cards=prefix, cards=cards, winnings_bb=rewards)
                    hashes[path.name] = sha(path)
                print(f"Extracted {name}, {split}, {bb100:+.1f} bb/100", flush=True)
        manifest = {"source": str(source), "source_report_sha256": sha(source/"summary.json"), "parent_sha256": sha(HEAD),
                    "features": list(FEATURES), "seed": SEED, "rollouts_per_hand": ROLLOUTS, "card_codes": DECK,
                    "deck_layout": "hero 2, opponent 2, board 5, remaining 43",
                    "run_loss_threshold_bb100": RUN_LOSS_BB100, "hand_loss_threshold_bb": HAND_LOSS_BB,
                    "blocks": blocks, "counts": counts, "deck_sha256": hashes,
                    "loss_hands_sha256": sha(dest/"loss-hands.jsonl"), "spots_sha256": sha(dest/"spots.jsonl")}
        write_json(dest/"manifest.json", manifest, "x")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    generate(args.source, args.output)
