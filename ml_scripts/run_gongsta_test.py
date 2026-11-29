"""Record 500 Gongsta hands in 100 consecutive five-hand blocks."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
import csv
import json
import os
from pathlib import Path
import sys

import torch

from evaluate_policy import POSITIONS, load_policy, summarize_deals
from game import BIG_BLIND, STARTING_STACK
from gongsta_cfr import gongsta_cfr_opponent, gongsta_hand_diagnostics
from main import start_hand
from preflop_all_in import breakeven_equity, history_key, is_all_in_decision


HANDS_PER_BLOCK = 5
TOTAL_BLOCKS = 100
TOTAL_HANDS = TOTAL_BLOCKS * HANDS_PER_BLOCK


def play_hand(policy, seed, position, number):
    bot_decisions = []
    opponent_decisions = []
    all_in = None

    def choose(information, rng=None, decision_records=None):
        nonlocal all_in
        action = policy(information, rng=rng, decision_records=bot_decisions)
        if is_all_in_decision(information):
            head = policy.all_in_head
            observations = head.history_counts.get(history_key(information), 0) if head else 0
            all_in = {
                "decision_index": len(bot_decisions) - 1,
                "action": action,
                "call_probability": bot_decisions[-1]["action_probabilities"]["call"],
                "breakeven_equity": breakeven_equity(information),
                "outcome_head_observations": observations,
            }
        return action

    def choose_opponent(player, opponent, pot, board, street, legal, rng, action_history):
        action = gongsta_cfr_opponent(player, opponent, pot, board, street, legal, rng, action_history)
        opponent_decisions.append({
            "history_length": len(action_history),
            "street": street,
            "position": player["position"],
            "legal_actions": list(legal),
            "pot": pot,
            "stack": player["stack"],
            "committed": player["bet"],
            "action": action,
        })
        return action

    policy.begin_episode(seed + 3)
    hand = start_hand(
        seed=seed,
        agent_position=position,
        agent_policy=choose,
        opponent_policy=choose_opponent,
        opponent_name="gongsta_cfr",
        write_rollout=False,
    )
    net = hand[POSITIONS[position]]["stack"] - STARTING_STACK
    return {
        "hand": number,
        "block": (number - 1) // HANDS_PER_BLOCK + 1,
        "hand_in_block": (number - 1) % HANDS_PER_BLOCK + 1,
        "seed": seed,
        "position": position,
        "net_chips": net,
        "outcome": "win" if net > 0 else "loss" if net < 0 else "split",
        "hand_result": hand,
        "bot_decisions": bot_decisions,
        "opponent_decisions": opponent_decisions,
        "opponent_diagnostics": gongsta_hand_diagnostics(),
        "preflop_all_in": all_in,
    }


def totals(hands):
    chips = [hand["net_chips"] for hand in hands]
    outcomes = Counter(hand["outcome"] for hand in hands)
    return {
        "hands": len(chips),
        "net_chips": sum(chips),
        "won_chips": sum(chip for chip in chips if chip > 0),
        "lost_chips": -sum(chip for chip in chips if chip < 0),
        "wins": outcomes["win"],
        "losses": outcomes["loss"],
        "splits": outcomes["split"],
        "full_stack_losses": chips.count(-STARTING_STACK),
    }


def summarize(hands):
    blocks = []
    for start in range(0, len(hands), HANDS_PER_BLOCK):
        block = hands[start:start + HANDS_PER_BLOCK]
        blocks.append({
            "block": block[0]["block"],
            "first_hand": block[0]["hand"],
            "last_hand": block[-1]["hand"],
            **totals(block),
        })
    total = totals(hands)
    all_ins = [hand for hand in hands if hand["preflop_all_in"] is not None]
    stats = {
        **total,
        **summarize_deals([block["net_chips"] / HANDS_PER_BLOCK for block in blocks]),
        "first_half_chips": sum(block["net_chips"] for block in blocks[:len(blocks) // 2]),
        "second_half_chips": sum(block["net_chips"] for block in blocks[len(blocks) // 2:]),
        "positive_blocks": sum(block["net_chips"] > 0 for block in blocks),
        "negative_blocks": sum(block["net_chips"] < 0 for block in blocks),
        "even_blocks": sum(block["net_chips"] == 0 for block in blocks),
        "by_position": {
            position: totals([hand for hand in hands if hand["position"] == position])
            for position in POSITIONS
        },
        "preflop_all_in": {
            "opportunities": len(all_ins),
            **{
                action: totals([hand for hand in all_ins if hand["preflop_all_in"]["action"] == action])
                for action in ("call", "fold")
            },
        },
        "cfr_decisions": sum(hand["opponent_diagnostics"]["decisions"] for hand in hands),
        "cfr_missing_infosets": sum(hand["opponent_diagnostics"]["missing_infosets"] for hand in hands),
    }
    return stats, blocks


def load_prefix(directory, seed, checkpoint):
    report = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if (
        report["seed_start"] != seed
        or report["checkpoint"]["sha256"] != checkpoint["sha256"]
        or report["opponent"] != "gongsta_cfr"
        or report["hands_per_block"] != HANDS_PER_BLOCK
    ):
        raise ValueError("The recorded prefix uses a different test setup")
    with (directory / "hands.jsonl").open(encoding="utf-8") as source:
        hands = [json.loads(line) for line in source]
    if len(hands) % HANDS_PER_BLOCK or not 0 < len(hands) < TOTAL_HANDS:
        raise ValueError("The recorded prefix must contain complete five-hand blocks")
    seats = tuple(POSITIONS)
    for index, hand in enumerate(hands):
        if (
            hand["hand"] != index + 1
            or hand["seed"] != seed + index
            or hand["position"] != seats[index % len(seats)]
            or hand["block"] != index // HANDS_PER_BLOCK + 1
            or hand["hand_in_block"] != index % HANDS_PER_BLOCK + 1
        ):
            raise ValueError(f"Unexpected recorded hand at index {index + 1}")
    summary, blocks = summarize(hands)
    if summary != report["summary"] or blocks != report["blocks"]:
        raise ValueError("The recorded prefix and its summary disagree")
    return hands


@torch.inference_mode()
def run(policy, seed, output, hands):
    seats = tuple(POSITIONS)
    with (output / "hands.jsonl").open("x", encoding="utf-8") as ledger, open(os.devnull, "w") as sink:
        for record in hands:
            ledger.write(json.dumps(record) + "\n")
        ledger.flush()
        for index in range(len(hands), TOTAL_HANDS):
            with redirect_stdout(sink):
                record = play_hand(policy, seed + index, seats[index % len(seats)], index + 1)
            ledger.write(json.dumps(record) + "\n")
            ledger.flush()
            hands.append(record)
            if (index + 1) % HANDS_PER_BLOCK == 0:
                print(f"Completed block {record['block']}/{TOTAL_BLOCKS}", file=sys.stderr, flush=True)
    return hands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1600000, help="first of 500 consecutive deal seeds")
    parser.add_argument("--prefix", type=Path, help="complete blocks from a recorded run to extend")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**64 - TOTAL_HANDS - 2:
        parser.error("the deck and policy seeds must fit in an unsigned 64-bit integer")
    if args.output.exists():
        parser.error(f"output directory already exists: {args.output}")

    torch.set_num_threads(1)
    policy, checkpoint = load_policy(args.checkpoint)
    prefix = load_prefix(args.prefix, args.seed, checkpoint) if args.prefix else []
    reused_hands = len(prefix)
    args.output.mkdir(parents=True, exist_ok=False)
    hands = run(policy, args.seed, args.output, prefix)
    summary, blocks = summarize(hands)
    report = {
        "schema_version": 1,
        "checkpoint": checkpoint,
        "opponent": "gongsta_cfr",
        "seed_start": args.seed,
        "starting_stack_chips": STARTING_STACK,
        "big_blind_chips": BIG_BLIND,
        "hands_per_block": HANDS_PER_BLOCK,
        "reused_hands": reused_hands,
        "summary": summary,
        "blocks": blocks,
    }
    with (args.output / "blocks.csv").open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=blocks[0].keys())
        writer.writeheader()
        writer.writerows(blocks)
    with (args.output / "summary.json").open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
