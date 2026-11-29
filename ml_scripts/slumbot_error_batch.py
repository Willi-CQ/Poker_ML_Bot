"""Fixed-policy Slumbot batch, collected in resumable 500-hand blocks."""

import argparse
import json
from pathlib import Path

import torch

from evaluate_slumbot import SlumbotClient, write_json
from pot_control_policy import PARENT, load_pot_policy
from train_pot_control import EVAL, frozen_parent
from train_slumbot_pilot import collect
from train_slumbot_targeted import sha


HEAD = EVAL / "pot-control-2900010/weighted.pt"
BLOCK = 500
PROBES = ("fold_weak_offsuit_first_reraise", "check_back_first_river",
          "suppress_first_expensive_river_raise", "favor_first_flop_turn_check",
          "favor_first_flop_turn_call")


def config(args):
    return {"hands": args.hands, "seed": args.seed, "block_hands": BLOCK, "stack_bb": 200,
            "primary": "net unadjusted bb/100 over all new deals",
            "candidate_sha256": sha(HEAD), "parent_sha256": sha(PARENT), "probes": list(PROBES),
            "flop_turn_odds_multiplier": 4, "familywise_alpha": .05,
            "halves": "first and last half in deal order", "request_interval_seconds": .2}


def blocks(args):
    for offset in range(0,args.hands,BLOCK):
        yield args.output/f"block-{offset//BLOCK+1:02d}", offset


def run(args):
    manifest = config(args)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output/"manifest.json"
    if path.exists():
        if json.loads(path.read_bytes()) != manifest:
            raise ValueError("The existing batch has different weights, seeds or sample size")
    else:
        write_json(path, manifest, "x")
    policy = load_pot_policy(frozen_parent(), HEAD, manifest["parent_sha256"])
    client = SlumbotClient(manifest["request_interval_seconds"])
    try:
        for directory, offset in blocks(args):
            collect(client, policy, directory, BLOCK, offset+1, args.seed+offset)
    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("collect","discover","select-river","report"))
    parser.add_argument("output",type=Path)
    parser.add_argument("--hands", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=3100000)
    parser.add_argument("--follow", action="store_true", help="Audit each complete block while the collector runs")
    args = parser.parse_args()
    if args.hands < 2*BLOCK or args.hands % (2*BLOCK) or not 0 <= args.seed <= 2**64-args.hands:
        parser.error("Use an even number of complete 500-hand blocks and non-overflowing policy seeds")
    if args.follow and args.command not in ("report","select-river"):
        parser.error("--follow applies to report and select-river")
    torch.set_num_threads(1)
    if args.command == "collect":
        run(args)
    elif args.command == "discover":
        from slumbot_error_report import discovery
        from slumbot_commitment_analysis import register as register_commitment
        from slumbot_river_subgroups import register
        args.output.mkdir(parents=True, exist_ok=True)
        register_commitment(args.output, args.hands, BLOCK)
        register(args.output, args.hands)
        print(discovery(args.output))
    elif args.command == "select-river":
        from slumbot_error_report import lock_river_rule
        lock_river_rule(args, config(args), blocks(args))
    else:
        from slumbot_error_report import report
        report(args, config(args), blocks(args))


if __name__ == "__main__":
    main()
