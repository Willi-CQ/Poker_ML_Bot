"""Collect consecutive deals for the frozen 10,000-hand Slumbot river-candidate trial."""

import argparse
import gzip
import http.client
import json
from pathlib import Path
import time

import torch

from audit_slumbot_pipeline import terminal_payout
from evaluate_slumbot import SlumbotClient, play
from run_equity_observer import freeze
from slumbot import ProtocolError
from train_river_call_reward import EVAL, HEAD, MODEL, PARENT, load_river_policy, reference, sha


N, SEED, BLOCK = 10_000, 5_100_000, 100
TRIAL = EVAL / "slumbot-river-consistency-5100000"


def protocol():
    return {"hands": N, "first_policy_seed": SEED, "candidate_sha256": sha(HEAD),
            "range_sha256": sha(MODEL), "parent_sha256": sha(PARENT),
            "opponent": "Anonymous server-dealt Slumbot, 200 BB per hand. Frozen candidate in both seats.",
            "primary": "Realised net BB per 100 hands and a two-sided t interval across 100 consecutive 100-hand blocks.",
            "secondary": "Block signs, worst and best block, peak-to-trough drawdown, halves, seats and eligible river actions.",
            "river": "Score the public pre-action forecast on the final reveal. Price the call-to-fold shift against the parent on the same river states.",
            "previous_hands_included": 0}


def records(directory):
    for ledger in sorted(directory.glob("hands-*.jsonl.gz")):
        with gzip.open(ledger, "rt", encoding="utf8") as stream:
            yield from map(json.loads, stream)


def collect(directory, first, count, max_seconds=None):
    return collect_fixed(directory, first, count, N, SEED, protocol(),
                         lambda: load_river_policy(reference(), HEAD, sha(PARENT), MODEL), max_seconds)


def collect_fixed(directory, first, count, total, seed, manifest, load_policy, max_seconds=None):
    """Play and checkpoint a predeclared fixed policy over consecutive server deals."""
    if not 1 <= first <= first + count - 1 <= total:
        raise ValueError("Deal indices outside the trial")
    directory.mkdir(parents=True, exist_ok=True)
    freeze(directory / "manifest.json", manifest)
    ledger = directory / f"hands-{first:05d}.jsonl.gz"
    # A closed gzip member per settled hand keeps previously flushed hands readable on restart.
    done = 0
    if ledger.exists():
        with gzip.open(ledger, "rt", encoding="utf8") as stream:
            for done, line in enumerate(stream, 1):
                h = json.loads(line)
                if (h["hand"], h["policy_seed"]) != (first+done-1, seed+first+done-2) or done > count:
                    raise ValueError("Unexpected prior ledger sequence")
    if done == count:
        return
    policy = load_policy()
    started = time.monotonic()
    failures = 0
    client = SlumbotClient(.20)
    try:
        for number in range(first + done, first + count):
            while True:
                if max_seconds and time.monotonic() - started >= max_seconds:
                    print("Planned checkpoint at", number - 1, flush=True)
                    return
                try:
                    hand = play(client, policy, number, seed + number - 1)
                    break
                except (OSError, http.client.HTTPException, ProtocolError) as exc:
                    client.close()
                    failures += 1
                    with (directory / f"interruptions-{first:05d}.jsonl").open("a", encoding="utf8") as log:
                        log.write(json.dumps({"next_hand": number, "consecutive": failures,
                                              "error": type(exc).__name__, "message": str(exc)}) + "\n")
                    print("Interrupted before settlement", number, str(exc), flush=True)
                    if failures >= 5 or (isinstance(exc, ProtocolError) and "HTTP 429" not in str(exc)
                                          and not any(f"HTTP {code}" in str(exc) for code in (500, 502, 503, 504))):
                        return
                    time.sleep(min(90, 5 * 2**failures))
                    client = SlumbotClient(.20)
            if terminal_payout(hand) != hand["winnings_chips"]:
                raise ValueError(f"Chip settlement mismatch on hand {number}")
            with gzip.open(ledger, "at", compresslevel=3, encoding="utf8", newline="\n") as stream:
                stream.write(json.dumps(hand, separators=(",", ":"), allow_nan=False) + "\n")
            failures = 0
            if number == first or number % 100 == 0:
                print(f"Settled {number}/{total}", flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--max-seconds", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    collect(args.output, args.first, args.count, args.max_seconds)
