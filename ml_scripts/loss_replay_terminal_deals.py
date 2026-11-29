"""Draw new hands on observed training-only shove lines, with exact call-or-fold settlement."""

import argparse
import json
from pathlib import Path

import numpy as np
from phevaluator import evaluate_cards
import torch

from evaluate_slumbot import write_json
from decisions import ACTIONS
from loss_replay_policy import FEATURES, decision
from pot_control_deals import complete_decks
from pot_control_policy import CARD_ID
from slumbot import BIG_BLIND, STARTING_STACK, information_state, parse_action
from slumbot_call_fold import DECK
from synthetic_fold_policy import new_run_directory
from train_loss_replay import baseline
from train_slumbot_targeted import sha


def training_shoves(source, replay):
    donors = []
    manifest = json.loads((replay/"manifest.json").read_bytes())
    for block in manifest["blocks"]:
        if block["split"] != "train":
            continue
        ledger = source / f"block-{block['block']:02d}" / "hands.jsonl"
        if sha(ledger) != block["sha256"]:
            raise ValueError("Training donor ledger has changed")
        with ledger.open(encoding="utf8") as stream:
            for hand in map(json.loads,stream):
                for frame in hand["server_frames"][:-1]:
                    state = parse_action(frame["action"])
                    if not state.street or set(state.legal_actions()) != {"fold","call"}:
                        continue
                    if state.spent[1-state.actor] != STARTING_STACK:
                        raise ValueError("A nonterminal call reached the terminal deck")
                    donors.append((hand["hand"], frame, hand["server_frames"][-1]["bot_hole_cards"]))
    if not donors:
        raise ValueError("No training-only all-in donors")
    return donors


@torch.inference_mode()
def generate(source, replay, output, contexts=2048, runouts=64):
    donors = training_shoves(source, replay)
    parent = baseline()
    rng = np.random.default_rng(3210000)
    n = contexts
    decks = np.empty((n,runouts,52), dtype=np.uint8)
    gains = np.empty((n,runouts),dtype=np.float32)
    x = np.zeros((n,len(FEATURES)),dtype=np.float32)
    active = np.zeros(n,dtype=bool)
    p_call = np.zeros(n,dtype=np.float32)
    ids, lines, used = [], [], set()
    for i in range(n):
        # Equal numbers of target opportunities and protected surrounding states.
        for _ in range(10000):
            number, frame, villain = donors[rng.integers(len(donors))]
            state = parse_action(frame["action"])
            board = [CARD_ID[c] for c in frame["board"]]
            opponent = [CARD_ID[c] for c in villain]
            available = np.setdiff1d(np.arange(52), board+opponent)
            hero = sorted(rng.choice(available,2,replace=False).tolist())
            key = (frame["action"], tuple(board), tuple(hero))
            if key in used or set(hero) == {CARD_ID[c] for c in frame["hole_cards"]}:
                continue
            hole = [DECK[c] for c in hero]
            info = information_state(state,state.actor,hole,frame["board"])
            features = decision(info)
            if (features is not None) == (i % 2 == 0):
                used.add(key)
                break
        else:
            raise ValueError("Not enough unique legal donor and hole-card combinations")
        deals = complete_decks(rng, hero, np.asarray(board), np.tile(opponent,(runouts,1)))
        invested = state.spent[state.actor] / BIG_BLIND
        for j, deal in enumerate(deals):
            public = [DECK[c] for c in deal[4:9]]
            ours = evaluate_cards(*hole,*public)
            theirs = evaluate_cards(*villain,*public)
            called_net = ((ours < theirs)-(ours > theirs))*STARTING_STACK / BIG_BLIND
            gains[i,j] = -invested-called_net
        if features is not None:
            x[i] = features
            active[i] = True
        p_call[i] = float(parent.action_logits(info).softmax(0)[ACTIONS.index("call")])
        ids.append(number)
        lines.append(frame["action"])
        decks[i] = deals
    with new_run_directory(output) as dest:
        path = dest/"terminal.npz"
        np.savez_compressed(path, cards=decks, features=x, eligible=active, parent_call=p_call,
                            fold_minus_call_bb=gains, source_hand=ids, history=lines)
        write_json(dest/"manifest.json", {"seed":3210000,"source_replay_sha256":sha(replay/"manifest.json"),
                   "training_donors":len(donors), "contexts":n,"runouts_per_context":runouts,
                   "eligible":int(active.sum()),"file_sha256":sha(path)}, "x")
    print(f"{n} new private/public decision states, {n*runouts} complete all-in deals",flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "replay", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    generate(args.source, args.replay, args.output)
