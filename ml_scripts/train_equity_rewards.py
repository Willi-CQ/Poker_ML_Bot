"""Generate independent cards on historical lines and learn a terminal-call adjustment in chips."""

from collections import Counter, defaultdict
import csv
import json
from math import log, log1p
import re

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

from audit_equity_observer import csv_table
from decisions import ACTIONS, STREETS
from run_equity_observer import FIT, MODEL, PRIOR_TRIAL, ROOT, freeze, read_jsonl
from slumbot import BOARD_COUNTS, POSITIONS, STARTING_STACK, information_state, parse_action
from slumbot_call_fold import DECK, uniform_equity
from slumbot_equity_forecast import EquityForecast, rng_for
from slumbot_turn_archive import FIT as PRIOR_ARCHIVE
from train_turn_fold import PARENT, reference, sha

TEMPERATURE = 10.
PER_GROUP = 256
GROUPS = ("preflop_close", "flop_close", "turn_close", "river_close", "turn_focus_shove", "turn_focus_open")
SPLIT_SIZES = (("train", 154), ("validation", 51), ("test", 51))


def templates(model):
    focus = set()
    for folder in (PRIOR_ARCHIVE, PRIOR_TRIAL):
        with (folder / "focal-cases.csv").open(encoding="utf8") as stream:
            focus.update((int(r["seed"]), int(r["step"])) for r in csv.DictReader(stream))
    buckets = defaultdict(list)
    for path in model["source_sha256"]:
        for h in read_jsonl(ROOT / path):
            seed = h["policy_seed"]
            assignment = rng_for("template-split", seed).random()
            split = "train" if assignment < .6 else "validation" if assignment < .8 else "test"
            for d, f in zip(h["decisions"], h["server_frames"][:-1], strict=True):
                info = d["information_state"]
                if "call" not in info["legal_actions"]:
                    continue
                history = f["action"]
                if (seed, d["step"]) in focus:
                    match = re.search(r"b\d+$", history)
                    before = parse_action(history[:match.start()])
                    shove = history[:match.start()] + "b" + str(before.raise_bounds()[1])
                    if parse_action(shove).actor is not None:
                        buckets["turn_focus_shove", split].append((seed, shove))
                    if max(d["stacks_chips"]) > 0 and d["stacks_chips"][1 - f["client_pos"]] > 0:
                        buckets["turn_focus_open", split].append((seed, history))
                if info["street"] == "river" or d["stacks_chips"][1 - f["client_pos"]] == 0:
                    buckets[info["street"] + "_close", split].append((seed, history))
    return buckets


def features(equity, price_fraction, pot_after_call):
    edge = equity - price_fraction
    return [1., edge, edge * log1p(pot_after_call / 10.)]


def adjusted_call(p_call, p_fold, x, coef):
    """Absolute call mass; all other probability stays in its original action pair."""
    if p_call <= 0 or p_fold <= 0:
        return p_call
    return float((p_call + p_fold) * expit(log(p_call / p_fold) + np.dot(x, coef)))


def train_head(rows):
    train = [r for r in rows if r["split"] == "train" and r["closing_call"] and min(r["p_call"], r["p_fold"]) > 0]
    x = np.array([features(r["equity"], r["price_fraction"], r["pot_bb"] + r["call_bb"]) for r in train])
    mass = np.array([r["p_call"] + r["p_fold"] for r in train])
    odds0 = np.array([log(r["p_call"] / r["p_fold"]) for r in train])
    gain = np.array([r["reward_call_bb"] for r in train])
    def objective(beta):
        delta = x @ beta
        q = expit(odds0 + delta)
        # KL(Bern(q) || Bern(q0)) in logit space, stable at probability one.
        kl = q * delta - np.logaddexp(0, odds0 + delta) + np.logaddexp(0, odds0)
        loss = np.mean(mass * (-q * gain + TEMPERATURE * kl)) + .01 * (beta @ beta)
        grad = x.T @ (mass * q * (1 - q) * (TEMPERATURE * delta - gain)) / len(x) + .02 * beta
        return loss, grad
    opt = minimize(objective, np.zeros(3), method="BFGS", jac=True)
    if not opt.success:
        raise ValueError(opt.message)
    return opt.x.tolist(), len(train)


@torch.inference_mode()
def generate():
    model = json.loads(MODEL.read_bytes())
    observer, policy = EquityForecast(model), reference()
    anchors = templates(model)
    rows, used = [], set()
    for group in GROUPS:
        for split, count in SPLIT_SIZES:
            rng = rng_for("synthetic-equity-4200000", group, split)
            source = anchors[group, split]
            if not source:
                raise ValueError(f"No historical templates for {group}/{split}")
            for _ in range(count):
                seed, history = rng.choice(source)
                state = parse_action(history)
                while True:
                    cards = rng.sample(DECK, 2 + BOARD_COUNTS[state.street])
                    hero, board = cards[:2], cards[2:]
                    key = (history, *sorted(hero), *board)
                    if key in used:
                        continue
                    if group.startswith("turn_focus") and not .35 <= uniform_equity(tuple(hero), tuple(board)) < .60:
                        continue
                    used.add(key)
                    break
                forecast = observer.predict(state, hero, board)
                info = information_state(state, state.actor, hero, board)
                probs = policy.action_logits(info).softmax(0).tolist()
                closing = forecast["closing_call"]
                assert closing == (group != "turn_focus_open")
                rows.append({"example": len(rows) + 1, "group": group, "split": split, "source_seed": seed,
                             "street": STREETS[state.street], "seat": POSITIONS[state.actor], "history": history,
                             "hero": " ".join(hero), "board": " ".join(board), "closing_call": closing,
                             "pot_bb": forecast["pot_bb"], "call_bb": forecast["call_bb"],
                             "price_fraction": forecast["break_even_equity"], "equity": forecast["slumbot"]["equity"],
                             "win": forecast["slumbot"]["win"], "tie": forecast["slumbot"]["tie"],
                             "uniform_equity": forecast["uniform"]["equity"], "p_call": probs[ACTIONS.index("call")],
                             "p_fold": probs[ACTIONS.index("fold")], "reward_fold_bb": 0. if closing else None,
                             "reward_call_bb": forecast["call_minus_fold_bb"]})
    csv_table(FIT / "synthetic.csv", list(rows[0]), rows)
    coef, n = train_head(rows)
    diagnostics = {}
    for split, _ in SPLIT_SIZES:
        group = [r for r in rows if r["closing_call"] and r["split"] == split]
        gain = []
        for r in group:
            x = features(r["equity"], r["price_fraction"], r["pot_bb"] + r["call_bb"])
            call = adjusted_call(r["p_call"], r["p_fold"], x, coef)
            gain.append((call - r["p_call"]) * r["reward_call_bb"])
        diagnostics[split] = {"closing_examples": len(group), "teacher_gain_bb_per_example": float(np.mean(gain))}
    head = {"format": "closing-call-reward-v1", "coef": coef, "temperature_bb": TEMPERATURE, "l2": .01,
            "fitted_nonzero_support": n, "parent_sha256": sha(PARENT), "range_sha256": sha(MODEL),
            "synthetic_sha256": sha(FIT / "synthetic.csv"), "groups": dict(Counter(r["group"] for r in rows)),
            "splits": diagnostics}
    freeze(FIT / "closing-head.json", head)
    print(json.dumps(head), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    generate()
