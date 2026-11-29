"""Reproduce the Slumbot pipeline audit from completed, disjoint hand ledgers."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import accumulate, combinations
import json
import math
from pathlib import Path
from random import Random
from statistics import mean, median, stdev

import torch

from evaluate_policy import PROJECT_ROOT, load_policy
from game import BIG_BLIND as LOCAL_BIG_BLIND, SMALL_BLIND as LOCAL_SMALL_BLIND
from evaluate_slumbot_bb_defense import (
    BASE, CONTINUATION, EVAL, PHASE_B, PILOT, TARGETED, BigBlindDefense, is_min_open, smoothed_action,
    teacher_counts, training_ledgers,
)
from decisions import ACTIONS, starting_hand_details
from slumbot import BIG_BLIND, POSITIONS, STARTING_STACK, decode_card, information_state, parse_action
from slumbot_call_fold import DECK, uniform_equity


FRESH = "slumbot-audit-2000-2400000"
DEFENSE = "slumbot-bb-defense-2500000"
ARCHIVE = (
    ("slumbot-200-1700000", 200, {None: "base"}),
    (PILOT + "/test", 200, {None: "pilot"}),
    (CONTINUATION + "/test", 400, {"starting": "pilot", "continued": "continuation"}),
    (PHASE_B + "/live", 400, {"starting": "pilot", "continued": "phase_b"}),
    ("slumbot-phase-b-500-2200000", 500, {None: "phase_b"}),
    (TARGETED + "/test", 400, {"starting": "phase_b", "continued": "targeted"}),
)
PROBES = ("weak_offsuit_fold_vs_reraise", "river_no_raise_ge10bb", "river_check_back")


def rate(values):
    """Input is chip profit (or a paired chip difference) per dealt hand."""
    scale = 100 / BIG_BLIND
    average = mean(values) * scale
    margin = 1.96 * stdev(values) * scale / math.sqrt(len(values)) if len(values) > 1 else None
    return {"hands": len(values), "bb100": average,
            "ci95": [average - margin, average + margin] if margin is not None else None}


def river_share(hand, frame):
    from phevaluator import evaluate_cards

    opponent = hand["server_frames"][-1]["bot_hole_cards"]
    hero = evaluate_cards(*frame["hole_cards"], *frame["board"])
    other = evaluate_cards(*opponent, *frame["board"])
    return (hero < other) + 0.5 * (hero == other)


def terminal_payout(hand):
    frame = hand["server_frames"][-1]
    state = parse_action(frame["action"])
    seat = POSITIONS.index(hand["position"])
    if state.actor is not None or state.history != tuple(hand["action_history"]):
        raise ValueError("Incomplete or inconsistent terminal action history")
    if state.folded is not None:
        return -state.spent[seat] if state.folded == seat else state.spent[1 - seat]
    return (2 * river_share(hand, frame) - 1) * min(state.spent)


def read_ledger(directory, expected, used_seeds):
    path = EVAL / directory / "hands.jsonl"
    with path.open(encoding="utf8") as stream:
        hands = [json.loads(line) for line in stream]
    if len(hands) != expected:
        raise ValueError(f"{directory} has {len(hands)} hands, expected {expected}")
    for hand in hands:
        seed = hand["policy_seed"]
        frames = hand["server_frames"]
        if any(frame.get("bot_hole_cards") for frame in frames[:-1]):
            raise ValueError(f"Opponent cards exposed before settlement at {directory}, seed {seed}")
        opponent = frames[-1].get("bot_hole_cards", [])
        cards = [*hand["hole_cards"], *opponent, *hand["board"]]
        if len(opponent) != 2 or len(cards) != len(set(cards)):
            raise ValueError(f"Missing or inconsistent settlement cards at {directory}, seed {seed}")
        if (seed in used_seeds or terminal_payout(hand) != hand["winnings_chips"]
                or frames[-1]["winnings"] != hand["winnings_chips"]):
            raise ValueError(f"Duplicated policy seed or payout mismatch at {directory}, seed {seed}")
        used_seeds.add(seed)
    return hands


def alternatives(hand):
    """Final chip returns for three independent one-change policies, first match per hand."""
    result = {}
    seat = POSITIONS.index(hand["position"])
    for decision, frame in zip(hand["decisions"], hand["server_frames"][:-1], strict=True):
        info = decision["information_state"]
        actions = info["legal_actions"]
        invested = STARTING_STACK - decision["stacks_chips"][seat]
        if info["street"] == "preflop" and PROBES[0] not in result:
            (rank1, suit1), (rank2, suit2) = frame["hole_cards"]
            weak = suit1 != suit2 and rank1 != rank2 and "A" not in (rank1, rank2)
            history = hand["action_history"][:info["history_length"]]
            raises = sum(a["action_kind"] in ("bet", "raise") for a in history)
            if weak and raises >= 2 and "fold" in actions:
                result[PROBES[0]] = -invested
        if info["street"] != "river":
            continue
        pot = decision["pot_chips"]
        bets = decision["street_bets_chips"]
        price = bets[1 - seat] - bets[seat]
        if PROBES[1] not in result and "raise" in actions and price >= 10 * BIG_BLIND:
            probs = decision["action_probabilities"]
            call_given_no_raise = probs["call"] / (probs["call"] + probs["fold"])
            call_gain = river_share(hand, frame) * (pot + price) - price
            result[PROBES[1]] = -invested + call_given_no_raise * call_gain
        if PROBES[2] not in result and seat == 1 and "check" in actions:
            result[PROBES[2]] = -invested + river_share(hand, frame) * pot
    return result


def decisions_by_line(hands):
    counts = defaultdict(Counter)
    first_bet_fractions = []
    sized = min_sized = 0
    shoves = outcome_matches = 0
    for h in hands:
        for d in h["decisions"]:
            info = d["information_state"]
            kind = d["action_kind"]
            if kind in ("bet", "raise"):
                sized += 1
                min_sized += int(d["wire_action"][1:]) == d["raise_to_bounds_chips"][0]
                if kind == "bet" and info["street"] != "preflop":
                    first_bet_fractions.append(int(d["wire_action"][1:]) / d["pot_chips"])
            if info["street"] != "preflop":
                actions = "facing_bet" if "call" in info["legal_actions"] else "free_check"
                counts[info["street"] + "_" + actions][kind] += 1
                continue
            before = h["action_history"][:info["history_length"]]
            n = sum(a["action_kind"] in ("bet", "raise") for a in before)
            if d["facing_preflop_all_in"]:
                shoves += 1
                outcome_matches += d["outcome_head_observations"] > 0
            line = "shove" if d["facing_preflop_all_in"] else ("unraised", "vs_open", "vs_3bet", "vs_4bet_plus")[min(n, 3)]
            counts["preflop_" + line][kind] += 1
    return {"actions": counts, "bets_and_raises": sized, "minimum_size": min_sized,
            "preflop_shoves": shoves, "gongsta_outcome_history_hits": outcome_matches,
            "median_postflop_first_bet_fraction_of_pot": median(first_bet_fractions) if first_bet_fractions else None}


def first_bet_sizes(hands):
    groups = defaultdict(list)
    for hand in hands:
        street = "preflop"
        bets = {POSITIONS[0]: BIG_BLIND, POSITIONS[1]: BIG_BLIND // 2}
        pot = sum(bets.values())
        for row in hand["action_history"]:
            if street != row["street"]:
                street = row["street"]
                bets = dict.fromkeys(POSITIONS, 0)
            pos, target = row["position"], row["bet_to"]
            payment = target - bets[pos]
            if street != "preflop" and row["action_kind"] == "bet":
                player = "hero" if pos == hand["position"] else "slumbot"
                groups[player + "_" + street].append(payment / pot)
            pot += payment
            bets[pos] = target
    return {key: {"bets": len(v), "median_fraction": median(v),
                  "at_least_half_pot": sum(x >= 0.5 for x in v),
                  "under_tenth_pot": sum(x < 0.1 for x in v)} for key, v in sorted(groups.items())}


def summarize(hands):
    values = [h["winnings_chips"] for h in hands]
    outcomes = defaultdict(list)
    flop_pots = defaultdict(list)
    deltas = {name: [] for name in PROBES}
    reached = Counter()
    for h in hands:
        value = h["winnings_chips"]
        last = h["action_history"][-1]
        outcome = "showdown"
        if last["action_kind"] == "fold":
            outcome = "hero_fold" if last["position"] == h["position"] else "opponent_fold"
        outcomes[outcome].append(value)
        # The flop pot is determined by both matched preflop contributions.
        pre = [a for a in h["action_history"] if a["street"] == "preflop"]
        group = "ended_preflop"
        if pre[-1]["action_kind"] != "fold":
            pot = 2 * pre[-1]["bet_to"] / BIG_BLIND
            group = "preflop_all_in" if pot == 2 * STARTING_STACK / BIG_BLIND else (
                "flop_pot_ge20bb" if pot >= 20 else "flop_pot_lt20bb")
        flop_pots[group].append(value)
        changed = alternatives(h)
        reached.update(changed.keys())
        for name in PROBES:
            deltas[name].append(changed.get(name, value) - value)

    def contributions(groups):
        return {name: {"hands": len(v), "net_bb": sum(v) / BIG_BLIND,
                       "bb100_over_all_hands": sum(v) / BIG_BLIND * 100 / len(values)}
                for name, v in sorted(groups.items())}

    return {
        **rate(values), "net_bb": sum(values) / BIG_BLIND,
        "wins": sum(x > 0 for x in values), "splits": values.count(0),
        "stack_losses": values.count(-STARTING_STACK), "stack_wins": values.count(STARTING_STACK),
        "by_position": {p: rate([h["winnings_chips"] for h in hands if h["position"] == p]) for p in POSITIONS},
        "server_baseline": rate([h["baseline_winnings_chips"] for h in hands]),
        "by_outcome": contributions(outcomes), "by_preflop_pot": contributions(flop_pots),
        **decisions_by_line(hands),
        "first_bet_sizes": first_bet_sizes(hands),
        "single_interventions": {key: {"reached": reached[key], "paired_delta": rate(v),
                                       "alternative_bb100": mean(x + d for x, d in zip(values, v)) * 100 / BIG_BLIND}
                                 for key, v in deltas.items()},
    }


def opponent_examples(hand):
    """Learn Slumbot's action with Slumbot as actor. Its own cards are known at settlement."""
    cards = hand["server_frames"][-1]["bot_hole_cards"]
    hand_class, bucket = starting_hand_details([decode_card(card) for card in cards])
    raises = 0
    street_bets = {"button_sb": BIG_BLIND // 2, "big_blind": BIG_BLIND}
    for row in hand["action_history"]:
        if row["street"] != "preflop":
            break
        pos, action = row["position"], row["action_kind"]
        high = max(street_bets.values())
        price = (high - street_bets[pos]) / BIG_BLIND
        if pos != hand["position"] and price > 0:
            legal = ("call", "fold") if high == STARTING_STACK else ("call", "fold", "raise")
            price_band = sum(price > edge for edge in (1, 3, 10, 50))
            line = (legal, pos, min(raises, 4), price_band)
            yield line, bucket, hand_class, action
        street_bets[pos] = row["bet_to"]
        raises += action in ("bet", "raise")


def training_signal_coverage(hands):
    from train_slumbot_targeted import PREFLOP_PRICE_BB, preflop_share

    counts = Counter()
    for h in hands:
        counts["opponent_actions_with_own_cards_at_settlement"] += len(h["action_history"]) - len(h["decisions"])
        for d in h["decisions"]:
            if not d["facing_preflop_all_in"]:
                continue
            seat = POSITIONS.index(h["position"])
            bets = d["street_bets_chips"]
            price = bets[1 - seat] - bets[seat]
            if price < PREFLOP_PRICE_BB * BIG_BLIND:
                continue
            equity = preflop_share(h["hole_cards"], h["server_frames"][-1]["bot_hole_cards"], h["policy_seed"])
            ev = equity * (d["pot_chips"] + price) - price
            counts["call_ev_positive" if ev > 0 else "call_ev_negative" if ev < 0 else "call_ev_zero"] += 1
    return counts


def review_preflop_shoves(hands):
    from evaluate_postflop import showdown_share
    from train_slumbot_targeted import preflop_share

    rows = []
    for h in hands:
        for d in h["decisions"]:
            if not d["facing_preflop_all_in"]:
                continue
            seat = POSITIONS.index(h["position"])
            price = d["stacks_chips"][seat]
            final_pot = d["pot_chips"] + price
            opponent = h["server_frames"][-1]["bot_hole_cards"]
            share = preflop_share(h["hole_cards"], opponent, h["policy_seed"])
            ev = (final_pot * share - price) / BIG_BLIND
            exact = None
            if abs(ev) <= 10:
                exact_share, runouts = showdown_share(h["hole_cards"], [], opponent)
                exact = {"runouts": runouts, "share": exact_share, "call_ev_bb": (final_pot * exact_share - price) / BIG_BLIND}
            rows.append({"hand": h["hand"], "paid_before_bb": (STARTING_STACK - price) / BIG_BLIND,
                         "action": d["action_kind"], "call_probability": d["action_probabilities"]["call"],
                         "pot_odds": price / final_pot, "sampled_share": share,
                         "call_ev_vs_revealed_bb": ev, "exact_if_within_10bb": exact})
    return rows


def teacher_probe(training, holdout):
    """Smoothed empirical frequencies. All counts come solely from training hands."""
    counts = defaultdict(Counter)
    training_decisions = 0
    for h in training:
        for line, bucket, hand_class, action in opponent_examples(h):
            training_decisions += 1
            for key in ((line,), (line, bucket), (line, hand_class)):
                counts[key][action] += 1
    scores = []
    coverage = Counter()
    for h in holdout:
        losses = []
        for line, bucket, hand_class, action in opponent_examples(h):
            by_line, by_bucket, by_class = (counts[k] for k in ((line,), (line, bucket), (line, hand_class)))
            legal = line[0]
            prior, cards = smoothed_action(action, legal, by_line, by_bucket, by_class)
            losses.append((-math.log(prior), -math.log(cards)))
            coverage["seen_line"] += bool(by_line)
            coverage["seen_hand_class_in_line"] += bool(by_class)
        scores.append(losses)
    n = sum(map(len, scores))
    total_line = sum(x for hand in scores for x, _ in hand)
    total_cards = sum(y for hand in scores for _, y in hand)
    delta = (total_cards - total_line) / n
    # Ratio of total loss to decisions. Cluster by dealt hand, including zero-decision hands.
    residuals = [sum(y - x - delta for x, y in hand) for hand in scores]
    margin = 1.96 * stdev(residuals) * math.sqrt(len(scores)) / n
    return {"training_hands": len(training), "training_decisions": training_decisions,
            "test_hands": len(scores), "test_decisions": n, **coverage, "line_nll": total_line / n,
            "line_and_cards_nll": total_cards / n, "paired_delta_nll": delta, "ci95": [delta-margin, delta+margin]}


@torch.inference_mode()
def preflop_sweep():
    policy, _ = load_policy(BASE)
    deck = [rank + suit for rank in "23456789TJQKA" for suit in "cdhs"]
    rows = {}
    # No later head applies at these non-all-in preflop decisions.
    for history in ("", "b200", "b250", "b200b600", "b200b300b1800"):
        state = parse_action(history)
        probabilities = []
        for combo in combinations(deck, 2):
            info = information_state(state, state.actor, list(combo), [])
            probabilities.append(policy.action_logits(info).softmax(-1)[ACTIONS.index("raise")].item())
        rows[history or "unopened"] = {"combos": len(probabilities), "min_raise_p": min(probabilities),
                                      "mean_raise_p": mean(probabilities), "max_raise_p": max(probabilities)}
    return rows


def local_free_folds():
    results = {}
    for opponent in ("gongsta_cfr", "random"):
        ledgers = EVAL / "phase-b-regression-2100000" / opponent / "hands.jsonl"
        counts = defaultdict(Counter)
        with ledgers.open(encoding="utf8") as stream:
            for line in stream:
                h = json.loads(line)
                group = counts[h["variant"]]
                group["hands"] += 1
                street = "preflop"
                bets = {POSITIONS[0]: LOCAL_BIG_BLIND, POSITIONS[1]: LOCAL_SMALL_BLIND}
                for action in h["hand_result"]["action_history"]:
                    if action["street"] != street:
                        street = action["street"]
                        bets = dict.fromkeys(POSITIONS, 0)
                    seat = action["position"]
                    if bets[seat] == max(bets.values()):
                        actor = "hero" if seat == h["position"] else "opponent"
                        group[actor + "_free_checks_available"] += 1
                        if action["action_kind"] == "fold":
                            group[actor + "_folded_for_free"] += 1
                    bets[seat] = action["bet_to"]
        results[opponent] = counts
    return results


@torch.inference_mode()
def postflop_sweep(policy):
    """Keep each public state fixed and vary private cards, including weak and strong holdings."""
    boards = ("Jh 7c 2s 9d 3h", "Ah Kh Qh 4c 2s", "8c 8h 4s Jd 5s")
    samples = []
    for runout in boards:
        for i, street in enumerate(("flop", "turn", "river")):
            board = runout.split()[:3+i]
            remaining = [card for card in DECK if card not in board]
            combos = Random(2711).sample(list(combinations(remaining, 2)), 160)
            ordered = sorted(combos, key=lambda pair: uniform_equity(pair, tuple(board)))
            for suffix, action in (("", "bet"), ("b1200", "raise")):
                history = "b200b600c/" + "kk/" * i + suffix
                state = parse_action(history)
                groups = []
                for quintile in (ordered[:32], ordered[-32:]):
                    values = []
                    for pair in quintile:
                        info = information_state(state, state.actor, list(pair), board)
                        values.append(policy.action_logits(info).softmax(0)[ACTIONS.index(action)].item())
                    groups.append(mean(values))
                samples.append({"street": street, "board": board, "history": history, "action": action,
                                "weakest_quintile_p": groups[0], "strongest_quintile_p": groups[1]})
    return samples


@torch.inference_mode()
def verify_policy(hands, policy):
    """Replay actions and probabilities on native server states with the original RNG seed."""
    decisions = 0
    for hand in hands:
        policy.begin_episode(hand["policy_seed"])
        for d, frame in zip(hand["decisions"], hand["server_frames"][:-1], strict=True):
            state = parse_action(frame["action"])
            info = information_state(state, frame["client_pos"], frame["hole_cards"], frame["board"])
            recorded = []
            action = policy(info, decision_records=recorded)
            if (action != d["action_kind"] or tuple(d["information_state"]["features"]) != info.features
                    or d["pot_chips"] != state.pot
                    or any(abs(p - d["action_probabilities"][a]) > 1e-6
                           for a, p in recorded[0]["action_probabilities"].items())):
                raise ValueError(f"Decision replay failed at seed {hand['policy_seed']}, step {d['step']}")
            decisions += 1
    return decisions


def plot_consistency(values, blocks, path, title="Unser Targeted-Checkpoint gegen Slumbot · 2.000 frische Hände",
                     block_size=100):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, (total, sessions) = plt.subplots(2, 1, figsize=(9.6, 6.4), layout="constrained")
    figure.suptitle(title, fontsize=15)
    total.plot(range(len(values) + 1), [0, *accumulate(v / BIG_BLIND for v in values)],
               color="#125575", linewidth=1.4)
    total.set(xlabel="Ausgeteilte Hände", ylabel="Kumuliertes Netto (BB)", xlim=(0, len(values)))
    sessions.bar(range(1, len(blocks) + 1), blocks, color=["#136f63" if v >= 0 else "#ab4938" for v in blocks])
    sessions.set(xlabel=f"Aufeinanderfolgender Block mit {block_size} Händen", ylabel="Nettogewinn (bb/100)",
                 xticks=range(1, len(blocks) + 1), xlim=(0.3, len(blocks) + 0.7))
    for ax in (total, sessions):
        ax.axhline(0, linewidth=0.8, color="#374151")
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive-only", action="store_true")
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    if args.archive_only and args.plot:
        parser.error("--plot requires the fresh consistency run")
    torch.set_num_threads(1)
    seeds = set()
    sources = {}

    def load(directory, expected):
        rows = read_ledger(directory, expected, seeds)
        path = EVAL / directory / "hands.jsonl"
        sources[directory] = {"hands": len(rows), "sha256": sha256(path.read_bytes()).hexdigest()}
        return rows

    training = []
    coverage = defaultdict(Counter)
    for path in training_ledgers():
        hands = load(path.parent.relative_to(EVAL).as_posix(), 200)
        training.extend(hands)
        coverage[path.parent.parent.name].update(training_signal_coverage(hands))
    frozen = defaultdict(list)
    for directory, n, variants in ARCHIVE:
        for hand in load(directory, n):
            frozen[variants[hand.get("policy_variant")]].append(hand)
    report = {"sources": sources, "archived_frozen": {k: summarize(v) for k, v in frozen.items()},
              "training_decisions": decisions_by_line(training), "preflop_sweep": preflop_sweep(),
              "local_free_folds": local_free_folds(), "training_signal_coverage": coverage}
    if not args.archive_only:
        from slumbot_postflop_policy import load_slumbot_policy
        from train_slumbot_pilot import compare_test, test_variant
        from train_slumbot_targeted import load_targeted_policy

        fresh = load(FRESH, 2000)
        manifest = json.loads((EVAL / FRESH / "summary.json").read_bytes())
        checkpoint = manifest["checkpoint"]
        for component in (checkpoint, *(checkpoint[k] for k in ("postflop_head", "call_fold_head", "targeted_head"))):
            path = PROJECT_ROOT / component["path"].replace("\\", "/")
            if component["sha256"] != sha256(path.read_bytes()).hexdigest():
                raise ValueError(f"Checkpoint mismatch at {path}")
        if not manifest["complete"] or [h["policy_seed"] for h in fresh] != list(range(2400000, 2402000)):
            raise ValueError("Unexpected fresh evaluation ledger")
        report["fresh_targeted"] = summarize(fresh)
        report["fresh_shove_review"] = review_preflop_shoves(fresh)
        report["teacher_holdout"] = teacher_probe(training, fresh)
        values = [h["winnings_chips"] for h in fresh]
        blocks = [mean(values[i:i+100]) * 100 / BIG_BLIND for i in range(0, len(values), 100)]
        margin = 2.093 * stdev(blocks) / math.sqrt(len(blocks))  # Student t, 19 df
        report["fresh_blocks"] = {"rates_100": blocks, "block_ci95": [mean(blocks)-margin, mean(blocks)+margin],
                                  "halves_bb100": [mean(blocks[:10]), mean(blocks[10:])]}
        report["hands_for_ci_half_width"] = {
            str(width): math.ceil((1.96 * stdev(values) * 100 / BIG_BLIND / width) ** 2)
            for width in (100, 50, 25, 10)
        }
        native_paths = {key: PROJECT_ROOT / checkpoint[k]["path"].replace("\\", "/")
                        for key, k in (("pilot", "postflop_head"), ("phase_b", "call_fold_head"),
                                       ("targeted", "targeted_head"))}
        base, _ = load_slumbot_policy(BASE, native_paths["pilot"], native_paths["phase_b"])
        reference = load_targeted_policy(base, native_paths["targeted"], {
            "base": checkpoint["sha256"], "postflop": checkpoint["postflop_head"]["sha256"],
            "phase_b": checkpoint["call_fold_head"]["sha256"],
        })
        report["postflop_sweep"] = postflop_sweep(reference)
        abba = load(DEFENSE, 1000)
        for i, h in enumerate(abba):
            if h["policy_seed"] != 2500000 + i or h["policy_variant"] != test_variant(i):
                raise ValueError("Unexpected ABBA assignment or seed")
        candidate = BigBlindDefense(reference, teacher_counts(training_ledgers()))
        arms = {variant: [h for h in abba if h["policy_variant"] == variant] for variant in ("starting", "continued")}
        report["bb_defense_abba"] = {**{v: summarize(h) for v, h in arms.items()}, "comparison": compare_test(abba)}
        # Treatment is identical off this branch. Eligibility is decided by seat and the opponent's first action.
        masked = [{"winnings_chips": h["winnings_chips"] if h["position"] == "big_blind"
                   and is_min_open(h["action_history"][:1]) else 0} for h in abba]
        report["bb_defense_abba"]["difference_on_eligible_branch_per_100_dealt"] = compare_test(masked)
        report["pooled_targeted"] = rate([h["winnings_chips"] for group in (frozen["targeted"], fresh, arms["starting"])
                                          for h in group])
        report["replayed_decisions"] = {"fresh": verify_policy(fresh, reference),
                                        "abba_starting": verify_policy(arms["starting"], reference),
                                        "abba_defense": verify_policy(arms["continued"], candidate)}
        if args.plot:
            plot_consistency(values, blocks, args.plot)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
