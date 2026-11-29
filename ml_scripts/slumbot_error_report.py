"""Hand-level chip attribution and paired counterfactuals for a frozen Slumbot batch."""

from collections import Counter, defaultdict
import json
import time
from math import sqrt
from statistics import mean, median, stdev

from scipy.stats import t

from audit_slumbot_pipeline import plot_consistency, rate, river_share, terminal_payout, verify_policy
from evaluate_slumbot import write_json
from pot_control_policy import PARENT, group_index, load_pot_policy
from slumbot import BIG_BLIND, BOARD_COUNTS, POSITIONS, SMALL_BLIND, STARTING_STACK, information_state, parse_action
from slumbot_call_fold import public_cards, uniform_equity
from slumbot_commitment_analysis import can_cross, evaluate as evaluate_commitment
from slumbot_commitment_analysis import register as register_commitment
from slumbot_error_batch import BLOCK, HEAD, PROBES
from slumbot_river_subgroups import design as subgroup_design, evaluate as evaluate_subgroup, public_tags
from slumbot_river_subgroups import select as select_subgroup
from train_pot_control import EVAL, frozen_parent
from train_slumbot_pilot import read_hands
from train_slumbot_targeted import sha


EXPLORATORY = ("fold_low_offsuit_button_open", "fold_low_offsuit_bb_vs_minopen",
               "fold_weak_draw_equity_flop_turn", "fold_weak_draw_equity_flop_turn_vs_raise",
               "check_behind_river_below_80pct", "flat_first_small_river_raise",
               "flat_first_middle_river_raise", "favor_first_oop_flop_turn_check",
               "favor_first_oop_river_check")
PAST = EVAL / "slumbot-pot-control-3000000"
(WEAK_RERAISE_FOLD, RIVER_CHECK_BACK, EXPENSIVE_NO_RAISE, MORE_CHECKS, MORE_CALLS) = PROBES
(LOW_BUTTON_FOLD, LOW_BB_FOLD, WEAK_PRESSURE_FOLD, WEAK_RAISED_FOLD,
 THIN_CHECK_BACK, SMALL_FLAT, MIDDLE_FLAT, OOP_CHECK, OOP_RIVER_CHECK) = EXPLORATORY
TILTED = {MORE_CHECKS, MORE_CALLS, OOP_CHECK, OOP_RIVER_CHECK}
PLOT_LABELS = {
    WEAK_RERAISE_FOLD:"Schwache Offsuit-Hände gegen Preflop-Reraise folden",
    RIVER_CHECK_BACK:"Am River in Position zurückchecken",
    EXPENSIVE_NO_RAISE:"Raise gegen teuren River-Einsatz durch Call/Fold ersetzen",
    MORE_CHECKS:"Flop/Turn in Position häufiger checken",
    MORE_CALLS:"Flop/Turn häufiger callen statt raisen",
    LOW_BUTTON_FOLD:"Niedrige Offsuit-Hände am Button folden",
    LOW_BB_FOLD:"Niedrige Offsuit-Hände im BB gegen Min-Open folden",
    WEAK_PRESSURE_FOLD:"Flop/Turn mit niedriger Equity gegen Bet folden",
    WEAK_RAISED_FOLD:"Flop/Turn mit niedriger Equity gegen Raise folden",
    THIN_CHECK_BACK:"River mit Handstärke bis 80 % zurückchecken",
    SMALL_FLAT:"Raise gegen River-Einsatz unter 10 BB durch Call ersetzen",
    MIDDLE_FLAT:"River-Raise mit mittlerer Handstärke durch Call ersetzen",
    OOP_CHECK:"Flop/Turn ohne Position häufiger checken",
    OOP_RIVER_CHECK:"River ohne Position häufiger checken",
}


def tilt(probs, action, left, right, forward_chips):
    """One-decision importance-sampling difference, centered on sunk chips."""
    mass = probs[left] + probs[right]
    if mass <= 0:
        return 0., 0.
    conditional = probs[left]/mass
    denominator = 1 + 3*conditional
    ratios = {left: 4/denominator, right: 1/denominator}
    return ((ratios.get(action, 1.)-1)*forward_chips,
            probs[left]*(4/denominator-1))


def risk_band(matched_bb):
    if matched_bb < 10:
        return "<10"
    if matched_bb < 40:
        return "10-<40"
    if matched_bb < 100:
        return "40-<100"
    return ">=100"


def first_large_pot(history, position):
    """Identify the action that first made both investments at least 20 BB."""
    bets = [BIG_BLIND, SMALL_BLIND]
    spent = bets.copy()
    street = "preflop"
    for action in history:
        if action["street"] != street:
            street = action["street"]
            bets = [0, 0]
        seat = POSITIONS.index(action["position"])
        spent[seat] += action["bet_to"] - bets[seat]
        bets[seat] = action["bet_to"]
        if min(spent) >= 20*BIG_BLIND:
            who = "hero" if action["position"] == position else "slumbot"
            return f"{street}/{who}_{action['action_kind']}"
    return "under_40bb"


def record_hand(hand):
    won = hand["winnings_chips"]
    seat = POSITIONS.index(hand["position"])
    terminal = parse_action(hand["server_frames"][-1]["action"])
    outcome = ("showdown" if terminal.folded is None else
               "hero_fold" if terminal.folded == seat else "opponent_fold")
    hero = hand["hole_cards"]
    offsuit = hero[0][1] != hero[1][1] and hero[0][0] != hero[1][0]
    low = offsuit and all(c[0] in "23456789" for c in hero)
    pre = [a for a in terminal.history if a["street"] == "preflop"]
    pre_raises = sum(a["action_kind"] in ("bet","raise") for a in pre)
    preflop_line = ("limped","single_raise","three_bet","four_bet_plus")[min(pre_raises,3)]
    if pre[-1]["action_kind"] == "fold":
        preflop_line = "preflop_fold"
    elif pre[-1]["bet_to"] == STARTING_STACK:
        preflop_line = "preflop_all_in"
    labels = {"position":hand["position"], "ending":outcome,
              "last_betting_street":terminal.history[-1]["street"],
              "first_matched_40bb":first_large_pot(terminal.history,hand["position"]),
              "preflop_line":preflop_line,
              "matched_terminal_pot_bb":risk_band(2*min(terminal.spent)/BIG_BLIND),
              "river_entry_bb":"no_river_action", "first_expensive_river":"none"}
    if any(a["street"] == "river" for a in terminal.history):
        wire = hand["server_frames"][-1]["action"].split("/")
        labels["river_entry_bb"] = risk_band(parse_action("/".join(wire[:3])+"/").pot/BIG_BLIND)
    probes = {}
    actions = Counter()
    bet_sizes = []
    river_choices = []
    river_prices = {}
    first_raises = {}
    commitment = None
    for frame, d in zip(hand["server_frames"][:-1], hand["decisions"], strict=True):
        state = parse_action(frame["action"])
        info = information_state(state, state.actor, frame["hole_cards"], frame["board"])
        probs = d["action_probabilities"]
        move = d["action_kind"]
        sunk = state.spent[seat]
        price = max(state.bets)-min(state.bets)
        forward = won + sunk
        if commitment is None and can_cross(state, seat, price):
            commitment = {
                "hand": hand["hand"], "street": info.street, "position": hand["position"], "move": move,
                "hero": hero, "board_at_decision": frame["board"], "decision_line": frame["action"],
                "price_bb": price / BIG_BLIND, "pot_bb": state.pot / BIG_BLIND, "invested_bb": sunk / BIG_BLIND,
                "uniform_equity": uniform_equity(*public_cards(info)), "fold_minus_played": -forward,
                "played_net_bb": won / BIG_BLIND, "opponent_at_settlement": hand["server_frames"][-1]["bot_hole_cards"],
            }
        group = group_index(info)
        actions[info.street, "facing" if price else "free", move] += 1
        if move in ("bet", "raise"):
            bet_sizes.append((int(d["wire_action"][1:]) == state.raise_bounds()[0], move,
                              info.street, (int(d["wire_action"][1:])-state.bets[seat])/state.pot))

        def note(name, gain, shift=0.):
            if name not in probes:
                probes[name] = (float(gain), move, float(shift), frame["action"])

        if state.street == 0:
            raises = sum(a["action_kind"] in ("bet","raise") for a in state.history)
            if offsuit and all(c[0] != "A" for c in hero) and raises >= 2 and "fold" in info.legal_actions:
                note(WEAK_RERAISE_FOLD, -forward)
            if low and not state.history and seat == 1:
                note(LOW_BUTTON_FOLD, -forward)
            if low and seat == 0 and frame["action"] == "b200":
                note(LOW_BB_FOLD, -forward)
            continue
        if state.street in (1,2):
            if group in (0,1):
                left,right = ("check","bet") if group == 0 else ("call","raise")
                note(MORE_CHECKS if group == 0 else MORE_CALLS, *tilt(probs,move,left,right,forward))
            if seat == 0 and not price and "bet" in info.legal_actions and state.pot >= 10*BIG_BLIND:
                note(OOP_CHECK, *tilt(probs,move,"check","bet",forward))
            if price >= 2*BIG_BLIND and uniform_equity(*public_cards(info)) <= .35:
                note(WEAK_PRESSURE_FOLD, -forward)
                if state.history[-1]["action_kind"] == "raise":
                    note(WEAK_RAISED_FOLD, -forward)
            continue

        share = river_share(hand,frame)
        call_forward = share*(state.pot+price)-price
        call_delta = call_forward-forward
        if seat == 1 and "check" in info.legal_actions:
            check_delta = share*state.pot-forward
            note(RIVER_CHECK_BACK, check_delta)
            if uniform_equity(*public_cards(info)) <= .8:
                note(THIN_CHECK_BACK, check_delta)
        if seat == 0 and "check" in info.legal_actions and "bet" in info.legal_actions:
            note(OOP_RIVER_CHECK, *tilt(probs,move,"check","bet",forward))
        if not price:
            continue
        strength = uniform_equity(*public_cards(info))
        band = "ge10bb" if price >= 10*BIG_BLIND else "lt10bb"
        if band not in river_prices:
            river_prices[band] = {
                "move":move, "strength":"weak" if strength < .2 else "strong" if strength > .8 else "middle",
                "preflop_raises":pre_raises, "previous_move":state.history[-1]["action_kind"],
                "share":share, "price":price, "pot_after_call":state.pot+price,
                "pot_fraction":price/max(1,state.pot-price), "call_gain":call_forward}
        if price >= 10*BIG_BLIND and labels["first_expensive_river"] == "none":
            labels["first_expensive_river"] = move
        if "raise" in info.legal_actions:
            if band not in first_raises:
                reply = terminal.history[len(state.history)+1]["action_kind"] if move == "raise" else None
                public_strength = river_prices[band]["strength"]
                first_raises[band] = {"move":move, "reply":reply, "delta":call_delta if reply else 0.,
                                      "strength":public_strength,
                                      "tags":public_tags(public_strength,seat,state.history[-1]["action_kind"],
                                                         pre_raises,price,state.pot)}
            if price >= 10*BIG_BLIND:
                # Keep non-raise draws. On a raise draw replace it by the old
                # Call/Fold mixture, falling back to Fold if its mass is zero.
                mass = probs["call"]+probs["fold"]
                mix = probs["call"]/mass if mass else 0.
                note(EXPENSIVE_NO_RAISE, mix*call_forward-forward if move == "raise" else 0.)
            else:
                note(SMALL_FLAT, call_delta if move == "raise" else 0.)
            if .2 <= strength <= .8:
                note(MIDDLE_FLAT, call_delta if move == "raise" else 0.)
        if move in ("call","fold","raise"):
            # For a raise, an immediate flat call would close the river.
            river_choices.append((price >= 10*BIG_BLIND, move,
                                  call_forward if move == "call" else -call_forward if move == "fold" else -call_delta))
    return {"hand":hand["hand"], "seed":hand["policy_seed"], "won":won,"labels":labels,
            "baseline":hand.get("baseline_winnings_chips"), "probes":probes, "actions":actions,
            "bet_sizes":bet_sizes, "river_choices":river_choices, "river_prices":river_prices,
            "first_raises":first_raises, "commitment":commitment, "cards":hero,
            "opponent_at_settlement":hand["server_frames"][-1]["bot_hole_cards"],
            "board":hand["board"], "terminal_line":hand["server_frames"][-1]["action"]}


def probe_stats(rows, name, family=1):
    deltas = [h["probes"][name][0] if name in h["probes"] else 0. for h in rows]
    observations = [h["probes"][name] for h in rows if name in h["probes"]]
    result = rate(deltas)
    block_rates = [mean(deltas[i:i+BLOCK])*100/BIG_BLIND for i in range(0,len(rows),BLOCK)]
    margin = t.ppf(1-.05/(2*family),len(block_rates)-1)*stdev(block_rates)/sqrt(len(block_rates))
    return {**result, "reached":len(observations), "actions":Counter(r[1] for r in observations),
            "mean_probability_shift":mean(r[2] for r in observations) if observations else None,
            "block_adjusted_interval":[result["bb100"]-margin,result["bb100"]+margin],
            "halves_bb100":[mean(v)*100/BIG_BLIND for v in (deltas[:len(rows)//2],deltas[len(rows)//2:])]}


def discovery(output):
    paths = [PAST/"abba/hands.jsonl", PAST/"continuation/hands.jsonl"]
    old = []
    for path in paths:
        with path.open(encoding="utf8") as stream:
            old.extend(record_hand(h) for h in map(json.loads,stream) if h.get("policy_variant") != "starting")
    if len(old) != 2000:
        raise ValueError("Incomplete discovery archive")
    stats = {name:probe_stats(old,name) for name in EXPLORATORY}
    chosen = max(EXPLORATORY,key=lambda name:stats[name]["ci95"][0])
    data = {"hands":len(old),"method":"largest pointwise lower 95% bound on previous frozen 2000",
            "source_sha256":[sha(p) for p in paths], "checkpoint_sha256":sha(HEAD),
            "selected_for_fresh_confirmation":chosen,"alternatives":stats}
    path = output/"discovery.json"
    if path.exists():
        if json.loads(path.read_bytes()) != data:
            raise ValueError("Prior discovery record differs")
    else:
        write_json(path,data,"x")
    return chosen


def attribution(rows, label):
    buckets = defaultdict(list)
    for h in rows:
        buckets[h["labels"][label]].append(h["won"])
    return {k:{"hands":len(v),"net_bb":sum(v)/BIG_BLIND,
               "contribution_bb100":sum(v)*100/(BIG_BLIND*len(rows)),"conditional":rate(v)}
            for k,v in sorted(buckets.items())}


def pooled_reference(rows):
    prior = json.loads((PAST/"manifest.json").read_bytes())
    if prior["candidate_sha256"] != sha(HEAD):
        raise ValueError("Historical batch used a different candidate")
    fresh_seeds = {h["seed"] for h in rows}
    old_seeds = set()
    old = []
    for part in ("abba","continuation"):
        with (PAST/part/"hands.jsonl").open(encoding="utf8") as ledger:
            for hand in map(json.loads,ledger):
                if hand.get("policy_variant") == "starting":
                    continue
                seed = hand["policy_seed"]
                if seed in fresh_seeds:
                    return {"overlapping_seeds":True}
                if seed in old_seeds:
                    raise ValueError("Duplicate seed in the historical reference")
                old_seeds.add(seed)
                old.append(hand["winnings_chips"])
    if len(old) != 2000:
        raise ValueError("Historical reference is incomplete")
    fresh = [h["won"] for h in rows]
    return {"previous":rate(old),"previous_and_fresh":rate(old+fresh)}


def examples(rows, probe):
    relevant = [h for h in rows if probe in h["probes"]]
    ordered = sorted(relevant,key=lambda h:h["probes"][probe][0])
    def summary(h):
        delta, move, _, line = h["probes"][probe]
        state = parse_action(line)
        return {"hand":h["hand"],"cards":h["cards"],"board_at_decision":h["board"][:BOARD_COUNTS[state.street]],
                "opponent_at_settlement":h["opponent_at_settlement"],"position":h["labels"]["position"],
                "pot_bb":state.pot/BIG_BLIND, "price_bb":(max(state.bets)-min(state.bets))/BIG_BLIND,
                "decision_line":line,"actual_move":move,"hand_net_bb":h["won"]/BIG_BLIND,
                "estimated_delta_bb":delta/BIG_BLIND}
    return {"largest_positive":[summary(h) for h in reversed(ordered) if h["probes"][probe][0]>0][:3],
            "largest_negative":[summary(h) for h in ordered if h["probes"][probe][0]<0][:3]}


def price_diagnostics(rows):
    buckets = defaultdict(list)
    raising = defaultdict(list)
    for h in rows:
        for band, spot in h["river_prices"].items():
            buckets[band].append(spot)
            key = band + "/" + spot["strength"]
            buckets[key].append(spot)
            pot_at_decision = spot["pot_after_call"] - spot["price"]
            pot_band = "pot_ge40bb" if pot_at_decision >= 40 * BIG_BLIND else "pot_lt40bb"
            buckets[f"{band}/{pot_band}"].append(spot)
            buckets[f"{band}/facing_{spot['previous_move']}"].append(spot)
            if band == "ge10bb" and spot["strength"] == "middle":
                buckets[key + ("/reraised_preflop" if spot["preflop_raises"]>=2 else "/other_preflop")].append(spot)
        for band,spot in h["first_raises"].items():
            if spot["move"] == "raise":
                for tag in ("all","reply_"+spot["reply"],"strength_"+spot["strength"]):
                    raising[band+"/"+tag].append(spot["delta"])
    prices = {}
    for name, group in sorted(buckets.items()):
        pots = sum(s["pot_after_call"] for s in group)
        ev = [s["call_gain"]/BIG_BLIND for s in group]
        average = mean(ev)
        margin = 1.96*stdev(ev)/sqrt(len(ev)) if len(ev)>1 else None
        fold_call_comparison = {}
        for played in ("fold", "call"):
            gains = [s["call_gain"] for s in group if s["move"] == played]
            if gains:
                fold_call_comparison[played] = {
                    "actions": len(gains),
                    "call_minus_fold_bb": sum(gains) / BIG_BLIND,
                    "call_minus_fold_bb_per_spot": mean(gains) / BIG_BLIND,
                }
        prices[name] = {"spots":len(ev), "actions":Counter(s["move"] for s in group),
                        "call_vs_fold_by_actual_move":fold_call_comparison,
                        "pot_weighted_showdown_share":sum(s["share"]*s["pot_after_call"] for s in group)/pots,
                        "pot_weighted_breakeven":sum(s["price"] for s in group)/pots,
                        "mean_call_vs_fold_bb":average, "ci95_bb_per_spot":[average-margin,average+margin] if margin is not None else None,
                        "max_price_to_previous_pot":max(s["pot_fraction"] for s in group),
                        "above_previous_training_max":sum(s["pot_fraction"]>4.261904762 for s in group)}
    flat = {k:{"raises":len(v),"call_minus_raise_net_bb":sum(v)/BIG_BLIND,
               "bb100_over_all_hands":sum(v)*100/(len(rows)*BIG_BLIND)} for k,v in sorted(raising.items())}
    return {"first_faced_bet_by_price":prices,"first_raise_opportunity_played_as_raise":flat}


def summarize(rows, chosen):
    values = [h["won"] for h in rows]
    rates = [mean(values[i:i+BLOCK])*100/BIG_BLIND for i in range(0,len(values),BLOCK)]
    block_margin = t.ppf(.975,len(rates)-1)*stdev(rates)/sqrt(len(rates))
    raw = rate(values)
    groups = {label:attribution(rows,label) for label in rows[0]["labels"]}
    confirmed = (*PROBES,chosen)
    tests = {name:probe_stats(rows,name,len(confirmed)) for name in confirmed}
    exploratory = {name:probe_stats(rows,name,len(EXPLORATORY)) for name in EXPLORATORY if name != chosen}
    for name, stats in (tests | exploratory).items():
        stats["estimator"] = "randomized odds tilt" if name in TILTED else "terminal counterfactual"
        if name not in TILTED:
            stats.pop("mean_probability_shift")
    for name, test in tests.items():
        changed = [h["won"] + (h["probes"][name][0] if name in h["probes"] else 0.) for h in rows]
        test["estimated_winrate_with_change"] = rate(changed)
    actions = Counter()
    choices, sizing = defaultdict(list), []
    for h in rows:
        actions.update(h["actions"])
        sizing.extend(h["bet_sizes"])
        for expensive,move,gain in h["river_choices"]:
            choices[("ge10bb" if expensive else "lt10bb",move)].append(gain)
    opening_sizes = [x[3] for x in sizing if x[1] == "bet" and x[2] != "preflop"]
    return {"raw":raw,"net_bb":sum(values)/BIG_BLIND,
            "block_ci95":[raw["bb100"]-block_margin, raw["bb100"]+block_margin],
            "blocks_bb100":rates,"positive_blocks":sum(r>0 for r in rates),
            "halves":[rate(v) for v in (values[:len(rows)//2],values[len(rows)//2:])],
            "stack_losses":values.count(-STARTING_STACK),"stack_wins":values.count(STARTING_STACK),
            "seats":Counter(h["labels"]["position"] for h in rows),
            "server_baseline":rate([h["baseline"] for h in rows]) if all(h["baseline"] is not None for h in rows) else None,
            "attribution":groups,"confirmed_probes":tests,
            "river_diagnostics":price_diagnostics(rows),
            "exploratory_probes":exploratory,
            "actions":{"/".join(key):n for key,n in sorted(actions.items())},
            "sizing":{"bets_and_raises":len(sizing),"minimum_size":sum(x[0] for x in sizing),
                      "median_postflop_bet_fraction":median(opening_sizes) if opening_sizes else None},
            "recorded_river_actions":{"/".join(key):{"actions":len(v),"net_vs_alternative_bb":sum(v)/BIG_BLIND}
                                       for key,v in sorted(choices.items())},
            "river_comparator":{"raise":"call","fold":"call","call":"fold"},
            "hand_examples":{name:examples(rows,name) for name in confirmed}}


def await_block(path, count):
    """Tail only new bytes; a hand is complete once its newline has been flushed."""
    while not path.exists():
        time.sleep(10)
    with path.open("rb") as ledger:
        completed = 0
        while completed < count:
            chunk = ledger.read(1024*1024)
            if chunk:
                completed += chunk.count(b"\n")
            else:
                time.sleep(10)


def plot_probes(tests, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = sorted(tests, key=lambda name: tests[name]["bb100"], reverse=True)
    fig, ax = plt.subplots(figsize=(10.4,4.4), layout="constrained")
    ax.axvline(0,color="#414b54",lw=1)
    for i, name in enumerate(ordered):
        row = tests[name]
        value = row["bb100"]
        low, high = row["block_adjusted_interval"]
        color = "#136f63" if low>0 else "#ab4938" if high<0 else "#526574"
        ax.errorbar(value,i,xerr=[[value-low],[high-value]],fmt="o",capsize=4,color=color)
    ax.set_yticks(range(len(ordered)),labels=[PLOT_LABELS[name] for name in ordered])
    ax.invert_yaxis()
    ax.set_xlabel("Gewinnänderung in bb/100 über alle ausgeteilten Hände")
    ax.set_title("Sechs Gegenproben · simultane 95-%-Intervalle aus 500-Hand-Blöcken")
    ax.grid(axis="x",alpha=.22)
    ax.spines[["top","right","left"]].set_visible(False)
    fig.savefig(destination,dpi=160)
    plt.close(fig)


def lock_river_rule(args, manifest, directories):
    if json.loads((args.output/"manifest.json").read_bytes()) != manifest:
        raise ValueError("Run manifest mismatch")
    design_file = args.output/"river-subgroup-design.json"
    registration = json.loads(design_file.read_bytes())
    if registration["design"] != subgroup_design(args.hands):
        raise ValueError("Subgroup design mismatch")
    training, hashes = [], {}
    for directory,offset in directories:
        if offset >= args.hands//2:
            break
        path = directory/"hands.jsonl"
        if args.follow:
            await_block(path,BLOCK)
        hands = read_hands(path,BLOCK,offset+1,args.seed+offset)
        if len(hands) != BLOCK:
            raise ValueError(f"Incomplete selection block at {path}")
        training.extend(record_hand(h) for h in hands)
        hashes[directory.name] = sha(path)
    result = {"first_half_hands":len(training),"design_sha256":sha(design_file),
              "ledger_sha256":hashes, **select_subgroup(training)}
    target = args.output/"selected-river-rule.json"
    if target.exists():
        if json.loads(target.read_bytes()) != result:
            raise ValueError("Saved river selection differs from the first half")
    else:
        write_json(target,result,"x")
    print(json.dumps({"selected":result["selected"],"hands":len(training)}),flush=True)


def report(args, manifest, directories):
    if json.loads((args.output/"manifest.json").read_bytes()) != manifest:
        raise ValueError("Run manifest mismatch")
    chosen = discovery(args.output)
    candidate = load_pot_policy(frozen_parent(),HEAD,sha(PARENT))
    rows, checksums = [], {}
    replayed = 0
    for directory,offset in directories:
        file = directory/"hands.jsonl"
        if args.follow:
            await_block(file,BLOCK)
        hands = read_hands(file,BLOCK,offset+1,args.seed+offset)
        if len(hands)!=BLOCK:
            raise ValueError(f"Incomplete block at {file}")
        for h in hands:
            frames = h["server_frames"]
            cards = h["hole_cards"] + frames[-1]["bot_hole_cards"] + h["board"]
            if (len(frames[-1]["bot_hole_cards"]) != 2 or len(set(cards)) != len(cards)
                    or any(f.get("bot_hole_cards") for f in frames[:-1])
                    or frames[-1]["winnings"] != h["winnings_chips"] or terminal_payout(h) != h["winnings_chips"]):
                raise ValueError(f"Settlement mismatch at {h['hand']}")
        replayed += verify_policy(hands,candidate)
        rows.extend(record_hand(h) for h in hands)
        checksums[directory.name] = sha(file)
        print(f"Audited {len(rows)}/{args.hands}",flush=True)
        if args.follow and len(rows)%2000 == 0:
            gains = [h["probes"][chosen][0] if chosen in h["probes"] else 0. for h in rows]
            print(json.dumps({"hands":len(rows),"raw_bb100":mean(h["won"] for h in rows)*100/BIG_BLIND,
                              "selected_probe_bb100":mean(gains)*100/BIG_BLIND,
                              "replayed_decisions":replayed}),flush=True)
    result = {**manifest, **summarize(rows,chosen), "replayed_decisions":replayed,
              "ledger_sha256":checksums,"discovery_sha256":sha(args.output/"discovery.json"),
              "same_checkpoint_reference":pooled_reference(rows)}
    commitment_path = args.output / "commitment-design.json"
    if commitment_path.exists():
        register_commitment(args.output, args.hands, BLOCK)
        result["early_fold_before_40bb"] = evaluate_commitment(rows, json.loads(commitment_path.read_bytes()), BLOCK)
        result["early_fold_before_40bb"]["design_sha256"] = sha(commitment_path)
    design_path = args.output/"river-subgroup-design.json"
    registration = json.loads(design_path.read_bytes()) if design_path.exists() else None
    if registration is not None and registration["design"] != subgroup_design(len(rows)):
        raise ValueError("Subgroup design does not match this batch")
    result["small_raise_public_rule"] = evaluate_subgroup(rows,BLOCK,registration)
    locked = args.output/"selected-river-rule.json"
    if locked.exists():
        saved = json.loads(locked.read_bytes())
        expected_blocks = dict(list(checksums.items())[:len(checksums)//2])
        group = result["small_raise_public_rule"]
        if (saved["selected"] != group["selected"] or saved["discovery_gain_over_blanket"] != group["discovery_gain_over_blanket"]
                or saved["ledger_sha256"] != expected_blocks or saved["design_sha256"] != sha(design_path)):
            raise ValueError("Locked river rule differs from the reconstructed first half")
        group["selection_sha256"] = sha(locked)
    plot_consistency([h["won"] for h in rows],result["blocks_bb100"],args.output/"verlauf.png",
                     title=f"Eingefrorener Potkontroll-Kandidat gegen Slumbot · {args.hands:,} Hände".replace(",","."),
                     block_size=BLOCK)
    plot_probes(result["confirmed_probes"],args.output/"gegenproben.png")
    write_json(args.output/"summary.json",result,"w")
    print(json.dumps(result["raw"]),flush=True)
