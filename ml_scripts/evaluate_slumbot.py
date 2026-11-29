"""Run a frozen local policy against the public Slumbot benchmark."""

import argparse
from collections import Counter, defaultdict
import http.client
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys
import time

import torch

from slumbot_postflop_policy import load_slumbot_policy
from preflop_all_in import history_key, is_all_in_decision
from slumbot import (
    BIG_BLIND, BOARD_COUNTS, POSITIONS, SMALL_BLIND, STARTING_STACK, ProtocolError,
    decode_card, information_state, parse_action, to_wire_action,
)


HOST = "slumbot.com"
DEFAULT_EQUITY_MODEL = Path(__file__).resolve().parents[1] / "evaluations" / "opponent-range-4200000" / "range.json"


class SlumbotClient:
    def __init__(self, request_interval=0.0):
        self.connection = http.client.HTTPSConnection(HOST, timeout=30)
        self.token = None
        self.request_interval = request_interval
        self.last_request = None

    def close(self):
        self.connection.close()

    def request(self, endpoint, **fields):
        if self.last_request is not None:
            delay = self.last_request + self.request_interval - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        if self.token is not None:
            fields["token"] = self.token
        self.last_request = time.monotonic()
        self.connection.request(
            "POST", f"/api/{endpoint}", body=json.dumps(fields),
            headers={"Content-Type": "application/json", "User-Agent": "Poker-ML-Bot-Benchmark/1.0"},
        )
        response = self.connection.getresponse()
        body = response.read()
        if response.status != 200:
            raise ProtocolError(f"Slumbot /api/{endpoint} returned HTTP {response.status}")
        payload = json.loads(body)
        if payload.get("error_msg"):
            raise ProtocolError(f"Slumbot rejected /api/{endpoint}")
        self.token = payload.pop("token", None) or self.token
        return payload


@torch.inference_mode()
def play(client, policy, hand_number, policy_seed, forecaster=None, turn_observer=None):
    policy.begin_episode(policy_seed)
    reply = client.request("new_hand")
    position = reply["client_pos"]
    if position not in (0, 1):
        raise ProtocolError("Invalid Slumbot seat")
    hole_cards = reply["hole_cards"]
    frames = [reply]
    decisions = []
    previous_board = []
    while True:
        if reply.get("client_pos", position) != position or reply.get("hole_cards", hole_cards) != hole_cards:
            raise ProtocolError("Slumbot changed the bot's seat or cards during a hand")
        action = reply["action"]
        state = parse_action(action)
        board = reply["board"]
        if (
            len(board) not in BOARD_COUNTS
            or board[:len(previous_board)] != previous_board
            or len(hole_cards) != 2
            or len(set(hole_cards + board)) != len(hole_cards + board)
        ):
            raise ProtocolError("Slumbot returned inconsistent cards")
        for card in hole_cards + board:
            decode_card(card)
        previous_board = board

        winnings = reply.get("winnings")
        if winnings is not None:
            if state.actor is not None or type(winnings) is not int or abs(winnings) > STARTING_STACK:
                raise ProtocolError("Invalid Slumbot terminal result")
            if state.folded is not None:
                sign = -1 if state.folded == position else 1
                if winnings != sign * state.spent[state.folded]:
                    raise ProtocolError("Slumbot fold payout disagrees with the chip ledger")
            elif len(board) != 5:
                raise ProtocolError("Slumbot showdown is missing board cards")
            break

        observation = information_state(state, position, hole_cards, board)
        observed_turn = None
        if turn_observer is not None and observation.street == "turn" and "call" in observation.legal_actions:
            turn_observer.action_logits(observation)
            observed_turn = turn_observer.last
        action_kind = policy(observation, decision_records=decisions)
        decision = decisions[-1]
        wire_action = to_wire_action(state, action_kind, decision.get("raise_to_chips"))
        if observed_turn is not None:
            decision["open_turn_forecast_only"] = observed_turn.copy()
        if forecaster is not None:
            decision["showdown_forecast"] = forecaster.predict(state, hole_cards, board)
        decision.update({
            "wire_action": wire_action,
            "pot_chips": state.pot,
            "street_bets_chips": state.bets,
            "stacks_chips": [STARTING_STACK - spent for spent in state.spent],
            "raise_to_bounds_chips": state.raise_bounds(),
            "facing_preflop_all_in": is_all_in_decision(observation),
            "outcome_head_observations": (
                policy.all_in_head.history_counts.get(history_key(observation), 0)
                if policy.all_in_head is not None and is_all_in_decision(observation) else 0
            ),
        })
        reply = client.request("act", incr=wire_action)
        if not reply["action"].startswith(action + wire_action):
            raise ProtocolError("Slumbot history does not contain the sent action")
        frames.append(reply)

    return {
        "hand": hand_number,
        "policy_seed": policy_seed,
        "position": POSITIONS[position],
        "hole_cards": hole_cards,
        "board": board,
        "winnings_chips": winnings,
        "baseline_winnings_chips": reply.get("baseline_winnings"),
        "action_history": state.history,
        "decisions": decisions,
        "server_frames": frames,
    }


def chip_stats(hands):
    values = [hand["winnings_chips"] for hand in hands]
    factor = 100 / BIG_BLIND
    win_rate = mean(values) * factor if values else None
    interval = None
    if len(values) > 1:
        margin = 1.96 * stdev(values) * factor / math.sqrt(len(values))
        interval = [win_rate - margin, win_rate + margin]
    return {
        "hands": len(values),
        "winnings_chips": sum(values),
        "bb_per_100": win_rate,
        "approx_ci95_bb_per_100": interval,
        "wins": sum(value > 0 for value in values),
        "losses": sum(value < 0 for value in values),
        "splits": values.count(0),
        "full_stack_losses": values.count(-STARTING_STACK),
    }


def summarize(hands):
    actions = Counter()
    legal_opportunities = Counter()
    bets = {street: Counter() for street in ("preflop", "flop", "turn", "river")}
    by_street = defaultdict(list)
    by_outcome = defaultdict(list)
    all_ins = []
    for hand in hands:
        last = hand["action_history"][-1]
        by_street[last["street"]].append(hand)
        outcome = "showdown"
        if last["action_kind"] == "fold":
            outcome = "bot_fold" if last["position"] == hand["position"] else "opponent_fold"
        by_outcome[outcome].append(hand)
        for decision in hand["decisions"]:
            kind = decision["action_kind"]
            actions[kind] += 1
            legal_opportunities.update(decision["information_state"]["legal_actions"])
            if kind in ("bet", "raise"):
                bets[decision["information_state"]["street"]][int(decision["wire_action"][1:])] += 1
            if decision["facing_preflop_all_in"]:
                all_ins.append((decision, hand))
    return {
        **chip_stats(hands),
        "by_position": {
            seat: chip_stats([hand for hand in hands if hand["position"] == seat])
            for seat in POSITIONS
        },
        "actions": dict(actions),
        "legal_opportunities": dict(legal_opportunities),
        "by_last_betting_street": {street: chip_stats(by_street[street]) for street in bets},
        "by_outcome": {kind: chip_stats(bucket) for kind, bucket in by_outcome.items()},
        "raise_to_chips_by_street": {street: dict(sorted(sizes.items())) for street, sizes in bets.items()},
        "preflop_all_in": {
            "opportunities": len(all_ins),
            "outcome_head_applied": sum(decision["outcome_head_observations"] > 0 for decision, _ in all_ins),
            **{
                kind: chip_stats([hand for decision, hand in all_ins if decision["action_kind"] == kind])
                for kind in ("fold", "call")
            },
        },
    }


def write_json(path, value, mode):
    with path.open(mode, encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hands", default=200, type=int)
    parser.add_argument("--policy-seed", default=1700000, type=int)
    parser.add_argument("--postflop-head", type=Path)
    parser.add_argument("--call-fold-head", type=Path)
    parser.add_argument("--targeted-head", type=Path)
    parser.add_argument("--synthetic-fold-head", type=Path)
    parser.add_argument("--pot-control-head", type=Path)
    parser.add_argument("--loss-replay-head", type=Path)
    parser.add_argument("--raise-control-head", type=Path)
    forecast_options = parser.add_mutually_exclusive_group()
    forecast_options.add_argument("--equity-model", type=Path, help="Use a specific opponent range for public showdown forecasts")
    forecast_options.add_argument("--no-equity-forecast", action="store_true", help="Reproduce an older evaluation without the observer")
    turn_heads = parser.add_mutually_exclusive_group()
    turn_heads.add_argument("--turn-fold-head", type=Path)
    turn_heads.add_argument("--turn-pressure-head", type=Path)
    turn_heads.add_argument("--turn-priority-head", type=Path)
    turn_heads.add_argument("--turn-continuation-head", type=Path, help="Apply the frozen open-turn call/raise value model")
    turn_heads.add_argument("--observe-turn-continuation", type=Path, help="Record open-turn values while playing Raise-Control")
    args = parser.parse_args()
    if args.hands < 1 or not 0 <= args.policy_seed <= 2**64 - args.hands:
        parser.error("hands must be positive and policy seeds must fit in 64 bits")
    if args.call_fold_head and not args.postflop_head:
        parser.error("--call-fold-head requires --postflop-head")
    if args.targeted_head and not args.call_fold_head:
        parser.error("--targeted-head requires --call-fold-head")
    if args.synthetic_fold_head and not args.targeted_head:
        parser.error("--synthetic-fold-head requires --targeted-head")
    if args.pot_control_head and not args.synthetic_fold_head:
        parser.error("--pot-control-head requires --synthetic-fold-head")
    if args.loss_replay_head and not args.pot_control_head:
        parser.error("--loss-replay-head requires --pot-control-head")
    if args.raise_control_head and not args.loss_replay_head:
        parser.error("--raise-control-head requires --loss-replay-head")
    if args.turn_fold_head and not args.raise_control_head:
        parser.error("--turn-fold-head requires --raise-control-head")
    if args.turn_pressure_head and not args.raise_control_head:
        parser.error("--turn-pressure-head requires --raise-control-head")
    if args.turn_priority_head and not args.raise_control_head:
        parser.error("--turn-priority-head requires --raise-control-head")
    head_path = args.turn_continuation_head or args.observe_turn_continuation
    if head_path and not args.raise_control_head:
        parser.error("A turn continuation head requires --raise-control-head")
    torch.set_num_threads(1)
    policy, checkpoint = load_slumbot_policy(args.checkpoint, args.postflop_head, args.call_fold_head)
    if args.targeted_head:
        from train_slumbot_targeted import load_targeted_policy, sha

        policy = load_targeted_policy(policy, args.targeted_head, {
            "base": checkpoint["sha256"], "postflop": checkpoint["postflop_head"]["sha256"],
            "phase_b": checkpoint["call_fold_head"]["sha256"],
        })
        checkpoint["targeted_head"] = {"path": str(args.targeted_head), "sha256": sha(args.targeted_head)}
    if args.synthetic_fold_head:
        from synthetic_fold_policy import load_synthetic_policy

        policy = load_synthetic_policy(policy, args.synthetic_fold_head, checkpoint["targeted_head"]["sha256"])
        checkpoint["synthetic_fold_head"] = {"path": str(args.synthetic_fold_head), "sha256": sha(args.synthetic_fold_head)}
    if args.pot_control_head:
        from pot_control_policy import load_pot_policy

        policy = load_pot_policy(policy, args.pot_control_head, checkpoint["synthetic_fold_head"]["sha256"])
        checkpoint["pot_control_head"] = {"path": str(args.pot_control_head), "sha256": sha(args.pot_control_head)}
    if args.loss_replay_head:
        from loss_replay_policy import load_loss_replay

        policy = load_loss_replay(policy, args.loss_replay_head, checkpoint["pot_control_head"]["sha256"])
        checkpoint["loss_replay_head"] = {"path": str(args.loss_replay_head), "sha256": sha(args.loss_replay_head)}
    if args.raise_control_head:
        from raise_control_policy import load_raise_control
        policy = load_raise_control(policy, args.raise_control_head, checkpoint["loss_replay_head"]["sha256"])
        checkpoint["raise_control_head"] = {"path": str(args.raise_control_head), "sha256": sha(args.raise_control_head)}
    if args.turn_fold_head:
        from turn_fold_policy import load_turn_fold

        policy = load_turn_fold(policy, args.turn_fold_head, checkpoint["raise_control_head"]["sha256"])
        checkpoint["turn_fold_head"] = {"path": str(args.turn_fold_head), "sha256": sha(args.turn_fold_head)}
    if args.turn_pressure_head:
        from turn_pressure import load_pressure

        policy = load_pressure(policy, args.turn_pressure_head, checkpoint["raise_control_head"]["sha256"])
        checkpoint["turn_pressure_head"] = {"path": str(args.turn_pressure_head), "sha256": sha(args.turn_pressure_head)}
    if args.turn_priority_head:
        from train_turn_priority import deploy
        policy = deploy(policy, args.turn_priority_head, checkpoint["raise_control_head"]["sha256"])
        checkpoint["turn_priority_head"] = {"path": str(args.turn_priority_head), "sha256": sha(args.turn_priority_head)}
    forecaster = None
    equity_path = args.equity_model
    if equity_path is None and not args.no_equity_forecast and DEFAULT_EQUITY_MODEL.is_file():
        equity_path = DEFAULT_EQUITY_MODEL
    if equity_path is not None:
        from hashlib import sha256
        from slumbot_equity_forecast import EquityForecast
        model_bytes = equity_path.read_bytes()
        forecaster = EquityForecast(json.loads(model_bytes))
        checkpoint["equity_model"] = {"path": str(equity_path), "sha256": sha256(model_bytes).hexdigest()}
    turn_observer = None
    if head_path:
        from small_pot_turn import load_continuation_head
        range_path = args.equity_model or DEFAULT_EQUITY_MODEL
        candidate = load_continuation_head(policy, head_path, checkpoint["raise_control_head"]["sha256"], range_path)
        if args.observe_turn_continuation:
            turn_observer = candidate
            key = "observed_turn_continuation"
        else:
            policy = candidate
            key = "turn_continuation_head"
        checkpoint[key] = {"path": str(head_path), "sha256": sha(head_path)}
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "checkpoint": checkpoint,
        "opponent": "slumbot",
        "api_origin": f"https://{HOST}",
        "requested_hands": args.hands,
        "policy_seed_start": args.policy_seed,
        "small_blind_chips": SMALL_BLIND,
        "big_blind_chips": BIG_BLIND,
        "starting_stack_chips": STARTING_STACK,
        "amounts_for_model": "scale native chips to the training stack before encoding",
        "history_amounts": "native chips",
        "bet_sizing": "minimum legal raise-to within the server rules",
        "deal_selection": "server-assigned anonymous hands",
    }
    write_json(args.output / "manifest.json", manifest, "x")
    client = SlumbotClient(request_interval=0.20 if args.postflop_head else 0.0)
    hands = []
    error = None
    try:
        with (args.output / "hands.jsonl").open("x", encoding="utf-8") as ledger:
            for number in range(1, args.hands + 1):
                record = play(client, policy, number, args.policy_seed + number - 1, forecaster, turn_observer)
                ledger.write(json.dumps(record) + "\n")
                ledger.flush()
                hands.append(record)
                if number == 1 or number % 25 == 0 or number == args.hands:
                    print(f"Slumbot hands completed {number}/{args.hands}", file=sys.stderr, flush=True)
    except (OSError, http.client.HTTPException, ValueError, KeyError) as exc:
        error = {"hand": len(hands) + 1, "type": type(exc).__name__, "message": str(exc)}
    finally:
        client.close()
        report = {
            **manifest,
            "complete": len(hands) == args.hands,
            "error": error,
            "summary": summarize(hands),
        }
        write_json(args.output / "summary.json", report, "x")
    if error:
        print(f"Hand {error['hand']} stopped: {error['message']}", file=sys.stderr)
        return 1
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
