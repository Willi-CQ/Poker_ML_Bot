"""Price the previously unlabelled open-turn synthetic cases with the frozen continuation fit."""

import csv
import json

import torch

from audit_equity_observer import csv_table
from run_equity_observer import FIT as EQUITY_FIT
from run_turn_continuation import FIT, HEAD, MODEL, context, eligible, reference, shift, values
from slumbot import information_state, parse_action
from slumbot_equity_forecast import EquityForecast
from turn_continuation_policy import CALL, RAISE


@torch.inference_mode()
def export():
    model = json.loads(HEAD.read_bytes())
    observer = EquityForecast(json.loads(MODEL.read_bytes()))
    policy = reference()
    rows = []
    with (EQUITY_FIT / "synthetic.csv").open(encoding="utf8") as stream:
        for case in csv.DictReader(stream):
            if case["group"] != "turn_focus_open":
                continue
            if case["closing_call"] != "False" or case["reward_call_bb"]:
                raise ValueError("Expected an unpriced open-turn example")
            state = parse_action(case["history"])
            hero, board = case["hero"].split(), case["board"].split()
            logits = policy.action_logits(information_state(state, state.actor, hero, board))
            probs = logits.softmax(0)
            pc, pr = float(probs[CALL]), float(probs[RAISE])
            supported = eligible(state, pc, pr)
            row = {k: case[k] for k in ("example", "split", "source_seed", "history", "hero", "board", "pot_bb",
                                        "call_bb", "equity", "uniform_equity")}
            row.update(eligible=int(supported), base_call=pc, base_raise=pr, q_call_bb=None, q_raise_bb=None,
                       candidate_call=pc, candidate_raise=pr)
            if supported:
                s = context(state, observer.predict(state, hero, board))
                q = values(s, model)
                change = shift(pc, pr, q)
                row.update(q_call_bb=q["call"], q_raise_bb=q["raise"], candidate_call=pc - change, candidate_raise=pr + change)
            rows.append(row)
    if len(rows) != 256:
        raise ValueError("Expected the complete previous open-turn test bank")
    csv_table(FIT / "open-fixtures.csv", list(rows[0]), rows)
    print("Supported open fixtures:", sum(r["eligible"] for r in rows), "/", len(rows))


if __name__ == "__main__":
    torch.set_num_threads(1)
    export()
