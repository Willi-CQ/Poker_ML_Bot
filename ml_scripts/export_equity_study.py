"""Verify experiment lineage and export the portable report tables."""

import json
import shutil

from export_poker_research import PAPER
from run_equity_observer import FIT, MODEL, ROOT, TRIAL, protocol
from slumbot_turn_archive import write_atomic
from train_turn_fold import sha


def export():
    data = PAPER / "data"
    audit = json.loads((TRIAL / "summary.json").read_bytes())
    head = json.loads((FIT / "closing-head.json").read_bytes())
    plan = json.loads((TRIAL / "manifest.json").read_bytes())
    if plan != protocol() or audit["hands"] != plan["hands"]:
        raise ValueError("Incomplete or incompatible live trial")
    for name, digest in audit["sha256"].items():
        if sha(TRIAL / name) != digest:
            raise ValueError(f"Trial source changed: {name}")
    if (sha(MODEL) != head["range_sha256"] or sha(FIT / "synthetic.csv") != head["synthetic_sha256"]
            or head["parent_sha256"] != plan["parent_sha256"]):
        raise ValueError("Reward training lineage differs")
    fixtures = TRIAL / "class-fixtures.csv"
    if not fixtures.is_file():
        from equity_class_coverage import coverage
        coverage()
    for src, dest in ((TRIAL / "hands.csv", "equity_hands.csv"), (TRIAL / "decisions.csv", "equity_decisions.csv"),
                      (FIT / "synthetic.csv", "equity_synthetic.csv"), (MODEL, "equity_range.json"),
                      (fixtures, "equity_class_fixtures.csv")):
        shutil.copyfile(src, data / dest)
    write_atomic(data / "equity_audit.json", {"protocol": plan, "audit": audit, "reward_head": head})
    path = data / "provenance.json"
    source = json.loads(path.read_bytes())
    source["showdown_probability_study"] = {"historical_hands": 47300, "new_deals": 1000, "unique_total": 48300}
    paths = [TRIAL / n for n in (*audit["sha256"], "summary.json")] + [MODEL, FIT / "closing-head.json", FIT / "synthetic.csv", fixtures]
    source["sha256"].update({p.relative_to(ROOT).as_posix(): sha(p) for p in paths})
    write_atomic(path, source)


if __name__ == "__main__":
    export()
