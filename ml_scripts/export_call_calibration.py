"""Package the registered turn-call calibration study for the editable research report."""

import json
import shutil

from export_poker_research import PAPER
from register_small_turn import ADDENDUM, SPEC
from run_call_calibration import FIT, HEAD, N, SOURCE, TRIAL, protocol
from run_equity_observer import ROOT
from slumbot_turn_archive import write_atomic
from train_turn_fold import sha


def read(path):
    return json.loads(path.read_bytes())


def export():
    result = read(TRIAL / "calibration.json")
    audit = read(TRIAL / "summary.json")
    design = read(TRIAL / "manifest.json")
    if design != protocol() or audit["hands"] != N or result["hands"] != N:
        raise ValueError("Changed call study design or partial results")
    src = [TRIAL / p for p in audit["sha256"]]
    for p in src:
        if sha(p) != audit["sha256"][p.name]:
            raise ValueError(f"Changed replay source {p}")
    registered = [ADDENDUM, SPEC, HEAD, TRIAL/"call-audit.csv", TRIAL/"river-followups.csv", TRIAL/"summary.json"]
    for p in registered:
        if sha(p) != result["sha256"][p.name]:
            raise ValueError(f"Changed calibration source {p}")
    data = PAPER / "data"
    if sha(data / "continuation_cases.csv") != sha(SOURCE / "cases.csv"):
        raise ValueError("Prior portable calibration cases differ")
    shutil.copyfile(TRIAL / "call-audit.csv", data / "calibration_cases.csv")
    shutil.copyfile(TRIAL / "hands.csv", data / "calibration_hands.csv")
    shutil.copyfile(TRIAL / "river-followups.csv", data / "calibration_rivers.csv")
    fixtures = FIT / "synthetic-calls.csv"
    if not fixtures.is_file():
        from register_small_turn import fixtures as price_fixtures
        price_fixtures()
    shutil.copyfile(fixtures, data / "calibration_fixtures.csv")
    write_atomic(data / "call_calibration.json", {"model": read(HEAD), "small_model": read(SPEC), "design": design,
                 "addendum": read(ADDENDUM), "checks": read(FIT/"checks.json"), "result": result, "audit": audit})
    p = data / "provenance.json"
    history = read(p)
    history["call_calibration"] = {"distinct_previous": 50300, "development_deals_reused": 1200,
                                   "fresh": N, "reserved_suffix_included": 1500, "unique_total": 50300 + N}
    for f in [*src, *registered, TRIAL/"calibration.json", FIT/"checks.json", fixtures]:
        history["sha256"][f.relative_to(ROOT).as_posix()] = sha(f)
    write_atomic(p, history)


if __name__ == "__main__":
    export()
