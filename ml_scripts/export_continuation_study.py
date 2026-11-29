"""Export hashed source tables for the prospective open-turn continuation study."""

import json
import shutil

from export_poker_research import PAPER
from run_turn_continuation import FIT, HEAD, TRIAL, protocol, sha
from run_equity_observer import ROOT
from slumbot_turn_archive import write_atomic


def export():
    design = json.loads((TRIAL / "manifest.json").read_bytes())
    audit = json.loads((TRIAL / "summary.json").read_bytes())
    model = json.loads(HEAD.read_bytes())
    if design != protocol() or audit["hands"] != design["hands"]:
        raise ValueError("Incomplete open-turn study or changed protocol")
    for f, digest in audit["sha256"].items():
        if sha(TRIAL / f) != digest:
            raise ValueError(f"Changed trial artifact {f}")
    if sha(FIT / "historical-cases.csv") != model["historical_cases_sha256"]:
        raise ValueError("Changed model fit data")
    if not (FIT / "open-fixtures.csv").exists():
        from turn_continuation_fixtures import export as build_fixtures
        build_fixtures()
    data = PAPER / "data"
    inputs = ((FIT / "historical-cases.csv", "continuation_history.csv"),
              (FIT / "open-fixtures.csv", "continuation_fixtures.csv"),
              (TRIAL / "hands.csv", "continuation_hands.csv"), (TRIAL / "cases.csv", "continuation_cases.csv"))
    for path, name in inputs:
        shutil.copyfile(path, data / name)
    write_atomic(data / "continuation_study.json", {"model": model, "design": design, "audit": audit,
                 "historical_checks": json.loads((FIT / "historical-checks.json").read_bytes())})
    path = data / "provenance.json"
    provenance = json.loads(path.read_bytes())
    provenance["open_turn_study"] = {"distinct_previous": 48300, "historical_fit": 10000,
                                     "historical_validation": 1000, "fresh": 2000, "unique_total": 50300}
    members = {HEAD, FIT / "historical-checks.json", *(p for p, _ in inputs),
               *(TRIAL / k for k in (*audit["sha256"], "summary.json"))}
    provenance["sha256"].update({p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(members)})
    write_atomic(path, provenance)


if __name__ == "__main__":
    export()
