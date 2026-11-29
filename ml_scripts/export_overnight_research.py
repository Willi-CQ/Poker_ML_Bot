"""Verify and export the closed discovery, training, holdout and prospective trial."""

import json
from pathlib import Path
import shutil

from audit_overnight_alternatives import audit as audit_upstream
from export_poker_research import PAPER
from overnight_diagnostics import FIT, DIAG
from run_overnight_confirmation import N, TRIAL as FRESH
from run_river_consistency import TRIAL, sha
from run_supervised_confirmation import TRIAL as FALLBACK, triggered
from slumbot_turn_archive import write_atomic


def export():
    complete=json.loads((FRESH/"summary.json").read_bytes())
    base=json.loads((TRIAL/"summary.json").read_bytes())
    sealed=json.loads((FIT/"freeze.json").read_bytes())
    held=json.loads((FIT/"holdout.json").read_bytes())
    if base["hands"]!=10000 or held["hands"]!=1000 or complete["hands"]!=N:
        raise ValueError("Research export requires all three scored phases")
    for file,digest in complete["sha256"].items():
        if sha(FRESH/file)!=digest:
            raise ValueError(f"Confirmation artifact differs: {file}")
    audit_upstream()
    tables={"discovery":DIAG/"closing-river.csv","calibration":DIAG/"river-calibration.csv","outcomes":DIAG/"outcomes.csv",
            "lines":DIAG/"action-lines.csv","validation":FIT/"validation.csv","holdout":FIT/"holdout-cases.csv",
            "fresh_hands":FRESH/"hands.csv","fresh_river":FRESH/"river.csv","fresh_blocks":FRESH/"blocks.csv"}
    tables.update(branches=DIAG/"river-branches.csv",responses=DIAG/"opponent-responses.csv",
                  upstream=FIT/"upstream-cases.csv")
    if (DIAG/"all-ins.csv").exists():
        tables["allins"]=DIAG/"all-ins.csv"
    for split in ("train","development","test"):
        tables["synthetic_"+split]=FIT/("synthetic-"+split+".csv")
    if (sha(tables["discovery"])!=sealed["discovery_cases_sha256"] or sha(tables["validation"])!=sealed["validation_sha256"]
            or sha(tables["holdout"])!=held["cases_sha256"] or sha(FIT/"freeze.json")!=held["freeze_sha256"]):
        raise ValueError("Source/training lineage mismatch")
    heads={}
    for name,digest in sealed["models"].items():
        p=FIT/(name+".json")
        if sha(p)!=digest:
            raise ValueError("Study checkpoint differs")
        heads[name]=json.loads(p.read_bytes())
    aggregate={"study":json.loads((FIT/"study-design.json").read_bytes()),"frozen":sealed,"models":heads,
               "holdout":held,"fresh":complete,"fresh_design":json.loads((FRESH/"design.json").read_bytes()),
               "fresh_manifest":json.loads((FRESH/"manifest.json").read_bytes()),
               "upstream":json.loads((FIT/"upstream.json").read_bytes()),
               "attribution_design":json.loads((FIT/"calibration-contrast-design.json").read_bytes()),"tables":{}}
    if aggregate["upstream"]["attribution_design_sha256"]!=sha(FIT/"calibration-contrast-design.json"):
        raise ValueError("Calibration attribution differs from its registered design")
    card_control=json.loads((FIT/"card-control.json").read_bytes())
    for sample in card_control["sources"].values():
        folder=FIT.parent/sample["directory"]
        if any(sha(folder/file)!=digest for file,digest in sample["sha256"].items()):
            raise ValueError("Starting-card control differs from its source trial")
    aggregate["card_control"]=card_control
    extra_hands=0
    if triggered():
        fallback=json.loads((FALLBACK/"summary.json").read_bytes())
        if fallback["hands"]!=5000 or any(sha(FALLBACK/file)!=digest for file,digest in fallback["sha256"].items()):
            raise ValueError("Supervised fallback audit is incomplete or differs from its evidence")
        aggregate.update(fallback=fallback, fallback_design=json.loads((FALLBACK/"design.json").read_bytes()),
                         fallback_manifest=json.loads((FALLBACK/"manifest.json").read_bytes()))
        tables.update(fallback_hands=FALLBACK/"hands.csv", fallback_river=FALLBACK/"river.csv")
        extra_hands=fallback["hands"]
    for name,source in tables.items():
        filename="overnight_"+name+".csv"
        shutil.copyfile(source,PAPER/"data"/filename)
        aggregate["tables"][filename]=sha(source)
    shutil.copyfile(Path(__file__).with_name("overnight_math.py"),PAPER/"analysis/overnight_math.py")
    write_atomic(PAPER/"data/overnight.json",aggregate)
    prov_path=PAPER/"data/provenance.json"
    prov=json.loads(prov_path.read_bytes())
    prov["overnight_repair"]={"source_reused":10000,"fit":7000,"validation":2000,"blind":1000,"fresh":N,
                              "additional_supervised":extra_hands,
                              "unique_research_deals":prov["river_consistency"]["unique_research_deals"]+N+extra_hands}
    root=FIT.parent.parent
    for source in (*tables.values(),FIT/"freeze.json",FIT/"holdout.json",FIT/"upstream.json",FIT/"calibration-contrast-design.json",FIT/"card-control.json",FRESH/"summary.json",FRESH/"manifest.json"):
        prov["sha256"][source.relative_to(root).as_posix()]=sha(source)
    if extra_hands:
        for file in ("summary.json","manifest.json","design.json"):
            src=FALLBACK/file
            prov["sha256"][src.relative_to(root).as_posix()]=sha(src)
    write_atomic(prov_path,prov)


if __name__=="__main__":
    export()
