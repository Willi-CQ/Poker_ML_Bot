"""Package the frozen training cases, sufficient priors, and fresh hand and decision tables."""

from pathlib import Path
from shutil import copyfile

from train_flop_response import DEST, VALIDATION, load, read, sha


def export():
    paper = DEST.parents[1]/"paper"
    load()
    receipt = read(DEST/"freeze.json")
    result = read(VALIDATION/"report.json")
    checks = {DEST/"training-cases.csv":receipt["cases_sha256"],DEST/"prior.json":receipt["prior_sha256"],
              **{VALIDATION/k:v for k,v in result["sha256"].items()}}
    for source,digest in checks.items():
        if sha(source) != digest:
            raise ValueError(f"Changed study source {source}")
    for directory, fields in ((DEST,{"model.json":"model.json","training-cases.csv":"training.csv","prior.json":"prior.json",
                                    "design.json":"design.json","freeze.json":"freeze.json"}),
                              (VALIDATION,{"report.json":"validation.json","cases.csv":"cases.csv","hands.csv":"hands.csv"})):
        for source,name in fields.items():
            copyfile(directory/source,paper/"data"/("flop_response_"+name))
    copyfile(Path(__file__).with_name("flop_response_math.py"),paper/"analysis"/"flop_response_math.py")


if __name__=="__main__":
    export()
