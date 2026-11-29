"""Directly play the frozen frequency-corrected agent on 1,000 fresh anonymous Slumbot deals."""

import json
from pathlib import Path

from filelock import FileLock
import torch

from river_raise_curriculum import load_candidate
from run_river_consistency import collect_fixed
from train_river_frequency import OUT, PREVIOUS, TRIAL as PRIOR, digest


N, SEED, BLOCK = 1000, 5900000, 100
TRIAL = OUT.parent/"river-frequency-regression-5900000"


def registration():
    fit = json.loads((OUT/"fit.json").read_bytes())
    prior = json.loads((PRIOR/"manifest.json").read_bytes())
    checkpoints = {"candidate":digest(OUT/"candidate.json"),"controls":digest(OUT/"controls.json"),
                   "previous":digest(PREVIOUS/"candidate.json")}
    if (checkpoints["candidate"]!=fit["candidate_sha256"] or checkpoints["controls"]!=fit["controls_sha256"]
            or any(prior[k]!=v for k,v in checkpoints.items())):
        raise ValueError("Frozen checkpoints differ from the 3,000-deal comparison")
    return {**checkpoints,"previous_trial":digest(PRIOR/"report.json"),"hands":N,"first_seed":SEED,"block":BLOCK,
            "runner":digest(Path(__file__)),"policy":digest(Path(__file__).with_name("river_raise_curriculum.py")),
            "design":"Play every deal with the actual sealed weighted policy. No updates or early stopping. "
                     "Report realized BB/100, net BB and a two-sided 95% t interval on ten 100-deal block sums.",
            "primary":["weighted_vs_previous","weighted_vs_raw"],
            "estimator":"A proposed first minimum raise is retained with probability 1-f_weighted (at least 0.2). "
                        "For each played first minimum raise use (f_weighted-f_control)/(1-f_weighted) times "
                        "(exact closing-call payoff minus observed raise continuation). All other deals contribute zero.",
            "inference":"Two-sided familywise 95% Bonferroni t intervals across the two primary contrasts on ten blocks. "
                        "Negative upper limit vs previous indicates regression, positive lower limit vs raw indicates "
                        "benefit specifically from weighting. An interval spanning zero leaves direction unresolved. "
                        "Also report nominal 95% vs minimum and price coverage at 50+ BB.",
            "pooled":"Secondary descriptive 4,000-deal contrast. Weight the previous parent-dealt estimate by 3/4 "
                     "and the new deployment by 1/4. Use stratified block variances, Welch degrees of freedom and "
                     "the same multiplicity correction for the primary pair. The first result motivated this repeat.",
            "integrity":"Replay all actions, legal wire amounts and settlements. Compare probabilities with the "
                        "frozen parent on every public decision, allowing only the registered first river raise-to-call shift."}


def candidate():
    return load_candidate(OUT/"candidate.json")


if __name__=="__main__":
    torch.set_num_threads(1)
    TRIAL.mkdir(exist_ok=True)
    with FileLock(str(TRIAL/"study.lock"),timeout=0):
        collect_fixed(TRIAL,1,N,N,SEED,registration(),candidate)
