"""Resume the registered overnight workflow from completed, verified local artifacts."""

import gzip
import json
from pathlib import Path
import subprocess
import sys
import time

from overnight_diagnostics import DIAG,FIT
from run_overnight_confirmation import TRIAL as FRESH
from run_river_consistency import TRIAL
from slumbot_turn_archive import write_atomic


SCRIPTS=Path(__file__).resolve().parent


def log(stage, **details):
    write_atomic(FIT/"workflow-status.json",{"stage":stage,**details})
    print(stage,details,flush=True)


def source_count():
    count=0
    for path in sorted(TRIAL.glob("hands-*.jsonl.gz")):
        try:
            with gzip.open(path,"rb") as stream:
                count+=sum(line.endswith(b"\n") for line in stream)
        except EOFError:
            # The collector may be writing its final member. Retry using a new file snapshot.
            return None
    return count


def wait_for(minimum):
    while True:
        count=source_count()
        if count is not None:
            if count>=minimum:
                return
            log("collecting_source",settled=count,next_stage_at=minimum)
        time.sleep(40)


def command(script,*args):
    return [sys.executable,"-u",str(SCRIPTS/(script+".py")),*args]


def run(stage,script,*args):
    log(stage)
    subprocess.run(command(script,*args),check=True)


def main():
    if not (DIAG/"summary.json").exists():
        wait_for(7000)
        run("discovery","overnight_diagnostics")
    if not (FIT/"freeze.json").exists():
        wait_for(9000)
        run("training","train_overnight_repair","train")
    wait_for(10000)
    if not (FIT/"holdout.json").exists():
        run("blind_1000","train_overnight_repair","holdout")
    source_audit=None
    if not (TRIAL/"summary.json").exists():
        source_audit=subprocess.Popen(command("audit_river_consistency"),stdout=subprocess.DEVNULL)
    try:
        if not (FRESH/"summary.json").exists():
            run("fresh_6000","run_overnight_confirmation","live")
            run("audit_fresh","audit_overnight_confirmation")
    finally:
        if source_audit is not None and source_audit.wait()!=0:
            raise RuntimeError("Full source replay failed")
    log("experiments_complete",source_hands=json.loads((TRIAL/"summary.json").read_bytes())["hands"],
        fresh_hands=json.loads((FRESH/"summary.json").read_bytes())["hands"])


if __name__=="__main__":
    # Hold an OS lock during the chain so a restarted monitor cannot launch duplicate server deals.
    FIT.mkdir(exist_ok=True)
    with (FIT/"workflow.lock").open("a+b") as lock:
        lock.seek(0)
        if sys.platform=="win32":
            import msvcrt
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            main()
        except Exception as exc:
            log("error",message=str(exc))
            raise
