"""Prepare a private Kaggle CPU script with just the runner's imported code and frozen inputs."""

import argparse
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
import zipfile

from evaluate_slumbot_bb_defense import BASE, EVAL, PHASE_B, PILOT, TARGETED
from pot_control_policy import PARENT as SYNTHETIC
from run_guarded_5000 import MODEL as GUARDED
from run_river_consistency import HEAD, MODEL, N, PARENT, load_river_policy, protocol, reference, sha
from slumbot_error_batch import HEAD as POT


def package(dest, owner, first, count):
    if not 1 <= first <= first + count - 1 <= N:
        raise ValueError("Invalid deal range")
    root = EVAL.parent
    load_river_policy(reference(), HEAD, sha(PARENT), MODEL)
    runtime = {BASE, EVAL/PILOT/"train-05/head.pt", EVAL/PHASE_B/"call-fold.pt",
               EVAL/TARGETED/"train-06/targeted.pt", SYNTHETIC, POT, GUARDED, PARENT, MODEL, HEAD}
    for mod in list(sys.modules.values()):
        filename = getattr(mod, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            if path.is_file() and path.suffix == ".py" and path.parent in (root / "src", root / "ml_scripts"):
                runtime.add(path)
    runtime.discard(Path(__file__).resolve())
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(runtime):
            archive.write(path, path.relative_to(root).as_posix())
    payload = buf.getvalue()
    dest.mkdir(parents=True, exist_ok=True)
    code = f'''from pathlib import Path
import base64, hashlib, io, json, subprocess, sys, tempfile, zipfile
from importlib import metadata
try:
    evaluator = metadata.version("phevaluator")
except metadata.PackageNotFoundError:
    evaluator = None
if evaluator != "0.6.0":
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "phevaluator==0.6.0"], check=True)
data = base64.b64decode({base64.b64encode(payload).decode("ascii")!r})
assert hashlib.sha256(data).hexdigest() == {hashlib.sha256(payload).hexdigest()!r}
with tempfile.TemporaryDirectory() as tmp:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        archive.extractall(tmp)
    sys.path.insert(0, str(Path(tmp) / "ml_scripts"))
    from run_river_consistency import collect, protocol, torch
    assert protocol() == {protocol()!r}
    torch.set_num_threads(1)
    print("Starting frozen candidate, first deal {first}, count {count}", flush=True)
    collect(Path("/kaggle/working"), {first}, {count}, max_seconds=9*3600)
'''
    (dest / "trial.py").write_text(code, encoding="utf8")
    meta = {"id": owner + "/river-reward-consistency-5100000", "title": "River Reward Consistency 5100000",
            "code_file": "trial.py", "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [],
            "kernel_sources": []}
    (dest / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(f"{len(runtime)} runtime files, {len(code):,} bytes, deals {first} to {first+count-1}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("owner")
    cli.add_argument("first", type=int)
    cli.add_argument("count", type=int)
    args = cli.parse_args()
    package(args.directory, args.owner, args.first, args.count)
