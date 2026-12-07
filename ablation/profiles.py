"""Depth-adjusted folding comparison; deliberately uses different Q chains."""
import json
from pathlib import Path
import random
import subprocess
import sys
import time

from ablation.common import ROOT, new_dir, save


PROFILES = {"B1D1H0G0": 9, "B1D1H0G1": 8, "B1D1H1G0": 6, "B1D1H1G1": 5}


def run_profiles(args):
    from ablation.run import checked_payload
    payload, manifest = checked_payload(args.payload)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    repeats = args.repeats if args.repeats is not None else cfg["repeats"]
    if repeats < 1:
        raise ValueError("Positive repeats required")
    output = new_dir(args.output)
    jobs = [(r, sample["id"], arm) for r in range(repeats)
            for sample in manifest["samples"] for arm in PROFILES]
    random.Random(cfg["seed"]).shuffle(jobs)
    protocol = dict(scope="body.0", comparison="per-variant depth=final_level+1; DIFFERENT Q chains",
                    profiles=PROFILES, seed=cfg["seed"], jobs=[])
    save(output / "native_protocol.json", protocol)
    for repeat, sample, arm in jobs:
        name = f"{arm}_{sample}_r{repeat}"
        command = [sys.executable, str(ROOT / "ablation/run.py"), "micro",
                   "--payload", str(payload), "--output", str(output / name),
                   "--config", str(args.config.resolve()), "--binary", str(args.binary.resolve()),
                   "--scope", "body.0", "--depth", str(PROFILES[arm]),
                   "--arms", arm, "--samples", sample, "--repeats", "1"]
        print("NATIVE START", name, flush=True)
        start = time.monotonic()
        result = subprocess.run(command, cwd=ROOT, check=False)
        protocol["jobs"].append(dict(id=name, arm=arm, sample=sample, repeat=repeat,
                                     returncode=result.returncode, seconds=time.monotonic()-start))
        save(output / "native_protocol.json", protocol)
        print("NATIVE DONE", name, "exit", result.returncode, flush=True)
        if result.returncode not in (0, 2):
            return result.returncode
    return 0 if all(j["returncode"] == 0 for j in protocol["jobs"]) else 2
