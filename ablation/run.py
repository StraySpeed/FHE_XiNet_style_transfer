"""Single entry point for optimization ablations and client/communication audits."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from ablation.common import FACTORS, arms, new_dir, parse_arm, save, sha, source_hashes


def linux(path):
    p = Path(path).resolve()
    if os.name != "nt":
        return str(p)
    return "/mnt/" + p.drive[0].lower() + p.as_posix()[2:]


def native(command):
    if os.name == "nt":
        return ["wsl", "-d", "Ubuntu", "--", *command]
    return command


def invoke(command, log, timeout):
    # The timeout runs IN Linux, so it terminates the worker and descendants,
    # rather than merely closing the Windows wsl.exe client.
    full = native(["timeout", "--signal=TERM", "--kill-after=15s", str(timeout),
                   "env", "OMP_NUM_THREADS=2", "OPENBLAS_NUM_THREADS=2", "CUDA_VISIBLE_DEVICES=", *command])
    began = time.monotonic()
    with Path(log).open("w", encoding="utf-8") as f:
        r = subprocess.run(full, stdout=f, stderr=subprocess.STDOUT, check=False)
    return {"command": full, "returncode": r.returncode, "wall_seconds": time.monotonic()-began,
            "status": "completed" if r.returncode == 0 else "timeout" if r.returncode in (124, 137) else "failed"}


def checked_payload(path):
    path = Path(path).resolve()
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if not manifest["fp64_folding_pass"]:
        raise ValueError("Payload failed folding parity")
    for name, digest in manifest["files"].items():
        if sha(path / name) != digest:
            raise ValueError(f"Payload checksum mismatch: {name}")
    return path, manifest


def backend_command(binary, mode, payload, sample, output, arm, cfg, scope):
    factors = parse_arm(arm)
    return [linux(binary), mode, linux(payload / "weights.bin"), linux(payload / sample), linux(output),
            f"--bsgs={factors['bsgs']}", f"--delay={factors['delay']}",
            f"--herpn={factors['herpn_fold']}", f"--gain={factors['gain_fold']}",
            f"--depth={cfg['depth']}", f"--cache={cfg['rotation_cache_per_input']}",
            f"--max-key-gib={cfg['max_key_gib']}", f"--scope={scope}"]


def experiment(args):
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    for key in ("depth", "repeats", "max_key_gib", "timeout_seconds"):
        if getattr(args, key, None) is not None:
            cfg[key] = getattr(args, key)
    if cfg["repeats"] < 1 or cfg["timeout_seconds"] < 1:
        raise ValueError("Positive repeats and timeout required")
    if cfg["threads"] != 2 or cfg["scale_bits"] != 40 or cfg["first_modulus_bits"] != 60 or cfg["slots"] != 32768:
        raise ValueError("Backend fixes two threads, 40/60 bit moduli and 32768 slots")
    if cfg["max_abs_pixels"] != .1 or cfg["rmse_pixels"] != .01 or cfg["fused_multiply_add"]:
        raise ValueError("Backend uses fixed precision gates and ordinary multiply/add")
    selected = arms(args.arms or cfg.get("arms"))
    if cfg.get("factor_design") == "BFD":
        for arm in selected:
            factors = parse_arm(arm)
            if factors["herpn_fold"] != factors["gain_fold"]:
                raise ValueError("BFD design requires HerPN and residual gain folding to switch together")
    payload, manifest = checked_payload(args.payload)
    samples = manifest["samples"]
    if args.samples:
        wanted = set(args.samples)
        samples = [s for s in samples if s["id"] in wanted]
        if {s['id'] for s in samples} != wanted:
            raise ValueError("Unknown sample IDs")
    if not args.binary.is_file():
        raise FileNotFoundError("Build the C++ evaluator first")
    output = new_dir(args.output)
    protocol = {"command": args.command, "scope": args.scope, "config": cfg, "arms": selected,
                "payload_manifest_sha256": sha(payload / "manifest.json"), "payload": str(payload),
                "samples": samples, "binary_sha256": sha(args.binary), "source_hashes": source_hashes(),
                "cpu_only": True, "key_policy": cfg["key_policy"], "jobs": []}
    save(output / "protocol.json", protocol)
    (output / "plans").mkdir()
    plans = {}
    for arm in selected:
        command = backend_command(args.binary, "plan", payload, samples[0]["payload"], output / "plans" / arm, arm, cfg, args.scope)
        result = invoke(command, output / "plans" / (arm + ".log"), cfg["timeout_seconds"])
        plan_path = output / "plans" / arm / "plan.json"
        if result["returncode"] == 0 and plan_path.is_file():
            plans[arm] = json.loads(plan_path.read_text())
        else:
            plans[arm] = {"plan_failure": result}
        print("PLAN", arm, {k: plans[arm].get(k) for k in ("final_level", "ring_dimension", "estimated_key_gib_upper", "depth_ok", "key_budget_ok")}, flush=True)
    # Do not silently mix chains across factorial arms.
    contexts = {(tuple(p["Q"]), tuple(p["P"]), p["ring_dimension"], p["slots"])
                for p in plans.values() if "Q" in p}
    if len(contexts) > 1:
        raise RuntimeError("Factorial arms do not share one CKKS context")
    save(output / "plans.json", plans)
    if args.command == "plan":
        return 0 if all("plan_failure" not in p for p in plans.values()) else 1
    encrypted = args.command in ("micro", "benchmark")
    repeats = cfg["repeats"] if encrypted else 1
    jobs = [(repeat, sample, arm) for repeat in range(repeats) for sample in samples for arm in selected]
    random.Random(cfg["seed"]).shuffle(jobs)
    (output / "runs").mkdir()
    for repeat, sample, arm in jobs:
        name = f"{arm}_{sample['id']}_r{repeat}"
        job = {"id": name, "arm": arm, "sample": sample["id"], "repeat": repeat}
        plan = plans[arm]
        if "plan_failure" in plan:
            job.update(status="skipped", reason="plan_failed")
        elif encrypted and (not plan["depth_ok"] or not plan["key_budget_ok"]):
            job.update(status="skipped", reason="depth_or_estimated_key_memory_budget")
        else:
            mode = "encrypted" if encrypted else "verify" if args.command == "validate" else "plain"
            command = backend_command(args.binary, mode, payload, sample["payload"], output / "runs" / name, arm, cfg, args.scope)
            print("RUN", name, "scope=" + args.scope, flush=True)
            job.update(invoke(command, output / "runs" / (name + ".log"), cfg["timeout_seconds"]))
        protocol["jobs"].append(job)
        save(output / "protocol.json", protocol)
        print(job["status"].upper(), name, flush=True)
    from ablation.report import report
    report(output, output / "report")
    return 0 if all(j["status"] == "completed" for j in protocol["jobs"]) else 2


def client_cost(args):
    """Measure local client costs and binary sizes without storing serialized keys."""
    if args.repeats < 2:
        raise ValueError("At least two repeats required")
    payload, manifest = checked_payload(args.payload)
    if not args.binary.is_file():
        raise FileNotFoundError("Build xinet_client_cost first")
    output = new_dir(args.output)
    command = [linux(args.binary), linux(payload / "weights.bin"), linux(output / "measurements"),
               str(args.repeats), *[linux(payload / s["payload"]) for s in manifest["samples"]]]
    protocol = dict(command="client", cpu_only=True, binary_sha256=sha(args.binary),
                    source_hashes=source_hashes(), payload_manifest_sha256=sha(payload / "manifest.json"),
                    payload=str(payload), samples=manifest["samples"], repeats=args.repeats,
                    measurement="Real input encryption and binary serialization; output is a level-29 ciphertext of the preserved plaintext reference, not full encrypted inference",
                    storage="Counting sink for keys; bounded memory buffers for ciphertext round trips; no serialized secrets written")
    save(output / "protocol.json", protocol)
    result = invoke(command, output / "client.log", args.timeout_seconds)
    protocol["execution"] = result
    save(output / "protocol.json", protocol)
    if result["returncode"] == 0:
        from ablation.client_report import report
        report(output)
    print(json.dumps(result))
    return result["returncode"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--build-dir", type=Path, default=ROOT / "ablation/build")
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--checkpoint", type=Path, required=True)
    prepare.add_argument("--images", type=Path, nargs="+", required=True)
    prepare.add_argument("--output", type=Path, required=True)
    client = sub.add_parser("client", help="CPU client timings and exact serialized sizes; no full HE model evaluation")
    client.add_argument("--payload", type=Path, required=True)
    client.add_argument("--output", type=Path, required=True)
    client.add_argument("--binary", type=Path, default=ROOT / "ablation/build/xinet_client_cost")
    client.add_argument("--repeats", type=int, default=20)
    client.add_argument("--timeout-seconds", type=int, default=600)
    for command in ("plan", "plain", "validate", "micro", "benchmark"):
        p = sub.add_parser(command)
        p.add_argument("--payload", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--config", type=Path, default=ROOT / "ablation/configs/factorial.json")
        p.add_argument("--binary", type=Path, default=ROOT / "ablation/build/xinet_ablation")
        p.add_argument("--arms", nargs="+")
        p.add_argument("--samples", nargs="+")
        p.add_argument("--scope", default="act32" if command == "micro" else "full")
        p.add_argument("--depth", type=int)
        p.add_argument("--repeats", type=int)
        p.add_argument("--max-key-gib", type=float)
        p.add_argument("--timeout-seconds", type=int)
    p = sub.add_parser("profiles", help="Residual folding with per-variant depth budgets (different Q chains)")
    p.add_argument("--payload", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path, default=ROOT / "ablation/configs/factorial.json")
    p.add_argument("--binary", type=Path, default=ROOT / "ablation/build/xinet_ablation")
    p.add_argument("--repeats", type=int)
    a = sub.add_parser("activation")
    a.add_argument("--checkpoint", type=Path, required=True)
    a.add_argument("--images", type=Path, nargs="+")
    a.add_argument("--image-root", type=Path)
    a.add_argument("--limit", type=int, default=200)
    a.add_argument("--output", type=Path, required=True)
    r = sub.add_parser("report")
    r.add_argument("--runs", type=Path, required=True)
    r.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "client":
        return client_cost(args)
    if args.command == "build":
        subprocess.run(native(["cmake", "-S", linux(ROOT / "ablation/cpp"), "-B", linux(args.build_dir), "-DCMAKE_BUILD_TYPE=Release"]), check=True)
        subprocess.run(native(["cmake", "--build", linux(args.build_dir), "-j", "2"]), check=True)
        return 0
    if args.command in ("prepare", "activation"):
        import torch
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        if args.command == "prepare":
            from ablation.export import prepare
            result = prepare(args.checkpoint, args.images, args.output)
            print(json.dumps({"samples": len(result["samples"]), "fp64_folding_pass": result["fp64_folding_pass"]}))
        else:
            from ablation.activation_analysis import analyze
            paths = args.images or []
            if args.image_root:
                paths += sorted(p for p in args.image_root.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
            analyze(args.checkpoint, paths[:args.limit], args.output)
        return 0
    if args.command == "report":
        from ablation.report import report
        report(args.runs, args.output)
        return 0
    if args.command == "profiles":
        from ablation.profiles import run_profiles
        return run_profiles(args)
    return experiment(args)


if __name__ == "__main__":
    raise SystemExit(main())
