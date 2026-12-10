"""Report only measured runs; retain skipped, failed and timed-out conditions."""
import csv
import json
from pathlib import Path
import statistics
import warnings
from ablation.common import new_dir, save, parse_arm


def summarize(protocol, root):
    groups = {}
    for arm in protocol["arms"]:
        jobs = [j for j in protocol["jobs"] if j["arm"] == arm]
        measured = []
        for j in jobs:
            p = root / "runs" / j["id"] / "metrics.json"
            if p.is_file():
                m = json.loads(p.read_text())
                m.update(sample=j["sample"], repeat=j["repeat"], process_status=j["status"])
                measured.append(m)
        row = {"arm": arm, "scope": protocol["scope"], "requested": len(jobs),
               "completed": sum(j["status"] == "completed" for j in jobs),
               "skipped": sum(j["status"] == "skipped" for j in jobs),
               "failed_or_timeout": sum(j["status"] in ("failed", "timeout") for j in jobs),
               "measured": len(measured), "precision_passes": sum(m["precision_pass"] for m in measured)}
        if protocol.get("config", {}).get("factor_design") == "BFD":
            f = parse_arm(arm)
            row.update(bsgs=f["bsgs"], folding=f["herpn_fold"], delay=f["delay"],
                       display_arm=f"B{f['bsgs']}F{f['herpn_fold']}D{f['delay']}")
        # Even failed precision runs remain in the timing/error distribution.
        if measured:
            for key in ("server_seconds", "online_segment_seconds", "preparation_seconds", "peak_rss_kib"):
                values = [m[key] for m in measured]
                row[key + "_median"] = statistics.median(values)
                row[key + "_min"] = min(values)
                row[key + "_max"] = max(values)
            for key in ("context_seconds", "keygen_seconds", "encryption_seconds", "decryption_seconds"):
                if all(key in m for m in measured):
                    values = [m[key] for m in measured]
                    row[key + "_median"] = statistics.median(values)
                    row[key + "_min"] = min(values)
                    row[key + "_max"] = max(values)
            row["max_abs_pixels"] = max(m["vs_variant_fp64"]["max_abs_pixels"] for m in measured)
            row["rmse_pixels_max"] = max(m["vs_variant_fp64"]["rmse_pixels"] for m in measured)
            row["final_level"] = measured[0]["final_level"]
        row["runs"] = measured
        groups[arm] = row
    # Speedup requires the same image/repeat set and all successful measurements.
    base = groups.get("B0D0H0G0")
    if base and base["measured"] and base["completed"] == base["requested"] == base["measured"] == base["precision_passes"]:
        baseline_keys = {(m["sample"], m["repeat"]) for m in base["runs"]}
        for row in groups.values():
            if row["completed"] == row["requested"] == row["measured"] == row["precision_passes"] and {(m["sample"], m["repeat"]) for m in row["runs"]} == baseline_keys:
                row["online_speedup_vs_0000"] = base["online_segment_seconds_median"] / row["online_segment_seconds_median"]
    return list(groups.values())


def report(runs, output):
    root = Path(runs)
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    out = new_dir(output)
    rows = summarize(protocol, root)
    save(out / "summary.json", {"scope": protocol["scope"], "config": protocol["config"], "conditions": rows})
    flat = [{k: v for k, v in r.items() if k != "runs"} for r in rows]
    fields = list(dict.fromkeys(k for r in flat for k in r))
    with (out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat)
    lines = ["# Ablation results", "", f"Scope: `{protocol['scope']}`. Command: `{protocol['command']}`.", "",
             "B=BSGS, D=delayed linear rescale, H=HerPN folding, G=residual gain folding.", "",
             "| Arm | Complete / requested | Skipped | Failed / timeout | Online segments s (median) | Server incl. prep s (median) | Peak GiB (max) | Max error pixel | RMSE pixel (max) | Level |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        def value(k, divisor=1):
            return f"{r[k]/divisor:.6g}" if k in r else "—"
        lines.append(f"| {r.get('display_arm', r['arm'])} | {r['completed']}/{r['requested']} | {r['skipped']} | {r['failed_or_timeout']} | {value('online_segment_seconds_median')} | {value('server_seconds_median')} | {value('peak_rss_kib_max', 1024**2)} | {value('max_abs_pixels')} | {value('rmse_pixels_max')} | {value('final_level')} |")
    if protocol.get("config", {}).get("factor_design") == "BFD":
        lines += ["", "Three-factor display: B=BSGS, F=both HerPN and residual gain folding, D=delayed rescaling. F=0 means H=G=0; F=1 means H=G=1."]
    lines += ["", "Online segment sums exclude streamed plaintext preparation; they are not resident-cache request latency.",
              "No full encoded-weight cache was generated. Independent fresh keys are used in each subprocess.",
              "All arms in this directory share Q/P, ring dimension and slots. CPU-only; standard encoding; no fused multiply-add.",
              "A missing number is unmeasured, never zero. Micro/stage measurements do not establish full-network speedup.",
              "Precision-failed measurements are retained. See protocol.json and individual logs for skipped/failed jobs.", ""]
    if protocol["scope"] != "full":
        lines += ["Micro error 'pixels' means normalized feature error multiplied by 127.5; it is not image-output error.", ""]
    if any(r["measured"] for r in rows):
        from ablation.plotting import latency
        try:
            latency(out / "latency.svg", rows)
            lines += ["![Latency](latency.png)", ""]
        except RuntimeError as exc:
            warnings.warn(str(exc), RuntimeWarning)
            lines += ["Plot omitted; install ablation/requirements.txt and rerun the report command.", ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return rows
