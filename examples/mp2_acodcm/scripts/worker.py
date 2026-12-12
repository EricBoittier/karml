"""Packing worker: keeps K run_one.py processes busy on this GPU, claiming runs from runlist.jsonl in order.

Claims are atomic mkdirs in claims/<id>; finished runs have runs/<id>/DONE (or FAILED, not retried).
lr 'auto' is resolved from the LR mini-check (best valid F MAE per molecule and width); such runs wait until both
check runs of their (mol, width) have finished.
  python worker.py --slots 4 [--groups prod lrcheck ...] [--runlist runlist.jsonl]
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scalecommon import HERE, RUNS  # noqa

CLAIMS = HERE / "claims"
LRCHECK = {16: "f16l1t2", 64: "f64l2t2", 128: "f128l1t2"}


def check_value(run_id):
    p = RUNS / run_id
    if (p / "FAILED").exists():
        return float("inf")
    if not (p / "DONE").exists():
        return None
    h = json.load(open(p / f"{run_id}_history.json"))
    return float(h["best"]["valid_forces_mae"])


def resolve_lr(r):
    if r["lr"] != "auto":
        return r["lr"]
    c = LRCHECK[r["features"]]
    vals = {lr: check_value(f"{r['mol']}_{c}_nall_s0_lr{lr}") for lr in ("2e-4", "5e-4")}
    if any(v is None for v in vals.values()):
        return None
    if all(v == float("inf") for v in vals.values()):
        return "5e-4"
    return min(vals, key=vals.get)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--groups", nargs="*", default=None)
    ap.add_argument("--runlist", default=str(HERE / "runlist.jsonl"))
    ap.add_argument("--max-runs", type=int, default=0, help="stop claiming after this many (0 = no limit)")
    a = ap.parse_args()
    CLAIMS.mkdir(exist_ok=True)
    running = {}
    n_started = 0
    while True:
        rows = [json.loads(l) for l in open(a.runlist) if l.strip()]
        if a.groups:
            rows = [r for r in rows if r["group"] in a.groups]
        waiting = 0
        for r in rows:
            if len(running) >= a.slots or (a.max_runs and n_started >= a.max_runs):
                break
            if (CLAIMS / r["id"]).exists():
                continue
            lr = resolve_lr(r)
            if lr is None:
                waiting += 1
                continue
            rr = dict(r, lr_resolved=lr, lr_value=float(lr.replace("e-", "e-")))
            if r["lr"] == "auto":
                rr["id"] = r["id"].replace("lrauto", f"lr{lr}")
                if (CLAIMS / rr["id"]).exists():
                    (CLAIMS / r["id"]).mkdir(exist_ok=True)
                    continue
            try:
                (CLAIMS / r["id"]).mkdir()
                if rr["id"] != r["id"]:
                    (CLAIMS / rr["id"]).mkdir(exist_ok=True)
            except FileExistsError:
                continue
            (CLAIMS / r["id"] / "who").write_text(f"{socket.gethostname()} {os.environ.get('SLURM_JOB_ID')} {time.strftime('%F %T')}\n")
            p = subprocess.Popen([sys.executable, str(Path(__file__).parent / "run_one.py"), json.dumps(rr)])
            running[p.pid] = (p, rr["id"], time.time())
            n_started += 1
            print(f"{time.strftime('%F %T')} start {rr['id']} lr={lr} (running {len(running)})", flush=True)
        for pid, (p, rid, t0) in list(running.items()):
            if p.poll() is not None:
                print(f"{time.strftime('%F %T')} end {rid} rc={p.returncode} wall={time.time() - t0:.0f}s", flush=True)
                del running[pid]
        unclaimed = [r for r in rows if not (CLAIMS / r["id"]).exists()]
        if not running and (not unclaimed or (a.max_runs and n_started >= a.max_runs)):
            print("nothing left; exit", flush=True)
            return
        if not running and waiting == len(unclaimed) and not any(
                not (RUNS / c.name / "DONE").exists() and not (RUNS / c.name / "FAILED").exists()
                for c in CLAIMS.iterdir() if c.is_dir() and "lrauto" not in c.name):
            # only auto runs left and nothing anywhere is still running -> cannot resolve: fall through after wait
            pass
        time.sleep(10)


if __name__ == "__main__":
    main()
