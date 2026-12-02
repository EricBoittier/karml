"""In-process packing worker: K training threads share ONE process (the RTX 5090s here accept one CUDA process
per GPU; extra processes fail with 'no supported devices'). Same claim/DONE protocol and lr 'auto' resolution
as worker.py. Each thread's stdout/stderr goes to its run's train.log via a thread-routed proxy.
  PYTHONPATH=<karml worktree> python worker_threads.py --slots 4 [--groups ...] [--runlist ...]
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TERM", "dumb")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scalecommon import RUNS  # noqa
from worker import CLAIMS, resolve_lr  # noqa
import run_one  # noqa


class Router:
    """sys.stdout/sys.stderr replacement: writes go to the calling thread's file, else to the real stream."""

    def __init__(self, real):
        self.real = real; self.local = threading.local()

    def _f(self):
        return getattr(self.local, "f", None) or self.real

    def write(self, s):
        return self._f().write(s)

    def flush(self):
        self._f().flush()

    def isatty(self):
        return False

    def fileno(self):
        return self.real.fileno()

    def __getattr__(self, k):
        return getattr(self.real, k)


OUT, ERR = Router(sys.stdout), Router(sys.stderr)


def run_inproc(rr):
    import yaml

    from karml.cli.make.make_training import main as train_main

    rd = RUNS / rr["id"]; rd.mkdir(parents=True, exist_ok=True)
    if rr.get("init_from"):  # warm start: optionally reduce the parent's max_degree first (convert_degree)
        src = Path(rr["init_from"])
        if rr.get("init_convert_degree") is not None:
            from karml.models.physnetjax.physnetjax.utils.convert_degree import convert_checkpoint, format_report
            dst = rd / f"init_L{int(rr['init_convert_degree'])}.json"
            rows = convert_checkpoint(src, dst, int(rr["init_convert_degree"]), natoms=run_one.MOL[rr["mol"]]["pad"], verbose=False)
            (rd / "init_conversion.txt").write_text(format_report(rows) + "\n")
            rr["init_ckpt"] = str(dst)
        else:
            rr["init_ckpt"] = str(src)
    cfg = run_one.config(rr)
    with open(rd / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    info = dict(rr, host=socket.gethostname(), cuda=os.environ.get("CUDA_VISIBLE_DEVICES"), slurm=os.environ.get("SLURM_JOB_ID"),
                start=time.strftime("%F %T"), E_ref_ev=__import__("scalecommon").eref_for_run(rr["id"], rr["mol"]), mode="threads",
                git=subprocess.run(["git", "-C", str(run_one.CODE), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip())
    json.dump(info, open(rd / "run.json", "w"), indent=1)
    t0 = time.time(); rc = 1
    with open(rd / "train.log", "w", buffering=1) as log:
        OUT.local.f = log; ERR.local.f = log
        try:
            import karml
            print(f"run {rr['id']} karml {karml.__file__} git {info['git']} thread {threading.get_ident()}")
            rc = train_main(["--config", str(rd / "config.yaml")])
        except BaseException:
            traceback.print_exc(); rc = 1
        info["train_rc"] = rc; info["train_wall_s"] = time.time() - t0
        if rc == 0:
            t1 = time.time()
            try:
                from eval_run import evaluate
                with open(rd / "eval.log", "w", buffering=1) as elog:
                    OUT.local.f = elog; ERR.local.f = elog
                    evaluate(rd, ("best", "final"), ("mp2test",))
                info["eval_rc"] = 0
            except BaseException:
                traceback.print_exc(); info["eval_rc"] = 1
            info["eval_wall_s"] = time.time() - t1
        OUT.local.f = None; ERR.local.f = None
    info["end"] = time.strftime("%F %T")
    json.dump(info, open(rd / "run.json", "w"), indent=1)
    (rd / ("DONE" if rc == 0 else "FAILED")).write_text(info["end"] + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--groups", nargs="*", default=None)
    ap.add_argument("--runlist", default=str(run_one.HERE / "runlist.jsonl"))
    ap.add_argument("--include", default=None, help="regex: only claim run ids matching it")
    ap.add_argument("--exclude", default=None, help="regex: never claim run ids matching it")
    ap.add_argument("--idle-exit-min", type=float, default=240, help="exit after this long with nothing claimable")
    a = ap.parse_args()
    import jax
    d = jax.devices()
    print("jax", jax.__version__, d, flush=True)
    if d[0].platform != "gpu":
        sys.exit(7)
    # rich.Live swaps sys.stdout process-wide while active, which breaks per-thread routing: stub it (display only).
    import karml.models.physnetjax.physnetjax.training.training as _T

    class _NoLive:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def update(self, *a, **k): pass
    _T.Live = _NoLive
    sys.stdout, sys.stderr = OUT, ERR
    CLAIMS.mkdir(exist_ok=True)
    running = {}; idle_since = None
    while True:
        rows = [json.loads(l) for l in open(a.runlist) if l.strip()]
        if a.groups:
            rows = [r for r in rows if r["group"] in a.groups]
        import re as _re
        if a.include:
            rows = [r for r in rows if _re.search(a.include, r["id"])]
        if a.exclude:
            rows = [r for r in rows if not _re.search(a.exclude, r["id"])]
        for r in rows:
            if len(running) >= a.slots:
                break
            if (CLAIMS / r["id"]).exists():
                continue
            lr = resolve_lr(r)
            if lr is None:
                continue
            if r.get("init_from") and not (Path(r["init_from"]).parent / "DONE").exists():
                continue  # parent checkpoint not trained yet
            rr = dict(r, lr_resolved=lr, lr_value=float(lr))
            if r["lr"] == "auto":
                rr["id"] = r["id"].replace("lrauto", f"lr{lr}")
            try:
                (CLAIMS / r["id"]).mkdir()
            except FileExistsError:
                continue
            if rr["id"] != r["id"]:
                try:
                    (CLAIMS / rr["id"]).mkdir()
                except FileExistsError:
                    continue  # identical run already claimed (e.g. the LR-check run)
            (CLAIMS / r["id"] / "who").write_text(f"{socket.gethostname()} {os.environ.get('SLURM_JOB_ID')} {time.strftime('%F %T')}\n")
            th = threading.Thread(target=run_inproc, args=(rr,), daemon=True, name=rr["id"]); th.start()
            running[rr["id"]] = (th, time.time())
            print(f"{time.strftime('%F %T')} start {rr['id']} lr={lr} (running {len(running)})", flush=True)
        for rid, (th, t0) in list(running.items()):
            if not th.is_alive():
                ok = (RUNS / rid / "DONE").exists()
                print(f"{time.strftime('%F %T')} end {rid} {'DONE' if ok else 'FAILED'} wall={time.time() - t0:.0f}s", flush=True)
                del running[rid]
        unclaimed = [r for r in rows if not (CLAIMS / r["id"]).exists()]
        if not running:
            if not unclaimed:
                print("nothing left; exit", flush=True); return
            idle_since = idle_since or time.time()
            if time.time() - idle_since > a.idle_exit_min * 60:
                print("idle too long (waiting on lr auto); exit", flush=True); return
        else:
            idle_since = None
        time.sleep(5)


if __name__ == "__main__":
    main()
