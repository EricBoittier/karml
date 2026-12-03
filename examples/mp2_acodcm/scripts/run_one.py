"""Train + evaluate one run of runlist.jsonl:  python run_one.py '<json row>' (lr already resolved)."""
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scalecommon import DATA, HERE, MOL, RUNS  # noqa

CODE = Path(__file__).resolve().parents[3]  # karml repository root
V = Path(os.environ.get("KARML_VENV", Path(sys.executable).parents[1]))


def config(r):
    mol = r["mol"]
    data = DATA / f"{mol}_train.npz" if r["N"] == "all" else HERE / "subsets" / f"{mol}_s{r['seed']}_n{r['N']}.npz"
    if r.get("data"):  # explicit train file (build_final.py rows)
        data = Path(r["data"])
    rd = RUNS / r["id"]
    return {
        "data": str(data), "valid_data": str(r.get("valid") or DATA / f"{mol}_valid.npz"), "ckpt_dir": str(rd), "tag": r["id"],
        "match_checkpoint_architecture": False, "distill": False, "charges": False, "use_energy_bias": True,
        "seed": int(r["seed"]), "batch_size": 32, "num_epochs": 1, "early_stop_patience": None,
        "learning_rate": float(r["lr_value"]), "ema_decay": 0.999, "objective": "valid_forces_mae",
        "energy_weight": 1.0, "forces_weight": 52.91, "cutoff": 6.0, "zbl": True,
        "max_atomic_number": MOL[mol]["zmax"], "n_res": int(r.get("n_res", 3)),
        "conversion": {"energy": 23.060549, "forces": 23.060549},
        "features": r["features"], "max_degree": r["max_degree"], "num_iterations": r["num_iterations"],
        "num_basis_functions": 16, "save_every_epoch": False, "best": False,
        "max_steps": int(r["max_steps"]), "eval_every_steps": 2000, "schedule_fn": "cosine_steps",
        "lr_warmup_steps": 1000, "lr_alpha": 0.01, "transform": "none", "export_best_json": True,
        "print_freq": 1,
        **({"physnet_checkpoint": str(r["init_ckpt"])} if r.get("init_ckpt") else {}),
        **({"rot_augment": True, "rot_perturbation": 1.0} if r.get("rot_augment") else {}),
    }


def main(r):
    import yaml

    rd = RUNS / r["id"]
    rd.mkdir(parents=True, exist_ok=True)
    cfg = config(r)
    with open(rd / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    info = dict(r, host=socket.gethostname(), cuda=os.environ.get("CUDA_VISIBLE_DEVICES"),
                slurm=os.environ.get("SLURM_JOB_ID"), start=time.strftime("%F %T"), E_ref_ev=__import__("scalecommon").eref_for_run(r["id"], r["mol"]),
                git=subprocess.run(["git", "-C", str(CODE), "rev-parse", "--short", "HEAD"], capture_output=True,
                                   text=True).stdout.strip())
    json.dump(info, open(rd / "run.json", "w"), indent=1)
    env = dict(os.environ, PYTHONPATH=str(CODE), XLA_PYTHON_CLIENT_PREALLOCATE="false", PYTHONWARNINGS="ignore",
               TERM="dumb")
    t0 = time.time()
    with open(rd / "train.log", "w") as log:
        log.write(f"run {r['id']} code {CODE} git {info['git']}\n"); log.flush()
        rc = subprocess.run([str(V / "bin" / "python"), "-c",
                             "import karml,sys; print('karml from', karml.__file__, flush=True); "
                             "from karml.cli.make.make_training import main; sys.exit(main(sys.argv[1:]))",
                             "--config", str(rd / "config.yaml")], stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    info["train_rc"] = rc; info["train_wall_s"] = time.time() - t0
    if rc == 0:
        t1 = time.time()
        with open(rd / "eval.log", "w") as log:
            erc = subprocess.run([str(V / "bin" / "python"), str(Path(__file__).parent / "eval_run.py"), str(rd)],
                                 stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        info["eval_rc"] = erc; info["eval_wall_s"] = time.time() - t1
    info["end"] = time.strftime("%F %T")
    json.dump(info, open(rd / "run.json", "w"), indent=1)
    (rd / ("DONE" if rc == 0 else "FAILED")).write_text(info["end"] + "\n")
    return rc


if __name__ == "__main__":
    sys.exit(main(json.loads(sys.argv[1])))
