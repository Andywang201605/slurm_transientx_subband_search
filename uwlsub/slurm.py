"""Build and submit Slurm array jobs; reconcile DB state with sacct."""
from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from pathlib import Path

from . import batching
from .config import Config
from .db import DB

log = logging.getLogger(__name__)

BAD_STATES = ("FAILED", "TIMEOUT", "OUT_OF_MEMORY", "CANCELLED", "NODE_FAIL", "BOOT_FAIL",
              "DEADLINE", "PREEMPTED")


def render_script(cfg: Config, stage: str, list_file: Path, n: int) -> str:
    s = cfg.stage_slurm(stage)
    slurm_log = cfg.log_dir / "slurm"
    arr = f"0-{n - 1}"
    if s.get("array_limit"):
        arr += f"%{int(s['array_limit'])}"

    L = ["#!/bin/bash", f"#SBATCH --job-name=uwl_{stage}", f"#SBATCH --array={arr}",
         f"#SBATCH --output={slurm_log}/%x_%A_%a.out",
         f"#SBATCH --error={slurm_log}/%x_%A_%a.out"]
    opts = {  # config key -> sbatch flag
        "account": "account", "partition": "partition", "qos": "qos", "time": "time",
        "mem": "mem", "cpus": "cpus-per-task", "gres": "gres", "nodes": "nodes",
        "mail_user": "mail-user", "mail_type": "mail-type", "constraint": "constraint",
    }
    for key, flag in opts.items():
        if s.get(key) not in (None, ""):
            L.append(f"#SBATCH --{flag}={s[key]}")
    for extra in s.get("extra_sbatch", []):        # raw lines, e.g. "--exclude=node01"
        L.append(f"#SBATCH {extra}")

    L += ["", "set -uo pipefail"]
    for m in s.get("modules", []):
        L.append(f"module load {m}")
    L += list(s.get("setup_lines", []))
    pkg_parent = Path(__file__).resolve().parent.parent
    L += [f"export PYTHONPATH={pkg_parent}:${{PYTHONPATH:-}}",
          f"export OMP_NUM_THREADS={s.get('cpus', 1)}",
          f"cd {cfg.workdir}",
          f"{s['python']} -m uwlsub --config {cfg.path} worker "
          f"--list {list_file} --index $SLURM_ARRAY_TASK_ID",
          ""]
    return "\n".join(L)


def submit_stage(cfg: Config, db: DB, stage: str, max_tasks: int | None = None,
                 dry_run: bool = False) -> int:
    """Submit pending tasks of one stage as one or more array jobs. Returns #tasks submitted.

    For 'convert' this first releases waiting batches (up to [scheduling] max_active_batches
    may be active at once); only the files of released batches are converted.
    """
    if stage == "convert":
        released = batching.release_batches(cfg, db, dry_run)
        if dry_run:
            rows = db.pending_converts_of(released)[:max_tasks] if max_tasks else \
                db.pending_converts_of(released)
        else:
            rows = db.submittable("convert", max_tasks)
        if released and dry_run:
            log.info("[convert] would release batch(es) %s", [db.get_batch(i)["tag"] for i in released])
    else:
        rows = db.submittable(stage, max_tasks)
    if not rows:
        return 0
    s = cfg.stage_slurm(stage)
    chunk = int(s.get("max_array_size", 1000))
    (cfg.log_dir / "slurm").mkdir(parents=True, exist_ok=True)
    cfg.joblist_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    total = 0
    for k in range(0, len(rows), chunk):
        part = rows[k:k + chunk]
        ids = [r["id"] for r in part]
        lf = cfg.joblist_dir / f"{stage}_{stamp}_{k // chunk}.txt"
        lf.write_text("\n".join(map(str, ids)) + "\n")
        spool = bool(cfg.d["db"]["spool"])
        if spool and not dry_run:      # spec file next to the list: workers never open the database
            lf.with_suffix(".json").write_text(json.dumps(db.task_specs(part)))
        script = render_script(cfg, stage, lf, len(ids))
        sp = lf.with_suffix(".sh")
        sp.write_text(script)
        if dry_run:
            print(f"--- {sp} ({len(ids)} tasks) ---\n{script}")
            total += len(ids)
            continue
        out = subprocess.run([s["sbatch"], "--parsable", str(sp)], capture_output=True, text=True)
        if out.returncode != 0:
            raise RuntimeError(f"sbatch failed: {out.stderr.strip()}")
        jobid = out.stdout.strip().split(";")[0]
        db.mark_submitted(((tid, f"{jobid}_{i}") for i, tid in enumerate(ids)), count_attempt=spool)
        log.info("[%s] submitted array job %s: %d task(s)", stage, jobid, len(ids))
        total += len(ids)
    return total


def sync(cfg: Config, db: DB) -> int:
    """Mark submitted/running tasks as failed if Slurm says their job died without reporting."""
    active = db.active_tasks()
    if not active:
        return 0
    base_ids = sorted({t["slurm_job_id"].split("_")[0] for t in active if t["slurm_job_id"]})
    if not base_ids:
        return 0
    sacct = cfg.d["slurm"]["sacct"]
    out = subprocess.run([sacct, "-X", "-n", "-P", "-o", "JobID,State", "-j", ",".join(base_ids)],
                         capture_output=True, text=True)
    if out.returncode != 0:
        log.warning("sacct failed: %s", out.stderr.strip())
        return 0
    state = {}
    for line in out.stdout.splitlines():
        jid, st = line.split("|")[:2]
        state[jid] = st.split()[0]
    n = 0
    for t in active:
        st = state.get(t["slurm_job_id"])
        if st and any(st.startswith(b) for b in BAD_STATES):
            db.mark_failed(t["id"], f"slurm state {st}")
            n += 1
    return n
