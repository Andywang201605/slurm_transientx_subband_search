"""What actually runs on the compute node for each task."""
from __future__ import annotations

import os
import signal
import socket
import subprocess
from pathlib import Path

from . import sigproc, subbands
from .config import Config
from .containers import wrap
from .db import DB


class Terminated(Exception):
    """Raised on SIGTERM (Slurm sends it just before killing a job at its time limit)."""


def _on_sigterm(signum, frame):
    raise Terminated("received SIGTERM (time limit / scancel?)")


# ---- paths -------------------------------------------------------------------
def window_conv_dir(cfg: Config, win) -> Path:
    return cfg.converted_dir / win["source"] / win["tag"]


def subband_fil(cfg: Config, win, sb: str) -> Path:
    return window_conv_dir(cfg, win) / f"{win['tag']}_{sb}.fil"


def search_dir(cfg: Config, win, sb: str) -> Path:
    return cfg.cand_dir / win["source"] / win["tag"] / sb


# ---- helpers -----------------------------------------------------------------
def _expand(args: list[str], **kw) -> list[str]:
    """Format each arg with kw; an arg that is exactly '{inputs}' expands to a list."""
    out = []
    for a in args:
        if a == "{inputs}":
            out += list(kw["inputs"])
        else:
            out.append(a.format(**kw))
    return out


def _run(cmd: list[str], log: Path, cwd: Path):
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        f.write("$ " + " ".join(cmd) + "\n\n")
        f.flush()
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=cwd).returncode
    if rc != 0:
        raise RuntimeError(f"command exited with {rc}; see {log}")


# ---- stage: convert ----------------------------------------------------------
def run_convert(cfg: Config, db: DB, task) -> str:
    win = db.get_window(task["window_id"])
    inputs = db.window_files(win["id"])
    outdir = window_conv_dir(cfg, win)
    outdir.mkdir(parents=True, exist_ok=True)
    full = outdir / f"{win['tag']}_full.fil"
    threads = cfg.stage_slurm("convert").get("cpus", 1)

    dcfg = cfg.d["convert"]["digifil"]
    args = _expand(dcfg["args"], inputs=inputs, output=str(full), threads=threads, tag=win["tag"])
    cmd = wrap(cfg, "digifil", [dcfg["cmd"], *args])
    _run(cmd, cfg.log_dir / "convert" / f"{win['tag']}.log", outdir)
    if not full.exists() or full.stat().st_size == 0:
        raise RuntimeError(f"digifil produced no output ({full})")

    hdr, _, _ = sigproc.read_header(str(full))
    ranges = subbands.channel_ranges(cfg.subbands, hdr)
    jobs = {str(subband_fil(cfg, win, name)): r for name, r in ranges.items()}
    sigproc.extract_many(str(full), jobs)
    made = list(ranges)
    if not cfg.d["convert"]["keep_fullband"]:
        full.unlink()
    return f"{len(made)} subband files"


# ---- stage: search -----------------------------------------------------------
def run_search(cfg: Config, db: DB, task) -> str:
    win = db.get_window(task["window_id"])
    sb = cfg.subband(task["subband"])
    fil = subband_fil(cfg, win, sb["name"])
    if not fil.exists():
        raise FileNotFoundError(f"{fil} missing - re-run the convert task for window {win['tag']}")
    outdir = search_dir(cfg, win, sb["name"])
    outdir.mkdir(parents=True, exist_ok=True)

    scfg = cfg.d["search"]
    h, _, _ = sigproc.read_header(str(fil))       # true frequency coverage of this subband
    fa, fb = h["fch1"], h["fch1"] + h["foff"] * (h["nchans"] - 1)
    kw = dict(input=str(fil), outdir=str(outdir), prefix=f"{win['tag']}_{sb['name']}",
              threads=cfg.stage_slurm("search").get("cpus", 1), tag=win["tag"],
              subband=sb["name"], nchans=h["nchans"], fmin=min(fa, fb), fmax=max(fa, fb))
    extra = list(sb.get("search_args", []))
    if "n" in sb:   # per-N overrides: [subband_splits.search_args] "52" = [...]
        extra += cfg.d["subband_splits"].get("search_args", {}).get(str(sb["n"]), [])
    args = _expand(scfg["args"], **kw) + _expand(extra, **kw)
    cmd = wrap(cfg, "transientx", [scfg["cmd"], *args])
    _run(cmd, cfg.log_dir / "search" / f"{win['tag']}_{sb['name']}.log", outdir)

    if scfg.get("delete_input_after"):
        fil.unlink(missing_ok=True)
    return f"output in {outdir}"


RUNNERS = {"convert": run_convert, "search": run_search}


def execute_task(cfg: Config, db: DB, task_id: int) -> int:
    """Run one task and record the outcome. Returns a process exit code."""
    signal.signal(signal.SIGTERM, _on_sigterm)
    task = db.get_task(task_id)
    if task is None:
        print(f"no such task {task_id}")
        return 2
    if task["status"] == "done":
        print(f"task {task_id} already done")
        return 0
    jobid = None
    if os.environ.get("SLURM_ARRAY_JOB_ID"):
        jobid = f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ.get('SLURM_ARRAY_TASK_ID', 0)}"
    db.mark_running(task_id, socket.gethostname(), jobid)
    try:
        msg = RUNNERS[task["stage"]](cfg, db, task)
    except BaseException as e:  # noqa: BLE001  (we want SIGTERM etc. recorded too)
        db.mark_failed(task_id, f"{type(e).__name__}: {e}")
        print(f"task {task_id} FAILED: {e}")
        return 1
    db.mark_done(task_id, msg)
    print(f"task {task_id} done: {msg}")
    return 0
