"""What actually runs on the compute node for each task."""
from __future__ import annotations

import json
import logging
import os
import signal
import socket
import subprocess
import time
from pathlib import Path

from . import batching
from . import dm as dmmod
from . import burstplot, rfi, sigproc, subbands
from .config import Config
from .containers import wrap
from .db import DB, now


log = logging.getLogger(__name__)


class Terminated(Exception):
    """Raised on SIGTERM (Slurm sends it just before killing a job at its time limit)."""


def _on_sigterm(signum, frame):
    raise Terminated("received SIGTERM (time limit / scancel?)")


def _expand(args: list[str], short: bool = False, **kw) -> list[str]:
    """Format each arg with kw. Args that are exactly '{inputs}', '{zap}' or '{zap_args}' expand to
    several arguments. short=True swaps the (long) zap list for a one-token summary, for logging."""
    out = []
    for a in args:
        if a == "{inputs}":
            out += list(kw["inputs"])
        elif a == "{zap_args}":      # [flag, tokens...] or nothing when there is nothing to zap
            out += list(kw["zap_args_short" if short else "zap_args"])
        elif a == "{zap}":           # tokens only
            out += list(kw["zap_short" if short else "zap"])
        else:
            out.append(a.format(**kw))
    return out


def _run(cmd: list[str], logfile: Path, cwd: Path, append: bool = False, show: list[str] | None = None):
    """Run cmd, stdout+stderr -> log. `show` is what gets written on the log's '$' line."""
    logfile.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with open(logfile, "a" if append else "w") as f:
        f.write("$ " + " ".join(show or cmd) + "\n\n")
        f.flush()
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=cwd).returncode
    if rc != 0:
        raise RuntimeError(f"command exited with {rc}; see {logfile}")
    return time.monotonic() - t0


def _g(x) -> str:
    return format(x, ".10g")


# ---- stage: convert (one input file -> all subband filterbanks) --------------
def run_convert(cfg: Config, db: DB, task) -> str:
    f = db.get_file(task["file_id"])
    tag = f"convert#{task['id']} {f['utc_start']}"
    t_start = time.monotonic()
    log.info("[%s] start: %s (%.0f MB)", tag, f["path"], (f["size"] or 0) / 1e6)
    outdir = cfg.file_dir(f)
    outdir.mkdir(parents=True, exist_ok=True)
    full = outdir / f"{f['utc_start']}_full.fil"
    threads = cfg.stage_slurm("convert").get("cpus", 1)

    dcfg = cfg.d["convert"]["digifil"]
    args = _expand(list(dcfg["args"]), inputs=[f["path"]], output=str(full), threads=threads,
                   tag=f["utc_start"])
    cmd = wrap(cfg, "digifil", [dcfg["cmd"], *args])
    el = _run(cmd, cfg.log_dir / "convert" / f"{f['utc_start']}.log", outdir)
    if not full.exists() or full.stat().st_size == 0:
        raise RuntimeError(f"digifil produced no output ({full})")
    log.info("[%s] digifil finished in %.0f s -> %.0f MB", tag, el, full.stat().st_size / 1e6)

    hdr, _, _ = sigproc.read_header(str(full))
    log.info("[%s] full band: %d chans, fch1 %.3f MHz, foff %.4f MHz, tsamp %.1f us, %.1f s", tag,
             hdr["nchans"], hdr["fch1"], hdr["foff"], hdr["tsamp"] * 1e6,
             sigproc.nsamples(str(full)) * hdr["tsamp"])
    ranges = subbands.channel_ranges(cfg.subbands, hdr)
    sigproc.extract_many(str(full), {str(cfg.subband_fil(f, n)): r for n, r in ranges.items()})
    msg = f"{len(ranges)} subband files"
    if cfg.d["zap"]["enabled"]:          # RFI statistics of the whole-band file (before it is deleted)
        nbad = rfi.compute_and_save(cfg, f, str(full))
        msg += f"; {nbad} RFI channels flagged"
        log.info("[%s] RFI: %d of %d channels flagged", tag, nbad, hdr["nchans"])
    # The full-band file is needed for the burst plots, so it is kept until the batch has finished
    # (batching.finish_batches then deletes the whole per-file directory).
    if not (cfg.d["convert"]["keep_fullband"] or cfg.d["burstplot"]["enabled"]):
        full.unlink()
    log.info("[%s] finished in %.0f s (%d subband files)", tag, time.monotonic() - t_start, len(ranges))
    return msg


def _replot(cfg: Config, kw: dict, outdir: Path, prefix: str) -> tuple[int, list[str]]:
    """Run replot_fil on every candidate file of this search step. Returns (n_candfiles, failures)."""
    rc = cfg.d["replot"]
    cands = sorted(c for c in outdir.glob(rc["cand_glob"].format(**kw))
                   if not c.name.endswith("_replot.cands"))      # never replot replot's own output (reruns)
    tool = "replot" if "replot" in cfg.d["containers"] else "transientx"   # [containers.replot] optional
    rlog = cfg.log_dir / "search" / f"{prefix}_replot.log"
    failures = []
    for c in cands:
        cmd = wrap(cfg, tool, [rc["cmd"], *_expand(list(rc["args"]), candfile=str(c), **kw)])
        show = wrap(cfg, tool, [rc["cmd"], *_expand(list(rc["args"]), short=True, candfile=str(c), **kw)])
        start = rlog.stat().st_size if rlog.exists() else 0
        try:
            _run(cmd, rlog, outdir, append=True, show=show)
            with open(rlog, errors="replace") as f:       # e.g. PGPLOT "plotting disabled" exits 0
                f.seek(start)
                new = f.read()
            bad = [p for p in rc["error_patterns"] if p in new]
            if bad:
                raise RuntimeError(f"replot output contains {bad[0]!r}; see {rlog}")
        except RuntimeError as e:
            if rc["fail_on_error"]:
                raise
            failures.append(f"{c.name}: {e}")
    return len(cands), failures


# ---- stage: search (one batch x one subband) ---------------------------------
def run_search(cfg: Config, db: DB, task) -> str:
    b = db.get_batch(task["batch_id"])
    files = db.batch_files(b["id"])
    sb = cfg.subband(task["subband"])
    tag = f"search#{task['id']} {b['tag']}/{sb['name']}"
    t_start = time.monotonic()
    fils = [cfg.subband_fil(f, sb["name"]) for f in files]
    missing = [str(p) for p in fils if not p.exists()]
    if missing:
        raise FileNotFoundError(f"converted file(s) missing: {missing[0]} (+{len(missing) - 1} more); "
                                f"reset the batch with `uwlsub reset --batch {b['tag']}`")
    outdir = cfg.search_dir(b, sb["name"])
    outdir.mkdir(parents=True, exist_ok=True)

    scfg = cfg.d["search"]
    steps = dmmod.steps_for(cfg.d, sb)
    dmx = dmmod.dm_max(steps)
    h, _, _ = sigproc.read_header(str(fils[0]))      # true frequency coverage of this subband
    fa, fb = h["fch1"], h["fch1"] + h["foff"] * (h["nchans"] - 1)
    t_total = sum(sigproc.nsamples(str(p)) for p in fils) * h["tsamp"]
    t_overlap = sum(f["tobs"] for f in files[:b["n_overlap"]])
    extra = list(sb.get("search_args", []))
    if "n" in sb:   # per-N overrides: [subband_splits.search_args] "52" = [...]
        extra += cfg.d["subband_splits"].get("search_args", {}).get(str(sb["n"]), [])

    zc = cfg.d["zap"]
    zap_rng, zap_missing = [], 0
    if zc["enabled"]:
        zap_rng, zap_missing = rfi.batch_zap(cfg, files, fa, fb, h["foff"])
    ztok = rfi.tokens(zap_rng, zc["ndigits"])
    zstr = " ".join(ztok)

    log.info("[%s] start: %d file(s), %d DM step(s) (dm_max %s), %d zap range(s)", tag, len(files),
             len(steps), _g(dmx), len(zap_rng))
    if zap_missing:
        log.warning("[%s] %d file(s) without usable RFI flags (not converted with zap enabled?)", tag, zap_missing)
    replotted, replot_fail = 0, []
    plotted, plot_fail = 0, []
    if cfg.d["replot"]["enabled"]:       # start a fresh replot log for this task
        for old in (cfg.log_dir / "search").glob(f"{b['tag']}_{sb['name']}*_replot.log"):
            old.unlink(missing_ok=True)

    for k, st in enumerate(steps):
        suffix = f"_s{k}" if len(steps) > 1 else ""
        prefix = f"{b['tag']}_{sb['name']}{suffix}"
        if cfg.d["replot"]["enabled"] or cfg.d["burstplot"]["enabled"]:    # outputs of an earlier run
            for old in [*outdir.glob(f"{prefix}*_replot.cands"), *outdir.glob(f"{prefix}*_burst.png")]:
                old.unlink(missing_ok=True)
        listfile = outdir / f"{prefix}.list"
        listfile.write_text("\n".join(map(str, fils)) + "\n")
        zapfile = outdir / f"{prefix}.zap"           # exactly what is passed to TransientX
        zapfile.write_text(zstr + "\n")
        note = f"<{len(zap_rng)} zap ranges, see {zapfile}>"
        kw = dict(zap=[zstr] if (ztok and zc["as_single_arg"]) else ztok,
                  zap_args=([] if not ztok else [zc["flag"], zstr] if zc["as_single_arg"] else [zc["flag"], *ztok]),
                  zap_short=[note] if ztok else [],
                  zap_args_short=[zc["flag"], note] if ztok else [],
                  zap_str=zstr, zapfile=str(zapfile), nzap=len(zap_rng),
                  inputs=[str(p) for p in fils], inputs_csv=",".join(map(str, fils)),
                  listfile=str(listfile), input=str(fils[0]), nfiles=len(fils),
                  outdir=str(outdir), prefix=prefix, tag=b["tag"], subband=sb["name"],
                  threads=cfg.stage_slurm("search").get("cpus", 1), nchans=h["nchans"],
                  fmin=min(fa, fb), fmax=max(fa, fb), dms=_g(st["dms"]), ddm=_g(st["ddm"]),
                  ndm=st["ndm"], downsamp=st["downsamp"], step=k, dm_max=_g(dmx),
                  t_total=f"{t_total:.3f}", t_overlap=f"{t_overlap:.3f}")
        sargs = list(scfg["args"]) + extra
        cmd = wrap(cfg, "transientx", [scfg["cmd"], *_expand(sargs, **kw)])
        show = wrap(cfg, "transientx", [scfg["cmd"], *_expand(sargs, short=True, **kw)])
        el = _run(cmd, cfg.log_dir / "search" / f"{prefix}.log", outdir, show=show)
        log.info("[%s] TransientX step %d/%d finished in %.0f s", tag, k + 1, len(steps), el)
        if cfg.d["replot"]["enabled"]:
            n, bad = _replot(cfg, kw, outdir, prefix)
            replotted += n
            replot_fail += bad
            log.info("[%s] replot: %d candidate file(s)%s", tag, n, f", {len(bad)} failed" if bad else "")
        if cfg.d["burstplot"]["enabled"]:
            n, bad = burstplot.plot_candfiles(cfg, files, b, sb, fils, outdir, prefix, kw,
                                              f"step {k + 1}/{len(steps)}: DM {_g(st['dms'])} + {st['ndm']} x {_g(st['ddm'])}")
            plotted += n
            plot_fail += bad
            log.info("[%s] burst plots: %d written%s", tag, n, f", {len(bad)} failed" if bad else "")
    if plot_fail and cfg.d["burstplot"]["fail_on_error"]:
        raise RuntimeError(f"{len(plot_fail)} burst plot(s) failed, first: {plot_fail[0]}")
    log.info("[%s] finished in %.0f s", tag, time.monotonic() - t_start)
    msg = f"{len(files)} files, {len(steps)} DM step(s), dm_max={_g(dmx)}; output in {outdir}"
    if zc["enabled"]:
        msg += f"; {len(zap_rng)} zap ranges"
        if zap_missing:
            msg += f" ({zap_missing} file(s) without usable RFI flags)"
    if cfg.d["burstplot"]["enabled"]:
        msg += f"; {plotted} burst plot(s)" + (f", {len(plot_fail)} FAILED" if plot_fail else "")
    if cfg.d["replot"]["enabled"]:
        msg += f"; replotted {replotted} candidate file(s)"
        if replot_fail:
            msg += f", {len(replot_fail)} FAILED: {replot_fail[0]}"
    return msg


RUNNERS = {"convert": run_convert, "search": run_search}


class SpecDB:
    """Read-only stand-in for DB inside a worker: serves the rows stored in the task's spec file."""

    def __init__(self, spec: dict):
        self.spec = spec

    def get_file(self, fid):
        return self.spec["file"]

    def get_batch(self, bid):
        return self.spec["batch"]

    def batch_files(self, bid):
        return self.spec["batch_files"]


def execute_spool(cfg: Config, spec: dict) -> int:
    """Run one task from its spec WITHOUT touching the database; leave a result file for ingest."""
    signal.signal(signal.SIGTERM, _on_sigterm)
    task = spec["task"]
    log.info("task %d (%s %s) starting on %s", task["id"], task["stage"], task["subband"] or "-",
             socket.gethostname())
    doc = {"task_id": task["id"], "host": socket.gethostname(), "started_at": now(),
           "slurm_job_id": (f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ.get('SLURM_ARRAY_TASK_ID', 0)}"
                            if os.environ.get("SLURM_ARRAY_JOB_ID") else None)}
    rc = 0
    try:
        doc["message"] = RUNNERS[task["stage"]](cfg, SpecDB(spec), task)
        doc["status"] = "done"
    except BaseException as e:  # noqa: BLE001  (record SIGTERM etc. too)
        doc["status"], doc["message"] = "failed", f"{type(e).__name__}: {e}"
        rc = 1
        log.error("task %d FAILED: %s", task["id"], doc["message"], exc_info=log.isEnabledFor(logging.DEBUG))
    doc["finished_at"] = now()
    cfg.spool_dir.mkdir(parents=True, exist_ok=True)
    tmp = cfg.spool_dir / f".{task['id']}.tmp"
    tmp.write_text(json.dumps(doc))
    os.replace(tmp, cfg.spool_dir / f"{task['id']}.json")     # atomic: ingest never sees half a file
    log.info("task %d %s: %s", task["id"], doc["status"], doc["message"])
    return rc


def execute_task(cfg: Config, db: DB, task_id: int) -> int:
    """Run one task and record the outcome. Returns a process exit code."""
    signal.signal(signal.SIGTERM, _on_sigterm)
    task = db.get_task(task_id)
    if task is None:
        log.error("no such task %d", task_id)
        return 2
    if task["status"] == "done":
        log.info("task %d already done", task_id)
        return 0
    jobid = None
    if os.environ.get("SLURM_ARRAY_JOB_ID"):
        jobid = f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ.get('SLURM_ARRAY_TASK_ID', 0)}"
    db.mark_running(task_id, socket.gethostname(), jobid)
    rc = 0
    try:
        msg = RUNNERS[task["stage"]](cfg, db, task)
        db.mark_done(task_id, msg)
        log.info("task %d done: %s", task_id, msg)
    except BaseException as e:  # noqa: BLE001  (record SIGTERM etc. too)
        db.mark_failed(task_id, f"{type(e).__name__}: {e}")
        log.error("task %d FAILED: %s", task_id, e, exc_info=log.isEnabledFor(logging.DEBUG))
        rc = 1
    try:  # the last finishing task closes its batch and frees disk space right away
        batching.finish_batches(cfg, db)
    except Exception as e:  # noqa: BLE001
        log.warning("finish_batches: %s", e)
    return rc