"""Command line interface:  python -m uwlsub --config cfg.toml <command> ..."""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from . import batching, logs, psrfits, slurm, stages
from .config import STAGES, Config
from .db import DB


log = logging.getLogger(__name__)


def open_db(cfg: Config) -> DB:
    cfg.ensure_dirs()
    j = cfg.d["db"]
    return DB(cfg.db_path, j["journal_mode"], j["timeout_sec"])


# ---- scan ------------------------------------------------------------------
def cmd_scan(cfg: Config, db: DB, args):
    sc = cfg.d["scan"]
    known = db.known_paths()
    now = time.time()
    pat = cfg.d["paths"]["file_glob"]
    new = skipped = 0
    for d in cfg.data_dirs:
        it = d.rglob(pat) if sc["recursive"] else d.glob(pat)
        for p in sorted(it):
            ap = str(p.resolve())
            if ap in known:
                continue
            if now - p.stat().st_mtime < sc["min_age_sec"]:
                skipped += 1          # probably still being written
                continue
            try:
                info = psrfits.read_info(ap)
            except Exception as e:  # noqa: BLE001
                log.warning("skip %s: %s", p, e)
                skipped += 1
                continue
            if info["obs_mode"] and info["obs_mode"].upper() != "SEARCH":
                skipped += 1
                continue
            db.add_file(info)
            new += 1
    log.info("scan: %d new files, %d skipped", new, skipped)
    batching.plan(cfg, db)


def cmd_plan(cfg, db, args):
    """Create missing batches/tasks (e.g. after adding a subband or changing [batching])."""
    batching.plan(cfg, db)


def cmd_batches(cfg, db, args):
    print(f"{'id':>4s} {'tag':18s} {'files':>5s} {'ovl':>3s} {'state':10s} {'searches':>9s}")
    for b in db.batch_overview():
        state = ("finished-" + b["outcome"]) if b["finished_at"] else ("active" if b["released_at"] else "waiting")
        print(f"{b['id']:4d} {b['tag']:18s} {b['nfiles']:5d} {b['n_overlap']:3d} {state:10s} "
              f"{b['ndone']:>4d}/{b['ntot']:<4d}")


# ---- submit / watch ----------------------------------------------------------
def cmd_submit(cfg, db, args):
    stages_ = STAGES if args.stage == "all" else (args.stage,)
    n = 0
    if not args.dry_run:
        batching.finish_batches(cfg, db)
    for st in stages_:
        n += slurm.submit_stage(cfg, db, st, args.max_tasks, args.dry_run)
    print(f"{n} tasks {'would be ' if args.dry_run else ''}submitted")


def cmd_watch(cfg, db, args):
    """Loop: sync with slurm, retry failures, submit what became runnable."""
    while True:
        ingest(cfg, db)
        slurm.sync(cfg, db)
        db.retry_failed(max_attempts=cfg.d["retry"]["max_attempts"])
        batching.finish_batches(cfg, db)
        n = sum(slurm.submit_stage(cfg, db, st, args.max_tasks) for st in STAGES)
        left = db.con.execute("SELECT count(*) FROM batches WHERE finished_at IS NULL").fetchone()[0]
        log.info("watch: submitted %d task(s), %d unfinished batch(es)", n, left)
        if left == 0:
            break
        time.sleep(args.interval)


# ---- status / retry / reset ----------------------------------------------------
def cmd_status(cfg, db, args):
    nf = db.con.execute("SELECT count(*) FROM files").fetchone()[0]
    mx = cfg.d["scheduling"]["max_active_batches"]
    bs = {r[0]: r[1] for r in db.con.execute(
        "SELECT CASE WHEN finished_at IS NOT NULL THEN 'finished-'||outcome "
        "WHEN released_at IS NOT NULL THEN 'active' ELSE 'waiting' END, count(*) FROM batches GROUP BY 1")}
    print(f"{nf} files; batches: " + (", ".join(f"{k} {v}" for k, v in sorted(bs.items())) or "none")
          + f"  (max active {mx or 'unlimited'})")
    for r in db.summary(args.by_subband):
        print(f"  {r['stage']:8s} {r['subband'] or '-':10s} {r['status']:10s} {r['n']}")
    if args.failed:
        print("\nfailed tasks:")
        for r in db.con.execute(
                "SELECT t.id,t.stage,t.subband,t.attempts,t.message,"
                "COALESCE(b.tag, f.utc_start) AS tag FROM tasks t "
                "LEFT JOIN batches b ON b.id=t.batch_id LEFT JOIN files f ON f.id=t.file_id "
                "WHERE t.status='failed' ORDER BY t.id LIMIT 50"):
            print(f"  #{r['id']} {r['tag']} {r['stage']}/{r['subband']} "
                  f"(try {r['attempts']}): {r['message']}")


def cmd_retry(cfg, db, args):
    print(f"{db.retry_failed(args.stage, args.max_attempts or cfg.d['retry']['max_attempts'])} tasks reset")


def cmd_reset(cfg, db, args):
    print(f"{db.reset(args.stage, args.status, args.batch)} tasks reset")


def cmd_cleanup(cfg, db, args):
    print(f"{batching.finish_batches(cfg, db)} batches closed")


def cmd_sync(cfg, db, args):
    print(f"{slurm.sync(cfg, db)} tasks marked failed from sacct")


# ---- execution -------------------------------------------------------------
def cmd_worker(cfg, args):
    """Runs on the compute node. With db.spool the database is never opened here."""
    lf = Path(args.list)
    spec_file = lf.with_suffix(".json")
    if spec_file.exists():
        return stages.execute_spool(cfg, json.loads(spec_file.read_text())[args.index])
    ids = [int(x) for x in lf.read_text().split()]            # older jobs: write to the DB directly
    return stages.execute_task(cfg, open_db(cfg), ids[args.index])


def ingest(cfg, db) -> int:
    n = db.ingest_results(cfg.spool_dir) if cfg.d["db"]["spool"] else 0
    if n:
        log.info("ingested %d task result(s)", n)
    return n


def cmd_cands(cfg, db, args):
    """Show how a candidate file is parsed with the current [burstplot] settings (check this first)."""
    from . import burstplot
    cols = args.columns or cfg.d["burstplot"]["cand_columns"]
    rows = burstplot.parse_candfile(args.file, cols)
    print(f"{len(rows)} candidate(s); columns used: {cols or 'from header'}")
    if rows and "mjd" in rows[0]:
        print(f"   (candidate times are absolute MJDs; converted with the filterbank's tstart when plotting)")
    for r in rows[:args.n]:
        print("  ", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def cmd_ingest(cfg, db, args):
    pass        # main() has just ingested; this command exists to do only that


def cmd_run(cfg, db, args):
    """Run task(s) in the foreground (testing without Slurm)."""
    rc = 0
    for tid in args.task_id:
        rc |= stages.execute_task(cfg, db, tid)
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(prog="uwlsub")
    ap.add_argument("--config", "-c", required=True)
    ap.add_argument("--verbose", "-v", action="store_true", help="debug-level logging")
    sub = ap.add_subparsers(dest="command", required=True)

    sub.add_parser("scan", help="index new PSRFITS files, build batches and tasks").set_defaults(f=cmd_scan)
    sub.add_parser("plan", help="create missing batches/tasks (after config changes) [NOT TESTED]").set_defaults(f=cmd_plan)

    p = sub.add_parser("submit", help="submit pending tasks to Slurm")
    p.add_argument("--stage", choices=[*STAGES, "all"], default="all")
    p.add_argument("--max-tasks", type=int)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(f=cmd_submit)

    p = sub.add_parser("watch", help="keep syncing/retrying/submitting until everything is done [NOT TESTED]")
    p.add_argument("--interval", type=int, default=300)
    p.add_argument("--max-tasks", type=int)
    p.set_defaults(f=cmd_watch)

    p = sub.add_parser("status")
    p.add_argument("--failed", action="store_true", help="list failed tasks with messages")
    p.add_argument("--by-subband", action="store_true", help="one line per subband")
    p.set_defaults(f=cmd_status)

    sub.add_parser("sync", help="mark tasks failed if Slurm reports their job died [NOT TESTED]").set_defaults(f=cmd_sync)

    p = sub.add_parser("retry", help="failed -> pending (respecting max attempts)")
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--max-attempts", type=int)
    p.set_defaults(f=cmd_retry)

    p = sub.add_parser("reset", help="force tasks back to pending")
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--status")
    p.add_argument("--batch", help="batch tag")
    p.set_defaults(f=cmd_reset)

    sub.add_parser("cleanup", help="close finished batches and delete converted files nobody needs [NOT TESTED]").set_defaults(f=cmd_cleanup)

    sub.add_parser("batches", help="list batches and their state [NOT TESTED]").set_defaults(f=cmd_batches)

    sub.add_parser("ingest", help="apply worker result files to the database").set_defaults(f=cmd_ingest)

    p = sub.add_parser("cands", help="show how a .cands file is parsed (for [burstplot] cand_columns)")
    p.add_argument("file")
    p.add_argument("--columns", nargs="+", help="override column names, e.g. snr time dm width")
    p.add_argument("-n", type=int, default=5, help="rows to show")
    p.set_defaults(f=cmd_cands)

    p = sub.add_parser("worker", help="(internal) run one task from a Slurm array job")
    p.add_argument("--list", required=True)
    p.add_argument("--index", type=int, required=True)
    p.set_defaults(f=cmd_worker)

    p = sub.add_parser("run", help="run task ids in the foreground")
    p.add_argument("task_id", type=int, nargs="+")
    p.set_defaults(f=cmd_run)

    args = ap.parse_args(argv)
    cfg = Config.load(args.config)
    logs.setup(cfg, worker=(args.command == "worker"), verbose=args.verbose)
    if args.command == "worker":
        return cmd_worker(cfg, args)
    db = open_db(cfg)
    ingest(cfg, db)
    return args.f(cfg, db, args) or 0


if __name__ == "__main__":
    sys.exit(main())
