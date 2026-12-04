"""Command line interface:  python -m uwlsub --config cfg.toml <command> ..."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import psrfits, slurm, stages
from .config import STAGES, Config
from .db import DB


def open_db(cfg: Config) -> DB:
    cfg.workdir.mkdir(parents=True, exist_ok=True)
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
                print(f"skip {p}: {e}")
                skipped += 1
                continue
            if info["obs_mode"] and info["obs_mode"].upper() != "SEARCH":
                skipped += 1
                continue
            db.add_file(info)
            new += 1
    print(f"scan: {new} new files, {skipped} skipped")
    build_windows(cfg, db)


def build_windows(cfg: Config, db: DB):
    """Pair every file with its time-adjacent successor (sliding window, stride 1)."""
    tol = cfg.d["scan"]["adjacency_tol_sec"]
    files = db.files_sorted()

    def adjacent(a, b):
        return (a["source"] == b["source"] and a["nchan"] == b["nchan"]
                and abs(a["fctr"] - b["fctr"]) < 1e-3 and abs(a["bw"] - b["bw"]) < 1e-3
                and abs(b["t0_sec"] - (a["t0_sec"] + a["tobs"])) <= tol)

    paired = set()
    nwin = 0
    for a, b in zip(files, files[1:]):
        if adjacent(a, b):
            db.add_window(a["utc_start"], a["source"], a["id"], b["id"])
            paired.update((a["id"], b["id"]))
            nwin += 1
    if cfg.d["scan"]["include_singletons"]:
        for f in files:
            if f["id"] not in paired:
                db.add_window(f["utc_start"], f["source"], f["id"], None)
                nwin += 1
    added = db.ensure_tasks([sb["name"] for sb in cfg.subbands])
    print(f"windows: {nwin} total; {added} new tasks created")


def cmd_plan(cfg, db, args):
    """Re-create tasks (e.g. after adding a subband to the config)."""
    added = db.ensure_tasks([sb["name"] for sb in cfg.subbands])
    print(f"{added} new tasks created")


# ---- submit / watch ----------------------------------------------------------
def cmd_submit(cfg, db, args):
    stages_ = STAGES if args.stage == "all" else (args.stage,)
    n = 0
    for st in stages_:
        n += slurm.submit_stage(cfg, db, st, args.max_tasks, args.dry_run)
    print(f"{n} tasks {'would be ' if args.dry_run else ''}submitted")


def cmd_watch(cfg, db, args):
    """Loop: sync with slurm, retry failures, submit what became runnable."""
    while True:
        slurm.sync(cfg, db)
        db.retry_failed(max_attempts=cfg.d["retry"]["max_attempts"])
        n = sum(slurm.submit_stage(cfg, db, st, args.max_tasks) for st in STAGES)
        left = db.con.execute("SELECT count(*) FROM tasks WHERE status NOT IN ('done') AND "
                              "NOT (status='failed' AND attempts>=?)",
                              (cfg.d["retry"]["max_attempts"],)).fetchone()[0]
        print(time.strftime("%H:%M:%S"), f"submitted {n}, unfinished {left}")
        if left == 0:
            break
        time.sleep(args.interval)


# ---- status / retry / reset ----------------------------------------------------
def cmd_status(cfg, db, args):
    nf = db.con.execute("SELECT count(*) FROM files").fetchone()[0]
    nw = db.con.execute("SELECT count(*) FROM windows").fetchone()[0]
    print(f"{nf} files, {nw} windows")
    for r in db.summary():
        print(f"  {r['stage']:8s} {r['subband'] or '-':10s} {r['status']:10s} {r['n']}")
    if args.failed:
        print("\nfailed tasks:")
        for r in db.con.execute(
                "SELECT t.id,w.tag,t.stage,t.subband,t.attempts,t.message FROM tasks t "
                "JOIN windows w ON w.id=t.window_id WHERE t.status='failed' ORDER BY t.id LIMIT 50"):
            print(f"  #{r['id']} {r['tag']} {r['stage']}/{r['subband']} "
                  f"(try {r['attempts']}): {r['message']}")


def cmd_retry(cfg, db, args):
    print(f"{db.retry_failed(args.stage, args.max_attempts or cfg.d['retry']['max_attempts'])} tasks reset")


def cmd_reset(cfg, db, args):
    print(f"{db.reset(args.stage, args.status, args.window)} tasks reset")


def cmd_sync(cfg, db, args):
    print(f"{slurm.sync(cfg, db)} tasks marked failed from sacct")


# ---- execution -------------------------------------------------------------
def cmd_worker(cfg, db, args):
    ids = [int(x) for x in Path(args.list).read_text().split()]
    return stages.execute_task(cfg, db, ids[args.index])


def cmd_run(cfg, db, args):
    """Run task(s) in the foreground (testing without Slurm)."""
    rc = 0
    for tid in args.task_id:
        rc |= stages.execute_task(cfg, db, tid)
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(prog="uwlsub")
    ap.add_argument("--config", "-c", required=True)
    sub = ap.add_subparsers(dest="command", required=True)

    sub.add_parser("scan", help="index new PSRFITS files, build windows and tasks").set_defaults(f=cmd_scan)
    sub.add_parser("plan", help="create missing tasks (after config changes)").set_defaults(f=cmd_plan)

    p = sub.add_parser("submit", help="submit pending tasks to Slurm")
    p.add_argument("--stage", choices=[*STAGES, "all"], default="all")
    p.add_argument("--max-tasks", type=int)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(f=cmd_submit)

    p = sub.add_parser("watch", help="keep syncing/retrying/submitting until everything is done")
    p.add_argument("--interval", type=int, default=300)
    p.add_argument("--max-tasks", type=int)
    p.set_defaults(f=cmd_watch)

    p = sub.add_parser("status")
    p.add_argument("--failed", action="store_true", help="list failed tasks with messages")
    p.set_defaults(f=cmd_status)

    sub.add_parser("sync", help="mark tasks failed if Slurm reports their job died").set_defaults(f=cmd_sync)

    p = sub.add_parser("retry", help="failed -> pending (respecting max attempts)")
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--max-attempts", type=int)
    p.set_defaults(f=cmd_retry)

    p = sub.add_parser("reset", help="force tasks back to pending")
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--status")
    p.add_argument("--window", help="window tag")
    p.set_defaults(f=cmd_reset)

    p = sub.add_parser("worker", help="(internal) run one task from a Slurm array job")
    p.add_argument("--list", required=True)
    p.add_argument("--index", type=int, required=True)
    p.set_defaults(f=cmd_worker)

    p = sub.add_parser("run", help="run task ids in the foreground")
    p.add_argument("task_id", type=int, nargs="+")
    p.set_defaults(f=cmd_run)

    args = ap.parse_args(argv)
    cfg = Config.load(args.config)
    db = open_db(cfg)
    return args.f(cfg, db, args) or 0


if __name__ == "__main__":
    sys.exit(main())
