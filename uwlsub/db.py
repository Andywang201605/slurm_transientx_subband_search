"""SQLite bookkeeping: files, batches (runs of consecutive files searched together) and tasks.

Task model
----------
* convert task : one per FILE            (file_id set)      -> per-subband filterbanks of that file
* search task  : one per BATCH x SUBBAND (batch_id, subband) -> TransientX on the batch's consecutive
                                                                subband filterbanks
Status: pending | submitted | running | done | failed | cleaned
('cleaned' = convert output was deleted after the batches using it finished.)
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import time
from contextlib import contextmanager

SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, source TEXT, obs_mode TEXT,
    utc_start TEXT, mjd_start REAL, t0_sec REAL, tobs REAL, tsamp REAL, nchan INTEGER,
    npol INTEGER, nbits INTEGER, fctr REAL, bw REAL, size INTEGER, mtime REAL, added_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_files_t0 ON files(t0_sec);

CREATE TABLE IF NOT EXISTS batches (
    id INTEGER PRIMARY KEY,
    tag TEXT UNIQUE NOT NULL,        -- UTC start of the first file (+suffix if needed)
    source TEXT,
    n_overlap INTEGER NOT NULL DEFAULT 0,   -- leading files shared with the previous batch
    released_at TEXT,                -- convert tasks of its files have been released to Slurm
    finished_at TEXT,
    outcome TEXT                     -- ok | failed
);
CREATE TABLE IF NOT EXISTS batch_files (
    batch_id INTEGER NOT NULL REFERENCES batches(id),
    pos INTEGER NOT NULL,
    file_id INTEGER NOT NULL REFERENCES files(id),
    PRIMARY KEY (batch_id, pos)
);
CREATE INDEX IF NOT EXISTS idx_bf_file ON batch_files(file_id);

CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY,
    stage TEXT NOT NULL,                     -- convert | search
    file_id INTEGER NOT NULL DEFAULT 0,      -- convert tasks
    batch_id INTEGER NOT NULL DEFAULT 0,     -- search tasks
    subband TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    slurm_job_id TEXT, host TEXT, submitted_at TEXT, started_at TEXT, finished_at TEXT, message TEXT,
    UNIQUE(stage, file_id, batch_id, subband)
);
CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(stage, status);
CREATE INDEX IF NOT EXISTS idx_tasks_batch ON tasks(batch_id);
CREATE INDEX IF NOT EXISTS idx_tasks_file ON tasks(file_id);
"""

_SCOPE_FILES = "(SELECT file_id FROM batch_files WHERE batch_id=?)"


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class DB:
    def __init__(self, path, journal_mode="DELETE", timeout=120):
        self.con = sqlite3.connect(str(path), timeout=timeout, isolation_level=None)
        self.con.row_factory = sqlite3.Row
        self.con.execute(f"PRAGMA journal_mode={journal_mode}")
        self.con.execute(f"PRAGMA busy_timeout={int(timeout * 1000)}")
        self.con.executescript(SCHEMA)

    @contextmanager
    def tx(self, retries: int = 10):
        for attempt in range(retries):
            try:
                self.con.execute("BEGIN IMMEDIATE")
                break
            except sqlite3.OperationalError as e:
                if "locked" not in str(e) or attempt == retries - 1:
                    raise
                time.sleep(1 + attempt)
        try:
            yield self.con
            self.con.execute("COMMIT")
        except BaseException:
            self.con.execute("ROLLBACK")
            raise

    # ---- files -----------------------------------------------------------
    def known_paths(self) -> set[str]:
        return {r["path"] for r in self.con.execute("SELECT path FROM files")}

    def add_file(self, info: dict) -> None:
        cols = ["path", "source", "obs_mode", "utc_start", "mjd_start", "t0_sec", "tobs",
                "tsamp", "nchan", "npol", "nbits", "fctr", "bw", "size", "mtime"]
        with self.tx() as c:
            c.execute(f"INSERT OR IGNORE INTO files({','.join(cols)},added_at) "
                      f"VALUES({','.join('?' * len(cols))},?)", [info[k] for k in cols] + [now()])

    def files_sorted(self):
        return self.con.execute("SELECT * FROM files ORDER BY t0_sec").fetchall()

    def get_file(self, fid):
        return self.con.execute("SELECT * FROM files WHERE id=?", (fid,)).fetchone()

    def files_in_batches(self) -> set[int]:
        return {r[0] for r in self.con.execute("SELECT DISTINCT file_id FROM batch_files")}

    # ---- batches -----------------------------------------------------------
    def add_batch(self, tag: str, source: str, file_ids: list[int], n_overlap: int) -> int:
        with self.tx() as c:
            t, k = tag, 1
            while c.execute("SELECT 1 FROM batches WHERE tag=?", (t,)).fetchone():
                k += 1
                t = f"{tag}_b{k}"
            bid = c.execute("INSERT INTO batches(tag,source,n_overlap) VALUES(?,?,?)",
                            (t, source, n_overlap)).lastrowid
            c.executemany("INSERT INTO batch_files(batch_id,pos,file_id) VALUES(?,?,?)",
                          [(bid, i, fid) for i, fid in enumerate(file_ids)])
            return bid

    def get_batch(self, bid):
        return self.con.execute("SELECT * FROM batches WHERE id=?", (bid,)).fetchone()

    def batch_files(self, bid):
        return self.con.execute("SELECT f.* FROM batch_files bf JOIN files f ON f.id=bf.file_id "
                                "WHERE bf.batch_id=? ORDER BY bf.pos", (bid,)).fetchall()

    def active_batches(self) -> list[int]:
        return [r[0] for r in self.con.execute(
            "SELECT id FROM batches WHERE released_at IS NOT NULL AND finished_at IS NULL")]

    def unreleased_batches(self, limit=None):
        q = "SELECT * FROM batches WHERE released_at IS NULL ORDER BY id"
        if limit:
            q += f" LIMIT {int(limit)}"
        return self.con.execute(q).fetchall()

    def release_batch(self, bid: int):
        """Mark released; files whose converted output was cleaned must be converted again."""
        with self.tx() as c:
            c.execute("UPDATE batches SET released_at=? WHERE id=?", (now(), bid))
            c.execute(f"UPDATE tasks SET status='pending', attempts=0, message=NULL "
                      f"WHERE stage='convert' AND status='cleaned' AND file_id IN {_SCOPE_FILES}", (bid,))

    def pending_converts_of(self, bids: list[int]):
        """Convert tasks that releasing `bids` would make runnable (for --dry-run)."""
        if not bids:
            return []
        qm = ",".join("?" * len(bids))
        return self.con.execute(
            f"SELECT DISTINCT t.* FROM tasks t JOIN batch_files bf ON bf.file_id=t.file_id "
            f"WHERE t.stage='convert' AND t.status IN ('pending','cleaned') "
            f"AND bf.batch_id IN ({qm}) ORDER BY t.file_id", bids).fetchall()

    # ---- tasks ---------------------------------------------------------------
    def ensure_tasks(self, subbands: list[str]) -> int:
        n0 = self.con.execute("SELECT count(*) FROM tasks").fetchone()[0]
        with self.tx() as c:
            c.execute("INSERT OR IGNORE INTO tasks(stage,file_id) "
                      "SELECT DISTINCT 'convert', file_id FROM batch_files")
            for b in c.execute("SELECT id FROM batches").fetchall():
                for sb in subbands:
                    c.execute("INSERT OR IGNORE INTO tasks(stage,batch_id,subband) VALUES('search',?,?)",
                              (b["id"], sb))
        return self.con.execute("SELECT count(*) FROM tasks").fetchone()[0] - n0

    def get_task(self, tid):
        return self.con.execute("SELECT * FROM tasks WHERE id=?", (tid,)).fetchone()

    def submittable(self, stage: str, limit: int | None = None):
        """Pending tasks of released, unfinished batches; searches also need all their files converted."""
        if stage == "convert":
            q = ("SELECT t.* FROM tasks t WHERE t.stage='convert' AND t.status='pending' AND EXISTS "
                 "(SELECT 1 FROM batch_files bf JOIN batches b ON b.id=bf.batch_id "
                 " WHERE bf.file_id=t.file_id AND b.released_at IS NOT NULL AND b.finished_at IS NULL) "
                 "ORDER BY t.file_id")
        else:
            q = ("SELECT t.* FROM tasks t JOIN batches b ON b.id=t.batch_id "
                 "WHERE t.stage='search' AND t.status='pending' "
                 "AND b.released_at IS NOT NULL AND b.finished_at IS NULL "
                 "AND NOT EXISTS (SELECT 1 FROM batch_files bf JOIN tasks c "
                 "  ON c.stage='convert' AND c.file_id=bf.file_id "
                 "  WHERE bf.batch_id=t.batch_id AND c.status!='done') "
                 "ORDER BY t.batch_id, t.subband")
        if limit:
            q += f" LIMIT {int(limit)}"
        return self.con.execute(q).fetchall()

    def mark_submitted(self, pairs, count_attempt: bool = False):
        """pairs: (task_id, slurm_job_id). In spool mode the attempt is counted here, because
        workers no longer update the database themselves."""
        inc = "attempts=attempts+1, " if count_attempt else ""
        with self.tx() as c:
            for tid, jid in pairs:
                c.execute(f"UPDATE tasks SET status='submitted', {inc}slurm_job_id=?, submitted_at=?, "
                          "message=NULL WHERE id=? AND status='pending'", (jid, now(), tid))

    # ---- spool mode: workers get a spec file and leave a result file -----------------
    def task_specs(self, rows) -> list[dict]:
        """Everything a worker needs for each task, so it never has to open the database."""
        out, cache = [], {}
        for t in rows:
            spec = {"task": dict(t)}
            if t["stage"] == "convert":
                spec["file"] = dict(self.get_file(t["file_id"]))
            else:
                bid = t["batch_id"]
                if bid not in cache:
                    cache[bid] = (dict(self.get_batch(bid)), [dict(f) for f in self.batch_files(bid)])
                spec["batch"], spec["batch_files"] = cache[bid]
            out.append(spec)
        return out

    def ingest_results(self, rdir) -> int:
        """Apply result files written by workers; returns how many were applied."""
        files = sorted(p for p in rdir.glob("*.json") if not p.name.startswith("."))
        if not files:
            return 0
        applied = []
        with self.tx() as c:
            for p in files:
                try:
                    r = json.loads(p.read_text())
                except (OSError, ValueError):
                    continue
                c.execute("UPDATE tasks SET status=?, message=?, host=?, "
                          "slurm_job_id=COALESCE(?, slurm_job_id), started_at=?, finished_at=? "
                          "WHERE id=? AND status IN ('submitted','running','failed')",
                          (r["status"], str(r.get("message", ""))[:2000], r.get("host"), r.get("slurm_job_id"),
                           r.get("started_at"), r.get("finished_at"), r["task_id"]))
                applied.append(p)
        for p in applied:
            p.unlink(missing_ok=True)
        return len(applied)

    def mark_running(self, tid, host, jobid=None):
        with self.tx() as c:
            c.execute("UPDATE tasks SET status='running', started_at=?, host=?, "
                      "slurm_job_id=COALESCE(?, slurm_job_id), attempts=attempts+1 WHERE id=?",
                      (now(), host, jobid, tid))

    def mark_done(self, tid, msg=""):
        with self.tx() as c:
            c.execute("UPDATE tasks SET status='done', finished_at=?, message=? WHERE id=?",
                      (now(), msg, tid))

    def mark_failed(self, tid, msg):
        with self.tx() as c:
            c.execute("UPDATE tasks SET status='failed', finished_at=?, message=? WHERE id=?",
                      (now(), str(msg)[:2000], tid))

    def mark_cleaned(self, file_id):
        with self.tx() as c:
            c.execute("UPDATE tasks SET status='cleaned' WHERE stage='convert' AND file_id=? "
                      "AND status='done'", (file_id,))

    def active_tasks(self):
        return self.con.execute("SELECT * FROM tasks WHERE status IN ('submitted','running')").fetchall()

    def retry_failed(self, stage=None, max_attempts=3) -> int:
        q, args = "UPDATE tasks SET status='pending' WHERE status='failed' AND attempts<?", [max_attempts]
        if stage:
            q += " AND stage=?"
            args.append(stage)
        with self.tx() as c:
            n = c.execute(q, args).rowcount
        self.reopen_batches()
        return n

    def reset(self, stage=None, status=None, batch_tag=None) -> int:
        """Force tasks back to pending (resets attempts); reopens affected finished batches."""
        q, args = "UPDATE tasks SET status='pending', attempts=0, message=NULL WHERE 1=1", []
        if stage:
            q += " AND stage=?"
            args.append(stage)
        if status:
            q += " AND status=?"
            args.append(status)
        if batch_tag:
            b = self.con.execute("SELECT id FROM batches WHERE tag=?", (batch_tag,)).fetchone()
            if b is None:
                raise ValueError(f"no batch {batch_tag!r}")
            q += f" AND (batch_id=? OR file_id IN {_SCOPE_FILES})"
            args += [b["id"], b["id"]]
        with self.tx() as c:
            n = c.execute(q, args).rowcount
        self.reopen_batches()
        return n

    def reopen_batches(self):
        """Finished batches whose own search tasks are pending/in flight again become active."""
        with self.tx() as c:
            for b in c.execute("SELECT id FROM batches WHERE finished_at IS NOT NULL "
                               "AND released_at IS NOT NULL").fetchall():
                bid = b["id"]
                has = c.execute(
                    "SELECT 1 FROM tasks WHERE stage='search' AND batch_id=? "
                    "AND status IN ('pending','submitted','running') LIMIT 1", (bid,)).fetchone()
                if has:
                    c.execute("UPDATE batches SET finished_at=NULL, outcome=NULL WHERE id=?", (bid,))
                    c.execute(f"UPDATE tasks SET status='pending', attempts=0 WHERE stage='convert' "
                              f"AND status='cleaned' AND file_id IN {_SCOPE_FILES}", (bid,))

    def summary(self, by_subband=False):
        cols = "stage, subband" if by_subband else "stage, '' AS subband"
        return self.con.execute(
            f"SELECT {cols}, status, count(*) AS n FROM tasks GROUP BY 1, 2, status ORDER BY 1, 2, status"
        ).fetchall()

    # ---- batch lifecycle -------------------------------------------------------
    def open_released_batches(self):
        return self.con.execute("SELECT * FROM batches WHERE released_at IS NOT NULL "
                                "AND finished_at IS NULL ORDER BY id").fetchall()

    def batch_resolution(self, bid: int, max_attempts: int):
        """None while work remains; 'ok' if everything is done; 'failed' if only exhausted failures remain."""
        conv = self.con.execute(f"SELECT status, attempts FROM tasks WHERE stage='convert' "
                                f"AND file_id IN {_SCOPE_FILES}", (bid,)).fetchall()
        srch = self.con.execute("SELECT status, attempts FROM tasks WHERE stage='search' AND batch_id=?",
                                (bid,)).fetchall()
        allt = list(conv) + list(srch)
        if any(t["status"] in ("submitted", "running") for t in allt):
            return None
        if any(t["status"] == "failed" and t["attempts"] < max_attempts for t in allt):
            return None
        if any(t["status"] == "pending" for t in conv):
            return None
        if any(t["status"] == "failed" for t in conv):
            return "failed"
        if any(t["status"] == "pending" for t in srch):
            return None
        if any(t["status"] == "failed" for t in srch):
            return "failed"
        return "ok"

    def claim_finish(self, bid: int, outcome: str) -> bool:
        with self.tx() as c:
            return c.execute("UPDATE batches SET finished_at=?, outcome=? WHERE id=? "
                             "AND finished_at IS NULL", (now(), outcome, bid)).rowcount == 1

    def file_needed_elsewhere(self, file_id: int, bid: int) -> bool:
        return self.con.execute(
            "SELECT 1 FROM batch_files bf JOIN batches b ON b.id=bf.batch_id "
            "WHERE bf.file_id=? AND b.id!=? AND b.finished_at IS NULL LIMIT 1", (file_id, bid)
        ).fetchone() is not None

    def batch_overview(self):
        return self.con.execute(
            "SELECT b.*, (SELECT count(*) FROM batch_files WHERE batch_id=b.id) AS nfiles, "
            "(SELECT count(*) FROM tasks WHERE batch_id=b.id AND stage='search' AND status='done') AS ndone, "
            "(SELECT count(*) FROM tasks WHERE batch_id=b.id AND stage='search') AS ntot "
            "FROM batches b ORDER BY b.id").fetchall()
