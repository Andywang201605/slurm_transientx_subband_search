"""SQLite bookkeeping: files, search windows (adjacent file pairs) and per-stage tasks."""
from __future__ import annotations

import datetime as dt
import sqlite3
import time
from contextlib import contextmanager

SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    id          INTEGER PRIMARY KEY,
    path        TEXT UNIQUE NOT NULL,
    source      TEXT,
    obs_mode    TEXT,
    utc_start   TEXT,
    mjd_start   REAL,
    t0_sec      REAL,          -- start, seconds since MJD0 (for adjacency tests)
    tobs        REAL,          -- seconds
    tsamp       REAL,
    nchan       INTEGER,
    npol        INTEGER,
    nbits       INTEGER,
    fctr        REAL,
    bw          REAL,
    size        INTEGER,
    mtime       REAL,
    added_at    TEXT
);
CREATE INDEX IF NOT EXISTS idx_files_t0 ON files(t0_sec);

-- a "window" = two adjacent files processed together (file2_id NULL = singleton)
CREATE TABLE IF NOT EXISTS windows (
    id        INTEGER PRIMARY KEY,
    tag       TEXT UNIQUE NOT NULL,     -- <utc of file1>; used in directory/file names
    source    TEXT,
    file1_id  INTEGER NOT NULL REFERENCES files(id),
    file2_id  INTEGER REFERENCES files(id),
    UNIQUE(file1_id, file2_id)
);

CREATE TABLE IF NOT EXISTS tasks (
    id            INTEGER PRIMARY KEY,
    window_id     INTEGER NOT NULL REFERENCES windows(id),
    stage         TEXT NOT NULL,        -- convert | search
    subband       TEXT NOT NULL DEFAULT '',   -- '' for convert
    status        TEXT NOT NULL DEFAULT 'pending',  -- pending|submitted|running|done|failed
    attempts      INTEGER NOT NULL DEFAULT 0,
    slurm_job_id  TEXT,                 -- <arrayjob>_<index>
    host          TEXT,
    submitted_at  TEXT,
    started_at    TEXT,
    finished_at   TEXT,
    message       TEXT,
    UNIQUE(window_id, stage, subband)
);
CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(stage, status);
"""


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
        """BEGIN IMMEDIATE transaction, retrying if the DB is locked."""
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
            c.execute(
                f"INSERT OR IGNORE INTO files({','.join(cols)},added_at) "
                f"VALUES({','.join('?' * len(cols))},?)",
                [info[k] for k in cols] + [now()],
            )

    def files_sorted(self):
        return self.con.execute("SELECT * FROM files ORDER BY t0_sec").fetchall()

    def get_file(self, fid):
        return self.con.execute("SELECT * FROM files WHERE id=?", (fid,)).fetchone()

    # ---- windows / tasks ---------------------------------------------------
    def add_window(self, tag, source, f1, f2) -> int:
        with self.tx() as c:
            c.execute("INSERT OR IGNORE INTO windows(tag,source,file1_id,file2_id) VALUES(?,?,?,?)",
                      (tag, source, f1, f2))
            return c.execute("SELECT id FROM windows WHERE tag=?", (tag,)).fetchone()["id"]

    def get_window(self, wid):
        return self.con.execute("SELECT * FROM windows WHERE id=?", (wid,)).fetchone()

    def window_files(self, wid) -> list[str]:
        w = self.get_window(wid)
        out = [self.get_file(w["file1_id"])["path"]]
        if w["file2_id"] is not None:
            out.append(self.get_file(w["file2_id"])["path"])
        return out

    def ensure_tasks(self, subbands: list[str]) -> int:
        """Create any missing convert/search task rows. Returns number added."""
        n0 = self.con.execute("SELECT count(*) FROM tasks").fetchone()[0]
        with self.tx() as c:
            for w in c.execute("SELECT id FROM windows").fetchall():
                c.execute("INSERT OR IGNORE INTO tasks(window_id,stage,subband) VALUES(?, 'convert', '')",
                          (w["id"],))
                for sb in subbands:
                    c.execute("INSERT OR IGNORE INTO tasks(window_id,stage,subband) VALUES(?, 'search', ?)",
                              (w["id"], sb))
        return self.con.execute("SELECT count(*) FROM tasks").fetchone()[0] - n0

    def get_task(self, tid):
        return self.con.execute("SELECT * FROM tasks WHERE id=?", (tid,)).fetchone()

    def submittable(self, stage: str, limit: int | None = None):
        """Pending tasks of `stage`; search tasks only once their window's convert is done."""
        if stage == "convert":
            q = "SELECT t.* FROM tasks t WHERE t.stage='convert' AND t.status='pending' ORDER BY t.window_id"
        else:
            q = ("SELECT t.* FROM tasks t JOIN tasks c ON c.window_id=t.window_id AND c.stage='convert' "
                 "WHERE t.stage='search' AND t.status='pending' AND c.status='done' "
                 "ORDER BY t.window_id, t.subband")
        if limit:
            q += f" LIMIT {int(limit)}"
        return self.con.execute(q).fetchall()

    def mark_submitted(self, pairs):
        """pairs: iterable of (task_id, slurm_job_id)."""
        with self.tx() as c:
            for tid, jid in pairs:
                c.execute("UPDATE tasks SET status='submitted', slurm_job_id=?, submitted_at=?, "
                          "message=NULL WHERE id=? AND status='pending'", (jid, now(), tid))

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

    def active_tasks(self):
        return self.con.execute("SELECT * FROM tasks WHERE status IN ('submitted','running')").fetchall()

    def retry_failed(self, stage=None, max_attempts=3) -> int:
        q = "UPDATE tasks SET status='pending' WHERE status='failed' AND attempts<?"
        args = [max_attempts]
        if stage:
            q += " AND stage=?"
            args.append(stage)
        with self.tx() as c:
            return c.execute(q, args).rowcount

    def reset(self, stage=None, status=None, window_tag=None) -> int:
        """Force tasks back to pending (resets attempts)."""
        q, args = ("UPDATE tasks SET status='pending', attempts=0, message=NULL WHERE 1=1", [])
        if stage:
            q += " AND stage=?"; args.append(stage)
        if status:
            q += " AND status=?"; args.append(status)
        if window_tag:
            q += " AND window_id IN (SELECT id FROM windows WHERE tag=?)"; args.append(window_tag)
        with self.tx() as c:
            return c.execute(q, args).rowcount

    def summary(self):
        return self.con.execute(
            "SELECT stage, subband, status, count(*) AS n FROM tasks "
            "GROUP BY stage, subband, status ORDER BY stage, subband, status").fetchall()
