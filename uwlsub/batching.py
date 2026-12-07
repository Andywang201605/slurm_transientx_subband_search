"""Chains of consecutive files -> overlapping batches; batch completion and cleanup.

Example with files_per_batch=4, overlap_files=1 for a chain f0 f1 ... f8:
    batch 0: f0 f1 f2 f3
    batch 1:       f3 f4 f5 f6      (f3 is NOT converted again)
    batch 2:             f6 f7 f8   (shorter last batch, if flush_partial)
Each batch is searched with TransientX on its consecutive subband filterbanks. When a batch
is done, every converted file not needed by another unfinished batch is deleted (here
f0-f2 after batch 0; f3-f5 after batch 1; f6-f8 after batch 2).
"""
from __future__ import annotations

import logging
import shutil

from .config import Config
from .db import DB

log = logging.getLogger(__name__)


def chains(cfg: Config, files) -> list[list]:
    tol = cfg.d["scan"]["adjacency_tol_sec"]

    def adjacent(a, b):
        return (a["source"] == b["source"] and a["nchan"] == b["nchan"]
                and abs(a["fctr"] - b["fctr"]) < 1e-3 and abs(a["bw"] - b["bw"]) < 1e-3
                and abs(b["t0_sec"] - (a["t0_sec"] + a["tobs"])) <= tol)

    out, cur = [], []
    for f in files:
        if cur and not adjacent(cur[-1], f):
            out.append(cur)
            cur = []
        cur.append(f)
    if cur:
        out.append(cur)
    return out


def plan(cfg: Config, db: DB) -> int:
    """Create batches for files not yet in any batch; then create missing tasks."""
    bc = cfg.d["batching"]
    B, O = bc["files_per_batch"], bc["overlap_files"]
    S = B - O
    in_batch = db.files_in_batches()
    nnew = 0
    for chain in chains(cfg, db.files_sorted()):
        done_idx = [i for i, f in enumerate(chain) if f["id"] in in_batch]
        last = max(done_idx) if done_idx else -1
        if last == -1 and len(chain) < 2 and not cfg.d["scan"]["include_singletons"]:
            continue
        while last + 1 < len(chain):
            if last == -1:
                members, n_ov, need = chain[:B], 0, B
                new_count = len(members)
            else:
                new = chain[last + 1:last + 1 + S]
                members = chain[max(0, last + 1 - O):last + 1] + new
                n_ov = len(members) - len(new)
                need, new_count = S, len(new)
            if new_count < need and not bc["flush_partial"]:
                break
            db.add_batch(members[0]["utc_start"], members[0]["source"], [m["id"] for m in members], n_ov)
            nnew += 1
            last = max(i for i, f in enumerate(chain) if f["id"] == members[-1]["id"])
            in_batch.update(m["id"] for m in members)
    added = db.ensure_tasks([sb["name"] for sb in cfg.subbands])
    log.info("batches: %d new; %d new tasks", nnew, added)
    return nnew


def _delete_file_outputs(cfg: Config, f) -> None:
    d = cfg.file_dir(f)
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)


def finish_batches(cfg: Config, db: DB) -> int:
    """Close batches with nothing left to do; delete converted files nobody else needs."""
    maxa = cfg.d["retry"]["max_attempts"]
    n = 0
    for b in db.open_released_batches():
        outcome = db.batch_resolution(b["id"], maxa)
        if outcome is None or not db.claim_finish(b["id"], outcome):
            continue
        n += 1
        cleaned = 0
        if outcome == "ok" and cfg.d["scheduling"]["cleanup_converted"]:
            for f in db.batch_files(b["id"]):
                if not db.file_needed_elsewhere(f["id"], b["id"]):
                    _delete_file_outputs(cfg, f)
                    db.mark_cleaned(f["id"])
                    cleaned += 1
        (log.info if outcome == "ok" else log.warning)(
            "batch %s finished: %s; %d converted file set(s) deleted", b["tag"], outcome, cleaned)
    return n


def release_batches(cfg: Config, db: DB, dry_run: bool = False) -> list[int]:
    """Release as many waiting batches as max_active_batches allows. Returns released batch ids."""
    mx = int(cfg.d["scheduling"]["max_active_batches"] or 0)
    cap = None if mx <= 0 else max(0, mx - len(db.active_batches()))
    rows = db.unreleased_batches(cap) if cap != 0 else []
    ids = [r["id"] for r in rows]
    if not dry_run:
        for bid in ids:
            db.release_batch(bid)
        if ids:
            log.info("released batch id(s) %s (active before: %d, limit %s)", ids, len(db.active_batches()) - len(ids),
                     mx or "none")
    return ids
