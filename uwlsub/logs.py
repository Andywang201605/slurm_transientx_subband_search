"""Logging setup. Workers log to stdout (-> the Slurm output file of that array task);
coordinator commands (scan/submit/watch/...) log to stdout and to <log_dir>/uwlsub.log."""
from __future__ import annotations

import logging
import sys

FMT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
DATEFMT = "%Y-%m-%d %H:%M:%S"


def setup(cfg, worker: bool = False, verbose: bool = False) -> None:
    lc = cfg.d["logging"]
    level = logging.DEBUG if verbose else getattr(logging, str(lc["level"]).upper(), logging.INFO)
    root = logging.getLogger("uwlsub")
    root.setLevel(level)
    root.propagate = False
    root.handlers.clear()
    fmt = logging.Formatter(FMT, DATEFMT)

    sh = logging.StreamHandler(sys.stdout)       # flushed after every record
    sh.setFormatter(fmt)
    root.addHandler(sh)

    if lc["file"] and not worker:                # one shared file, coordinator processes only
        try:
            cfg.log_dir.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(cfg.log_dir / "uwlsub.log")
            fh.setFormatter(fmt)
            root.addHandler(fh)
        except OSError as e:
            root.warning("cannot open log file in %s: %s", cfg.log_dir, e)
