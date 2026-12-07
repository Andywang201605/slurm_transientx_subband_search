"""Configuration loading (TOML) with defaults and a few path helpers."""
from __future__ import annotations

import copy
from pathlib import Path

try:  # Python >= 3.11
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # pip install tomli

DEFAULTS = {
    "paths": {
        "file_glob": "*.sf",
        "data_dirs": [],
    },
    "db": {
        # WAL does NOT work reliably on NFS/Lustre; keep DELETE unless you know better.
        "journal_mode": "DELETE",
        "timeout_sec": 120,
        # Workers never touch the database: they read a spec file written at submit time and write
        # a small result file; the login-node commands (submit/watch/status/sync/...) ingest those.
        # Needed on Lustre/NFS where concurrent SQLite writers give "disk I/O error".
        "spool": True,
    },
    "scan": {
        "recursive": True,
        "min_age_sec": 60,          # ignore files modified more recently than this
        "adjacency_tol_sec": 2.0,   # max gap between end of file i and start of file i+1
        "include_singletons": False,
    },
    "containers": {"runtime": "apptainer"},
    "slurm": {
        "sbatch": "sbatch",
        "sacct": "sacct",
        "python": "python3",
        "modules": [],
        "setup_lines": [],
        "max_array_size": 1000,
    },
    "convert": {
        "keep_fullband": False,
        "digifil": {
            "cmd": "digifil",
            "args": ["-b", "8", "-threads", "{threads}", "-o", "{output}", "{inputs}"],
        },
    },
    "search": {
        "cmd": "transientx_fil",
        "args": [],
    },
    "zap": {
        "enabled": False,
        "nsigma": 5.0,        # MAD-based outlier threshold on per-channel mean and std
        "window": 2,          # pad every flagged channel by this many channels each side
        "dead_frac": 0.1,     # also flag channels with std < dead_frac * median std
        "min_files": 1,       # zap a channel if flagged in >= this many files of the batch (1 = union)
        "flag": "-z",         # TransientX option that takes the zap list
        "as_single_arg": False,   # False: -z zap f1 f2 zap f3 f4 ...   True: -z "zap f1 f2 zap f3 f4 ..."
        "ndigits": 3,
    },
    "replot": {
        "enabled": False,
        "cmd": "replot_fil",
        "args": [],
        "cand_glob": "{prefix}*.cands",     # candidate files of one search, relative to the output dir
        "fail_on_error": True,
        "error_patterns": ["plotting disabled"],   # text in the replot output that counts as failure
    },
    "subband_splits": {"n": [], "shifted": True},
    "dm": {},
    "batching": {"files_per_batch": 4, "overlap_files": 1, "flush_partial": True},
    "scheduling": {"max_active_batches": 1, "cleanup_converted": True},
    "logging": {
        "level": "INFO",      # DEBUG adds per-output slicing details; `uwlsub -v ...` forces DEBUG
        "file": True,         # coordinator commands also append to <log_dir>/uwlsub.log
    },
    "burstplot": {
        "enabled": False,
        # replot_fil's output: only candidates that survived its cuts. Relative to the subband output dir.
        "cand_glob": "{prefix}*_replot.cands",
        # one name per column of that file; "-" = ignore.  Layout (tab-separated):
        #   beam  cand#  MJD  DM  width[ms]  S/N  ?  ?  replot.png  ?  filterbank
        "cand_columns": ["beam", "cand", "mjd", "dm", "width", "snr", "-", "-", "png", "-", "fil"],
        "time_unit": "s",                 # only for a "time" column: "s" or "ms" since the start of the filterbank
        "width_unit": "ms",               # unit of a plain "width" column: ms | s | samples | log2
        # frequency the candidate MJD refers to: "auto" (found from the burst itself and reported in the
        # info panel) or top | center | bottom of the subband
        "time_reference": "auto",
        "snr_min": 0.0,                   # plot candidates with at least this S/N ...
        "max_per_candfile": 0,            # ... and at most this many per candidate file (0 = all)
        "window_ms": 200.0,               # minimum width of the plotted time window (else 40 x burst width)
        "search_ms": 100.0,               # +- window in which the burst peak is looked for around the candidate time
        "nchan_sub": 64,                  # frequency bins in the subband panel
        "nchan_full": 128,                # frequency bins in the full-band panel
        "ntime": 256,                     # time bins across the window
        "dpi": 90,
        "fail_on_error": False,           # True: a failed plot fails the search task
    },
    "retry": {"max_attempts": 3},
}

STAGES = ("convert", "search")


def _merge(base: dict, new: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


class Config:
    def __init__(self, d: dict, path: str | Path):
        self.d = d
        self.path = Path(path).resolve()
        self._validate()

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        with open(path, "rb") as f:
            user = tomllib.load(f)
        return cls(_merge(DEFAULTS, user), path)

    # ---- paths -----------------------------------------------------------
    @staticmethod
    def _p(x) -> Path:
        return Path(x).expanduser()

    @property
    def workdir(self) -> Path:
        return self._p(self.d["paths"]["workdir"])

    @property
    def db_path(self) -> Path:
        return self._p(self.d["paths"].get("db", self.workdir / "search.sqlite"))

    @property
    def data_dirs(self) -> list[Path]:
        return [self._p(x) for x in self.d["paths"]["data_dirs"]]

    @property
    def converted_dir(self) -> Path:
        return self._p(self.d["paths"].get("converted_dir", self.workdir / "converted"))

    @property
    def cand_dir(self) -> Path:
        return self._p(self.d["paths"].get("candidates_dir", self.workdir / "candidates"))

    @property
    def log_dir(self) -> Path:
        return self._p(self.d["paths"].get("log_dir", self.workdir / "logs"))

    @property
    def joblist_dir(self) -> Path:
        return self.workdir / "joblists"

    @property
    def spool_dir(self) -> Path:
        """Where workers drop their per-task result files (db.spool = true)."""
        return self.workdir / "spool" / "results"

    # ---- per-file / per-batch output locations ------------------------------
    def file_dir(self, f) -> Path:
        return self.converted_dir / f["source"] / f["utc_start"]

    def subband_fil(self, f, sb: str) -> Path:
        return self.file_dir(f) / f"{f['utc_start']}_{sb}.fil"

    def search_dir(self, batch, sb: str) -> Path:
        return self.cand_dir / batch["source"] / batch["tag"] / sb

    # ---- subbands --------------------------------------------------------
    @property
    def subbands(self) -> list[dict]:
        """Explicit [[subbands]] followed by automatic N-way splits."""
        if not hasattr(self, "_sbs"):
            from .subbands import generate
            self._sbs = list(self.d.get("subbands", [])) + generate(self.d["subband_splits"])
        return self._sbs

    def subband(self, name: str) -> dict:
        for sb in self.subbands:
            if sb["name"] == name:
                return sb
        raise KeyError(f"subband {name!r} not in config")

    # ---- slurm -----------------------------------------------------------
    def stage_slurm(self, stage: str) -> dict:
        """Global [slurm] keys overridden by [slurm.<stage>]."""
        s = self.d["slurm"]
        out = {k: v for k, v in s.items() if not isinstance(v, dict)}
        out.update(s.get(stage, {}))
        return out

    # ---- containers ------------------------------------------------------
    def container(self, tool: str) -> dict:
        c = self.d["containers"].get(tool, {})
        return {"runtime": self.d["containers"].get("runtime", "none"), **c}

    def ensure_dirs(self) -> None:
        """Create the directories we write to. Apptainer cannot bind a host path that
        does not exist, so this must happen before any container command is built."""
        for d in (self.workdir, self.converted_dir, self.cand_dir, self.log_dir, self.joblist_dir,
                  self.spool_dir):
            d.mkdir(parents=True, exist_ok=True)

    def container_binds(self, tool: str) -> list[str]:
        self.ensure_dirs()
        binds = list(self.container(tool).get("binds", []))
        for p in [*self.data_dirs, self.workdir, self.converted_dir, self.cand_dir]:
            b = str(p)
            if b not in binds:
                binds.append(b)
        return binds

    def _validate(self):
        if "workdir" not in self.d["paths"]:
            raise ValueError("[paths] workdir is required")
        sbs = self.subbands
        if not sbs:
            raise ValueError("define [[subbands]] and/or [subband_splits] n = [...]")
        names = [sb["name"] for sb in sbs]
        if len(set(names)) != len(names):
            raise ValueError("subband names must be unique")
        b = self.d["batching"]
        if not (b["files_per_batch"] > b["overlap_files"] >= 0):
            raise ValueError("[batching] need files_per_batch > overlap_files >= 0")
        from . import dm
        for sb in sbs:
            try:
                dm.steps_for(self.d, sb)
            except (ValueError, OSError, KeyError) as e:
                raise ValueError(f"DM setup for subband {sb['name']}: {e}")
        for sb in self.d.get("subbands", []):
            if "fmin" not in sb or "fmax" not in sb or sb["fmin"] >= sb["fmax"]:
                raise ValueError(f"subband {sb.get('name')}: need fmin < fmax")