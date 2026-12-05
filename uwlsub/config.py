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
        "delete_input_after": False,
    },
    "subband_splits": {"n": [], "shifted": True},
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

    def container_binds(self, tool: str) -> list[str]:
        binds = list(self.container(tool).get("binds", []))
        for p in [*self.data_dirs, self.workdir, self.converted_dir, self.cand_dir]:
            if not p.exists():
                p.mkdir(parents=True, exist_ok=True)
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
        for sb in self.d.get("subbands", []):
            if "fmin" not in sb or "fmax" not in sb or sb["fmin"] >= sb["fmax"]:
                raise ValueError(f"subband {sb.get('name')}: need fmin < fmax")
