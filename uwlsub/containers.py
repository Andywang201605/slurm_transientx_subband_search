"""Wrap a command so it runs inside an Apptainer/Singularity image (or directly)."""
from __future__ import annotations

from .config import Config


def wrap(cfg: Config, tool: str, cmd: list[str]) -> list[str]:
    """tool = key under [containers.*] in the config, e.g. 'digifil' or 'transientx'."""
    c = cfg.container(tool)
    runtime = c["runtime"]
    if runtime in ("none", "", None):
        return cmd
    if runtime not in ("apptainer", "singularity"):
        raise ValueError(f"unsupported container runtime {runtime!r}")
    if "image" not in c:
        raise ValueError(f"[containers.{tool}] image is required")
    out = [runtime, "exec"]
    if c.get("nv"):
        out.append("--nv")                       # expose NVIDIA GPU (TransientX)
    out += ["--bind", ",".join(cfg.container_binds(tool))]
    out += list(c.get("extra_args", []))
    out.append(str(c["image"]))
    return out + cmd
