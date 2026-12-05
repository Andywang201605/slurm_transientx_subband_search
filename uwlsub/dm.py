"""DM trial specification (explicit dms/ddm/ndm or a DDplan table) and dispersion delays."""
from __future__ import annotations

import functools

K_DM = 4148.808  # s MHz^2 / (pc cm^-3)


def delay(dm: float, flo: float, fhi: float) -> float:
    """Dispersion delay (s) between the bottom and top of a band, MHz."""
    if flo <= 0:
        raise ValueError("bad frequency range")
    return K_DM * dm * (flo ** -2 - fhi ** -2)


@functools.lru_cache(maxsize=None)
def parse_ddplan(path: str) -> tuple:
    """Parse a DDplan.py table (or a simple 'lowDM highDM dDM [downsamp]' list).

    DDplan rows have >= 6 numeric columns:
        Low DM  High DM  dDM  DownSamp  dsubDM  #DMs  [DMs/call calls WorkFract]
    Any line that is not purely numeric (headers, comments) is ignored.
    """
    steps = []
    with open(path) as f:
        for line in f:
            try:
                v = [float(t) for t in line.split()]
            except ValueError:
                continue
            if len(v) >= 6:
                low, high, ddm, ds, n = v[0], v[1], v[2], v[3], int(round(v[5]))
            elif len(v) in (3, 4):
                low, high, ddm = v[:3]
                ds = v[3] if len(v) == 4 else 1
                n = int(round((high - low) / ddm)) if ddm > 0 else 0
            else:
                continue
            if ddm <= 0 or n <= 0:
                continue
            steps.append({"dms": low, "ddm": ddm, "ndm": n, "downsamp": int(ds)})
    if not steps:
        raise ValueError(f"no DM steps found in {path}")
    for s in steps:
        s["dm_high"] = s["dms"] + s["ddm"] * s["ndm"]
    return tuple(tuple(sorted(s.items())) for s in steps)


def _from_spec(spec: dict, sb: dict) -> list[dict]:
    if "ddplan_file" in spec:
        path = str(spec["ddplan_file"]).format(subband=sb["name"], n=sb.get("n", ""))
        return [dict(t) for t in parse_ddplan(path)]
    if all(k in spec for k in ("dms", "ddm", "ndm")):
        s = {"dms": float(spec["dms"]), "ddm": float(spec["ddm"]), "ndm": int(spec["ndm"]),
             "downsamp": int(spec.get("downsamp", 1))}
        s["dm_high"] = s["dms"] + s["ddm"] * s["ndm"]
        return [s]
    raise ValueError(f"subband {sb['name']}: set [dm] ddplan_file, or dms + ddm + ndm")


def steps_for(d: dict, sb: dict) -> list[dict]:
    """DM steps for one subband. Precedence: subband['dm'] > [dm.by_n]['N'] > [dm]."""
    dmc = d.get("dm", {})
    if "dm" in sb:
        spec = sb["dm"]
    elif "n" in sb and str(sb["n"]) in dmc.get("by_n", {}):
        spec = dmc["by_n"][str(sb["n"])]
    else:
        spec = {k: v for k, v in dmc.items() if k != "by_n"}
    return _from_spec(spec, sb)


def dm_max(steps: list[dict]) -> float:
    return max(s["dm_high"] for s in steps)
