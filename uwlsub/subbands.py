"""Subband definitions: explicit frequency ranges and automatic N-way splits.

Automatic splits
----------------
For each N in `[subband_splits].n`:
  * "normal" set  n{N}_k{i}: N subbands whose edges are linspace(0, nchan, N+1)
  * "shifted" set n{N}_h{i}: N-1 subbands, same width but shifted by half a subband,
    i.e. spanning [mid_i, mid_{i+1}) where mid_i is the centre of normal subband i.
    Together the two sets guarantee that any signal narrower than half a subband
    sits entirely inside at least one subband.
N=1 is just the full band (no shifted set).
Channel ranges are computed from the *actual* channel count of the converted
filterbank, so they stay right if you change digifil's channelisation (-F).
"""
from __future__ import annotations


def generate(split_cfg: dict) -> list[dict]:
    out = []
    for n in split_cfg.get("n", []):
        n = int(n)
        if n < 1:
            raise ValueError("subband_splits.n entries must be >= 1")
        w = len(str(n))
        out += [{"name": f"n{n}_k{i:0{w}d}", "n": n, "index": i, "shifted": False} for i in range(n)]
        if n > 1 and split_cfg.get("shifted", True):
            out += [{"name": f"n{n}_h{i:0{w}d}", "n": n, "index": i, "shifted": True}
                    for i in range(n - 1)]
    return out


def auto_range(sb: dict, nchan: int) -> tuple[int, int]:
    n = sb["n"]
    if n > nchan:
        raise ValueError(f"{n} subbands requested but only {nchan} channels")
    edges = [round(i * nchan / n) for i in range(n + 1)]
    if not sb["shifted"]:
        return edges[sb["index"]], edges[sb["index"] + 1]
    mids = [(edges[i] + edges[i + 1]) // 2 for i in range(n)]
    i = sb["index"]
    return mids[i], mids[i + 1]


def freq_range(sb: dict, hdr: dict) -> tuple[int, int]:
    """Channel range of an explicit [fmin, fmax] MHz subband (either channel order)."""
    nch = hdr["nchans"]
    freqs = [hdr["fch1"] + hdr["foff"] * i for i in range(nch)]
    sel = [i for i, f in enumerate(freqs) if sb["fmin"] <= f <= sb["fmax"]]
    if not sel:
        raise ValueError(f"no channels in {sb['fmin']}-{sb['fmax']} MHz "
                         f"(file covers {min(freqs):.1f}-{max(freqs):.1f})")
    return sel[0], sel[-1] + 1


def channel_ranges(subbands: list[dict], hdr: dict) -> dict[str, tuple[int, int]]:
    out = {}
    for sb in subbands:
        i0, i1 = freq_range(sb, hdr) if "fmin" in sb else auto_range(sb, hdr["nchans"])
        if i1 <= i0:
            raise ValueError(f"subband {sb['name']} is empty")
        out[sb["name"]] = (i0, i1)
    return out
