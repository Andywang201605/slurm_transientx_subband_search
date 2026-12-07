"""Channel-based RFI flagging on the whole-band filterbank -> TransientX `zap` ranges.

Convert stage : per-channel mean/std over the whole file -> flagged channels -> small JSON sidecar
                <workdir>/zap/<source>/<utc>.json   (survives the deletion of converted .fil files)
Search stage  : combine the sidecars of the batch's files, clip to the subband's frequency
                extent and expand to  `-z zap f1 f2 zap f3 f4 ...`  on the command line.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from . import sigproc


# ---- statistics ---------------------------------------------------------------
def channel_stats(path: str, chunk: int = 4096):
    """Per-channel mean and std over time (chunked, float64 accumulators; no big array in RAM)."""
    hdr, _, hsize = sigproc.read_header(path)
    nch, nifs = hdr["nchans"], hdr.get("nifs", 1)
    nsamp = sigproc.nsamples(path)
    mm = np.memmap(path, dtype=sigproc._dtype(hdr["nbits"]), mode="r", offset=hsize,
                   shape=(nsamp, nifs, nch))
    s, s2 = np.zeros(nch), np.zeros(nch)
    for i in range(0, nsamp, chunk):
        b = np.asarray(mm[i:i + chunk], dtype=np.float64).sum(axis=1)   # sum over IFs (nifs=1 normally)
        s += b.sum(axis=0)
        s2 += (b * b).sum(axis=0)
    del mm
    mean = s / nsamp
    std = np.sqrt(np.maximum(s2 / nsamp - mean ** 2, 0.0))
    freqs = hdr["fch1"] + hdr["foff"] * np.arange(nch)
    return freqs, mean, std, hdr


# ---- flagging (same algorithm as the interactive version) ----------------------
def _robust_flag(stat, nsigma):
    """Flag outliers relative to the global median using MAD."""
    med = np.median(stat)
    sigma = 1.4826 * np.median(np.abs(stat - med))
    if sigma == 0:                      # quantized/flat data: avoid flagging everything
        sigma = np.finfo(float).eps
    return np.abs(stat - med) > nsigma * sigma


def flag_mask(mean, std, nsigma=5.0, window=1, dead_frac=0.1) -> np.ndarray:
    mean, std = np.asarray(mean), np.asarray(std)
    bad = _robust_flag(std, nsigma) | _robust_flag(mean, nsigma)
    bad |= std < dead_frac * np.median(std)
    if window > 0:                      # pad by `window` channels on each side
        bad = np.convolve(bad.astype(int), np.ones(2 * window + 1, dtype=int), mode="same") > 0
    return bad


def mask_to_ranges(bad) -> list[tuple[int, int]]:
    """Merge consecutive bad channels into inclusive (first, last) index ranges."""
    idx = np.flatnonzero(bad)
    if not idx.size:
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    return list(zip(starts.tolist(), ends.tolist()))


def index_ranges_to_freq(ranges, freqs) -> list[tuple[float, float]]:
    df = abs(np.median(np.diff(freqs))) if len(freqs) > 1 else 0.0
    return [(float(min(freqs[a], freqs[b]) - df / 2), float(max(freqs[a], freqs[b]) + df / 2))
            for a, b in ranges]


def flag_rfi_channels(freqs, mean, std, nsigma=5.0, window=1, dead_frac=0.1, as_freq=False):
    """Drop-in equivalent of the interactive function: returns (ranges, bad)."""
    bad = flag_mask(mean, std, nsigma, window, dead_frac)
    ranges = mask_to_ranges(bad)
    return (index_ranges_to_freq(ranges, np.asarray(freqs)) if as_freq else ranges), bad


# ---- sidecar I/O ----------------------------------------------------------------
def zap_path(cfg, f) -> Path:
    return cfg.workdir / "zap" / f["source"] / f"{f['utc_start']}.json"


def compute_and_save(cfg, f, full_fil: str) -> int:
    """Flag RFI channels of one converted whole-band file; returns the number of flagged channels."""
    zc = cfg.d["zap"]
    freqs, mean, std, hdr = channel_stats(full_fil)
    bad = flag_mask(mean, std, zc["nsigma"], zc["window"], zc["dead_frac"])
    doc = {"nchans": int(hdr["nchans"]), "fch1": float(hdr["fch1"]), "foff": float(hdr["foff"]),
           "bad": np.flatnonzero(bad).tolist(),
           "params": {k: zc[k] for k in ("nsigma", "window", "dead_frac")}}
    p = zap_path(cfg, f)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc))
    os.replace(tmp, p)
    return int(bad.sum())


# ---- search-time: combine files, clip to subband, format ---------------------------
def batch_zap(cfg, files, fa: float, fb: float, foff: float):
    """Zap ranges (MHz) for one subband of a batch.

    A channel is zapped if it is flagged in at least [zap] min_files of the batch's files.
    Returns (ranges, n_files_without_usable_flags).
    """
    zc = cfg.d["zap"]
    docs, missing = [], 0
    for f in files:
        p = zap_path(cfg, f)
        docs.append(json.loads(p.read_text())) if p.exists() else None
        missing += not p.exists()
    if not docs:
        return [], missing
    ref = docs[0]
    nch = ref["nchans"]
    count, used = np.zeros(nch, dtype=int), 0
    for d in docs:
        if d["nchans"] != nch or abs(d["fch1"] - ref["fch1"]) > 1e-6 or abs(d["foff"] - ref["foff"]) > 1e-9:
            missing += 1                # different channelisation: ignore
            continue
        count[np.asarray(d["bad"], dtype=int)] += 1
        used += 1
    bad = count >= max(1, min(int(zc["min_files"]), used))
    freqs = ref["fch1"] + ref["foff"] * np.arange(nch)
    ranges = index_ranges_to_freq(mask_to_ranges(bad), freqs)
    lo, hi = min(fa, fb) - abs(foff) / 2, max(fa, fb) + abs(foff) / 2
    return [(max(a, lo), min(b, hi)) for a, b in ranges if b > lo and a < hi], missing


def tokens(ranges, ndigits: int = 3) -> list[str]:
    """['zap', lo, hi, 'zap', lo, hi, ...]"""
    out = []
    for lo, hi in ranges:
        out += ["zap", f"{lo:.{ndigits}f}", f"{hi:.{ndigits}f}"]
    return out