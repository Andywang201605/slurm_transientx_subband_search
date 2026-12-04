"""Dependency-free reader for the headers of search-mode PSRFITS files.

Only the primary header and the SUBINT binary-table header are read; the data
are never touched, so scanning thousands of files is fast.
"""
from __future__ import annotations

import datetime as dt
import os
from math import prod

BLOCK = 2880
_MJD0 = dt.datetime(1858, 11, 17)


def _parse_value(raw: str):
    raw = raw.strip()
    if raw.startswith("'"):
        out, i = [], 1
        while i < len(raw):
            if raw[i] == "'":
                if i + 1 < len(raw) and raw[i + 1] == "'":
                    out.append("'")
                    i += 2
                    continue
                break
            out.append(raw[i])
            i += 1
        return "".join(out).rstrip()
    raw = raw.split("/")[0].strip()
    if raw == "T":
        return True
    if raw == "F":
        return False
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw.replace("D", "E"))
    except ValueError:
        return raw


def _read_header(f) -> dict:
    cards: dict = {}
    while True:
        block = f.read(BLOCK)
        if len(block) < BLOCK:
            raise EOFError("truncated FITS header")
        for i in range(0, BLOCK, 80):
            card = block[i:i + 80].decode("ascii", "replace")
            key = card[:8].strip()
            if key == "END":
                return cards
            if card[8:10] == "= ":
                cards[key] = _parse_value(card[10:])


def _data_nbytes(h: dict) -> int:
    naxis = h.get("NAXIS", 0)
    if naxis == 0:
        return 0
    size = prod(h[f"NAXIS{i}"] for i in range(1, naxis + 1))
    n = abs(h["BITPIX"]) // 8 * h.get("GCOUNT", 1) * (h.get("PCOUNT", 0) + size)
    return -(-n // BLOCK) * BLOCK


def mjd_to_datetime(mjd: float) -> dt.datetime:
    return _MJD0 + dt.timedelta(days=mjd)


def read_info(path: str) -> dict:
    """Return basic metadata of one search-mode PSRFITS file."""
    st = os.stat(path)
    with open(path, "rb") as f:
        prim = _read_header(f)
        f.seek(_data_nbytes(prim), os.SEEK_CUR)
        sub = None
        while True:
            try:
                h = _read_header(f)
            except EOFError:
                break
            if str(h.get("EXTNAME", "")).strip() == "SUBINT":
                sub = h
                break
            f.seek(_data_nbytes(h), os.SEEK_CUR)
    if sub is None:
        raise ValueError(f"{path}: no SUBINT extension (not a search-mode PSRFITS file?)")

    imjd = int(prim["STT_IMJD"])
    smjd = int(prim["STT_SMJD"])
    offs = float(prim.get("STT_OFFS", 0.0))
    nsub = int(sub["NAXIS2"])
    nsblk = int(sub["NSBLK"])
    tbin = float(sub["TBIN"])
    start_utc = mjd_to_datetime(imjd + (smjd + offs) / 86400.0)
    return {
        "path": os.path.abspath(path),
        "size": st.st_size,
        "mtime": st.st_mtime,
        "source": str(prim.get("SRC_NAME", "UNKNOWN")).strip().replace(" ", "_").replace("/", "_"),
        "obs_mode": str(prim.get("OBS_MODE", "")).strip(),
        "t0_sec": imjd * 86400.0 + smjd + offs,  # seconds since MJD 0 (UTC)
        "mjd_start": imjd + (smjd + offs) / 86400.0,
        "utc_start": start_utc.strftime("%Y%m%dT%H%M%S"),
        "tobs": nsub * nsblk * tbin,
        "tsamp": tbin,
        "nchan": int(sub["NCHAN"]),
        "npol": int(sub.get("NPOL", 1)),
        "nbits": int(sub.get("NBITS", 0)),
        "fctr": float(prim.get("OBSFREQ", 0.0)),
        "bw": float(prim.get("OBSBW", 0.0)),
        "backend": str(prim.get("BACKEND", "")).strip(),
    }
