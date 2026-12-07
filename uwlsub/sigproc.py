"""Minimal SIGPROC filterbank header I/O and frequency-range (subband) extraction."""
from __future__ import annotations

import logging
import os
import struct
import time

import numpy as np

log = logging.getLogger(__name__)

_TYPES = {
    "telescope_id": "i", "machine_id": "i", "data_type": "i", "barycentric": "i",
    "pulsarcentric": "i", "nbits": "i", "nsamples": "i", "nchans": "i", "nifs": "i",
    "nbeams": "i", "ibeam": "i", "source_name": "s", "rawdatafile": "s",
    "az_start": "d", "za_start": "d", "src_raj": "d", "src_dej": "d", "tstart": "d",
    "tsamp": "d", "fch1": "d", "foff": "d", "refdm": "d", "period": "d",
}


def _rd_str(f) -> str:
    (n,) = struct.unpack("<i", f.read(4))
    return f.read(n).decode("ascii")


def _wr_str(f, s: str):
    f.write(struct.pack("<i", len(s)) + s.encode("ascii"))


def read_header(path: str):
    """Return (header dict, ordered key list, header size in bytes)."""
    hdr, order = {}, []
    with open(path, "rb") as f:
        if _rd_str(f) != "HEADER_START":
            raise ValueError(f"{path}: not a SIGPROC filterbank file")
        while True:
            key = _rd_str(f)
            if key == "HEADER_END":
                break
            t = _TYPES.get(key)
            if t is None:
                raise ValueError(f"{path}: unsupported header key {key!r}")
            if t == "i":
                (v,) = struct.unpack("<i", f.read(4))
            elif t == "d":
                (v,) = struct.unpack("<d", f.read(8))
            else:
                v = _rd_str(f)
            hdr[key] = v
            order.append(key)
        return hdr, order, f.tell()


def write_header(f, hdr: dict, order: list):
    _wr_str(f, "HEADER_START")
    for key in order:
        _wr_str(f, key)
        t = _TYPES[key]
        if t == "i":
            f.write(struct.pack("<i", int(hdr[key])))
        elif t == "d":
            f.write(struct.pack("<d", float(hdr[key])))
        else:
            _wr_str(f, hdr[key])
    _wr_str(f, "HEADER_END")


def _dtype(nbits: int):
    try:
        return {8: np.uint8, 16: np.uint16, 32: np.float32}[nbits]
    except KeyError:
        raise ValueError(f"nbits={nbits} not supported (use digifil -b 8)")


def nsamples(path: str) -> int:
    hdr, _, hsize = read_header(path)
    return (os.path.getsize(path) - hsize) // (
        np.dtype(_dtype(hdr["nbits"])).itemsize * hdr.get("nifs", 1) * hdr["nchans"])


def extract_many(src: str, jobs: dict, chunk_samples: int = 1 << 14) -> None:
    """Cut several channel ranges out of `src` in ONE pass over the data.

    jobs: {dst_path: (i0, i1)} with channel indices [i0, i1). Each output gets a
    corrected nchans/fch1. Written as dst+'.tmp' then renamed. A range covering the
    whole band is hard-linked/copied instead of rewritten.
    """
    t0 = time.monotonic()
    hdr, order, hsize = read_header(src)
    nch, nifs = hdr["nchans"], hdr.get("nifs", 1)
    dtype = _dtype(hdr["nbits"])
    nsamp = (os.path.getsize(src) - hsize) // (np.dtype(dtype).itemsize * nifs * nch)
    mm = np.memmap(src, dtype=dtype, mode="r", offset=hsize, shape=(nsamp, nifs, nch))
    log.info("slicing %s: %d samples x %d chans -> %d output file(s)", os.path.basename(src), nsamp, nch, len(jobs))

    outs = []   # (dst, tmp, fileobj, i0, i1)
    try:
        for dst, (i0, i1) in jobs.items():
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if (i0, i1) == (0, nch):
                if os.path.exists(dst):
                    os.unlink(dst)
                try:
                    os.link(src, dst)
                except OSError:
                    import shutil
                    shutil.copyfile(src, dst)
                log.debug("%s: full band, linked/copied", os.path.basename(dst))
                continue
            new = dict(hdr)
            new["nchans"] = i1 - i0
            new["fch1"] = hdr["fch1"] + hdr["foff"] * i0
            if "nsamples" in new:
                new["nsamples"] = nsamp
            tmp = dst + ".tmp"
            f = open(tmp, "wb")
            write_header(f, new, order)
            outs.append((dst, tmp, f, i0, i1))
            log.debug("%s: channels %d-%d, fch1 %.3f MHz", os.path.basename(dst), i0, i1 - 1, new["fch1"])
        for s in range(0, nsamp, chunk_samples):
            block = mm[s:s + chunk_samples]
            for _, _, f, i0, i1 in outs:
                f.write(np.ascontiguousarray(block[:, :, i0:i1]).tobytes())
    finally:
        del mm
        for _, _, f, _, _ in outs:
            f.close()
    for dst, tmp, _, _, _ in outs:
        os.replace(tmp, dst)
    mb = sum(os.path.getsize(d) for d in jobs if os.path.exists(d)) / 1e6
    log.info("slicing done in %.1f s (%.0f MB written)", time.monotonic() - t0, mb)
