"""Burst plots for TransientX candidates.

For every (selected) candidate of a search one PNG is written next to the .cands file:
  left  : the burst in the SEARCHED SUBBAND  (frequency-summed profile + dedispersed waterfall)
  right : the burst in the FULL BAND         (same, with the subband's frequency range marked and
                                              the subband-only profile overlaid)
  below : basic information about the burst and the search.

The sub-band data are the converted subband filterbanks of the batch, the full-band data are the
per-file `*_full.fil` files, which are therefore kept until the batch is finished
(see run_convert).  Only short windows around each burst are read and dedispersed.
"""
from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

import numpy as np

from . import psrfits, rfi, sigproc
from .dm import K_DM

log = logging.getLogger(__name__)

# header-name -> canonical column name (used when the .cands file has a '# col col ...' line)
_ALIASES = [
    ("snr", r"^(snr|sn|s/n|s_n)$"),
    ("dm", r"^dm$"),
    ("width", r"^(w|width|boxcar)$"),
    ("time", r"^(t|time|toa|tcand|time_s|t_s)$"),
    ("sample", r"^(sample|samp|isamp|idx_sample)$"),
    ("mjd", r"^mjd$"),
]


# ---- candidate files -------------------------------------------------------------
def _isnum(tok: str) -> bool:
    try:
        float(tok)
        return True
    except ValueError:
        return False


def _canon(tok: str) -> str:
    t = tok.strip().lower().replace("(", "_").replace(")", "")
    for key, pat in _ALIASES:
        if re.match(pat, t):
            return key
    return "-"


_NUMERIC = {"snr", "dm", "time", "sample", "mjd", "width", "width_ms", "width_s", "width_samples", "log2width"}


def parse_candfile(path, columns=None) -> list[dict]:
    """Read a whitespace/tab-separated candidate file (e.g. TransientX `*_replot.cands`).

    `columns`: one name per column, in order; "-" skips a column. Numeric names: snr, dm, mjd,
    time, sample, width (+ width_ms | width_s | width_samples | log2width). Any other name keeps
    the text (e.g. beam, cand, png, fil). With no `columns`, a '#' header line is used if present.
    """
    rows, header = [], None
    with open(path, errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                toks = s.lstrip("#").split()
                if toks and not _isnum(toks[0]) and header is None:
                    header = [_canon(t) for t in toks]
                continue
            rows.append(s.split())
    cols = list(columns) if columns else header
    if not cols:
        raise ValueError(f"{path}: cannot tell what the columns are - set [burstplot] cand_columns "
                         f"(see `uwlsub cands FILE`)")
    out = []
    for i, toks in enumerate(rows):
        d = {"index": i}
        for name, tok in zip(cols, toks):
            if name in ("-", ""):
                continue
            if name in _NUMERIC:
                try:
                    d[name] = float(tok)
                except ValueError:
                    raise ValueError(f"{path}: line {i + 1}: column '{name}' is {tok!r}, not a number - "
                                     f"check [burstplot] cand_columns against the file (`uwlsub cands FILE`)")
            else:
                d[name] = tok
        out.append(d)
    if out:
        miss = [k for k in ("snr", "dm") if k not in out[0]]
        if miss or not any(k in out[0] for k in ("time", "sample", "mjd")):
            raise ValueError(f"{path}: columns {cols} lack snr/dm and/or a time column (time | sample | mjd)")
    return out


def cand_values(d: dict, bc: dict, tsamp: float, mjd0: float):
    """-> (t_s since the start of the batch, width_s, snr, dm)"""
    if "time" in d:
        t = d["time"] * (1e-3 if bc["time_unit"] == "ms" else 1.0)
    elif "sample" in d:
        t = d["sample"] * tsamp
    else:
        t = (d["mjd"] - mjd0) * 86400.0
    if "width_ms" in d:
        w = d["width_ms"] * 1e-3
    elif "width_s" in d:
        w = d["width_s"]
    elif "width_samples" in d:
        w = d["width_samples"] * tsamp
    elif "log2width" in d:
        w = (2 ** d["log2width"]) * tsamp
    elif "width" in d:
        u = bc["width_unit"]
        w = {"ms": d["width"] * 1e-3, "s": d["width"], "samples": d["width"] * tsamp,
             "log2": (2 ** d["width"]) * tsamp}[u]
    else:
        w = 1e-3
    return t, max(w, tsamp), d["snr"], d["dm"]


# ---- data access -------------------------------------------------------------------
class FilSet:
    """Consecutive filterbank files handled as one continuous stream (sample 0 = first sample of file 0)."""

    def __init__(self, paths):
        self.paths = [str(p) for p in paths]
        if not self.paths:
            raise ValueError("no filterbank files")
        self.hdr, _, _ = sigproc.read_header(self.paths[0])
        self.nch = self.hdr["nchans"]
        self.nifs = self.hdr.get("nifs", 1)
        self.tsamp = self.hdr["tsamp"]
        self.dtype = sigproc._dtype(self.hdr["nbits"])
        self.hs, self.n = [], []
        for p in self.paths:
            h, _, hs = sigproc.read_header(p)
            if h["nchans"] != self.nch or abs(h["tsamp"] - self.tsamp) > 1e-12:
                raise ValueError(f"{p}: channelisation differs from {self.paths[0]}")
            self.hs.append(hs)
            self.n.append(sigproc.nsamples(p))
        self.cum = np.r_[0, np.cumsum(self.n)]
        self.freqs = self.hdr["fch1"] + self.hdr["foff"] * np.arange(self.nch)

    @property
    def nsamp(self) -> int:
        return int(self.cum[-1])

    def read(self, s0: int, n: int) -> np.ndarray:
        """Samples [s0, s0+n) as (n, nch); anything outside the data is zero."""
        out = np.zeros((n, self.nch), self.dtype)
        for i, p in enumerate(self.paths):
            a, b = max(s0, int(self.cum[i])), min(s0 + n, int(self.cum[i + 1]))
            if b <= a:
                continue
            mm = np.memmap(p, dtype=self.dtype, mode="r", offset=self.hs[i],
                           shape=(self.n[i], self.nifs, self.nch))
            out[a - s0:b - s0] = mm[a - int(self.cum[i]):b - int(self.cum[i]), 0, :]
            del mm
        return out


def dedisperse(data, freqs, dm, tsamp, f_ref, s_start, nt, tsc, mask, edges, block=64):
    """Incoherent dedispersion of `data` (N, nch) to f_ref, summarised as (nt, ngroups).

    Output bin j covers samples [s_start + j*tsc, s_start + (j+1)*tsc) at f_ref; every channel is
    read at its own dispersion shift. Channels are normalised (median/MAD over the span), masked
    channels are ignored, channels are averaged into groups given by `edges` (channel indices).
    """
    N, nch = data.shape
    ng = len(edges) - 1
    out = np.zeros((nt, ng), np.float32)
    cnt = np.zeros(ng)
    sub = data[::max(1, N // 4000)].astype(np.float32)
    med = np.median(sub, axis=0)
    mad = 1.4826 * np.median(np.abs(sub - med), axis=0)
    # Quantised data (e.g. 2-bit: values 0..3) often has >50% of the samples on ONE level, which makes
    # the MAD exactly 0. Use mean/std for such channels instead of dropping them.
    ctr = np.where(mad > 0, med, sub.mean(axis=0))
    scl = np.where(mad > 0, mad, sub.std(axis=0))
    shifts = np.rint(K_DM * dm * (freqs ** -2.0 - f_ref ** -2.0) / tsamp).astype(np.int64)
    gid = np.searchsorted(edges, np.arange(nch), side="right") - 1
    L = nt * tsc
    for c0 in range(0, nch, block):
        use = [i for i in range(c0, min(nch, c0 + block)) if not mask[i] and scl[i] > 0]
        if not use:
            continue
        a = s_start + shifts[use]
        lo, hi = int(a.min()), int(a.max()) + L
        v0, v1 = max(lo, 0), min(hi, N)
        blk = np.zeros((len(use), hi - lo), np.float32)          # zeros outside the data
        if v1 > v0:
            blk[:, v0 - lo:v1 - lo] = ((data[v0:v1][:, use].astype(np.float32) - ctr[use]) / scl[use]).T
        for k, i in enumerate(use):
            seg = blk[k, a[k] - lo:a[k] - lo + L]
            if tsc > 1:
                seg = seg.reshape(nt, tsc).mean(1)
            out[:, gid[i]] += seg
            cnt[gid[i]] += 1
    good = cnt > 0
    out[:, good] /= cnt[good]
    out[:, ~good] = np.nan
    return out


def _robust_snr(p):
    p = np.asarray(p, float)
    med = np.nanmedian(p)
    sig = 1.4826 * np.nanmedian(np.abs(p - med))
    return (p - med) / (sig if sig > 0 else 1.0)


def _channel_mask(cfg, files, freqs) -> np.ndarray:
    """Channels flagged as RFI (from the sidecars written at conversion), on the grid of `freqs`."""
    mask = np.zeros(len(freqs), bool)
    if not cfg.d["zap"]["enabled"]:
        return mask
    docs = [json.loads(p.read_text()) for p in (rfi.zap_path(cfg, f) for f in files) if p.exists()]
    if not docs:
        return mask
    ref = docs[0]
    count = np.zeros(ref["nchans"], int)
    for d in docs:
        if d["nchans"] == ref["nchans"]:
            count[np.asarray(d["bad"], int)] += 1
    bad = count >= max(1, min(int(cfg.d["zap"]["min_files"]), len(docs)))
    idx = np.clip(np.rint((freqs - ref["fch1"]) / ref["foff"]).astype(int), 0, ref["nchans"] - 1)
    return bad[idx]


def _edges(nch, ng):
    ng = max(1, min(ng, nch))
    return np.linspace(0, nch, ng + 1).round().astype(int)


# ---- one candidate -----------------------------------------------------------------
def _panel(fs, mask, dm, f_ref, t_pk, span, bc, ngroups):
    """Dedispersed waterfall of a FilSet around the peak time t_pk (arrival at f_ref)."""
    ts = fs.tsamp
    nt = int(bc["ntime"])
    tsc = max(1, int(round(span / ts / nt)))
    nt = max(8, int(span / (ts * tsc)))
    delay = K_DM * dm * (fs.freqs.min() ** -2.0 - f_ref ** -2.0)
    s_start = int(round(t_pk / ts)) - (nt * tsc) // 2
    lead = min(0, int(np.floor(K_DM * dm * (fs.freqs.max() ** -2.0 - f_ref ** -2.0) / ts)))
    s0 = s_start + lead
    n = nt * tsc + int(np.ceil(delay / ts)) - lead + 2
    data = fs.read(s0, n)
    edges = _edges(fs.nch, ngroups)
    wf = dedisperse(data, fs.freqs, dm, ts, f_ref, s_start - s0, nt, tsc, mask, edges)
    gfreq = np.array([fs.freqs[edges[g]:edges[g + 1]].mean() for g in range(len(edges) - 1)])
    t_ms = ((np.arange(nt) + 0.5) * tsc * ts - nt * tsc * ts / 2) * 1e3
    return wf, gfreq, t_ms, tsc


def plot_candidate(cfg, bc, files, sb, sub_set, full_set, cand, outpng, ctx):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts = sub_set.tsamp
    mjd0 = float(sub_set.hdr["tstart"])               # time origin = start of the filterbank TransientX read
    t_c, width, snr, dm = cand_values(cand, bc, ts, mjd0)
    fs_ = sub_set.freqs
    f_top, f_bot = float(fs_.max()), float(fs_.min())
    delay = K_DM * dm * (f_bot ** -2.0 - f_top ** -2.0)              # dispersion delay across the subband
    ref = bc["time_reference"]

    # 1. locate the burst (dedispersed, boxcar-smoothed peak) in the subband data
    search = float(bc["search_ms"]) * 1e-3
    if ref == "auto":     # the candidate time may refer to any frequency of the subband: look at all of them
        lo, hi = t_c - delay - search, t_c + search
        t_pred = None
    else:
        f0 = {"top": f_top, "center": float(fs_.mean()), "bottom": f_bot}[ref]
        t_pred = t_c + K_DM * dm * (f_top ** -2.0 - f0 ** -2.0)      # expected arrival at the subband top
        lo, hi = t_pred - search, t_pred + search
    ns = max(8, int((hi - lo) / ts))
    s_start = int(round(lo / ts))
    data = sub_set.read(s_start, ns + int(np.ceil(delay / ts)) + 2)
    sub_mask = _channel_mask(cfg, files, fs_)
    prof = dedisperse(data, fs_, dm, ts, f_top, 0, ns, 1, sub_mask, np.array([0, sub_set.nch]))[:, 0]
    if not np.isfinite(prof).any():
        raise ValueError("no usable channels in the subband data around the candidate time "
                         "(all masked or constant, or the time is outside the data)")
    w = max(1, int(round(width / ts)))
    sm = np.convolve(_robust_snr(prof), np.ones(w) / np.sqrt(w), mode="same")
    j = int(np.nanargmax(sm)) if np.isfinite(sm).any() else ns // 2
    t_pk = (s_start + j) * ts                                        # arrival time at the subband top
    offset_ms = (t_pk - t_pred) * 1e3 if t_pred is not None else float("nan")
    inv = f_top ** -2.0 + (t_c - t_pk) / (K_DM * dm)                 # frequency the candidate time refers to
    f_ref_inferred = inv ** -0.5 if inv > 0 else float("nan")

    span = max(float(bc["window_ms"]) * 1e-3, 40 * width)
    wf_s, g_s, tms, tsc_s = _panel(sub_set, sub_mask, dm, f_top, t_pk, span, bc, bc["nchan_sub"])

    wf_f = None
    if full_set is not None:
        ff_top = float(full_set.freqs.max())
        t_pk_full = t_pk + K_DM * dm * (ff_top ** -2.0 - f_top ** -2.0)
        full_mask = _channel_mask(cfg, files, full_set.freqs)
        wf_f, g_f, tms_f, tsc_f = _panel(full_set, full_mask, dm, ff_top, t_pk_full, span, bc, bc["nchan_full"])

    # ---- figure ----
    fig = plt.figure(figsize=(12, 8.6), dpi=int(bc["dpi"]))
    gs = fig.add_gridspec(2, 1, height_ratios=[4.6, 1.5], hspace=0.22,
                          left=0.07, right=0.98, top=0.93, bottom=0.02)
    gp = gs[0].subgridspec(2, 2, height_ratios=[1.0, 3.3], hspace=0.07, wspace=0.22)
    ax_p1 = fig.add_subplot(gp[0, 0])
    ax_w1 = fig.add_subplot(gp[1, 0], sharex=ax_p1)
    ax_p2 = fig.add_subplot(gp[0, 1])
    ax_w2 = fig.add_subplot(gp[1, 1], sharex=ax_p2)
    ax_t = fig.add_subplot(gs[1])
    ax_t.axis("off")

    def draw(ax_p, ax_w, wf, gfreq, t_ms, prof_extra=None, title=""):
        p = np.nanmean(wf, axis=1)
        p = _robust_snr(p)
        ax_p.plot(t_ms, p, color="k", lw=0.8)
        if prof_extra is not None:
            ax_p.plot(t_ms, _robust_snr(prof_extra), color="tab:red", lw=0.8, label="subband only")
            ax_p.legend(loc="upper right", fontsize=7, frameon=False)
        ax_p.axvline(0, color="tab:blue", lw=0.5, ls=":")
        ax_p.set_ylabel("S/N")
        ax_p.set_title(title, fontsize=10)
        ax_p.tick_params(labelbottom=False)
        fin = wf[np.isfinite(wf)]
        vmin, vmax = (np.percentile(fin, 1), np.percentile(fin, 99.7)) if fin.size else (-1, 1)
        df = abs(gfreq[1] - gfreq[0]) / 2 if len(gfreq) > 1 else 1.0
        origin = "upper" if sub_set.hdr["foff"] < 0 else "lower"
        ax_w.imshow(np.nan_to_num(wf.T), aspect="auto", origin=origin, cmap="viridis", vmin=vmin, vmax=vmax,
                    interpolation="nearest",
                    extent=[t_ms[0], t_ms[-1], gfreq.min() - df, gfreq.max() + df])
        ax_w.set_xlabel("time relative to the burst peak [ms]")
        ax_w.set_ylabel("frequency [MHz]")

    sb_lo, sb_hi = f_bot - abs(sub_set.hdr["foff"]) / 2, f_top + abs(sub_set.hdr["foff"]) / 2
    draw(ax_p1, ax_w1, wf_s, g_s, tms, title=f"subband {sb['name']}  ({sb_lo:.0f}-{sb_hi:.0f} MHz)")
    if wf_f is not None:
        in_sb = (g_f >= sb_lo) & (g_f <= sb_hi)
        extra = np.nanmean(wf_f[:, in_sb], axis=1) if in_sb.any() else None
        draw(ax_p2, ax_w2, wf_f, g_f, tms_f, prof_extra=extra,
             title=f"full band  ({full_set.freqs.min():.0f}-{full_set.freqs.max():.0f} MHz)")
        for y in (sb_lo, sb_hi):
            ax_w2.axhline(y, color="red", lw=1.2)
        ax_w2.axhspan(sb_lo, sb_hi, color="red", alpha=0.07)
        ax_w2.text(0.01, 0.98, f"{sb['name']}", color="red", transform=ax_w2.transAxes, va="top",
                   ha="left", fontsize=9, bbox=dict(facecolor="white", alpha=0.6, lw=0, pad=1.5))
    else:
        for a in (ax_p2, ax_w2):
            a.axis("off")
        ax_p2.text(0.5, 0.5, "full-band data not available\n(file removed or burstplot not enabled\n"
                   "when this file was converted)", ha="center", va="center", transform=ax_p2.transAxes)

    mjd = mjd0 + t_pk / 86400.0
    utc = psrfits.mjd_to_datetime(mjd).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    left = [
        ("Source", ctx["source"]), ("Batch", ctx["batch"]),
        ("Subband", f"{sb['name']}  {sb_lo:.1f}-{sb_hi:.1f} MHz  ({sub_set.nch} ch)"),
        ("Candidate", f"#{cand['index']} in {ctx['candfile']}"),
        ("DM step", ctx["dmstep"]),
    ]
    right = [
        ("S/N (TransientX)", f"{snr:.1f}"), ("DM", f"{dm:.2f} pc cm$^{{-3}}$"),
        ("Width", f"{width * 1e3:.3f} ms"),
        ("Peak time", f"{utc} UTC  (MJD {mjd:.8f} at {f_top:.0f} MHz)"),
        ("Candidate time refers to", f"~{f_ref_inferred:.0f} MHz (inferred from the burst peak)"
         if t_pred is None else f"{ref} of subband; peak is {offset_ms:+.1f} ms from it (~{f_ref_inferred:.0f} MHz inferred)"),
        ("Dispersion delay", f"{delay * 1e3:.0f} ms across subband"),
        ("RFI channels masked", f"{int(sub_mask.sum())}/{sub_set.nch} in subband"),
    ]
    for x, items in ((0.0, left), (0.42, right)):
        for k, (a, b) in enumerate(items):
            ax_t.text(x, 0.95 - k * 0.14, f"{a}:", fontsize=9, weight="bold", transform=ax_t.transAxes, va="top")
            ax_t.text(x + 0.16, 0.95 - k * 0.14, str(b), fontsize=9, transform=ax_t.transAxes, va="top")
    fig.suptitle(f"{ctx['source']}  {ctx['batch']}/{sb['name']}  cand #{cand['index']}   "
                 f"S/N {snr:.1f}  DM {dm:.1f}", fontsize=12, y=0.985)
    fig.savefig(outpng)
    plt.close(fig)
    return {"offset_ms": offset_ms, "f_ref_inferred": f_ref_inferred, "t_peak": t_pk, "snr": snr, "dm": dm}


def _png_name(candfile: Path, cand: dict) -> str:
    """Name after replot's own PNG (..._01_01_replot.png -> ..._01_01_burst.png) when the file lists it."""
    p = cand.get("png")
    if p and p.lower().endswith(".png"):
        stem = Path(p).name[:-4]
        return (stem[:-len("_replot")] if stem.endswith("_replot") else stem) + "_burst.png"
    return f"{candfile.stem}_c{cand['index']:04d}_burst.png"


# ---- all candidates of one search step -----------------------------------------------
def plot_candfiles(cfg, files, b, sb, sub_fils, outdir: Path, prefix: str, kw: dict, step_note: str):
    """Plot the candidates of every .cands file of this search step. Returns (n_ok, [failures])."""
    bc = cfg.d["burstplot"]
    candfiles = sorted(outdir.glob(bc["cand_glob"].format(**kw)))
    if not candfiles:
        return 0, []
    sub_set = FilSet(sub_fils)
    fulls = [cfg.file_dir(f) / f"{f['utc_start']}_full.fil" for f in files]
    full_set = FilSet(fulls) if all(p.exists() for p in fulls) else None
    if full_set is None:
        log.warning("full-band files missing for batch %s: plotting the subband view only", b["tag"])
    ok, fails = 0, []
    for cf in candfiles:
        try:
            cands = parse_candfile(cf, bc["cand_columns"])
        except ValueError as e:                       # wrong/unknown format: report, do not crash the search
            fails.append(str(e))
            log.error("%s", e)
            continue
        cands = [c for c in cands if c["snr"] >= bc["snr_min"]]
        cands.sort(key=lambda c: -c["snr"])
        if int(bc["max_per_candfile"]) > 0:
            cands = cands[:int(bc["max_per_candfile"])]
        t0 = time.monotonic()
        ctx = {"source": b["source"], "batch": b["tag"], "candfile": cf.name, "dmstep": step_note}
        for c in cands:
            png = cf.with_name(_png_name(cf, c))
            try:
                plot_candidate(cfg, bc, files, sb, sub_set, full_set, c, png, ctx)
                ok += 1
            except Exception as e:  # noqa: BLE001
                fails.append(f"{cf.name} #{c['index']}: {type(e).__name__}: {e}")
                log.warning("burst plot failed for %s #%d: %s", cf.name, c["index"], e,
                            exc_info=log.isEnabledFor(logging.DEBUG))
        log.info("burst plots for %s: %d candidate(s) plotted in %.0f s", cf.name, len(cands), time.monotonic() - t0)
    return ok, fails
