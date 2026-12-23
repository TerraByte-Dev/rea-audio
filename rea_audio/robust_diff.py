"""What is in A that is not in B, when B's background is not a sample-exact copy.

The exact diff (difference.py) subtracts waveforms. That is the right evidence when both files come from one
render. It falls apart as soon as the shared part was played or rendered again: clock drift, a loop re-played
with slightly different timing or velocities, noise that is never the same twice, another EQ or level, a codec.
Every sample then differs and the whole background stays audible.

This method compares *what sounds where* instead of the samples themselves.

1. Time map. Onset envelopes are cross-correlated, first over the whole file and then in 3-second windows
   that follow each other. That gives a lag curve that follows drift, tempo wander and small edits.
   B is resampled onto A's clock, so the two can be switched in sync.
2. Level and EQ. A per-bin gain curve, the median over active frames, matches B's spectrum to A's.
   A slow per-frame gain follows fades and mix moves. Medians keep the added part from biasing either one.
3. Tolerance. B's matched magnitude is max-filtered across ±2 bins and ±3 frames (±17 ms), so a hit that
   lands a little early or late, or a slightly detuned partial, still covers A.
4. Mask. Anything in A louder than that covered B is kept (a Wiener-style soft mask, median-smoothed
   against musical noise) and resynthesized with A's own phase. The reverse direction gives what is only in B.

What it cannot do: separate two different songs, or find a part that sits in exactly the same frequencies and
moments as something B also has. The result is an estimate. Musical noise and lost low-level detail are
normal. Check it by ear and keep the exact diff as the evidence when the files really are one render.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from scipy import ndimage, signal

from .util import SR

N_FFT, HOP = 2048, 256
ENV_HOP = 128                      # onset envelope hop: 2.9 ms
WINDOW_S, STEP_S, SEARCH_S = 3.0, 0.5, 0.12
SMOOTH = (3, 5)                    # bins x frames averaged before comparing
TIGHT = {"bins": 1, "frames": 1, "smooth": (1, 3)}   # after the linear fit B lines up cell by cell


def _mono(x: np.ndarray) -> np.ndarray:
    return x.mean(1) if x.ndim == 2 else x


def onset_env(x: np.ndarray) -> np.ndarray:
    """Positive log-spectral flux at ENV_HOP, summed over bands, mean-removed."""
    f, t, z = signal.stft(_mono(x), SR, nperseg=1024, noverlap=1024 - ENV_HOP, boundary=None, padded=False)
    mag = np.log1p(100 * np.abs(z))
    flux = np.maximum(0, np.diff(mag, axis=1)).sum(0)
    flux = np.concatenate([[0], flux])
    return (flux - flux.mean()) / (flux.std() + 1e-9)


def _xcorr_peak(a: np.ndarray, b: np.ndarray, lo: int, hi: int) -> tuple[float, float]:
    """Lag (in envelope frames, b relative to a) in [lo, hi] maximizing correlation; parabolic refine."""
    c = signal.correlate(b, a, mode="full", method="fft")
    zero = len(a) - 1
    lo, hi = max(lo, -zero), min(hi, len(b) - 1)
    seg = c[zero + lo: zero + hi + 1]
    if not len(seg):
        return 0.0, 0.0
    k = int(np.argmax(seg))
    frac = 0.0
    if 0 < k < len(seg) - 1:
        y0, y1, y2 = seg[k - 1], seg[k], seg[k + 1]
        den = y0 - 2 * y1 + y2
        frac = 0.5 * (y0 - y2) / den if den else 0.0
    norm = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b))) or 1.0
    return lo + k + frac, float(seg[k] / norm)


def _refine(a: np.ndarray, b: np.ndarray, lag: float, start: int = 0, length: int | None = None,
            span: int = 1024) -> float:
    """Sample-accurate lag near an envelope estimate, read from the most energetic second of A[start:start+length],
    when the waveforms really do share a signal there: the same render, a codec of it, or the same render
    through another room, mic or EQ. Whitened cross-correlation (GCC-PHAT) peaks at the direct path even
    under reverb, where the onset envelope leans late by the room's energy. Otherwise the estimate stands."""
    x, y = _mono(a), _mono(b)
    end = len(x) if length is None else min(len(x), start + length)
    n = min(end - start, SR)
    if n < SR // 4:
        return lag
    step = max(1, (end - start - n) // 8)
    i = max(range(start, end - n + 1, step), key=lambda j: float(np.dot(x[j:j + n], x[j:j + n])))
    piece = x[i:i + n]
    lo = i + int(round(lag)) - span
    if lo < 0 or lo + n + 2 * span > len(y) or not piece.any():
        return lag
    region = y[lo:lo + n + 2 * span]
    m = 1 << int(np.ceil(np.log2(len(region) + n)))
    cross = np.fft.rfft(region, m) * np.conj(np.fft.rfft(piece * np.hanning(n), m))
    c = np.fft.irfft(cross / np.maximum(np.abs(cross), 1e-12), m)[: 2 * span + 1]
    k = int(np.argmax(np.abs(c)))
    floor = float(np.median(np.abs(c))) * 1.4826 + 1e-12
    if abs(c[k]) > 12 * floor:
        return float(lo + k - i)
    return lag


def time_map(a: np.ndarray, b: np.ndarray, *, offset: int | None = None) -> dict:
    """lag(t) in samples on A's clock: A's sample t corresponds to B's sample t + lag(t)."""
    ea, eb = onset_env(a), onset_env(b)
    if offset is None:
        bound = int(min(30 * SR, max(len(a), len(b))) / ENV_HOP)
        g, gconf = _xcorr_peak(ea, eb, -bound, bound)
        g = _refine(a, b, g * ENV_HOP) / ENV_HOP
    else:
        g, gconf = offset / ENV_HOP, 1.0
    w, step, search = int(WINDOW_S * SR / ENV_HOP), int(STEP_S * SR / ENV_HOP), int(SEARCH_S * SR / ENV_HOP)
    centers, lags, confs = [], [], []
    prev = g
    for s in range(0, max(1, len(ea) - w + 1), step):
        piece = ea[s:s + w]
        if piece.std() < 1e-6:
            continue
        start = s + int(math.floor(prev)) - search
        if start < 0 or start + w + 2 * search > len(eb):
            continue
        region = eb[start:start + w + 2 * search]
        c = signal.correlate(region, piece, mode="valid", method="fft")
        energy = np.convolve(region ** 2, np.ones(w), mode="valid")
        c = c / np.sqrt(np.maximum(energy * float(np.dot(piece, piece)), 1e-12))
        k = int(np.argmax(c))
        frac = 0.0
        if 0 < k < len(c) - 1:
            den = c[k - 1] - 2 * c[k] + c[k + 1]
            frac = 0.5 * (c[k - 1] - c[k + 1]) / den if den else 0.0
        lag, conf = start + k + frac - s, float(c[k])
        if conf > 0.25 and 0 < k < len(c) - 1:
            centers.append(s + w / 2)
            lags.append(lag)
            confs.append(conf)
            prev = 0.5 * prev + 0.5 * lag
    if len(lags) >= 3:
        lags_s = ndimage.median_filter(np.array(lags), size=5, mode="nearest")
    elif lags:
        lags_s = np.array(lags)
    else:
        centers, lags_s, confs = [len(ea) / 2], np.array([g]), [gconf]
    centers = np.array(centers) * ENV_HOP
    lags_s = lags_s * ENV_HOP
    refined = 0
    if len(lags_s) and offset is None:
        half = int(WINDOW_S * SR / 2)
        new = np.array([_refine(a, b, l, int(c) - half, 2 * half) for c, l in zip(centers, lags_s)])
        refined = int(np.sum(new != lags_s))
        lags_s = new
    t = np.arange(len(a))
    lag = np.interp(t, centers, lags_s)
    if len(centers) >= 2:          # extrapolate the end drift linearly instead of holding it flat
        p = np.polyfit(centers, lags_s, 1)
        lag[t < centers[0]] = np.polyval(p, t[t < centers[0]]) - np.polyval(p, centers[0]) + lags_s[0]
        lag[t > centers[-1]] = np.polyval(p, t[t > centers[-1]]) - np.polyval(p, centers[-1]) + lags_s[-1]
    drift_ppm = float(np.polyfit(centers, lags_s, 1)[0] * 1e6) if len(centers) >= 2 else 0.0
    if refined:                    # sample-exact windows outrank the envelope's first guess
        g = float(np.median(lags_s)) / ENV_HOP
    return {"lag": lag, "global_offset_samples": int(round(g * ENV_HOP)), "global_confidence": round(gconf, 3),
            "windows": len(confs), "median_confidence": round(float(np.median(confs)), 3) if confs else 0.0,
            "drift_ppm": round(drift_ppm, 1), "sample_exact_windows": refined,
            "lag_range_ms": [round(float(lags_s.min()) / SR * 1000, 2), round(float(lags_s.max()) / SR * 1000, 2)]}


def warp(b: np.ndarray, lag: np.ndarray) -> np.ndarray:
    """B resampled onto A's clock (zeros where A's time has no B)."""
    pos = np.arange(len(lag)) + lag
    xp = np.arange(len(b))
    chans = b if b.ndim == 2 else b[:, None]
    out = np.stack([np.interp(pos, xp, chans[:, c], left=0.0, right=0.0) for c in range(chans.shape[1])], 1)
    return out.astype(np.float32) if b.ndim == 2 else out[:, 0].astype(np.float32)


def _stft(x: np.ndarray) -> np.ndarray:
    """(channels, bins, frames)"""
    chans = x if x.ndim == 2 else x[:, None]
    return np.stack([signal.stft(chans[:, c], SR, nperseg=N_FFT, noverlap=N_FFT - HOP)[2] for c in range(chans.shape[1])])


def _stft_follow(b: np.ndarray, lag: np.ndarray, frames: int) -> np.ndarray:
    """B's STFT on A's frame grid, each frame read at B's matching position (rounded to a sample). Same
    framing and scaling as scipy.signal.stft, so at zero lag it equals _stft(b). Reading frames instead of
    resampling the waveform keeps B's top octave intact (interpolation would dull it and fake a difference)."""
    chans = b if b.ndim == 2 else b[:, None]
    half = N_FFT // 2
    win = signal.get_window("hann", N_FFT)
    pad = half + int(np.abs(lag).max()) + N_FFT
    xp = np.pad(chans, ((pad, pad), (0, 0)))
    centers = np.arange(frames) * HOP
    at = np.clip(centers, 0, len(lag) - 1)
    starts = centers + np.round(lag[at]).astype(int) - half + pad
    starts = np.clip(starts, 0, len(xp) - N_FFT)
    idx = starts[:, None] + np.arange(N_FFT)[None, :]
    out = []
    for c in range(chans.shape[1]):
        seg = xp[idx, c] * win[None, :]
        out.append(np.fft.rfft(seg, axis=1).T / win.sum())
    return np.stack(out)


def _istft(z: np.ndarray, n: int) -> np.ndarray:
    out = np.stack([signal.istft(z[c], SR, nperseg=N_FFT, noverlap=N_FFT - HOP)[1][:n] for c in range(z.shape[0])], 1)
    if len(out) < n:
        out = np.pad(out, ((0, n - len(out)), (0, 0)))
    return out.astype(np.float32)


def match(ma: np.ndarray, mb: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Per-bin EQ gain and slow per-frame gain that bring B's magnitude to A's (medians: an added part in A
    does not pull them)."""
    act = (mb > mb.max() * 1e-4) & (ma > ma.max() * 1e-4)
    ratio = np.where(act, ma / np.maximum(mb, 1e-12), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # silent bins have no ratio; they get 1
        eq = np.nanmedian(ratio, axis=1)
    eq = np.where(np.isfinite(eq), eq, 1.0)
    eq = np.exp(ndimage.median_filter(np.log(np.clip(eq, 1e-3, 1e3)), size=9, mode="nearest"))
    r2 = np.where(act, ma / np.maximum(mb * eq[:, None], 1e-12), np.nan)
    with np.errstate(all="ignore"):
        frame = np.nanmedian(np.where(act.sum(0) > 8, r2, np.nan), axis=0)
    frame = np.where(np.isfinite(frame), frame, np.nan)
    idx = np.arange(len(frame))
    good = np.isfinite(frame)
    frame = np.interp(idx, idx[good], frame[good]) if good.any() else np.ones_like(frame, dtype=float)
    smooth = int(2.0 * SR / HOP) | 1
    frame = np.exp(ndimage.median_filter(np.log(np.clip(frame, 1e-3, 1e3)), size=smooth, mode="nearest"))
    f = np.fft.rfftfreq(N_FFT, 1 / SR)
    bands = [(0, 200), (200, 2000), (2000, 8000), (8000, SR / 2)]
    eq_db = {f"{lo:g}-{hi:g} Hz": round(float(20 * np.log10(np.median(eq[(f >= lo) & (f < hi)]))), 1) for lo, hi in bands}
    return eq, frame, {"eq_b_to_a_db": eq_db,
                       "level_b_to_a_db": [round(float(20 * np.log10(frame.min())), 1), round(float(20 * np.log10(frame.max())), 1)]}


def local_gain(ma: np.ndarray, mb: np.ndarray, *, bands: int = 16, frames: int = 5, limit_db: float = 6.0) -> np.ndarray:
    """A re-played part is never at the same level twice (a hit 2 dB harder, a note held longer). Per
    log-spaced band and frame, the median ratio over the band's bins follows those changes; a narrow
    added part (a voice's harmonics, one note) holds a minority of a band's bins and barely moves it."""
    nb = ma.shape[0]
    edges = np.unique(np.round(np.geomspace(4, nb, bands + 1)).astype(int))
    edges = np.concatenate([[0], edges])
    g = np.ones_like(ma)
    lim = 10 ** (limit_db / 20)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = ma / np.maximum(mb, 1e-12)
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi <= lo:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # an all-silent band column is fine
            band = np.nanmedian(np.where(mb[lo:hi] > 0, r[lo:hi], np.nan), axis=0)
        band = np.where(np.isfinite(band), band, 1.0)
        band = np.exp(ndimage.median_filter(np.log(np.clip(band, 1 / lim, lim)), size=frames, mode="nearest"))
        g[lo:hi] = band[None, :]
    return g


def linear_fit(a: np.ndarray, bw: np.ndarray) -> tuple[np.ndarray, dict]:
    """B on A's clock through the one linear filter per channel that best turns it into A: G = S_ab / S_bb
    from long Welch segments. A filter covers a fixed room, a mic or speaker, an EQ, a polarity flip and
    the blur of resampling, with phase, so what it explains cancels almost like an exact null. An added
    part in A is uncorrelated with B and does not bias S_ab. It cannot follow a new balance or a
    re-played part, so compare() keeps it only when it leaves less of A than the spectral match."""
    n = len(a)
    nper = int(min(65536, 2 ** int(np.floor(np.log2(max(n / 8, 4096))))))
    out = np.zeros_like(a, dtype=np.float32)
    win = signal.get_window("hann", nper)
    for c in range(a.shape[1]):
        _, sab = signal.csd(bw[:, c], a[:, c], SR, nperseg=nper)
        _, sbb = signal.welch(bw[:, c], SR, nperseg=nper)
        g = sab / np.maximum(sbb, sbb.max() * 1e-10)
        h = np.roll(np.fft.irfft(g, n=nper), nper // 2) * win
        out[:, c] = signal.fftconvolve(bw[:, c], h)[nper // 2: nper // 2 + n]
    res = float(np.sum((a.astype(np.float64) - out) ** 2) / (np.sum(a.astype(np.float64) ** 2) or 1.0))
    return out, {"filter_samples": nper, "residual_db": round(10 * math.log10(max(res, 1e-30)), 2)}


def masks(ma: np.ndarray, mb: np.ndarray, *, strength: float = 1.0, bins: int = 2, frames: int = 3,
          smooth: tuple[int, int] = SMOOTH):
    """Soft masks for 'only in A' and 'only in B'. Powers are averaged over a few cells first: a noise source
    rendered twice never has the same per-cell magnitudes, but its local average does, while a voice harmonic
    or a held note stays put for tens of milliseconds."""
    pa = ndimage.uniform_filter(ma ** 2, size=smooth, mode="nearest") if smooth else ma ** 2
    pb = ndimage.uniform_filter(mb ** 2, size=smooth, mode="nearest") if smooth else mb ** 2
    cover_b = ndimage.maximum_filter(pb, size=(2 * bins + 1, 2 * frames + 1), mode="nearest")
    cover_a = ndimage.maximum_filter(pa, size=(2 * bins + 1, 2 * frames + 1), mode="nearest")
    with np.errstate(divide="ignore", invalid="ignore"):
        only_a = np.clip(1 - strength * cover_b / np.maximum(pa, 1e-20), 0, 1)
        only_b = np.clip(1 - strength * cover_a / np.maximum(pb, 1e-20), 0, 1)
    only_a = ndimage.median_filter(only_a, size=(3, 5), mode="nearest")
    only_b = ndimage.median_filter(only_b, size=(3, 5), mode="nearest")
    return only_a, only_b


def compare(a: np.ndarray, b: np.ndarray, *, offset: int | None = None, strength: float = 1.0, local: bool = True,
            linear: bool = True, tm: dict | None = None) -> tuple[tuple, dict]:
    """((A, B on A's clock, only in A, only in B on A's clock), info)."""
    if min(len(a), len(b)) < SR or not all(np.isfinite(x).all() for x in (a, b)):
        raise ValueError("Use finite audio with at least one second in each input.")
    if not 0.25 <= strength <= 4:
        raise ValueError("--strength must be between 0.25 and 4.")
    tm = tm or time_map(a, b, offset=offset)
    bw = warp(b, tm["lag"])                 # for listening in sync, and the linear fit
    a2 = a if a.ndim == 2 else a[:, None]
    za = _stft(a)
    ma = np.sqrt((np.abs(za) ** 2).sum(0))

    def spectral(zb, tight=False):
        mb = np.sqrt((np.abs(zb) ** 2).sum(0))
        eq, frame, lvl = match(ma, mb)
        mbm = mb * eq[:, None] * frame[None, :]
        if local:
            mbm = mbm * local_gain(ma, mbm)
        oa, ob = masks(ma, mbm, strength=strength, **(TIGHT if tight else {}))
        return oa, ob, lvl

    n = len(a)
    zb_used = _stft_follow(b, tm["lag"], za.shape[2])
    only_a, only_b, lvl = spectral(zb_used)
    out_a = _istft(za * only_a[None], n)
    lin = {}
    if linear:
        bw2 = bw if bw.ndim == 2 else bw[:, None]
        y, fit = linear_fit(a2, bw2)
        zy = _stft(y if a.ndim == 2 else y[:, 0])
        la, _, _ = spectral(zy, tight=True)
        # a cell is only in A when neither explanation of B covers it: the filter covers what a fixed
        # room or EQ smears, the spectral match covers a new balance or a re-played part
        lin = {**fit, "cells_it_covers": round(float(((la < only_a - 0.5)).mean()), 4)}
        only_a = np.minimum(only_a, la)
        out_a = _istft(za * only_a[None], n)
    out_b = _istft(zb_used * only_b[None], n)
    covered = float((only_a > 0.5).mean())
    ea = float(np.sum(out_a.astype(np.float64) ** 2))
    tot = float(np.sum(a.astype(np.float64) ** 2)) or 1.0
    info = {"method": "robust", "strength": strength,
            "time_map": {k: v for k, v in tm.items() if k != "lag"},
            **lvl, "linear_fit": lin,
            "only_in_a_relative_db": round(10 * math.log10(ea / tot), 2) if ea > 0 else None,
            "only_in_a_cell_share": round(covered, 4)}
    warn = []
    if tm["median_confidence"] < 0.4:
        warn.append("The time map is uncertain (weak onset agreement). The backgrounds may differ too much, "
                    "or one file has long quiet stretches.")
    if ea / tot > 10 ** (-15 / 10):
        warn.append(f"'Only in A' holds {10 * math.log10(ea / tot):.1f} dB of A. Above about -15 dB the two files "
                    "probably do not share a background (another song, another arrangement); this method then "
                    "returns most of A.")
    if covered > 0.3:
        warn.append("Over 30% of A's time-frequency cells are 'only in A'. The two files may not share a background.")
    info["warnings"] = warn
    return (a.astype(np.float32), bw, out_a, out_b), info


def events(x: np.ndarray, top: int = 5, sr: int = SR) -> list[dict]:
    """The loudest 100 ms windows of a result, at least a second apart."""
    m = _mono(x).astype(np.float64)
    block = sr // 10
    p = np.add.reduceat(m * m, np.arange(0, len(m), block)) / block
    out = []
    for j in np.argsort(-p):
        if not p[j] or len(out) == top:
            break
        if all(abs(o["seconds_a"] - j / 10) >= 1 for o in out):
            out.append({"seconds_a": round(j / 10, 2), "rms_dbfs": round(10 * math.log10(p[j]), 1)})
    return out
