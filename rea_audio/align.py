"""rea-audio align: put takes of the same part on one clock, without changing their pitch.

Two takes of a vocal, a guitar part played twice, a live and a studio version: they never line up sample for
sample, and the gap is not one offset but a tempo that wanders. `align` finds where each moment of a take sits in
the reference and writes the take back out on the reference's clock.

1. Features, every 5.8 ms: chroma (which notes sound), the shape of a 40-band log-mel spectrum (what timbre
   sounds), an onset curve (where things start) and loudness against the file's own median.
2. Multi-resolution DTW (the method of synctoolbox and Mueller's MrMsDTW, written here without its code): a full
   dynamic-time-warping path on frames 16 to 64 times coarser, then the same search again at each finer level
   only inside a band around the coarser path. Memory and time grow with the length of the file, not its square.
3. The path becomes a smooth, never-backwards time map, sharpened at each onset of the reference by a local
   cross-correlation of onset curves (+-25 ms).
4. Warp: a phase vocoder reads the take at the mapped positions, with identity phase locking (Laroche and
   Dolson) and a phase reset at the take's own onsets, so attacks stay sharp and pitch does not move. Where the
   map is a pure shift the output is the input moved, sample for sample.

    rea-audio align lead.wav take2.wav take3.wav -o aligned

Writes Aligned-<take>.wav for each take (same length as the reference), align.json with each time map
(100 points a second) and how far it bends, and ALIGN.md. `comp` builds on it.

What it cannot do: align material that is not the same part (a different arrangement, another melody), or
follow a take that leaves out or repeats whole sections without a cost: the path will stretch through them,
and the report flags stretches beyond 2x.
"""

from __future__ import annotations

import math
import tempfile
from itertools import pairwise
from pathlib import Path

import librosa
import numpy as np
from numba import njit
from scipy import ndimage, signal

from .util import SR, decode_native, publish_folder, resample, save_wav, write_json, write_text

HOP = 256                    # feature hop: 5.8 ms
NFFT = 2048
MAX_COARSE = 3000            # frames at the coarsest level (full DTW there)
RADIUS = 8                   # band half-width, in frames of the level being searched
PV_N, PV_H = 2048, 512       # phase vocoder frame and hop
QUIET = -35.0                # dB under the file's typical level: a rest
STEP_PENALTY = 1.0           # added to a non-diagonal DTW step: tempo changes must earn their keep
CHROMA_W = 0.5
MAP_RATE = 100               # time map points per second in align.json


# ------------------------------------------------------------------------------------------------ features
def features(x: np.ndarray) -> dict:
    """Per frame (hop 256): chroma (12), mel shape (40), onset strength and relative loudness."""
    m = x.mean(1) if x.ndim == 2 else x
    mag = np.abs(librosa.stft(m.astype(np.float32), n_fft=NFFT, hop_length=HOP, center=True))
    power = mag ** 2
    mel = librosa.feature.melspectrogram(S=power, sr=SR, n_mels=40, fmax=11000)
    logmel = 10 * np.log10(mel + 1e-10)
    chroma = librosa.feature.chroma_stft(S=power, sr=SR, tuning=0.0, norm=None)
    loud = 10 * np.log10(power.sum(0) + 1e-10)
    active = loud > np.percentile(loud, 95) - 50
    rel = loud - (np.median(loud[active]) if active.any() else 0.0)
    flux = np.maximum(np.diff(logmel, axis=1, prepend=logmel[:, :1]), 0).sum(0)
    flux = flux - ndimage.uniform_filter1d(flux, 40)        # a local mean of 0.23 s: only starts stand out
    onset = np.maximum(flux, 0)
    onset = onset / (np.percentile(onset, 99) + 1e-9)
    shape = logmel - logmel.mean(0, keepdims=True)
    return {"chroma": chroma.T, "shape": shape.T, "onset": np.minimum(onset, 2.0), "loud": rel,
            "frames": mag.shape[1]}


def _pool(f: dict, k: int) -> dict:
    """Average k frames into one (onset takes the max, so a start is not averaged away)."""
    if k == 1:
        return f
    n = f["frames"] // k
    if n < 2:
        raise ValueError("A file is too short to align (under a second)")

    def avg(a):
        return a[: n * k].reshape(n, k, *a.shape[1:]).mean(1)

    return {"chroma": avg(f["chroma"]), "shape": avg(f["shape"]),
            "onset": f["onset"][: n * k].reshape(n, k).max(1), "loud": avg(f["loud"]), "frames": n}


def _unit(a: np.ndarray) -> np.ndarray:
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)


def _prep(f: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    quiet = f["loud"] < QUIET
    chroma = _unit(f["chroma"])
    chroma[quiet] = 0.0                                     # silence has no notes
    return chroma.astype(np.float64), _unit(f["shape"]).astype(np.float64), \
        f["onset"].astype(np.float64), np.clip(f["loud"], -60, 20).astype(np.float64)


# ------------------------------------------------------------------------------------------------ DTW
@njit(cache=False)
def _cost(ca, sa, oa, la, cb, sb, ob, lb, i, j):
    c = 0.0
    na = 0.0
    nb = 0.0
    for k in range(ca.shape[1]):
        c += ca[i, k] * cb[j, k]
        na += ca[i, k] * ca[i, k]
        nb += cb[j, k] * cb[j, k]
    chroma = 1.0 - c if na > 0 and nb > 0 else (0.0 if na == 0 and nb == 0 else 0.6)
    s = 0.0
    for k in range(sa.shape[1]):
        s += sa[i, k] * sb[j, k]
    loud = min(abs(la[i] - lb[j]) / 20.0, 1.0)
    return CHROMA_W * chroma + (1.0 - s) + 0.8 * abs(oa[i] - ob[j]) + 0.5 * loud


@njit(cache=False)
def _banded_dtw(ca, sa, oa, la, cb, sb, ob, lb, lo, hi, pen):
    """DTW (steps (1,1) weight 2, (1,0) and (0,1) weight 1 plus pen unless both frames rest) over row i's
    columns lo[i]..hi[i]-1."""
    n = ca.shape[0]
    w = 0
    for i in range(n):
        w = max(w, hi[i] - lo[i])
    inf = 1e30
    d = np.full((n, w), inf)
    step = np.zeros((n, w), np.int8)
    for i in range(n):
        for jj in range(hi[i] - lo[i]):
            j = lo[i] + jj
            c = _cost(ca, sa, oa, la, cb, sb, ob, lb, i, j)
            p = pen if (la[i] > QUIET or lb[j] > QUIET) else 0.0       # rests absorb timing for free
            if i == 0 and j == 0:
                d[i, jj] = c
                continue
            best = inf
            st = 0
            if i > 0 and lo[i - 1] <= j - 1 < hi[i - 1]:
                v = d[i - 1, j - 1 - lo[i - 1]] + 2 * c
                if v < best:
                    best, st = v, 1
            if i > 0 and lo[i - 1] <= j < hi[i - 1]:
                v = d[i - 1, j - lo[i - 1]] + c + p
                if v < best:
                    best, st = v, 2
            if jj > 0:
                v = d[i, jj - 1] + c + p
                if v < best:
                    best, st = v, 3
            d[i, jj] = best
            step[i, jj] = st
    # backtrack from the last cell
    i, j = n - 1, hi[n - 1] - 1
    path = np.empty((n + cb.shape[0] + 1, 2), np.int64)
    k = 0
    while True:
        path[k, 0] = i
        path[k, 1] = j
        k += 1
        st = step[i, j - lo[i]]
        if st == 0:
            break
        if st == 1:
            i -= 1
            j -= 1
        elif st == 2:
            i -= 1
        else:
            j -= 1
    return path[:k][::-1], d[n - 1, hi[n - 1] - 1 - lo[n - 1]]


def _band(path: np.ndarray, n: int, m: int, k: int, r: int) -> tuple[np.ndarray, np.ndarray]:
    """Columns allowed at the next level (k times finer), for each of its n rows."""
    lo = np.full(n, m, np.int64)
    hi = np.zeros(n, np.int64)
    for i, j in path:
        a, b = i * k, min(n, (i + 1) * k)
        lo[a:b] = np.minimum(lo[a:b], j * k)
        hi[a:b] = np.maximum(hi[a:b], (j + 1) * k)
    lo[(path[-1, 0] + 1) * k:] = lo[min(n - 1, (path[-1, 0] + 1) * k - 1)]
    hi[(path[-1, 0] + 1) * k:] = m
    lo = np.clip(np.minimum.accumulate(lo[::-1])[::-1] - r, 0, m - 1)   # never backwards
    hi = np.clip(np.maximum.accumulate(hi) + r, 1, m)
    lo[0], hi[-1] = 0, m
    return lo, hi


def dtw_path(fa: dict, fb: dict) -> tuple[np.ndarray, list[int]]:
    """Frame path (ref frame, take frame) at the finest level, by multi-resolution DTW."""
    top = max(16, 4 ** math.ceil(math.log(max(fa["frames"], fb["frames"]) / MAX_COARSE, 4))) \
        if max(fa["frames"], fb["frames"]) > MAX_COARSE * 16 else 16
    levels = [top]
    while levels[-1] > 1:
        levels.append(max(1, levels[-1] // 4))
    path = None
    for li, k in enumerate(levels):
        a, b = _prep(_pool(fa, k)), _prep(_pool(fb, k))
        n, m = len(a[0]), len(b[0])
        if path is None:
            lo, hi = np.zeros(n, np.int64), np.full(n, m, np.int64)
        else:
            lo, hi = _band(path, n, m, levels[li - 1] // k, RADIUS)
        path, _ = _banded_dtw(*a, *b, lo, hi, STEP_PENALTY)
    return path, levels


# ------------------------------------------------------------------------------------------------ time map
def _xcorr_shift(ea: np.ndarray, eb: np.ndarray, ia: int, ib: int, half: int, search: int) -> tuple[float, float]:
    """Shift (frames) that best lines up eb around ib with ea around ia, and its normalized correlation."""
    if ia - half < 0 or ia + half > len(ea) or ib - half - search < 0 or ib + half + search > len(eb):
        return 0.0, 0.0
    piece = ea[ia - half:ia + half]
    region = eb[ib - half - search:ib + half + search]
    if piece.std() < 1e-9:
        return 0.0, 0.0
    c = signal.correlate(region - region.mean(), piece - piece.mean(), mode="valid")
    norm = np.sqrt(np.convolve((region - region.mean()) ** 2, np.ones(len(piece)), mode="valid")
                   * np.sum((piece - piece.mean()) ** 2)) + 1e-12
    c = c / norm
    k = int(np.argmax(c))
    frac = 0.0
    if 0 < k < len(c) - 1:
        den = c[k - 1] - 2 * c[k] + c[k + 1]
        frac = 0.5 * (c[k - 1] - c[k + 1]) / den if den else 0.0
    return k + frac - search, float(c[k])


def time_map(fa: dict, fb: dict, path: np.ndarray) -> np.ndarray:
    """For each reference frame, the take's frame (float), monotonic.

    The DTW path is exact at onsets but wanders inside held notes (any point of a decay costs about the same),
    so the map is drawn through anchors: each onset of the reference, placed by the raw path and sharpened by a
    local cross-correlation of the two onset curves (+-25 ms). Where onsets are more than a second apart the
    smoothed path fills in."""
    n = fa["frames"]
    j = np.zeros(n)
    cnt = np.zeros(n)
    np.add.at(j, path[:, 0], path[:, 1])
    np.add.at(cnt, path[:, 0], 1)
    raw = j / np.maximum(cnt, 1)
    smooth = ndimage.uniform_filter1d(ndimage.median_filter(raw, 9, mode="nearest"), 9, mode="nearest")
    ea, eb = fa["onset"], fb["onset"]
    peaks, _ = signal.find_peaks(ea, height=0.3, distance=int(0.08 * SR / HOP))
    pts, vals, shift = [], [], []
    for p in peaks:
        s, conf = _xcorr_shift(ea, eb, int(p), round(raw[p]), int(0.15 * SR / HOP), int(0.025 * SR / HOP) + 1)
        if conf > 0.5:
            pts.append(int(p))
            vals.append(round(raw[p]) + s)
            shift.append(round(raw[p]) + s - raw[p])
    pts, vals, shift = np.array(pts, int), np.array(vals, float), np.array(shift, float)
    if len(pts) >= 5:            # a correction its neighbours don't share is a wrong peak, not a timing detail
        keep = np.abs(shift - ndimage.median_filter(shift, 5, mode="nearest")) < 0.012 * SR / HOP
        pts, vals = pts[keep], vals[keep]
    gap = int(1.0 * SR / HOP)
    fill = []
    edges = np.concatenate([[0], pts, [n - 1]]) if len(pts) else np.array([0, n - 1])
    for a, b in pairwise(edges):
        if b - a > gap:                                   # long stretches without onsets follow the smoothed path
            fill.extend(range(a + gap // 2, b - gap // 4, gap // 4))
    fill = np.array(sorted(set(fill)), int)
    allp = np.concatenate([pts, fill])
    allv = np.concatenate([vals, smooth[fill]])
    if len(allp) < 2:
        return np.maximum.accumulate(np.clip(smooth, 0, fb["frames"] - 1))
    order = np.argsort(allp, kind="stable")
    allp, allv = allp[order], allv[order]
    jm = np.interp(np.arange(n), allp, allv)
    k = np.arange(n)
    jm[k < allp[0]] = allv[0] + (k[k < allp[0]] - allp[0])         # within a second of the ends: the reference's
    jm[k > allp[-1]] = allv[-1] + (k[k > allp[-1]] - allp[-1])     # pace (no onset there to say otherwise)
    return np.maximum.accumulate(np.clip(jm, 0, fb["frames"] - 1))


# ------------------------------------------------------------------------------------------------ warp
@njit(cache=False)
def _pv_phases(mag, ph0, ph1, reset):
    """Identity phase-locked vocoder phases. ph0/ph1: input phase at the read position and one hop later."""
    k, b = mag.shape
    out = np.empty((k, b))
    prev = ph0[0].copy()
    for f in range(k):
        cur = np.empty(b)
        if f == 0 or reset[f]:
            for i in range(b):
                cur[i] = ph0[f, i]
        else:
            # peaks of this frame carry the previous output phase forward by the input's advance
            peak = np.zeros(b, np.int64) - 1
            for i in range(1, b - 1):
                if mag[f, i] > mag[f, i - 1] and mag[f, i] >= mag[f, i + 1]:
                    peak[i] = i
            # each bin follows its nearest peak (regions split halfway between peaks)
            last = -1
            nearest = np.empty(b, np.int64)
            for i in range(b):
                if peak[i] >= 0:
                    last = i
                nearest[i] = last
            nxt = -1
            for i in range(b - 1, -1, -1):
                if peak[i] >= 0:
                    nxt = i
                if nxt >= 0 and (nearest[i] < 0 or nxt - i < i - nearest[i]):
                    nearest[i] = nxt
            for i in range(b):
                pk = nearest[i]
                if pk < 0:
                    cur[i] = prev[i] + (ph1[f - 1, i] - ph0[f - 1, i])
                    continue
                pk_phase = prev[pk] + (ph1[f - 1, pk] - ph0[f - 1, pk])
                cur[i] = pk_phase + (ph0[f, i] - ph0[f, pk])
        for i in range(b):
            out[f, i] = cur[i]
        prev = cur
    return out


def _frames_at(x: np.ndarray, pos: np.ndarray, win: np.ndarray) -> np.ndarray:
    size = len(win)
    pad = size + size // 4
    xp = np.pad(x, (pad, pad))
    starts = np.clip(np.round(pos).astype(np.int64) - size // 2 + pad, 0, len(xp) - size)
    return np.fft.rfft(xp[starts[:, None] + np.arange(size)[None, :]] * win[None, :], axis=1)


def warp(take: np.ndarray, sample_map: np.ndarray, onsets: np.ndarray | None = None, sr: int = SR) -> np.ndarray:
    """The take on the reference clock: output sample t plays the take at sample_map[t], pitch unchanged."""
    chans = take if take.ndim == 2 else take[:, None]
    n_out = len(sample_map)
    k = max(1, round(sr / 46050))                     # the same frame in seconds at 88.2/96 kHz
    size, hop = PV_N * k, PV_H * k
    win = signal.get_window("hann", size)
    centers = np.arange(0, n_out + hop, hop)
    pos = np.interp(centers, np.arange(n_out), sample_map)
    inside = (pos >= 0) & (pos <= len(chans) - 1)
    # a frame whose read step equals the hop is a pure shift: keep the take's own phase there
    step = np.diff(pos, prepend=pos[0] - hop)
    reset = np.zeros(len(pos), np.bool_)
    if onsets is not None and len(onsets):
        near = np.searchsorted(onsets, pos)
        lo = onsets[np.clip(near - 1, 0, len(onsets) - 1)]
        hi = onsets[np.clip(near, 0, len(onsets) - 1)]
        reset = (np.minimum(np.abs(pos - lo), np.abs(pos - hi)) < hop / 2)
    reset |= np.abs(step - hop) < 0.5
    out = np.zeros((n_out + size, chans.shape[1]))
    norm = np.zeros(n_out + size)
    mono = chans.mean(1)
    x0 = _frames_at(mono, pos, win)
    x1 = _frames_at(mono, pos + hop, win)
    ph = _pv_phases(np.abs(x0), np.angle(x0), np.angle(x1), reset)
    # one set of phases (from the mid) drives every channel: the stereo image holds
    rot = ph - np.angle(x0)
    for c in range(chans.shape[1]):
        xc = _frames_at(chans[:, c], pos, win) * np.exp(1j * rot)
        frames = np.fft.irfft(xc, size, axis=1) * win[None, :]
        frames[~inside] = 0.0
        for f, s in enumerate(centers - size // 2):
            a, b = max(0, s), min(len(out), s + size)
            if b > a:
                out[a:b, c] += frames[f, a - s:b - s]
                if c == 0:
                    norm[a:b] += win[a - s:b - s] ** 2
    out = out[:n_out] / np.maximum(norm[:n_out], 1e-3)[:, None]
    return out if take.ndim == 2 else out[:, 0]


# ------------------------------------------------------------------------------------------------ align
def onto(a: dict, take: np.ndarray, sr: int) -> np.ndarray:
    """The take, at its own sample rate, on the reference's clock (a: align()'s map, made at SR)."""
    n = round(len(a["map"]) * sr / SR)
    at = a["map"] if sr == SR else np.interp(np.arange(n) * SR / sr, np.arange(len(a["map"])), a["map"]) * sr / SR
    return warp(take, at, a["onsets_take"] * sr / SR, sr)


def align(ref: np.ndarray, take: np.ndarray) -> dict:
    """Time map from the reference's clock to the take's (samples), and how it bends."""
    fa, fb = features(ref), features(take)
    path, levels = dtw_path(fa, fb)
    jm = time_map(fa, fb, path)
    t = np.arange(len(ref))
    sample_map = np.interp(t, np.arange(fa["frames"]) * HOP, jm * HOP)
    rate = np.gradient(jm)
    rate_s = ndimage.uniform_filter1d(rate, int(0.5 * SR / HOP), mode="nearest")
    active = fa["loud"] > -30
    offsets = (jm - np.arange(fa["frames"])) * HOP / SR
    stretched = np.flatnonzero(((rate_s > 2) | (rate_s < 0.5)) & active)
    on_b = librosa.onset.onset_detect(onset_envelope=fb["onset"], sr=SR, hop_length=HOP, units="samples",
                                      backtrack=False)
    return {"map": sample_map, "frame_map": jm, "levels": levels,
            "onsets_take": np.asarray(on_b, float),
            "offset_s": {"start": round(float(offsets[0]), 3), "median": round(float(np.median(offsets)), 3),
                         "min": round(float(offsets.min()), 3), "max": round(float(offsets.max()), 3)},
            "tempo_ratio": {"p5": round(float(np.percentile(rate_s[active] if active.any() else rate_s, 5)), 3),
                            "p95": round(float(np.percentile(rate_s[active] if active.any() else rate_s, 95)), 3)},
            "stretched_s": round(len(stretched) * HOP / SR, 2)}


def words(name: str, a: dict) -> str:
    o, r = a["offset_s"], a["tempo_ratio"]
    s = (f"{name}: starts {o['start']:+.3f} s from the reference, drifts between {o['min']:+.3f} and "
         f"{o['max']:+.3f} s; it runs at {r['p5']:.2f}x to {r['p95']:.2f}x the reference's pace")
    if a["stretched_s"] > 0.5:
        s += (f". {a['stretched_s']:.1f} s needed more than 2x stretch: the take probably leaves out or adds "
              "something there")
    return s + "."


def write(ref: Path, takes: list[Path], out: Path):
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new output folder: {out}")
    for p in [ref, *takes]:
        if not p.is_file():
            raise ValueError(f"Provide a local audio file: {p}")
    if not takes:
        raise ValueError("Give a reference and at least one take")
    x, sr_ref = decode_native(ref.resolve())
    x = resample(x, sr_ref, SR).astype(np.float64)              # timing is read at 44.1 kHz...
    names = _names(takes)
    info = {"format": "audio-align/1", "reference": ref.name, "takes": []}
    md = ["# Align", "", (f"Reference: {ref.name}. Each take is written on the reference's clock as "
                          "Aligned-<take>.wav, at its own pitch."), ""]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        for p, name in zip(takes, names):
            y, sr = decode_native(p.resolve())
            a = align(x, resample(y, sr, SR).astype(np.float64))
            w = onto(a, y.astype(np.float64), sr)               # ...and applied to the take as recorded
            save_wav(stage / f"Aligned-{name}.wav", w, sr, like=ref)
            every = SR // MAP_RATE
            info["takes"].append({"take": p.name, "file": f"Aligned-{name}.wav", "rate_hz": sr, "offset_s": a["offset_s"],
                                  "tempo_ratio": a["tempo_ratio"], "stretched_s": a["stretched_s"],
                                  "map_rate_hz": MAP_RATE,
                                  "map_s": [round(float(v) / SR, 4) for v in a["map"][::every]]})
            md.append("- " + words(p.name, a))
        md += ["", ("align.json holds each time map: map_s[k] is where in the take the reference's time k/100 s "
                    "falls.")]
        write_json(stage / "align.json", info, compact=True)
        write_text(stage / "ALIGN.md", "\n".join(md) + "\n")
        publish_folder(stage, out)
    return dict(folder=str(out), **{k: v for k, v in info.items() if k != "takes"},
                takes=[{k: v for k, v in t.items() if k != "map_s"} for t in info["takes"]])


def _names(paths: list[Path]) -> list[str]:
    stems = [p.stem for p in paths]
    out = []
    for i, s in enumerate(stems):
        clean = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in s)[:40] or f"take{i + 1}"
        out.append(clean if stems.count(s) == 1 else f"{clean}-{i + 1}")
    return out
