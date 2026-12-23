"""rea-audio inpaint: spectral repair in a box of time and frequency - remove a cough, a squeak, a phone, a siren
or a dropout, and fill the hole from the sound around it.

A box is a time range and, optionally, a frequency range: `3.20-3.45` (all frequencies) or `3.20-3.45@500-4000`.
Each box is repaired with one of three methods:

  attenuate  (default) turn each time-frequency cell in the box down to the level the music around it has in that
             frequency bin, never up. That level is the higher of two estimates: the 150 ms before and after the box,
             carried across it in dB, and a running 90th percentile of the bin over a window three times the box
             plus 0.6 s (an intruder that fills the box, or a siren that only crosses a bin, is a minority there).
             --strength gentle lets a cell stand 6 dB over that level first; strong uses the 75th percentile.
             Gains are linked across channels (the stereo image holds), the box's edges are tapered in time and
             frequency, and only samples near the box change (everything else is bit-identical)
  replace    rebuild the box's magnitudes from that interpolated context and continue each bin's phase from the
             left edge (its measured instantaneous frequency) blended into the right edge's: for dropouts and
             long intruders where the original cells hold nothing worth keeping
  ar         time-domain autoregressive prediction, forward from the left and backward from the right (least
             squares, order up to 256, so low notes are carried), crossfaded: for full-band gaps and clicks up to
             30 ms (100 ms at most), where it rebuilds waveforms an STFT cannot

`auto` picks ar for a full-band box up to 30 ms and attenuate otherwise.

`--find` lists candidate boxes without changing anything: regions that stand 12 dB or more above the same bins'
running median over 1.5 s. Drum hits and note starts qualify too, so the list is for an agent or a person to pick
from (with `look` to see them), never to apply blindly.

    rea-audio inpaint take.wav --box 3.20-3.45@500-4000 -o fixed
    rea-audio inpaint take.wav --box 12.004-12.016 --box 40.1-40.6@2000-6000 --method replace -o fixed
    rea-audio inpaint take.wav --find -o candidates

Every run writes Repaired.wav, Removed.wav (what came out), inpaint.json with each box's method and how much it
removed, and `proof`'s numbers for the whole file.
"""

from __future__ import annotations

import math
import re
import tempfile
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

from .util import SR, decode_native, publish_folder, save_wav, write_json, write_text

NFFT, HOP = 2048, 256          # at 44.1/48 kHz; both double at 88.2/96 kHz (see _grid)
CTX_S = 0.15
AR_MAX_S = 0.030
STRENGTHS = {"gentle": (90, 2.0), "normal": (90, 1.0), "strong": (75, 1.0)}   # attenuate: (percentile, headroom)
METHODS = ("auto", "attenuate", "replace", "ar")


def _grid(sr: int) -> tuple[int, int]:
    """STFT size and hop with the same length in seconds at every session rate."""
    k = max(1, round(sr / 46050))
    return NFFT * k, HOP * k


def parse_box(text: str) -> dict:
    m = re.fullmatch(r"\s*([0-9.]+)\s*-\s*([0-9.]+)\s*(?:@\s*([0-9.]+)\s*-\s*([0-9.]+)\s*)?", text)
    if not m:
        raise ValueError(f"A box is START-END in seconds, optionally @LOW-HIGH in Hz (e.g. 3.2-3.45@500-4000): {text!r}")
    t0, t1 = float(m[1]), float(m[2])
    lo, hi = (float(m[3]), float(m[4])) if m[3] else (0.0, math.inf)
    if t1 <= t0 or hi <= lo:
        raise ValueError(f"A box must end after it starts: {text!r}")
    return {"from_s": t0, "to_s": t1, "lo_hz": lo, "hi_hz": hi}


def _full_band(b: dict, sr: int = SR) -> bool:
    return b["lo_hz"] <= 20 and b["hi_hz"] >= min(sr / 2 * 0.95, 20000)


# ------------------------------------------------------------------------------------------------ STFT methods
def _stft(x, sr=SR):
    nfft, hop = _grid(sr)
    return signal.stft(x, sr, window="hann", nperseg=nfft, noverlap=nfft - hop, boundary="even", padded=True)[2]


def _istft(z, n, sr=SR):
    nfft, hop = _grid(sr)
    return signal.istft(z, sr, window="hann", nperseg=nfft, noverlap=nfft - hop, boundary=True)[1][:n]


def _geometry(b: dict, nframes: int, sr: int = SR):
    """Frame and bin ranges of the box, and the context frames on each side."""
    nfft, hop = _grid(sr)
    f0 = max(0, math.floor(b["from_s"] * sr / hop))
    f1 = min(nframes, math.ceil(b["to_s"] * sr / hop) + 1)
    df = sr / nfft
    b0 = max(0, math.floor(b["lo_hz"] / df))
    b1 = min(nfft // 2 + 1, math.ceil(min(b["hi_hz"], sr / 2) / df) + 1)
    c = max(2, int(CTX_S * sr / hop))
    left = np.arange(max(0, f0 - c - 2), max(0, f0 - 2))
    right = np.arange(min(nframes, f1 + 2), min(nframes, f1 + 2 + c))
    return f0, f1, b0, b1, left, right


def _context_level(mag, b0, b1, f0, f1, left, right):
    """Per bin, the context's level interpolated across the box in dB: (bins, frames)."""
    eps = 1e-12
    sides = []
    for idx in (left, right):
        sides.append(np.median(mag[b0:b1][:, idx], axis=1) if len(idx) else None)
    lft, rgt = sides
    if lft is None and rgt is None:
        return np.zeros((b1 - b0, f1 - f0))
    lft = rgt if lft is None else lft
    rgt = lft if rgt is None else rgt
    w = np.linspace(0, 1, f1 - f0)[None, :]
    return np.exp((1 - w) * np.log(lft + eps)[:, None] + w * np.log(rgt + eps)[:, None])


def _running_level(mag, b0, b1, f0, f1, q=90, sr=SR):
    """Per bin, a running high percentile (q) over a window that holds more of the surroundings than of the box
    (3 x the box + 0.6 s): an intruder that fills the box, or one that only crosses a bin briefly (a siren's sweep),
    is the minority in every window, while the music's own changes are followed. A high percentile, not the median,
    because tonal music leaves most of a bin's frames empty and a median would call every note an intruder."""
    n = f1 - f0
    half = n + int(0.3 * sr / _grid(sr)[1])
    lo, hi = max(0, f0 - half), min(mag.shape[1], f1 + half)
    seg = np.log(mag[b0:b1, lo:hi] + 1e-12)
    med = ndimage.percentile_filter(seg, q, size=(1, 2 * half + 1), mode="nearest")
    return np.exp(med[:, f0 - lo: f0 - lo + n])


def _taper(n: int, edge: int) -> np.ndarray:
    """1 inside, raised-cosine to 0 over `edge` cells at both ends (for a mask that must not cut hard)."""
    w = np.ones(n)
    e = min(edge, n // 2)
    if e > 0:
        r = 0.5 - 0.5 * np.cos(np.pi * (np.arange(e) + 0.5) / e)
        w[:e], w[-e:] = r, r[::-1]
    return w


def attenuate(x: np.ndarray, b: dict, strength: str = "normal", sr: int = SR) -> np.ndarray:
    """x: (n, ch). Returns the repaired x; only the cells in the box are turned down, never up."""
    zs = [_stft(x[:, c], sr) for c in range(x.shape[1])]
    mid = np.abs(np.mean(zs, axis=0)) if len(zs) > 1 else np.abs(zs[0])
    f0, f1, b0, b1, left, right = _geometry(b, mid.shape[1], sr)
    # the music's level: whichever is higher of the edges' level carried across the box and the running level
    q, headroom = STRENGTHS[strength]
    ref = np.maximum(_context_level(mid, b0, b1, f0, f1, left, right), _running_level(mid, b0, b1, f0, f1, q, sr))
    cur = mid[b0:b1, f0:f1]
    g = np.minimum(1.0, headroom * ref / (cur + 1e-12))
    # taper the mask's strength at the box edges: 2 bins in frequency (unless at DC / Nyquist), 2 frames in time
    tf = _taper(b1 - b0 + 4, 2)[2:-2] if not _full_band(b, sr) else np.ones(b1 - b0)
    tt = _taper(f1 - f0 + 4, 2)[2:-2]
    g = 1 - (1 - g) * tf[:, None] * tt[None, :]
    return _apply(x, zs, (b0, b1, f0, f1), g, sr)


def replace(x: np.ndarray, b: dict, sr: int = SR) -> np.ndarray:
    """Rebuild the box from context magnitudes with phase continued from both edges."""
    zs = [_stft(x[:, c], sr) for c in range(x.shape[1])]
    out = []
    for z in zs:
        mag = np.abs(z)
        f0, f1, b0, b1, left, right = _geometry(b, mag.shape[1], sr)
        ref = _context_level(mag, b0, b1, f0, f1, left, right)
        k = np.arange(b0, b1)
        expected = 2 * np.pi * k * HOP / NFFT                       # the ratio is the same at every rate

        n = f1 - f0
        steps = np.arange(1, n + 1)[None, :]
        la = _advance(z, b0, b1, expected, range(max(0, f0 - 9), f0 - 1))
        ra = _advance(z, b0, b1, expected, range(f1, min(z.shape[1] - 1, f1 + 8)))
        ph_l = np.angle(z[b0:b1, f0 - 1])[:, None] + la[:, None] * steps if f0 >= 1 else np.zeros((b1 - b0, n))
        back = np.arange(n, 0, -1)[None, :]
        ph_r = np.angle(z[b0:b1, f1])[:, None] - ra[:, None] * back if f1 < z.shape[1] else ph_l
        w = np.linspace(0, 1, n)[None, :]
        cplx = (1 - w) * np.exp(1j * ph_l) + w * np.exp(1j * ph_r)
        new = ref * cplx / (np.abs(cplx) + 1e-9)
        tf = _taper(b1 - b0 + 4, 2)[2:-2] if not _full_band(b, sr) else np.ones(b1 - b0)
        mix = tf[:, None] * np.ones((1, n))
        mix[:, :1] *= 0.5
        mix[:, -1:] *= 0.5
        z2 = z.copy()
        z2[b0:b1, f0:f1] = (1 - mix) * z[b0:b1, f0:f1] + mix * new
        out.append(z2)
    return _merge(x, zs, out, (f0, f1), sr)


def _advance(z, b0, b1, expected, frames) -> np.ndarray:
    """Per-bin phase advance per hop (instantaneous frequency), as the circular mean over consecutive context
    frame pairs: one pair is noisy, eight are steady enough to carry a tone across a long box."""
    frames = list(frames)
    if not frames:
        return expected
    acc = np.zeros(b1 - b0, complex)
    for i in frames:
        d = np.angle(z[b0:b1, i + 1]) - np.angle(z[b0:b1, i]) - expected
        acc += np.abs(z[b0:b1, i]) * np.exp(1j * d)
    return expected + np.angle(acc)


def _apply(x, zs, box, g, sr=SR):
    b0, b1, f0, f1 = box
    out = []
    for z in zs:
        z2 = z.copy()
        z2[b0:b1, f0:f1] *= g
        out.append(z2)
    return _merge(x, zs, out, (f0, f1), sr)


def _merge(x, zs, out, frames, sr=SR):
    """x + (istft(changed) - istft(original)) only around the box: the rest of the file stays bit-identical."""
    f0, f1 = frames
    nfft, hop = _grid(sr)
    lo = max(0, (f0 - nfft // hop - 2) * hop)
    hi = min(len(x), (f1 + nfft // hop + 2) * hop)
    y = x.copy()
    for c, (z, z2) in enumerate(zip(zs, out)):
        d = _istft(z2, len(x), sr) - _istft(z, len(x), sr)
        y[lo:hi, c] += d[lo:hi]
    return y


def _ar_fit(part: np.ndarray, p: int) -> np.ndarray:
    """Least-squares (covariance-method) AR predictor: part[t] ~ sum_k c_k part[t-1-k]."""
    m = np.lib.stride_tricks.sliding_window_view(part, p + 1)
    a, b = m[:, :-1][:, ::-1], m[:, -1]
    ata = a.T @ a
    lam = 1e-8 * np.trace(ata) / p + 1e-20
    return np.linalg.solve(ata + lam * np.eye(p), a.T @ b)


def _extrapolate(hist: np.ndarray, coef: np.ndarray, n: int) -> np.ndarray:
    a = np.r_[1.0, -coef]
    zi = signal.lfiltic([1.0], a, hist[-len(coef):][::-1])
    return signal.lfilter([1.0], a, np.zeros(n), zi=zi)[0]


def ar(x: np.ndarray, b: dict, sr: int = SR) -> np.ndarray:
    """Forward prediction from the left, backward prediction from the right, raised-cosine crossfade
    (the weighted forward-backward AR extrapolation used for gaps in tonal audio). A long, high-order predictor:
    at 44.1 kHz a low note needs hundreds of samples of memory to be continued."""
    lo, hi = round(b["from_s"] * sr), round(b["to_s"] * sr)
    n = hi - lo
    ctx = max(16384, 8 * n)
    y = x.copy()
    w = 0.5 - 0.5 * np.cos(np.pi * np.arange(n) / max(n - 1, 1))
    for c in range(x.shape[1]):
        left, right = x[max(0, lo - ctx):lo, c], x[hi:hi + ctx, c]
        p = int(min(256, len(left) // 8 if len(left) else 0, len(right) // 8 if len(right) else 0)) or \
            int(min(256, max(len(left), len(right)) // 8))
        if p < 8:
            continue
        fwd = _extrapolate(left, _ar_fit(left, p), n) if len(left) > 2 * p else None
        bwd = _extrapolate(right[::-1], _ar_fit(right[::-1], p), n)[::-1] if len(right) > 2 * p else None
        if fwd is None and bwd is None:
            continue
        fwd = bwd if fwd is None else fwd
        bwd = fwd if bwd is None else bwd
        y[lo:hi, c] = (1 - w) * fwd + w * bwd
    return y


def repair(x: np.ndarray, b: dict, method: str = "auto", strength: str = "normal", sr: int = SR
           ) -> tuple[np.ndarray, str]:
    if method == "auto":
        method = "ar" if (_full_band(b, sr) and b["to_s"] - b["from_s"] <= AR_MAX_S) else "attenuate"
    if method == "ar" and b["to_s"] - b["from_s"] > 0.1:
        raise ValueError("ar rebuilds at most 100 ms; use --method replace for a longer gap")
    # only the neighbourhood matters: work on it alone (a one-second cough in an hour-long file is a one-second job),
    # cut on the STFT grid so the result is the same as working on the whole file
    hop = _grid(sr)[1]
    reach = 4 * (b["to_s"] - b["from_s"]) + 1.5
    lo = max(0, int((b["from_s"] - reach) * sr) // hop * hop)
    hi = min(len(x), (int((b["to_s"] + reach) * sr) // hop + 1) * hop)
    near = {**b, "from_s": b["from_s"] - lo / sr, "to_s": b["to_s"] - lo / sr}
    part = x[lo:hi]
    fixed = (attenuate(part, near, strength, sr) if method == "attenuate" else
             {"replace": replace, "ar": ar}[method](part, near, sr))
    y = x.copy()
    y[lo:hi] = fixed
    return y, method


# ------------------------------------------------------------------------------------------------ find
def _running_median(db: np.ndarray, width: int) -> np.ndarray:
    """Running median along time. 1.5 s of context changes slowly, so it is taken on every fourth frame's
    neighbourhood and interpolated: a full song in seconds instead of minutes."""
    step = 4
    if db.shape[1] < step * 8:
        return ndimage.median_filter(db, size=(1, width), mode="nearest")
    coarse = ndimage.median_filter(db[:, ::step], size=(1, max(3, (width // step) | 1)), mode="nearest")
    at = np.minimum(np.arange(db.shape[1]) / step, coarse.shape[1] - 1)
    i = np.minimum(at.astype(int), coarse.shape[1] - 2)
    w = (at - i).astype(np.float32)
    return coarse[:, i] * (1 - w) + coarse[:, i + 1] * w


def find(x: np.ndarray, *, excess_db: float = 12.0, limit: int = 12, sr: int = SR) -> list[dict]:
    """Regions standing excess_db over the same bins' 1.5 s running median: candidates, not verdicts."""
    m = x.mean(1) if x.ndim == 2 else x
    nfft, hop = _grid(sr)
    hop *= 2
    f, t, z = signal.stft(m, sr, nperseg=nfft, noverlap=nfft - hop)
    db = (20 * np.log10(np.abs(z) + 1e-9)).astype(np.float32)
    width = max(3, int(1.5 * sr / hop) | 1)
    over = db - _running_median(db, width)
    floor = np.percentile(db, 99) - 70
    hot = (over > excess_db) & (db > floor)
    hot = ndimage.binary_closing(hot, structure=np.ones((3, 3)))
    lab, _n = ndimage.label(hot)
    edge = 0.06
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        cells = lab[sl] == i
        if cells.sum() < 40:                                         # noise flickers in a few cells; events fill many
            continue
        fr, tr = sl
        t0, t1 = float(t[tr.start]), float(t[min(tr.stop, len(t) - 1)])
        if t0 < edge or t1 > len(m) / sr - edge:                     # the file's own start and end are not events
            continue
        lo, hi = float(f[fr.start]), float(f[min(fr.stop, len(f) - 1)])
        ex = float(np.mean(over[sl][cells]))
        dur = t1 - t0
        kind = ("click" if dur <= 0.03 and hi - lo > 4000 else
                "tone" if hi < 1.26 * max(lo, 1.0) else "burst")
        out.append({"from_s": round(t0, 3), "to_s": round(t1, 3), "lo_hz": round(lo), "hi_hz": round(hi),
                    "excess_db": round(ex, 1), "kind": kind, "box": f"{t0:.3f}-{t1:.3f}@{lo:.0f}-{hi:.0f}",
                    "_score": ex * cells.sum()})
    out.sort(key=lambda r: -r["_score"])
    out = out[:limit]
    for r in out:
        r.pop("_score")
    return sorted(out, key=lambda r: r["from_s"])


# ------------------------------------------------------------------------------------------------ command
def write(src: Path, out: Path, *, boxes=(), method: str = "auto", strength: str = "normal", find_only: bool = False):
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new output folder: {out}")
    if not src.is_file():
        raise ValueError(f"Provide a local audio file: {src}")
    if method not in METHODS:
        raise ValueError(f"--method is one of {', '.join(METHODS)}")
    if strength not in STRENGTHS:
        raise ValueError(f"--strength is one of {', '.join(STRENGTHS)}")
    parsed = [parse_box(b) if isinstance(b, str) else b for b in boxes]
    if not parsed and not find_only:
        raise ValueError("Give at least one --box, or --find to list candidates")
    x, sr = decode_native(src.resolve())
    x = x.astype(np.float64)
    channels = x.shape[1]
    if channels == 2 and np.array_equal(x[:, 0], x[:, 1]):
        x = x[:, :1]
    dur = len(x) / sr
    for b in parsed:
        b["hi_hz"] = min(b["hi_hz"], sr / 2)
        if b["to_s"] > dur:
            raise ValueError(f"Box {b['from_s']:g}-{b['to_s']:g} s runs past the end ({dur:.2f} s)")
    cands = find(x, sr=sr)
    out.parent.mkdir(parents=True, exist_ok=True)
    if find_only:
        info = {"format": "audio-inpaint/1", "source": src.name, "rate_hz": sr, "candidates": cands}
        md = ["# Inpaint: candidate boxes", "", (f"{src.name}: {len(cands)} region(s) stand 12 dB or more over their "
                                                 "surroundings. Drum hits and note starts qualify too: look before "
                                                 "repairing."), "",
              "| Box | Kind | Over surroundings |", "|---|---|---|",
              *[f"| `{c['box']}` | {c['kind']} | {c['excess_db']:g} dB |" for c in cands]]
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            stage = Path(tmp) / "result"
            stage.mkdir()
            write_json(stage / "inpaint.json", info)
            write_text(stage / "INPAINT.md", "\n".join(md) + "\n")
            publish_folder(stage, out)
        return dict(folder=str(out), **info)
    from . import proof
    y = x.copy()
    done = []
    for b in parsed:
        before = y.copy()
        y, used = repair(y, b, method, strength, sr)
        lo, hi = int(b["from_s"] * sr), int(b["to_s"] * sr)
        rem = before[lo:hi] - y[lo:hi]
        lvl = 10 * math.log10(float(np.sum(rem ** 2)) / (float(np.sum(before[lo:hi] ** 2)) + 1e-20) + 1e-20)
        done.append({**{k: round(v, 3) for k, v in b.items()}, "method": used, "removed_db": round(lvl, 1)})
    p = proof.measure(x.astype(np.float32), y.astype(np.float32), sr=sr)
    info = {"format": "audio-inpaint/1", "source": src.name, "rate_hz": sr, "boxes": done, "proof": p, "candidates": cands}
    md = ["# Inpaint", "", f"{src.name}", "", "| Box | Method | Removed (dB against the box) |", "|---|---|---|",
          *[f"| {d['from_s']:g}-{d['to_s']:g} s, {d['lo_hz']:g}-{d['hi_hz']:g} Hz | {d['method']} | "
            f"{d['removed_db']:g} |" for d in done], "",
          ("Listen to Removed.wav: it should hold only the intruder. If it holds music too, tighten the box or use "
           "--strength gentle; if the intruder is still there, --strength strong or --method replace. Everything "
           "outside the boxes is unchanged."), "",
          proof.summary(p)]
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        for name, v in (("Repaired.wav", y), ("Removed.wav", x - y)):
            save_wav(stage / name, np.repeat(v, channels // v.shape[1], 1), sr, like=src)
        write_json(stage / "inpaint.json", info)
        write_text(stage / "INPAINT.md", "\n".join(md) + "\n")
        publish_folder(stage, out)
    return dict(folder=str(out), **info)
