"""rea-audio look: see a recording the way a listener hears it - one PNG sheet and the numbers behind it.

A plain spectrogram shows energy on a grid. `look` draws the views that track what a listener notices, and
writes each as numbers an agent can read without opening the picture:

  spectrogram   time-frequency REASSIGNED spectrogram on a log axis (Auger & Flandrin; Fulop & Fitz): every
                STFT cell's energy is moved to its own instantaneous frequency and group delay, so harmonics
                are thin lines and hits are sharp edges instead of smeared blocks. Overlaid: the spectral
                centroid (brightness) and the 50 / 85 / 95 % rolloff curves (where that share of the energy
                lies below)
  mel           128-band mel spectrogram: frequency spaced the way pitch is heard
  chroma        energy per pitch class C..B, octave folded: the harmony
  contrast      spectral contrast per octave band (Jiang et al., ICME 2002): peak over valley. High = clear
                notes in that band, low = noise or a dense wash
  flatness      Wiener entropy per frame: 0 = a pure tone, 1 = white noise
  rhythm        onset strength with the detected onsets, and a Fourier tempogram (Grosche, Muller & Kurth,
                ICASSP 2010) from 30 to 300 BPM with the tempo line through it

`look A B` draws A, B (B on A's clock, as `proof` aligns it) and B - A: the spectrogram and chroma difference
in dB (orange = more in B, blue = less in B), and the curves of both. look.json lists the moments where they
differ most, so a claim like "the de-esser only touched the s's" can be checked by eye and by number.

    rea-audio look song.wav -o look
    rea-audio look song.wav --start 62 --length 8 -o look-drop
    rea-audio look before.wav after.wav -o look-compare

Ideas from PerceptoMap (hqrrr/PerceptoMap, a real-time VST); this is an independent offline implementation.
It never calls a model.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np

from .util import SR, decode, publish_folder, write_json, write_text

ASR = 22050                      # rate for mel, chroma and rhythm (librosa's own scale)
HOP = 512                        # at ASR: 23 ms frames
NFFT_HI = 4096                   # spectrogram at SR: 10.8 Hz bins, so bass notes separate
FMIN = 30.0
CHUNK_S = 30.0                   # reassigned spectrogram is built 30 s at a time: memory stays flat
PITCH = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
ROLLOFFS = (0.50, 0.85, 0.95)
CHANGE_FLOOR_DB = -30.0          # look A B: a window counts as changed when B - A is within 30 dB of the program
W = 1600                         # sheet width
GUTTER = 64                      # left labels
BG = (13, 13, 17)
INK = (214, 214, 222)
DIM = (120, 120, 134)
# Krumhansl-Kessler key profiles
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

# an ember map close to magma: dark, perceptually ordered, readable on a phone
_EMBER = np.array([(0, 0, 4), (28, 16, 68), (79, 18, 123), (129, 37, 129), (181, 54, 122), (229, 80, 100),
                   (251, 135, 97), (254, 194, 135), (252, 253, 191)], float)
# diverging: blue (less in B) - near black - orange (more in B); safe for red-green colour blindness
_DIVERGE = np.array([(90, 170, 255), (40, 70, 120), (14, 14, 18), (130, 70, 20), (255, 160, 50)], float)


def _lut(stops: np.ndarray, n: int = 256) -> np.ndarray:
    x = np.linspace(0, 1, len(stops))
    t = np.linspace(0, 1, n)
    return np.stack([np.interp(t, x, stops[:, c]) for c in range(3)], 1).astype(np.uint8)


EMBER, DIVERGE = _lut(_EMBER), _lut(_DIVERGE)


def _r(x, n=2):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


# ----------------------------------------------------------------------------------------------- analysis
def _grid(dur: float, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Pixel edges: W - GUTTER time columns, h log-frequency rows from FMIN to Nyquist."""
    cols = W - GUTTER
    return np.linspace(0, dur, cols + 1), np.geomspace(FMIN, SR / 2, h + 1)


def spectrogram(y: np.ndarray, h: int = 300) -> dict:
    """Reassigned power on a (h, cols) log-frequency pixel grid, plus per-frame centroid, rolloff, flatness
    and contrast from the same STFT (at SR, so the top octave is seen)."""
    import librosa

    dur = len(y) / SR
    tedges, fedges = _grid(dur, h)
    cols = len(tedges) - 1
    # hop: dense enough for the picture, never more than ~4 frames per pixel column
    hop = int(2 ** np.clip(np.round(np.log2(max(dur * SR / (cols * 4), 1))), 7, 11))
    power = np.zeros((h, cols))
    frames = []
    chunk = int(CHUNK_S * SR)
    pad = NFFT_HI
    for s in range(0, len(y), chunk):
        a, b = max(0, s - pad), min(len(y), s + chunk + pad)
        seg = y[a:b].astype(np.float32)
        if len(seg) < NFFT_HI:
            seg = np.pad(seg, (0, NFFT_HI - len(seg)))
        freqs, times, mags = librosa.reassigned_spectrogram(seg, sr=SR, n_fft=NFFT_HI, hop_length=hop,
                                                            fill_nan=False, ref_power=1e-7)
        times = times + a / SR
        keep = np.isfinite(freqs) & np.isfinite(times) & (times >= s / SR) & (times < min(len(y), s + chunk) / SR)
        hist, _, _ = np.histogram2d(freqs[keep], times[keep], bins=(fedges, tedges), weights=mags[keep] ** 2)
        power += hist
        S = np.abs(librosa.stft(seg, n_fft=NFFT_HI, hop_length=hop))
        ft = librosa.frames_to_time(np.arange(S.shape[1]), sr=SR, hop_length=hop) + a / SR
        own = (ft >= s / SR) & (ft < min(len(y), s + chunk) / SR)
        if own.any():
            frames.append((ft[own], S[:, own]))
    t = np.concatenate([f[0] for f in frames]) if frames else np.zeros(0)
    S = np.concatenate([f[1] for f in frames], 1) if frames else np.zeros((NFFT_HI // 2 + 1, 0))
    fbin = librosa.fft_frequencies(sr=SR, n_fft=NFFT_HI)
    P = S ** 2
    tot = P.sum(0) + 1e-20
    energy = 10 * np.log10(tot / NFFT_HI + 1e-20)
    centroid = (fbin[:, None] * P).sum(0) / tot
    cum = np.cumsum(P, 0) / tot
    roll = {f"r{int(q * 100)}": fbin[np.minimum((cum < q).sum(0), len(fbin) - 1)] for q in ROLLOFFS}
    roll["r995"] = fbin[np.minimum((cum < 0.995).sum(0), len(fbin) - 1)]
    flat = librosa.feature.spectral_flatness(S=S, power=2.0)[0] if S.shape[1] else np.zeros(0)
    contrast = librosa.feature.spectral_contrast(S=S, sr=SR, n_fft=NFFT_HI, fmin=100.0, n_bands=6) \
        if S.shape[1] else np.zeros((7, 0))
    loud = energy > (np.percentile(energy, 95) - 40) if len(energy) else np.zeros(0, bool)
    ltas = 10 * np.log10(P[:, loud].mean(1) + 1e-20) if loud.any() else np.full(len(fbin), -200.0)
    return dict(power=power, tedges=tedges, fedges=fedges, t=t, energy_db=energy, centroid=centroid, flatness=flat,
                contrast=contrast, hop=hop, ltas=ltas, fbin=fbin, **roll)


def tonal(y22: np.ndarray) -> dict:
    """Mel, chroma, onsets and tempogram at 22.05 kHz."""
    import librosa

    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y22, sr=ASR, n_fft=2048, hop_length=HOP,
                                                             n_mels=128, fmin=FMIN), ref=1.0)
    chroma = librosa.feature.chroma_stft(y=y22, sr=ASR, n_fft=4096, hop_length=HOP, tuning=0.0)
    oenv = librosa.onset.onset_strength(y=y22, sr=ASR, hop_length=HOP)
    onsets = librosa.onset.onset_detect(onset_envelope=oenv, sr=ASR, hop_length=HOP, units="time", backtrack=False)
    win = 384                                                       # ~8.9 s of onset frames
    tg = np.abs(librosa.feature.fourier_tempogram(onset_envelope=oenv, sr=ASR, hop_length=HOP, win_length=win))
    bpm = librosa.fourier_tempo_frequencies(sr=ASR, hop_length=HOP, win_length=win)
    band = (bpm >= 30) & (bpm <= 300)
    tg, bpm = tg[band], bpm[band]
    n = min(tg.shape[1], len(oenv))
    tg = tg[:, :n]
    tempo = None
    if len(y22) > 4 * ASR and oenv.max() > 0:
        tempo = _refine_tempo(oenv, float(np.atleast_1d(librosa.feature.tempo(onset_envelope=oenv, sr=ASR,
                                                                              hop_length=HOP))[0]))
    line = np.zeros(0)
    if tg.size and tempo:
        # the local tempo, followed near the global one (a free argmax jumps between octaves of the beat)
        near = (bpm >= tempo / 1.3) & (bpm <= tempo * 1.3)
        line = bpm[near][np.argmax(tg[near], 0)] if near.any() else np.full(n, tempo)
        if len(line) > 9:
            from scipy.ndimage import median_filter
            line = median_filter(line, size=43, mode="nearest")
    return {"mel": mel, "chroma": chroma, "oenv": oenv, "onsets": onsets, "tempogram": tg, "bpm": bpm,
            "tempo_line": line, "tempo": tempo, "ft": librosa.frames_to_time(np.arange(len(oenv)), sr=ASR, hop_length=HOP)}


def top_end(ltas: np.ndarray, fbin: np.ndarray) -> dict:
    """Where the long-term spectrum ends, and whether it ends at a cliff (a lowpass or a lossy encoder's
    cutoff: 20 dB or more lost within 1 kHz) rather than the natural roll-off of the source."""
    from scipy.ndimage import uniform_filter1d
    s = uniform_filter1d(ltas, 9)
    peak = float(s[fbin > FMIN].max())
    df = float(fbin[1] - fbin[0])
    w1, w2, w3 = int(1500 / df), int(500 / df), int(1000 / df)
    # highest frequency with a 20 dB step down within a kilohertz above it, and real program below it
    for i in range(len(s) - w3 - 1, w1, -1):
        if fbin[i] < 4000:
            break
        below, over = s[i - w1:i - w2].mean(), s[i + 1:i + w3].mean()
        if below - over >= 20 and below > peak - 50:
            plateau = float(np.median(s[(fbin > fbin[i] - 4000) & (fbin < fbin[i] - 2000)]))
            knee = np.flatnonzero((fbin < fbin[i] + 1000) & (s > plateau - 6))
            return {"top_end_hz": round(float(fbin[knee[-1]] if len(knee) else fbin[i])), "cliff": True}
    above = np.flatnonzero((fbin > 1000) & (s > peak - 60))
    return {"top_end_hz": round(float(fbin[above[-1]])) if len(above) else None, "cliff": False}


def _refine_tempo(oenv: np.ndarray, bpm: float) -> float:
    """librosa's estimate sits on a coarse BPM grid; refine it on the onset autocorrelation (parabolic peak
    within 8 %), so a 120 BPM loop reads 120, not 117.5."""
    fps = ASR / HOP
    x = oenv - oenv.mean()
    n = len(x)
    ac = np.fft.irfft(np.abs(np.fft.rfft(x, 2 * n)) ** 2)[:n]
    lag0 = 60 * fps / bpm
    lo, hi = int(lag0 * 0.92), int(np.ceil(lag0 * 1.08))
    if hi + 1 >= n or lo < 2:
        return bpm
    k = lo + int(np.argmax(ac[lo:hi + 1]))
    a, b, c = ac[k - 1], ac[k], ac[k + 1]
    den = a - 2 * b + c
    off = 0.5 * (a - c) / den if den < 0 else 0.0
    return 60 * fps / (k + float(np.clip(off, -0.5, 0.5)))


def key_estimate(chroma: np.ndarray) -> dict | None:
    prof = chroma.mean(1) if chroma.size else None
    if prof is None or prof.sum() <= 0 or np.allclose(prof, prof.mean()):
        return None
    scores = []
    for mode, ref in (("major", MAJOR), ("minor", MINOR)):
        for k in range(12):
            scores.append((float(np.corrcoef(prof, np.roll(ref, k))[0, 1]), f"{PITCH[k]} {mode}"))
    scores.sort(reverse=True)
    return {"key": scores[0][1], "r": _r(scores[0][0], 3), "runner_up": scores[1][1],
            "margin": _r(scores[0][0] - scores[1][0], 3)}


def analyse(y: np.ndarray, *, h: int = 300) -> dict:
    """y: mono float at SR."""
    import librosa

    sp = spectrogram(y, h)
    y22 = librosa.resample(y.astype(np.float32), orig_sr=SR, target_sr=ASR, res_type="soxr_hq")
    to = tonal(y22)
    return {**sp, **to, "duration": len(y) / SR}


def _sig(x, n=3):
    return None if x is None or not np.isfinite(x) else float(f"{x:.{n}g}")


def _pct(x, q):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return None if not len(x) else float(np.percentile(x, q))


def numbers(a: dict, start: float = 0.0) -> dict:
    """The sheet as numbers: what an agent reads instead of the picture."""
    live = a["energy_db"] > (np.percentile(a["energy_db"], 95) - 40 if len(a["energy_db"]) else 0)
    sel = lambda k: a[k][live] if len(a[k]) == len(live) else a[k]
    prof = a["chroma"].mean(1) if a["chroma"].size else np.zeros(12)
    prof = prof / (prof.max() + 1e-12)
    order = np.argsort(-prof)
    flat = sel("flatness")
    noisy = []
    if len(a["flatness"]):
        for i in np.argsort(-a["flatness"])[:200]:
            ts = float(a["t"][i])
            if live[i] and all(abs(ts - n) > 1.0 for n in noisy):
                noisy.append(ts)
            if len(noisy) == 3:
                break
    line = a["tempo_line"]
    dur = a["duration"]
    bands = ["<200", "200-400", "400-800", "800-1.6k", "1.6k-3.2k", "3.2k-6.4k", ">6.4k"]
    return {
        "duration_s": _r(dur, 3),
        "brightness": {"centroid_median_hz": _r(_pct(sel("centroid"), 50), 0),
                       "rolloff_50_hz": _r(_pct(sel("r50"), 50), 0), "rolloff_85_hz": _r(_pct(sel("r85"), 50), 0),
                       "rolloff_95_hz": _r(_pct(sel("r95"), 50), 0),
                       **top_end(a["ltas"], a["fbin"])},
        "noise": {"flatness_median": _sig(_pct(flat, 50)), "flatness_p90": _sig(_pct(flat, 90)),
                  "noisiest_at_s": [round(start + t, 2) for t in sorted(noisy)]},
        "contrast_db": {b: _r(float(np.median(a["contrast"][i][live])) if live.any() and a["contrast"].shape[1]
                              else None, 1) for i, b in enumerate(bands)},
        "harmony": {"pitch_classes": {PITCH[i]: _r(prof[i], 2) for i in range(12)},
                    "strongest": [PITCH[i] for i in order[:3]], "key_estimate": key_estimate(a["chroma"])},
        "rhythm": {"tempo_bpm": _r(a["tempo"], 1), "onsets": len(a["onsets"]),
                   "onsets_per_s": _r(len(a["onsets"]) / dur if dur else None, 2),
                   "tempo_line_range_bpm": [_r(_pct(line, 10), 1), _r(_pct(line, 90), 1)] if len(line) else None},
    }


def words(n: dict) -> list[str]:
    out = []
    b = n["brightness"]
    if b["rolloff_50_hz"]:
        out.append(f"Half the energy sits below {b['rolloff_50_hz']:g} Hz and 95% below {b['rolloff_95_hz']:g} Hz; "
                   f"brightness (centroid) {b['centroid_median_hz']:g} Hz.")
    if b["cliff"]:
        out.append(f"The spectrum stops at a cliff at {b['top_end_hz'] / 1000:.1f} kHz: a lowpass or a lossy encode "
                   "(`rea-audio probe` names the codec).")
    f = n["noise"]["flatness_median"]
    if f is not None:
        kind = "tonal" if f < 0.01 else "mixed" if f < 0.1 else "noise-like"
        out.append(f"Mostly {kind} (flatness {f:g}; 0 = tone, 1 = noise).")
    h = n["harmony"]
    if h["key_estimate"]:
        k = h["key_estimate"]
        sure = "clear" if (k["margin"] or 0) > 0.05 else "weak"
        out.append(f"Strongest pitch classes {', '.join(h['strongest'])}; key estimate {k['key']} ({sure}, r {k['r']}).")
    r = n["rhythm"]
    if r["tempo_bpm"]:
        lo, hi = r["tempo_line_range_bpm"] or (None, None)
        steady = lo and hi and hi - lo <= 0.06 * r["tempo_bpm"]
        out.append(f"Tempo about {r['tempo_bpm']:g} BPM ({'steady' if steady else f'local tempo {lo:g}-{hi:g} BPM'}); "
                   f"{r['onsets']} onsets, {r['onsets_per_s']:g} per second.")
    return out


# ----------------------------------------------------------------------------------------------- drawing
def _font(size: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                                                # Pillow < 10.1
        return ImageFont.load_default()


def _norm(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((x - lo) / max(hi - lo, 1e-9), 0, 1)


def _heat(img, top: int, h: int, z: np.ndarray, lut: np.ndarray):
    """z: (rows, cols) in 0..1, row 0 = lowest; drawn into [GUTTER, W) x [top, top + h)."""
    from PIL import Image
    if z.size == 0:
        return
    rgb = lut[(np.clip(z, 0, 1) * (len(lut) - 1)).astype(int)][::-1]
    tile = Image.fromarray(rgb, "RGB").resize((W - GUTTER, h), Image.Resampling.BILINEAR)
    img.paste(tile, (GUTTER, top))


def _resample_cols(z: np.ndarray, t: np.ndarray, dur: float) -> np.ndarray:
    """Frames at times t -> one column per pixel (mean of the frames in it)."""
    cols = W - GUTTER
    if z.ndim == 1:
        z = z[None]
    if z.shape[1] == 0:
        return np.zeros((z.shape[0], cols))
    idx = np.clip((t / max(dur, 1e-9) * cols).astype(int), 0, cols - 1)
    out = np.zeros((z.shape[0], cols))
    cnt = np.bincount(idx, minlength=cols).astype(float)
    for r in range(z.shape[0]):
        out[r] = np.bincount(idx, weights=z[r], minlength=cols)
    filled = cnt > 0
    out[:, filled] /= cnt[filled]
    if not filled.all() and filled.any():                            # short files: hold the nearest frame
        src = np.flatnonzero(filled)
        near = src[np.clip(np.searchsorted(src, np.arange(cols)), 0, len(src) - 1)]
        out = out[:, near]
    return out


def _x(t: float, dur: float) -> float:
    return GUTTER + t / max(dur, 1e-9) * (W - GUTTER)


def _yf(f: float, top: int, h: int) -> float:
    return top + h - (math.log(max(f, FMIN) / FMIN) / math.log(SR / 2 / FMIN)) * h


def _label(d, top, title, note=""):
    f = _font(14)
    box = d.textbbox((GUTTER + 8, top + 4), title, font=f)
    d.rectangle([box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3], fill=BG)
    d.text((GUTTER + 8, top + 4), title, fill=INK, font=f)
    if note:
        f = _font(12)
        box = d.textbbox((W - 8, top + 5), note, font=f, anchor="ra")
        d.rectangle([box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3], fill=BG)
        d.text((W - 8, top + 5), note, fill=DIM, font=f, anchor="ra")


def _freq_ticks(d, top, h):
    for f, s in ((50, "50"), (100, "100"), (250, "250"), (500, "500"), (1000, "1k"), (2000, "2k"), (4000, "4k"),
                 (8000, "8k"), (16000, "16k")):
        y = _yf(f, top, h)
        d.line([(GUTTER - 5, y), (GUTTER, y)], fill=DIM)
        d.text((GUTTER - 8, y), s, fill=DIM, font=_font(11), anchor="rm")


def _time_axis(d, top, dur, start):
    step = next(s for s in (0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120) if dur / s <= 16)
    t = math.ceil(start / step) * step - start
    while t <= dur + 1e-9:
        x = _x(t, dur)
        if x > W - 24:
            break
        d.line([(x, top), (x, top + 5)], fill=DIM)
        v = t + start
        s = f"{int(v // 60)}:{v % 60:04.1f}" if step < 1 else f"{int(v // 60)}:{round(v % 60):02d}"
        d.text((x, top + 8), s, fill=DIM, font=_font(11), anchor="ma")
        t += step


def _curve(d, top, h, t, v, dur, lo, hi, colour, log=False, width=2):
    if len(v) < 2:
        return
    cols = _resample_cols(np.asarray(v, float), np.asarray(t, float), dur)[0]
    pts = []
    for i, val in enumerate(cols):
        if log:
            y = _yf(val, top, h)
        else:
            y = top + h - _norm(np.array(val), lo, hi) * h
        pts.append((GUTTER + i + 0.5, float(y)))
    d.line(pts, fill=colour, width=width)


def _spec_db(a: dict) -> np.ndarray:
    return 10 * np.log10(a["power"] + 1e-14)


def _panels(img, d, top, a, dur, start, ref_db, title_suffix=""):
    """One file's panels from `top`; returns the new top."""
    # spectrogram
    h = 300
    db = _spec_db(a)
    _heat(img, top, h, _norm(db, ref_db - 80, ref_db), EMBER)
    _curve(d, top, h, a["t"], a["centroid"], dur, 0, 1, (120, 220, 255), log=True)
    for k, c in (("r50", (255, 255, 255)), ("r85", (190, 190, 190)), ("r95", (130, 130, 130))):
        _curve(d, top, h, a["t"], a[k], dur, 0, 1, c, log=True, width=1)
    _freq_ticks(d, top, h)
    _label(d, top, "Reassigned spectrogram" + title_suffix,
           "blue: brightness (centroid) · white/grey: 50 / 85 / 95 % rolloff")
    top += h + 6
    # mel
    h = 110
    mel = a["mel"]
    z = _resample_cols(mel, a["ft"][:mel.shape[1]], dur)
    mref = float(np.percentile(mel, 99.5)) if mel.size else 0.0
    _heat(img, top, h, _norm(z, mref - 80, mref), EMBER)
    _label(d, top, "Mel (128 bands)" + title_suffix)
    top += h + 6
    # chroma
    h = 120
    z = _resample_cols(a["chroma"], a["ft"][:a["chroma"].shape[1]], dur)
    _heat(img, top, h, z, EMBER)
    for i, p in enumerate(PITCH):
        d.text((GUTTER - 8, top + h - (i + 0.5) * h / 12), p, fill=DIM, font=_font(10), anchor="rm")
    _label(d, top, "Chroma: pitch classes" + title_suffix)
    top += h + 6
    # contrast
    h = 70
    con = a["contrast"]
    z = _resample_cols(con, a["t"][:con.shape[1]], dur)
    _heat(img, top, h, _norm(z, 0, 40), EMBER)
    for i, s in ((0, "<200"), (3, "1.6k"), (6, ">6.4k")):
        d.text((GUTTER - 8, top + h - (i + 0.5) * h / 7), s, fill=DIM, font=_font(10), anchor="rm")
    _label(d, top, "Spectral contrast per octave" + title_suffix, "bright = clear notes in that band, dark = noise")
    top += h + 6
    # flatness + onset strength
    h = 90
    d.rectangle([GUTTER, top, W, top + h], fill=(20, 20, 26))
    cols = _resample_cols(a["flatness"], a["t"], dur)[0] if len(a["flatness"]) else np.zeros(W - GUTTER)
    for i, v in enumerate(cols):                                     # log scale: 1e-4 .. 1
        y = top + h - _norm(np.log10(max(v, 1e-6)), -4, 0) * h
        d.line([(GUTTER + i, top + h), (GUTTER + i, y)], fill=(90, 70, 140))
    oenv = a["oenv"]
    _curve(d, top, h, a["ft"][:len(oenv)], oenv, dur, 0, max(float(oenv.max()), 1e-9) if len(oenv) else 1,
           (240, 200, 120), width=1)
    for o in a["onsets"]:
        x = _x(o, dur)
        d.line([(x, top + h - 12), (x, top + h)], fill=(255, 255, 255))
    _label(d, top, "Noise vs tone (flatness, purple) · onset strength (gold) · onsets (ticks)" + title_suffix)
    top += h + 6
    # tempogram
    h = 110
    tg = a["tempogram"]
    if tg.size:
        z = _resample_cols(tg, a["ft"][:tg.shape[1]], dur)
        z = z / (z.max(0, keepdims=True) + 1e-12)
        # rows are linear in BPM already (Fourier tempogram), 30..300
        _heat(img, top, h, z, EMBER)
        _curve(d, top, h, a["ft"][:len(a["tempo_line"])], a["tempo_line"], dur, 30, 300, (120, 220, 255))
    for bpm in (60, 90, 120, 150, 180, 240):
        y = top + h - _norm(np.array(bpm), 30, 300) * h
        d.text((GUTTER - 8, float(y)), str(bpm), fill=DIM, font=_font(10), anchor="rm")
    _label(d, top, "Tempogram 30-300 BPM" + title_suffix, "blue: local tempo")
    return top + h + 6


def _header(d, lines):
    d.text((GUTTER, 14), lines[0], fill=INK, font=_font(20))
    for i, s in enumerate(lines[1:3]):
        d.text((GUTTER, 42 + i * 18), s, fill=DIM, font=_font(13))
    return 42 + 18 * min(2, len(lines) - 1) + 12


def sheet(a: dict, title: str, sub: list[str], start: float) -> object:
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (W, 1100), BG)
    d = ImageDraw.Draw(img)
    top = _header(d, [title, *sub])
    ref = float(np.percentile(_spec_db(a), 99.5))
    top = _panels(img, d, top, a, a["duration"], start, ref)
    _time_axis(d, top, a["duration"], start)
    return img.crop((0, 0, W, top + 26))


def compare_sheet(a: dict, b: dict, title: str, sub: list[str], start: float) -> object:
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (W, 1500), BG)
    d = ImageDraw.Draw(img)
    top = _header(d, [title, *sub])
    dur = a["duration"]
    ref = float(np.percentile(np.concatenate([_spec_db(a).ravel(), _spec_db(b).ravel()]), 99.5))
    for x, name in ((a, "A"), (b, "B")):
        h = 240
        _heat(img, top, h, _norm(_spec_db(x), ref - 80, ref), EMBER)
        _curve(d, top, h, x["t"], x["centroid"], dur, 0, 1, (120, 220, 255), log=True)
        _freq_ticks(d, top, h)
        _label(d, top, f"{name}: reassigned spectrogram", "blue: brightness")
        top += h + 6
    h = 240
    diff = spec_diff(a, b, ref)
    _heat(img, top, h, _norm(diff, -24, 24), DIVERGE)
    _freq_ticks(d, top, h)
    _label(d, top, "B - A, dB", "orange: more in B · blue: less in B · ±24 dB full scale")
    top += h + 6
    for x, name in ((a, "A"), (b, "B")):
        h = 84
        z = _resample_cols(x["chroma"], x["ft"][:x["chroma"].shape[1]], dur)
        _heat(img, top, h, z, EMBER)
        for i in (0, 4, 7, 9):
            d.text((GUTTER - 8, top + h - (i + 0.5) * h / 12), PITCH[i], fill=DIM, font=_font(10), anchor="rm")
        _label(d, top, f"{name}: chroma")
        top += h + 6
    # curves: level, brightness, flatness for both
    emax = max(float(np.max(a["energy_db"], initial=-200)), float(np.max(b["energy_db"], initial=-200)))
    for key, lab, lo, hi, logf in (("energy_db", "Level (dB)", emax - 40, emax + 3, False),
                                   ("centroid", "Brightness (centroid, log Hz)", 0, 1, True),
                                   ("flatness", "Noise vs tone (log flatness)", -4, 0, False)):
        h = 90
        d.rectangle([GUTTER, top, W, top + h], fill=(20, 20, 26))
        for x, c in ((a, (200, 200, 210)), (b, (255, 160, 50))):
            v = x[key]
            if key == "flatness":
                v = np.log10(np.maximum(v, 1e-6))
            _curve(d, top, h, x["t"], v, dur, lo, hi, c, log=logf, width=2)
        _label(d, top, lab, "grey: A · orange: B")
        top += h + 6
    _time_axis(d, top, dur, start)
    return img.crop((0, 0, W, top + 26))


def spec_diff(a: dict, b: dict, ref: float) -> np.ndarray:
    """B - A in dB on the pixel grid, quieted where both are below the picture's floor."""
    da, db = _spec_db(a), _spec_db(b)
    floor = ref - 80
    diff = np.maximum(db, floor) - np.maximum(da, floor)
    return diff


def differences(a: dict, b: dict, start: float, n: int = 8, overlap: tuple[float, float] | None = None) -> list[dict]:
    """The stretches where B differs from A (0.5 s smoothing), loudest change first, at most n."""
    ref = float(np.percentile(np.concatenate([_spec_db(a).ravel(), _spec_db(b).ravel()]), 99.5))
    diff = spec_diff(a, b, ref)
    dur = a["duration"]
    cols = diff.shape[1]
    win = max(1, round(0.5 / max(dur / cols, 1e-9)))
    box = np.ones(win)
    # the level of what changed against what A had in that window (like proof's removed layer, per moment)
    raw = np.abs(b["power"] - a["power"]).sum(0)
    if overlap:                                                      # where B has no audio on A's clock (latency)
        c = (np.arange(cols) + 0.5) * dur / cols
        raw[(c < overlap[0] + 0.1) | (c > overlap[1] - 0.1)] = 0
    moved = np.convolve(raw, box, mode="same")
    held = np.convolve(np.maximum(a["power"], b["power"]).sum(0), box, mode="same")
    k = 10 * np.log10(moved / (held + 1e-20) + 1e-12)
    loud = np.convolve(np.maximum(a["power"], b["power"]).sum(0), box, mode="same")
    k[loud < loud.max() * 1e-6] = -120                               # silence on both sides is not a change
    fc = np.sqrt(a["fedges"][:-1] * a["fedges"][1:])
    sec = dur / cols
    on = np.concatenate([[False], k >= CHANGE_FLOOR_DB, [False]])
    starts, ends = np.flatnonzero(on[1:] & ~on[:-1]), np.flatnonzero(~on[1:] & on[:-1])
    spans = []
    for s, e in zip(starts, ends):
        # the smoothing window widens a span by half a window on each side; take it back
        s2, e2 = min(s + win // 2, e - 1), max(e - win // 2, s + 1)
        if e2 <= s2:
            s2, e2 = s, e
        peak = s + int(np.argmax(k[s:e]))
        col = diff[:, s2:e2].mean(1)
        spans.append({"from_s": round(float(start + s2 * sec), 2), "to_s": round(float(start + e2 * sec), 2),
                      "peak_at_s": round(float(start + (peak + 0.5) * sec), 2), "change_db": _r(k[peak], 1),
                      "more_in_b_hz": _r(fc[int(np.argmax(col))], 0) if col.max() > 3 else None,
                      "less_in_b_hz": _r(fc[int(np.argmin(col))], 0) if col.min() < -3 else None})
    spans.sort(key=lambda r: -r["change_db"])
    return sorted(spans[:n], key=lambda r: r["from_s"])


# ----------------------------------------------------------------------------------------------- command
def _load(path: Path, start: float, length: float | None) -> np.ndarray:
    if not path.is_file():
        raise ValueError(f"Provide a local audio file: {path}")
    y = decode(path.resolve(), mono=True)
    a = int(max(0.0, start) * SR)
    b = len(y) if length is None else min(len(y), a + int(length * SR))
    if b - a < SR // 4:
        raise ValueError(f"Less than 0.25 s of audio to look at in {path.name} (check --start/--length)")
    return y[a:b]


def _markdown(title: str, files: list[str], nums: list[dict], extra: list[str]) -> str:
    lines = [f"# {title}", ""]
    for f, n in zip(files, nums):
        lines += [f"## {f}", "", *[f"- {w}" for w in words(n)], ""]
    lines += extra
    lines += ["", ("The sheet, top to bottom: reassigned spectrogram (log frequency) with brightness and rolloff, mel, "
                   "chroma, spectral contrast, noise vs tone with onsets, tempogram. All numbers are in look.json.")]
    return "\n".join(lines) + "\n"


def write(src: Path, out: Path, *, other: Path | None = None, start: float = 0.0, length: float | None = None):
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new output folder: {out}")
    y = _load(src, start, length)
    sub = [f"{src.name} · {len(y) / SR:.1f} s" + (f" from {start:g} s" if start else "")]
    if other is None:
        a = analyse(y)
        n = numbers(a, start)
        sub.append(" · ".join(words(n)[:2]))
        img = sheet(a, "rea-audio look", sub, start)
        info = {"format": "audio-look/1", "file": src.name, "start_s": start, **n}
        md = _markdown("Look", [src.name], [n], [])
    else:
        from . import proof
        z = _load(other, start, length)
        bz, lag, both = proof.align(y, z)
        a, b = analyse(y), analyse(bz)
        na, nb = numbers(a, start), numbers(b, start)
        moments = differences(a, b, start, overlap=(both.start / SR, both.stop / SR))
        sub[0] = f"A: {src.name} · B: {other.name} (on A's clock, {lag / SR * 1000:+.1f} ms) · {len(y) / SR:.1f} s"
        if moments:
            sub.append("Changed: " + ", ".join(f"{m['from_s']:g}-{m['to_s']:g} s" for m in moments[:5]))
        img = compare_sheet(a, b, "rea-audio look: A vs B", sub, start)
        delta = {"centroid_hz": _sub(nb["brightness"]["centroid_median_hz"], na["brightness"]["centroid_median_hz"]),
                 "rolloff_95_hz": _sub(nb["brightness"]["rolloff_95_hz"], na["brightness"]["rolloff_95_hz"]),
                 "flatness": _sig(nb["noise"]["flatness_median"] - na["noise"]["flatness_median"])
                 if None not in (nb["noise"]["flatness_median"], na["noise"]["flatness_median"]) else None,
                 "onsets": nb["rhythm"]["onsets"] - na["rhythm"]["onsets"]}
        info = {"format": "audio-look/1", "a": {"file": src.name, **na}, "b": {"file": other.name, **nb},
                "start_s": start, "latency_samples": lag, "delta": delta, "most_different": moments}
        extra = ["## Where B differs from A", ""]
        extra += [f"- {m['from_s']:g}-{m['to_s']:g} s (peak {m['peak_at_s']:g} s): the change is {m['change_db']:g} dB "
                  "against the program"
                  + (f", more in B around {m['more_in_b_hz']:g} Hz" if m["more_in_b_hz"] else "")
                  + (f", less in B around {m['less_in_b_hz']:g} Hz" if m["less_in_b_hz"] else "") for m in moments]
        if not moments:
            extra.append(f"- Nothing changed above {CHANGE_FLOOR_DB:g} dB against the program.")
        md = _markdown("Look: A vs B", [f"A: {src.name}", f"B: {other.name}"], [na, nb], extra)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        img.save(stage / "Look.png", optimize=True)
        write_json(stage / "look.json", info)
        write_text(stage / "LOOK.md", md)
        publish_folder(stage, out)
    return dict(folder=str(out), sheet=str(out / "Look.png"), **info)


def _sub(x, y, n=0):
    return None if x is None or y is None else round(x - y, n) if n else round(x - y)
