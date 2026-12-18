"""rea-audio model: learn a monophonic instrument from a solo recording, re-play it, and prove how close it is.

Analysis-by-synthesis with tables, not a neural net. The model is a few kilobytes of JSON you can read.

1. Analysis, every 5.8 ms:
   - f0 by pYIN, refined from the first harmonics' peaks;
   - loudness (A-weighted dB);
   - the amplitude of every harmonic under Nyquist;
   - the noise left between the harmonics, in 16 bands (breath, bow, buzz, consonants).
2. Instrument: harmonic and noise levels relative to loudness, tabulated by register (up to 5 pitch ranges) and
   dynamic (3 loudness ranges): timbre follows the performance (the MIDI-DDSP idea). Unvoiced noise (breaths,
   consonants) gets its own table by loudness. Vibrato rate and depth are measured.
3. Performance: Notes.mid (notes, velocity, pitch bend at +-2 semitones, CC11 expression and CC2 breath, thinned
   to an editable density) and lanes.csv (every frame, for a faithful re-render).
4. Render: an additive harmonic + filtered-noise synth plays the lanes through the tables (Dry.wav). Copy.wav
   plays the measured harmonics frame by frame instead: a re-encoding, the ceiling of what the lanes hold.
5. Noise and residual: the stationary floor from the pauses (Noise.wav), and Residual.wav = the part of the
   recording's spectrum the model does not account for. The lanes are read as the mic heard them, so the tables
   learn the instrument in its room; for the room on its own use `rea-audio room`.
6. Proof:
   - f0 error of the render (cents) and loudness error (dB), re-analysed;
   - MR-STFT distance to the recording for the model, the copy, and a plain sawtooth on the same lanes (the
     baseline a table has to beat);
   - held out: tables fitted on the first 70% only, then the last 30% played from its lanes and scored against
     the real last 30%. This is the number that says whether it learned the instrument or re-encoded the take;
   - the residual's level, and its 3 worst seconds.

    rea-audio model solo.wav -o flute
    rea-audio model solo.wav --range 200-2500 -o flute

Monophonic only: one note at a time (voice, flute, sax, violin, a bass line). Chords, a mix, or a solo with a
loud accompaniment break the f0 tracker, and the proof will show it.
"""

from __future__ import annotations

import csv
import io
import itertools
import math
import tempfile
import warnings
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy import ndimage, signal

from .util import SR, decode, publish_folder, write_json, write_text

HOP = 256
NFFT = 4096
MAX_H = 60
NOISE_BANDS = np.geomspace(80, 18000, 17)          # 16 bands
REG_BINS, LOUD_BINS = 5, 3
MIN_CELL = 30                                      # frames a table cell needs before it counts
HELD_OUT = 0.3


# ------------------------------------------------------------------------------------------------ analysis
def _a_weight(freqs: np.ndarray) -> np.ndarray:
    return 10 ** (librosa.A_weighting(np.maximum(freqs, 1.0)) / 10)


def analyse(x: np.ndarray, fmin: float = 60.0, fmax: float = 2000.0) -> dict:
    """Frame lanes: f0, voicing, loudness, harmonic amplitudes (linear), noise band levels (dB)."""
    f0, _, vprob = librosa.pyin(x.astype(np.float32), fmin=fmin, fmax=fmax, sr=SR, frame_length=4096,
                                hop_length=HOP, center=True)
    win = signal.get_window("hann", NFFT)
    S = np.abs(librosa.stft(x.astype(np.float32), n_fft=NFFT, hop_length=HOP, window=win, center=True))
    n = min(S.shape[1], len(f0))
    S, f0, vprob = S[:, :n], f0[:n], vprob[:n]
    freqs = np.fft.rfftfreq(NFFT, 1 / SR)
    power = S ** 2
    loud = 10 * np.log10((power * _a_weight(freqs)[:, None]).sum(0) / (win.sum() ** 2 / 4) + 1e-12)
    voiced = np.nan_to_num(vprob) * np.isfinite(f0)
    f0 = np.where(np.isfinite(f0), f0, 0.0)
    scale = 2.0 / win.sum()
    amps = np.zeros((n, MAX_H))
    harm_mask = np.zeros_like(S, dtype=bool)
    bin_hz = SR / NFFT
    for t in np.flatnonzero(f0 > 0):
        col = S[:, t]
        est = []
        for k in range(1, MAX_H + 1):
            fk = k * f0[t]
            if fk > SR / 2 * 0.95:
                break
            b = round(fk / bin_hz)
            lo, hi = max(1, b - 2), min(len(col) - 2, b + 2)
            if hi <= lo:
                break
            p = lo + int(np.argmax(col[lo:hi + 1]))
            a, m, c = np.log(col[p - 1] + 1e-12), np.log(col[p] + 1e-12), np.log(col[p + 1] + 1e-12)
            den = a - 2 * m + c
            d = min(0.5, max(-0.5, 0.5 * (a - c) / den)) if den < 0 else 0.0
            amps[t, k - 1] = math.exp(m - 0.25 * (a - c) * d) * scale
            if k <= 6 and col[p] > 0:
                est.append(((p + d) * bin_hz / k, col[p]))
            harm_mask[max(0, b - 3):b + 4, t] = True
        if est:
            fs, ws = np.array(est).T
            ok = np.abs(fs / f0[t] - 1) < 0.03
            if ok.any():
                f0[t] = float(np.average(fs[ok], weights=ws[ok]))
    nb = len(NOISE_BANDS) - 1
    noise = np.zeros((n, nb))
    resid = np.where(harm_mask, np.nan, power)
    for i in range(nb):
        sel = (freqs >= NOISE_BANDS[i]) & (freqs < NOISE_BANDS[i + 1])
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(resid[sel], axis=0)
        med = np.where(np.isfinite(med), med, np.median(power[sel], axis=0))
        noise[:, i] = 10 * np.log10(med + 1e-14)
    return {"f0": f0, "voiced": voiced, "loud": loud, "amps": amps, "noise": noise, "frames": n}


# ------------------------------------------------------------------------------------------------ the instrument
def _edges(v: np.ndarray, k: int) -> np.ndarray:
    e = np.unique(np.percentile(v, np.linspace(0, 100, k + 1)))
    return e if len(e) >= 2 else np.array([v.min() - 1, v.max() + 1])


def fit(lanes: dict, frames: np.ndarray | None = None) -> dict:
    """Tables of harmonic and noise level (dB re loudness) by register and dynamic, from the given frames."""
    n = lanes["frames"]
    use = np.ones(n, bool) if frames is None else frames
    vo = use & (lanes["voiced"] > 0.5) & (lanes["f0"] > 0)
    if vo.sum() < MIN_CELL:
        raise ValueError("Too little pitched sound to learn from (under 0.2 s voiced): is it a monophonic solo?")
    reg = np.log2(lanes["f0"][vo])
    loud = lanes["loud"][vo]
    re_, le_ = _edges(reg, min(REG_BINS, max(1, int(vo.sum() // (MIN_CELL * LOUD_BINS))))), _edges(loud, LOUD_BINS)
    nr, nl = len(re_) - 1, len(le_) - 1
    ri = np.clip(np.searchsorted(re_, reg, side="right") - 1, 0, nr - 1)
    li = np.clip(np.searchsorted(le_, loud, side="right") - 1, 0, nl - 1)
    hdb = 20 * np.log10(lanes["amps"][vo] + 1e-9) - loud[:, None]
    hdb[lanes["amps"][vo] <= 0] = np.nan
    ndb = lanes["noise"][vo] - loud[:, None]
    H = np.full((nr, nl, MAX_H), np.nan)
    N = np.full((nr, nl, ndb.shape[1]), np.nan)
    count = np.zeros((nr, nl), int)
    for a in range(nr):
        for b in range(nl):
            m = (ri == a) & (li == b)
            count[a, b] = int(m.sum())
            if m.sum() >= MIN_CELL // 3:
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    H[a, b] = np.nanmedian(hdb[m], 0)
                N[a, b] = np.median(ndb[m], 0)
    H, N = _fill(H), _fill(N)
    un = use & (lanes["voiced"] < 0.2) & (lanes["loud"] > np.percentile(lanes["loud"], 30))
    ule = _edges(lanes["loud"][un], LOUD_BINS) if un.sum() >= MIN_CELL else le_
    U = np.full((len(ule) - 1, ndb.shape[1]), np.nan)
    if un.sum() >= MIN_CELL:
        ul = lanes["loud"][un]
        ui = np.clip(np.searchsorted(ule, ul, side="right") - 1, 0, len(ule) - 2)
        for b in range(len(ule) - 1):
            if (ui == b).sum() >= 5:
                U[b] = np.median(lanes["noise"][un][ui == b] - ul[ui == b, None], 0)
    U = _fill(U[None])[0] if np.isfinite(U).any() else np.nanmedian(N, axis=(0, 1))[None].repeat(len(ule) - 1, 0)
    return {"register_edges_hz": [round(float(2 ** v), 2) for v in re_], "loudness_edges_db": [round(float(v), 2)
                                                                                                 for v in le_],
            "harmonics_db": np.round(H, 2), "noise_db": np.round(N, 2), "cell_frames": count,
            "unvoiced_loudness_edges_db": [round(float(v), 2) for v in ule], "unvoiced_noise_db": np.round(U, 2),
            "noise_band_edges_hz": [round(float(v), 1) for v in NOISE_BANDS], "vibrato": vibrato(lanes, use)}


def _fill(T: np.ndarray) -> np.ndarray:
    """Empty cells take the nearest filled cell (per entry, along register then dynamic)."""
    T = T.copy()
    for k in range(T.shape[2]):
        sl = T[:, :, k]
        ok = np.isfinite(sl)
        if not ok.any():
            sl[:] = -80.0
            continue
        idx = ndimage.distance_transform_edt(~ok, return_distances=False, return_indices=True)
        T[:, :, k] = sl[tuple(idx)]
    return T


def _lookup(table: np.ndarray, edges_r: np.ndarray, edges_l: np.ndarray, reg: np.ndarray,
            loud: np.ndarray) -> np.ndarray:
    """Bilinear interpolation between cell centres (clamped at the ends). table: (R, L, K) -> (n, K)."""
    cr = (edges_r[:-1] + edges_r[1:]) / 2
    cl = (edges_l[:-1] + edges_l[1:]) / 2

    def pos(v, c):
        if len(c) == 1:
            return np.zeros(len(v), int), np.zeros(len(v), int), np.zeros(len(v))
        i = np.clip(np.searchsorted(c, v) - 1, 0, len(c) - 2)
        w = np.clip((v - c[i]) / (c[i + 1] - c[i]), 0, 1)
        return i, i + 1, w

    r0, r1, wr = pos(reg, cr)
    l0, l1, wl = pos(loud, cl)
    return ((1 - wr)[:, None] * ((1 - wl)[:, None] * table[r0, l0] + wl[:, None] * table[r0, l1])
            + wr[:, None] * ((1 - wl)[:, None] * table[r1, l0] + wl[:, None] * table[r1, l1]))


def vibrato(lanes: dict, use: np.ndarray) -> dict:
    """Rate and depth of the pitch wobble in held notes of 0.5 s or more."""
    vo = use & (lanes["voiced"] > 0.5) & (lanes["f0"] > 0)
    lab, _n = ndimage.label(vo)
    rates, depths = [], []
    fr = SR / HOP
    for sl in ndimage.find_objects(lab):
        seg = lanes["f0"][sl]
        if len(seg) < 0.5 * fr:
            continue
        c = 1200 * np.log2(seg / np.median(seg))
        c = c - ndimage.uniform_filter1d(c, int(0.35 * fr), mode="nearest")
        spec = np.abs(np.fft.rfft(c * np.hanning(len(c)), 4096))
        f = np.fft.rfftfreq(4096, 1 / fr)
        band = (f >= 3) & (f <= 9)
        if not band.any() or spec[band].max() < 3 * np.median(spec[1:]):
            continue
        rates.append(float(f[band][np.argmax(spec[band])]))
        depths.append(float(np.std(c) * 2 * math.sqrt(2)))
    if not rates:
        return {"present": False}
    return {"present": True, "rate_hz": round(float(np.median(rates)), 2),
            "depth_cents": round(float(np.median(depths)), 1), "notes": len(rates)}


# ------------------------------------------------------------------------------------------------ render
def _upsample(v: np.ndarray, n: int) -> np.ndarray:
    return np.interp(np.arange(n), np.arange(len(v)) * HOP, v)


def render(lanes: dict, patch: dict | None, n: int, *, copy: bool = False, saw: bool = False,
           seed: int = 0) -> np.ndarray:
    """Harmonics + shaped noise from the lanes. patch=None with copy=True replays the measured harmonics."""
    f0 = lanes["f0"].copy()
    voiced = np.clip((lanes["voiced"] - 0.2) / 0.6, 0, 1) * (f0 > 0)
    # hold f0 through unvoiced gaps so phases stay continuous
    idx = np.flatnonzero(f0 > 0)
    if not len(idx):
        return np.zeros(n)
    f0 = np.interp(np.arange(len(f0)), idx, f0[idx])
    loud = lanes["loud"]
    m = len(f0)
    if copy:
        amp_db = 20 * np.log10(lanes["amps"] + 1e-9)
    elif saw:
        k = np.arange(1, MAX_H + 1)
        amp_db = -20 * np.log10(k)[None, :] + loud[:, None] - 6
    else:
        er, el = np.log2(np.array(patch["register_edges_hz"])), np.array(patch["loudness_edges_db"])
        amp_db = _lookup(np.array(patch["harmonics_db"]), er, el, np.log2(f0), loud) + loud[:, None]
    amp = 10 ** (amp_db / 20) * voiced[:, None]
    out = np.zeros(n)
    step = SR
    phase = np.zeros(MAX_H)
    ks = np.arange(1, MAX_H + 1)
    f_up_all = _upsample(f0, n)
    for a in range(0, n, step):
        b = min(n, a + step)
        fseg = f_up_all[a:b]
        ph = phase[None, :] + 2 * np.pi * np.cumsum(fseg[:, None] * ks[None, :], 0) / SR
        phase = ph[-1] % (2 * np.pi)
        t = np.arange(a, b)
        fr = t / HOP
        i0 = np.clip(fr.astype(int), 0, m - 1)
        i1 = np.clip(i0 + 1, 0, m - 1)
        w = (fr - i0)[:, None]
        A = (1 - w) * amp[i0] + w * amp[i1]
        A = A * np.clip((SR / 2 * 0.95 - fseg[:, None] * ks[None, :]) / 500, 0, 1)
        out[a:b] = np.sum(A * np.sin(ph), 1)
    if copy:
        ndb = lanes["noise"]
    elif saw:
        ndb = np.full_like(lanes["noise"], -120.0)
    else:
        er, el = np.log2(np.array(patch["register_edges_hz"])), np.array(patch["loudness_edges_db"])
        nv = _lookup(np.array(patch["noise_db"]), er, el, np.log2(f0), loud) + loud[:, None]
        ue = np.array(patch["unvoiced_loudness_edges_db"])
        U = np.array(patch["unvoiced_noise_db"])
        ui = np.clip(np.searchsorted(ue, loud, side="right") - 1, 0, len(U) - 1)
        nu = U[ui] + loud[:, None]
        v = voiced[:, None]
        ndb = 10 * np.log10(v * 10 ** (nv / 10) + (1 - v) * 10 ** (nu / 10) + 1e-14)
    return out + _noise(ndb, n, seed)


def _noise(ndb: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Noise whose STFT median power per band and frame follows ndb (dB of |S|^2 per bin, as analysed)."""
    rng = np.random.default_rng(seed)
    freqs = np.fft.rfftfreq(NFFT, 1 / SR)
    centres = np.sqrt(NOISE_BANDS[:-1] * NOISE_BANDS[1:])
    lvl = np.stack([np.interp(np.log(np.maximum(freqs, 1)), np.log(centres), row) for row in ndb], 1)
    mag = 10 ** (lvl / 20) / math.sqrt(math.log(2))          # median of |noise|^2 is ln2 x its mean
    mag[freqs < NOISE_BANDS[0] * 0.7] = 0
    frames = mag.shape[1]
    win = signal.get_window("hann", NFFT)
    white = rng.standard_normal(n + NFFT)
    W = librosa.stft(white.astype(np.float32), n_fft=NFFT, hop_length=HOP, window=win, center=True)[:, :frames]
    norm = math.sqrt(np.sum(win ** 2))                       # |STFT| of unit white noise per bin
    y = librosa.istft(W / norm * mag[:, : W.shape[1]], hop_length=HOP, window=win, center=True, length=n)
    return y


# ------------------------------------------------------------------------------------------------ performance
def notes(lanes: dict) -> list[dict]:
    """Note events from voicing, pitch jumps over 0.6 semitone that hold 40 ms, and 6 dB loudness jumps."""
    fr = SR / HOP
    vo = (lanes["voiced"] > 0.5) & (lanes["f0"] > 0)
    midi = np.where(vo, 69 + 12 * np.log2(np.maximum(lanes["f0"], 1) / 440), np.nan)
    sm = ndimage.median_filter(np.nan_to_num(midi), 9)
    out = []
    lab, _ = ndimage.label(vo)
    hold = int(0.04 * fr)
    for sl in ndimage.find_objects(lab):
        a, b = sl[0].start, sl[0].stop
        if b - a < int(0.04 * fr):
            continue
        cuts = [a]
        ref = np.median(sm[a:a + hold])
        i = a + hold
        while i < b - hold:
            jump = abs(sm[i] - ref) > 0.6 and abs(np.median(sm[i:i + hold]) - ref) > 0.6
            rise = lanes["loud"][i] - lanes["loud"][max(a, i - int(0.03 * fr))] > 6
            if (jump or rise) and i - cuts[-1] > hold:
                cuts.append(i)
                ref = np.median(sm[i:i + hold])
                i += hold
            else:
                i += 1
        cuts.append(b)
        for s, e in itertools.pairwise(cuts):
            pitch = round(float(np.median(sm[s:e])))
            out.append({"start_s": s / fr, "end_s": e / fr, "pitch": pitch,
                        "peak_db": float(lanes["loud"][s:e].max())})
    if out:
        lo, hi = min(n["peak_db"] for n in out), max(n["peak_db"] for n in out)
        for n in out:
            n["velocity"] = round(30 + 97 * (n["peak_db"] - lo) / max(hi - lo, 1e-6))
    return out


def write_midi(lanes: dict, events: list[dict], path: Path, *, program: int = 73) -> dict:
    import pretty_midi
    fr = SR / HOP
    pm = pretty_midi.PrettyMIDI(initial_tempo=120)
    inst = pretty_midi.Instrument(program=program, name="model")
    for n in events:
        inst.notes.append(pretty_midi.Note(velocity=n["velocity"], pitch=int(np.clip(n["pitch"], 0, 127)),
                                           start=n["start_s"], end=max(n["end_s"], n["start_s"] + 0.02)))
    midi = 69 + 12 * np.log2(np.maximum(lanes["f0"], 1) / 440)
    bends = ccs = 0
    last_b, last_e, last_br = None, None, None
    step = max(1, int(fr / 50))                       # 50 lane points a second, sent only when they move
    loud = lanes["loud"]
    lo, hi = np.percentile(loud, 5), np.percentile(loud, 99)
    nl = lanes["noise"].mean(1) - loud
    for n in events:
        a, b = int(n["start_s"] * fr), int(n["end_s"] * fr)
        for t in range(a, b, step):
            v = int(np.clip((midi[t] - n["pitch"]) / 2 * 8191, -8192, 8191)) if lanes["f0"][t] > 0 else 0
            if last_b is None or abs(v - last_b) > 80:
                inst.pitch_bends.append(pretty_midi.PitchBend(v, t / fr))
                last_b, bends = v, bends + 1
            e = int(np.clip((loud[t] - lo) / max(hi - lo, 1e-6) * 127, 0, 127))
            if last_e is None or abs(e - last_e) >= 3:
                inst.control_changes.append(pretty_midi.ControlChange(11, e, t / fr))
                last_e, ccs = e, ccs + 1
            br = int(np.clip((nl[t] + 60) / 40 * 127, 0, 127))
            if last_br is None or abs(br - last_br) >= 4:
                inst.control_changes.append(pretty_midi.ControlChange(2, br, t / fr))
                last_br, ccs = br, ccs + 1
    pm.instruments.append(inst)
    pm.write(str(path))
    dur = lanes["frames"] / fr
    return {"notes": len(events), "pitch_bends": bends, "controllers": ccs,
            "events_per_s": round((len(events) * 2 + bends + ccs) / max(dur, 1e-6), 1)}


def lanes_csv(lanes: dict) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["time_s", "f0_hz", "voiced", "loudness_db", *[f"noise_{int(a)}_{int(b)}_db"
                                                              for a, b in itertools.pairwise(NOISE_BANDS)]])
    for t in range(lanes["frames"]):
        w.writerow([round(t * HOP / SR, 4), round(float(lanes["f0"][t]), 2), round(float(lanes["voiced"][t]), 3),
                    round(float(lanes["loud"][t]), 2), *[round(float(v), 1) for v in lanes["noise"][t]]])
    return buf.getvalue()


# ------------------------------------------------------------------------------------------------ proof
def _slice(lanes: dict, a: int, b: int) -> dict:
    return {k: (v[a:b] if isinstance(v, np.ndarray) else v) for k, v in lanes.items()} | {"frames": b - a}


def pitch_error_cents(ref: dict, est: dict) -> tuple[float | None, float | None]:
    """Median |cents| between two analyses on frames both call voiced, and the % of those frames off by > 50 cents
    (octave slips and wrong notes: one slip in RMS would swamp the median, so they are counted apart)."""
    n = min(ref["frames"], est["frames"])
    m = (ref["voiced"][:n] > 0.5) & (est["voiced"][:n] > 0.5) & (ref["f0"][:n] > 0) & (est["f0"][:n] > 0)
    if m.sum() < 10:
        return None, None
    c = np.abs(1200 * np.log2(est["f0"][:n][m] / ref["f0"][:n][m]))
    ok = c <= 50
    return (float(np.median(c[ok])) if ok.any() else None), float(100 * (1 - ok.mean()))


def worst_windows(rec: np.ndarray, res: np.ndarray, k: int = 3) -> list[dict]:
    n = len(rec) // SR
    if n < 1:
        return []
    er = (rec[: n * SR] ** 2).reshape(n, SR).sum(1)
    ee = (res[: n * SR] ** 2).reshape(n, SR).sum(1)
    db = 10 * np.log10(ee / (er + 1e-20) + 1e-20)
    db[er < er.max() * 1e-4] = -np.inf
    out = []
    for i in np.argsort(-db)[:k]:
        if np.isfinite(db[i]):
            out.append({"from_s": int(i), "to_s": int(i + 1), "residual_db": round(float(db[i]), 1)})
    return out


def spectral_residual(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """What the render misses: the recording's magnitude above the render's, on the recording's phase.

    A plain waveform difference would be meaningless here (the synth's phases are its own), so this is the
    part of the recording's spectrum the model does not account for."""
    win = signal.get_window("hann", NFFT)
    X = librosa.stft(x.astype(np.float32), n_fft=NFFT, hop_length=NFFT // 4, window=win)
    Y = np.abs(librosa.stft(y.astype(np.float32), n_fft=NFFT, hop_length=NFFT // 4, window=win))
    m = min(X.shape[1], Y.shape[1])
    R = X.copy()
    mag = np.abs(X[:, :m])
    R[:, :m] = X[:, :m] * (np.maximum(mag - Y[:, :m], 0.0) / (mag + 1e-12))
    return librosa.istft(R, hop_length=NFFT // 4, window=win, length=len(x)).astype(np.float32)


def _gain_match(y: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return y * math.sqrt(float(np.sum(ref ** 2)) / (float(np.sum(y ** 2)) + 1e-20))


def model(x: np.ndarray, fmin: float = 60.0, fmax: float = 2000.0) -> dict:
    """Everything in memory: lanes, patch, renders, room, residual and the proof."""
    from . import proof
    from . import room as rm
    n = len(x)
    lanes = analyse(x, fmin, fmax)
    if (lanes["voiced"] > 0.5).sum() < MIN_CELL:
        raise ValueError("Too little pitched sound to learn from: is it a monophonic solo?")
    patch = fit(lanes)
    dry = render(lanes, patch, n)
    copy = render(lanes, None, n, copy=True)
    saw = _gain_match(render(lanes, None, n, saw=True), x)
    # The lanes are read off the recording as the mic heard it, so the tables learn the instrument in its room
    # (reverb tails land in the noise lanes and the harmonic levels). Splitting the room back out from a synth
    # whose phases are its own did not hold up in testing (RT60 off by 2-3x), so it is not attempted here.
    residual = spectral_residual(x, dry)
    tone, tone_info = rm.room_tone(x, max(1.0, n / SR))
    re = analyse(dry, fmin, fmax)
    vo = (lanes["voiced"] > 0.5) & (re["voiced"] > 0.5)
    m = min(len(vo), re["frames"])
    loud_err = float(np.sqrt(np.mean((lanes["loud"][:m][vo[:m]] - re["loud"][:m][vo[:m]]) ** 2))) if vo.any() else None
    # held out: learn on the first 70% of frames, play the rest from its lanes
    cut_f = int(lanes["frames"] * (1 - HELD_OUT))
    cut = cut_f * HOP
    held = {}
    if lanes["frames"] - cut_f > 2 * SR / HOP:
        first = np.zeros(lanes["frames"], bool)
        first[:cut_f] = True
        try:
            p70 = fit(lanes, first)
            tail = _slice(lanes, cut_f, lanes["frames"])
            tn = n - cut
            ho = render(tail, p70, tn, seed=1)
            ho_full = render(tail, patch, tn, seed=1)
            hos = _gain_match(render(tail, None, tn, saw=True), x[cut:])
            xt = x[cut:]

            held = {"from_s": round(cut / SR, 2), "seconds": round(tn / SR, 2),
                    "model_70": proof.mrstft(xt, ho), "model_all": proof.mrstft(xt, ho_full),
                    "sawtooth": proof.mrstft(xt, hos)}
        except ValueError as e:
            held = {"skipped": str(e)}
    pe, slips = pitch_error_cents(lanes, re)
    proof_info = {
        "pitch_error_cents": _r(pe, 1),
        "pitch_slips_pct": _r(slips, 1),
        "loudness_error_db": _r(loud_err, 2),
        "mrstft": {"model": proof.mrstft(x, dry), "copy": proof.mrstft(x, copy), "sawtooth": proof.mrstft(x, saw)},
        "held_out": held,
        "residual_db": _r(10 * math.log10(float(np.sum(residual ** 2)) / (float(np.sum(x ** 2)) + 1e-20) + 1e-20), 1),
        "worst_seconds": worst_windows(x, residual),
    }
    return {"lanes": lanes, "patch": patch, "dry": dry, "copy": copy, "residual": residual, "tone": tone, "tone_info": tone_info, "proof": proof_info}


def _r(v, n=2):
    return None if v is None or not np.isfinite(v) else round(float(v), n)


def _patch_json(p: dict) -> dict:
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in p.items()}


def words(pr: dict, patch: dict) -> list[str]:
    m = pr["mrstft"]
    out = [(f"Pitch: the render is within {pr['pitch_error_cents']} cents of the recording (median, voiced frames), "
            f"with {pr['pitch_slips_pct']}% of frames off by more than 50 cents; loudness within "
            f"{pr['loudness_error_db']} dB.")]
    head = (f"Timbre (MR-STFT, lower is closer): model {m['model']}, frame-by-frame copy {m['copy']}, plain "
            f"sawtooth {m['sawtooth']}.")
    if m["model"] <= m["copy"]:
        tail = " The tables are as close as re-encoding every frame, from a few kilobytes."
    elif m["model"] >= m["sawtooth"]:
        tail = " The tables are no closer than a sawtooth: this sound is not a pitched solo the model can learn."
    else:
        gain = (m["sawtooth"] - m["model"]) / (m["sawtooth"] - m["copy"])
        tail = f" The tables close {gain * 100:.0f}% of the gap from a sawtooth to re-encoding every frame."
    out.append(head + tail)
    h = pr["held_out"]
    if "model_70" in h:
        verdict = ("it learned the instrument: notes it never saw sound about as close as the ones it learned from"
                   if h["model_70"] <= h["model_all"] * 1.1 else
                   "it learned part of the instrument: unseen notes are further off than learned ones")
        if h["model_70"] >= h["sawtooth"]:
            verdict = "it did not generalise: on unseen notes it is no better than a sawtooth"
        out.append(f"Held out (last {h['seconds']} s, never seen): {h['model_70']} against {h['model_all']} when it "
                   f"had seen them and {h['sawtooth']} for a sawtooth: {verdict}.")
    v = patch["vibrato"]
    if v.get("present"):
        out.append(f"Vibrato: {v['rate_hz']} Hz, {v['depth_cents']} cents peak to peak ({v['notes']} notes).")
    return out


def write(src: Path, out: Path, *, fmin: float = 60.0, fmax: float = 2000.0) -> dict:
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new output folder: {out}")
    if not src.is_file():
        raise ValueError(f"Provide a local audio file: {src}")
    if not 20 <= fmin < fmax <= 5000:
        raise ValueError("--range is LOW-HIGH Hz within 20-5000")
    x = decode(src.resolve(), sr=SR, mono=True).astype(np.float64)
    if len(x) < 3 * SR:
        raise ValueError("Give at least 3 seconds of solo")
    r = model(x, fmin, fmax)
    lanes, patch, pr = r["lanes"], r["patch"], r["proof"]
    events = notes(lanes)
    out.parent.mkdir(parents=True, exist_ok=True)
    pj = _patch_json(patch)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        st = Path(tmp) / "result"
        for d in ("instrument", "performance", "render", "residual"):
            (st / d).mkdir(parents=True)
        write_json(st / "instrument" / "patch.json", {"format": "rea-audio-patch/1", **pj}, compact=True)
        midi_info = write_midi(lanes, events, st / "performance" / "Notes.mid")
        write_text(st / "performance" / "lanes.csv", lanes_csv(lanes))
        for name, y in (("render/Dry.wav", r["dry"]), ("render/Copy.wav", r["copy"]),
                        ("residual/Residual.wav", r["residual"]), ("residual/Noise.wav", r["tone"])):
            sf.write(st / name, y.astype(np.float32), SR, subtype="FLOAT")
        size = len((st / "instrument" / "patch.json").read_bytes())
        honesty = None
        if (pr["pitch_slips_pct"] or 0) > 10:
            honesty = (f"{pr['pitch_slips_pct']}% of voiced frames re-analyse more than 50 cents off: this is probably "
                       "not one note at a time (a chord, two players, a loud backing) or the --range is wrong. "
                       "Do not trust the tables.")
        elif midi_info["events_per_s"] > 60:
            honesty = (f"Notes.mid carries {midi_info['events_per_s']} events a second: a re-render from it is close "
                       "to a re-encoding of this take. Judge the model on the held-out score.")
        info = {"format": "audio-model/1", "source": src.name, "seconds": round(len(x) / SR, 2),
                "patch_bytes": size, "performance": midi_info, "proof": pr, "noise": r["tone_info"], "honesty": honesty}
        write_json(st / "proof.json", info)
        md = ["# Model", "", (f"{src.name}: {info['seconds']} s, {midi_info['notes']} notes. The instrument is "
                              f"instrument/patch.json ({size / 1024:.1f} KB of tables)."), "", *[f"- {w}" for w in words(pr, patch)],
              f"- Residual {pr['residual_db']} dB under the recording; worst seconds: "
              + ", ".join(f"{w['from_s']}-{w['to_s']} s ({w['residual_db']} dB)" for w in pr["worst_seconds"]) + ".",
              (f"- Notes.mid: {midi_info['notes']} notes, {midi_info['pitch_bends']} pitch bends, "
               f"{midi_info['controllers']} controller moves ({midi_info['events_per_s']} events/s); lanes.csv has "
               "every frame."), ""]
        if honesty:
            md += [honesty, ""]
        md += [("The tables learn the instrument as the mic heard it, room included. To read the room on its own, "
                "run `rea-audio room` on the recording."), "",
               ("Listen: render/Dry.wav (the model), render/Copy.wav (frame-by-frame re-encoding), "
                "residual/Residual.wav (what it misses), residual/Noise.wav (the floor).")]
        write_text(st / "MODEL.md", "\n".join(md) + "\n")
        publish_folder(st, out)
    return {"folder": str(out), **info}
