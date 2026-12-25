"""rea-audio room: what room a recording was made in, its room tone, and (with a dry take or a sweep) its IR.

Three things, from what you have:

1. Any recording (blind). The decay time (RT60) per octave and the early decay time (EDT), read from the
   recording's own free decays: every place a note or word stops and the room rings out. In each octave band the
   level envelope (10 ms frames) is searched for stretches that fall by 15 dB or more; a line is fitted to each
   past its first 5 dB (the source letting go), and only straight ones count. The headline RT60 is the median
   of every clean decay from 500 Hz to 2 kHz.
2. Room tone. The recording's pauses (frames within 4 dB of its quietest level and 10 dB under its loud parts,
   200 ms or longer) are cut out,
   joined with equal-power crossfades and looped to the length asked for, ready to fill an edit. With under a
   second of pause, the tone is synthesized as noise shaped to the quietest frames instead (and the report says
   so). Its level, its octave spectrum and any mains hum are reported.
3. With `--dry` (the same performance before the room, or a sweep you played into it: `--make-sweep`), the
   impulse response itself: Welch cross-spectra over 6 s windows for long material, one regularized
   deconvolution for a sweep, cut where it meets its own noise floor. From the
   IR: RT60 (T20) and EDT per octave, DRR, C50, C80 and pre-delay, and IR.wav for any convolution reverb.
   The fit says how much of the room recording the dry take through that IR explains.

    rea-audio room recording.wav -o room
    rea-audio room recording.wav --dry close-mic.wav -o room
    rea-audio room --make-sweep -o sweep        # play Sweep.wav in the room, record it, then:
    rea-audio room swept.wav --dry sweep/Sweep.wav -o room

Blind numbers are estimates and come with how many decays they rest on. A recording with no pauses (a dense
mix, a held drone) has few free decays; the report says when there are too few to trust.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

from .util import SR, decode, file_rate, publish_folder, resample, save_wav, write_json, write_text

OCT = (125, 250, 500, 1000, 2000, 4000, 8000)
FRAME = int(0.01 * SR)
MIN_DROP_DB = 15.0
MIN_DECAYS = 4
CLEAR_DB = 25.0           # an impulse response needs this much decay clear of its noise to be timed
RISE_DB = 3.0             # a decay ends where the level climbs this far over its lowest point so far


def _r(x, n=2):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def _db(p):
    return 10 * np.log10(np.maximum(p, 1e-20))


def _band(x: np.ndarray, c: float) -> np.ndarray:
    hi = min(c * math.sqrt(2), SR / 2 * 0.95)
    sos = signal.butter(4, [c / math.sqrt(2), hi], "bandpass", fs=SR, output="sos")
    return signal.sosfilt(sos, x)


# ------------------------------------------------------------------------------------------------ blind decay
def decays(env: np.ndarray, floor: float) -> list[tuple[float, float, float]]:
    """(rt60_s, edt_s, r2) for each free decay in a 10 ms dB envelope."""
    out = []
    n = len(env)
    peaks, _ = signal.find_peaks(env, distance=5, prominence=6)
    for p in peaks:
        end, low, low_i = p, env[p], p
        while end + 1 < n and env[end + 1] <= low + RISE_DB and env[end + 1] > floor + 5:
            end += 1
            if env[end] < low:
                low, low_i = env[end], end
        seg = env[p:low_i + 1]
        if len(seg) < 8 or seg[0] - seg.min() < MIN_DROP_DB:
            continue
        last = int(np.argmin(seg))
        seg = seg[:last + 1]
        start = int(np.argmax(seg <= seg[0] - 5))                # skip the first 5 dB (the source letting go)
        y = seg[start:]
        if len(y) < 6 or y[0] - y[-1] < 10:
            continue
        t = np.arange(len(y)) * FRAME / SR
        slope, icpt = np.polyfit(t, y, 1)
        if slope >= 0:
            continue
        fit = slope * t + icpt
        r2 = 1 - np.sum((y - fit) ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-12)
        e10 = int(np.argmax(seg <= seg[0] - 10))
        edt = None
        if e10 > 1:
            te = np.arange(e10 + 1) * FRAME / SR
            s_e = np.polyfit(te, seg[:e10 + 1], 1)[0]
            edt = -60 / s_e if s_e < 0 else None
        out.append((-60.0 / slope, edt, float(r2)))
    return out


def blind(x: np.ndarray) -> dict:
    """RT60 and EDT per octave from the recording's own free decays; the headline pools 500 Hz to 2 kHz."""
    m = x.mean(1) if x.ndim == 2 else x
    res = {"by_octave": {}, "decays_used": {}}
    pool, pool_edt = [], []
    for c in OCT:
        b = _band(m, c)
        n = len(b) // FRAME
        if n < 50:
            break
        env = _db(ndimage.uniform_filter1d((b[: n * FRAME] ** 2).reshape(n, FRAME).mean(1), 3))
        floor = float(np.percentile(env, 5))
        ds = [d for d in decays(env, floor) if d[2] >= 0.9 and 0.05 < d[0] < 15]
        res["decays_used"][str(c)] = len(ds)
        rts = [d[0] for d in ds]
        edts = [d[1] for d in ds if d[1] is not None]
        if c in (500, 1000, 2000):
            pool += rts
            pool_edt += edts
        if len(rts) >= MIN_DECAYS:
            res["by_octave"][str(c)] = {"rt60_s": _r(np.median(rts)),
                                        "edt_s": _r(np.median(edts)) if len(edts) >= MIN_DECAYS else None}
    res["rt60_s"] = _r(np.median(pool)) if len(pool) >= MIN_DECAYS else None
    res["edt_s"] = _r(np.median(pool_edt)) if len(pool_edt) >= MIN_DECAYS else None
    res["confidence"] = ("none" if res["rt60_s"] is None else
                         "low" if len(pool) < 10 else "medium" if len(pool) < 25 else "high")
    return res


# ------------------------------------------------------------------------------------------------ IR
def _edc(h: np.ndarray) -> np.ndarray:
    e = np.cumsum((h ** 2)[::-1])[::-1]
    return _db(e / (e[0] + 1e-30))


def _slope_time(edc: np.ndarray, top: float, bottom: float) -> float | None:
    i0, i1 = int(np.argmax(edc <= top)), int(np.argmax(edc <= bottom))
    if edc[-1] > bottom or i1 <= i0 + 2:
        return None
    t = np.arange(i0, i1) / SR
    s = np.polyfit(t, edc[i0:i1], 1)[0]
    return -60 / s if s < 0 else None


def _decay_time(h: np.ndarray, clear: float) -> float | None:
    """RT60 from the part of a decay (from its peak on) that stands clear of the noise: -5 to -25 dB (T20) with 35 dB
    clear, down to -5 to -15 dB (T10) with 25. Less than that and the time read would be the noise's, so there is none.
    The energy the decay would have had past the cut is added back (ISO 3382-1); without it, long decays read short."""
    if clear < CLEAR_DB:
        return None
    left = np.cumsum((h ** 2)[::-1])[::-1]
    edc, missing, rt = _db(left / (left[0] + 1e-30)), 0.0, None
    for _ in range(4):
        rt = _slope_time(edc, -5, -min(25.0, clear - 10))
        if rt is None:
            return None
        a = int(np.argmax(edc <= -5))
        gone = 10 ** (-6 * (len(h) - a) / SR / rt)          # the share of what is left at -5 dB that lies past the cut
        missing = float(left[a]) * gone / max(1 - gone, 0.1)
        edc = _db((left + missing) / (left[0] + missing + 1e-30))
    return rt


def _floor(tail: np.ndarray) -> tuple[np.ndarray, float | None]:
    """The 10 ms level envelope and the noise floor it ends in; None when it is still falling at its end."""
    n = len(tail) // FRAME
    if n < 10:
        return np.zeros(0), None
    env = _db((tail[: n * FRAME] ** 2).reshape(n, FRAME).mean(1))
    a, b, c = (int(k * n) for k in (0.6, 0.74, 0.88))       # stop short of the end: an estimated IR is faded there
    before, late = float(np.median(env[a:b])), float(np.median(env[b:c]))
    if before - late > 3 or env.max() - late > 90:          # still decaying, or down in the numerical dust
        return env, None
    return env, late


def _reach(tail: np.ndarray) -> float:
    """How many dB of the decay stand clear of its noise floor (100 when it has none)."""
    env, floor = _floor(tail)
    return 100.0 if floor is None else float(env.max() - floor)


def _floor_cut(tail: np.ndarray, subtract: bool = True) -> np.ndarray:
    """Cut a decay where it meets its noise floor and take that floor's power out (Lundeby-style). A tail that is
    still falling at its end (a clean or synthetic IR) has no floor: it is kept whole."""
    w = FRAME
    n = len(tail) // w
    env, floor = _floor(tail)
    if floor is None:
        return tail
    smooth = ndimage.uniform_filter1d(env, 3)
    pk = int(np.argmax(smooth))
    below = np.flatnonzero(smooth[pk:] < floor + 5)
    end = (pk + int(below[0])) * w if len(below) else n * w
    # A quiet gap before an isolated reflection is not the end of the response.
    # Keep clearly resolved returns, with room for the 20 ms export fade. The
    # peak-relative bound avoids chasing numerical leakage in a quiet tail.
    strong = np.flatnonzero(env > max(floor + 15, float(env.max()) - 48))
    if strong.size and strong[-1] * w >= end:
        end = min(len(tail), (int(strong[-1]) + 4) * w)
    cut = tail[: max(end, 5 * w)]
    if not subtract:
        return cut
    e = cut ** 2 - 10 ** (floor / 10)
    return np.sign(cut) * np.sqrt(np.maximum(e, 0))


def trim(h: np.ndarray, subtract: bool = True) -> tuple[np.ndarray, int]:
    """The IR from 2 ms before its peak to where it meets its noise floor. For timing, that floor is taken out too; the
    exported IR keeps its samples as they are."""
    pk = int(np.argmax(np.abs(h)))
    a = max(0, pk - int(0.002 * SR))
    out = _floor_cut(h[a:], subtract).copy()
    fade = min(len(out) // 4, int(0.02 * SR))
    if fade > 1:
        out[-fade:] *= np.hanning(2 * fade)[fade:]
    return out, pk - a


def _isolated_returns(h: np.ndarray, peak: int) -> list[float]:
    """Report distinct impulses only when they explain most of the late energy."""
    block = int(.030 * SR)
    tail = h[peak + block:]
    if not len(tail) or h[peak] == 0:
        return []
    radius = round(.002 * SR)
    peaks, _ = signal.find_peaks(np.r_[0, abs(tail), 0], height=.08 * abs(h[peak]), distance=block)
    peaks -= 1
    if not 1 <= len(peaks) <= 10:
        return []
    energy = sum(np.sum(tail[max(0, p - radius):p + radius + 1] ** 2) for p in peaks)
    if energy < .85 * np.sum(tail ** 2):
        return []
    return [round(float((p + block) * 1000 / SR), 2) for p in peaks]


def ir_metrics(h: np.ndarray) -> dict:
    """RT60 (T20) and EDT per octave and as T_mid (500 Hz and 1 kHz), broadband T20/T30/EDT, DRR, C50, C80 and
    pre-delay."""
    raw = h[max(0, int(np.argmax(np.abs(h))) - int(0.002 * SR)):]
    reach = _reach(raw)
    h, pk = trim(h)
    d_end = pk + int(0.0025 * SR)
    e_dir = float(np.sum(h[:d_end] ** 2))
    e_rev = float(np.sum(h[d_end:] ** 2))

    def clarity(ms):
        k = pk + int(ms / 1000 * SR)
        if reach < CLEAR_DB or not np.any(h[k:]):
            return None
        return 10 * math.log10(float(np.sum(h[:k] ** 2)) / (float(np.sum(h[k:] ** 2)) + 1e-20) + 1e-20)

    edc = _edc(h[pk:])
    after = h[d_end:]
    env = ndimage.uniform_filter1d(after ** 2, int(0.001 * SR)) if len(after) else after
    first = int(np.argmax(env >= 0.1 * env.max())) if len(env) and env.max() > 0 else 0
    out = {"isolated_returns_ms": _isolated_returns(h, pk),
           "rt60_s": None, "edt_s": None, "clear_of_noise_db": _r(reach, 1),
           "rt60_broadband_s": _r(_decay_time(h[pk:], reach)),
           "t30_broadband_s": _r(_slope_time(edc, -5, -35)) if reach >= 45 else None,
           "edt_broadband_s": _r(_slope_time(edc, 0, -10)) if reach >= CLEAR_DB else None,
           "drr_db": _r(10 * math.log10(e_dir / (e_rev + 1e-20) + 1e-20), 1),
           "c50_db": _r(clarity(50), 1), "c80_db": _r(clarity(80), 1),
           "predelay_ms": _r((d_end - pk + first) / SR * 1000, 1), "length_s": _r(len(h) / SR, 3),
           "by_octave": {}}
    for c in OCT:
        hb = _band(raw if reach < 100 else np.r_[h, np.zeros(int(0.05 * SR))], c)
        clear = _reach(hb)                                # each octave is cut at its own noise floor
        hb, start = trim(hb)
        e = _edc(hb)
        out["by_octave"][str(c)] = {"rt60_s": _r(_decay_time(hb[start:], clear)),
                                    "edt_s": _r(_slope_time(e, 0, -10)) if clear >= CLEAR_DB else None}
    for key in ("rt60_s", "edt_s"):                       # the headline is T_mid: the 500 Hz and 1 kHz octaves
        mids = [out["by_octave"][k][key] for k in ("500", "1000") if out["by_octave"][k][key]]
        out[key] = _r(np.mean(mids)) if mids else out[key.replace("_s", "_broadband_s")] if reach == 100 else None
    return out


def estimate_ir(dry: np.ndarray, wet: np.ndarray) -> tuple[np.ndarray, int]:
    """IR from dry to wet. Long material: Welch cross-spectra over 6 s windows (fxmatch's estimator, longer).
    Short material (a sweep): one regularized deconvolution over the whole file, so a long tail still fits."""
    from .fxmatch import fit_ir
    if len(dry) >= 4 * 2 ** 18:
        h, pre = fit_ir(dry, wet, 2 ** 18)
        # An echo that comes t later overlaps the window by less, so Welch reads it low by the window's own
        # autocorrelation at t. Put that back, or long rooms read short, but only as far as the decay stands clear of
        # the noise: past that point it would only turn the noise up.
        n, pk = len(h), int(np.argmax(np.abs(h)))
        shrink = np.fft.irfft(np.abs(np.fft.rfft(np.hanning(n), 2 * n)) ** 2)[:n]
        lag = np.minimum(np.abs(np.arange(n) - pre), len(_floor_cut(h[pk:], subtract=False)))
        return h / np.maximum(shrink[lag] / shrink[0], 0.316), pre
    n = 1 << math.ceil(math.log2(len(dry) + len(wet)))
    x, y = np.fft.rfft(dry, n), np.fft.rfft(wet, n)
    p = np.abs(x) ** 2
    h = np.fft.irfft(np.conj(x) * y / (p + 1e-3 * float(np.median(p)) + 1e-20), n)
    pre = int(0.010 * SR)
    return np.r_[h[-pre:], h[: len(wet) - pre]], pre


def through(x: np.ndarray, h: np.ndarray, pre: int) -> np.ndarray:
    """x through the IR as exported: cut at its noise floor, with the timing it was estimated at."""
    ir, peak = trim(h, subtract=False)
    zero = peak + pre - int(np.argmax(np.abs(h)))
    return signal.fftconvolve(x, np.r_[np.zeros(max(0, -zero)), ir])[max(0, zero):][: len(x)]


def make_sweep(seconds: float = 8.0, f0: float = 20.0, f1: float = 20000.0) -> np.ndarray:
    """An exponential sine sweep (Farina) at -6 dBFS with 2 s of silence after it, faded in and out."""
    t = np.arange(int(seconds * SR)) / SR
    k = seconds / math.log(f1 / f0)
    s = 0.5 * np.sin(2 * np.pi * f0 * k * (np.exp(t / k) - 1))
    f = int(0.05 * SR)
    s[:f] *= np.hanning(2 * f)[:f]
    s[-f:] *= np.hanning(2 * f)[f:]
    return np.r_[s, np.zeros(2 * SR)]


# ------------------------------------------------------------------------------------------------ room tone
def pauses(x: np.ndarray, min_s: float = 0.2) -> list[tuple[int, int]]:
    m = x.mean(1) if x.ndim == 2 else x
    w = int(0.02 * SR)
    n = len(m) // w
    lv = _db((m[: n * w] ** 2).reshape(n, w).mean(1))
    quiet = (lv <= np.percentile(lv, 10) + 4) & (lv <= np.percentile(lv, 90) - 10)
    quiet = ndimage.binary_opening(quiet, np.ones(3))
    lab, _ = ndimage.label(quiet)
    out = []
    trim_f = 2
    for sl in ndimage.find_objects(lab):
        a, b = sl[0].start + trim_f, sl[0].stop - trim_f
        if (b - a) * w >= min_s * SR:
            out.append((a * w, b * w))
    return out


def room_tone(x: np.ndarray, seconds: float, seed: int = 0) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    segs = pauses(x)
    total = sum(b - a for a, b in segs)
    chans = x if x.ndim == 2 else x[:, None]
    n_out = int(seconds * SR)
    fade = int(0.03 * SR)
    if total >= SR:
        out = np.zeros((n_out + 2 * fade, chans.shape[1]))
        pos = 0
        order = list(range(len(segs)))
        while pos < n_out:
            rng.shuffle(order)
            for i in order:
                a, b = segs[i]
                piece = chans[a:b]
                if len(piece) <= 2 * fade:
                    continue
                w = np.ones(len(piece))
                r = np.arange(fade)
                w[:fade] = np.sin(0.5 * np.pi * (r + 0.5) / fade)
                w[-fade:] = np.cos(0.5 * np.pi * (r + 0.5) / fade)
                end = min(len(out), pos + len(piece))
                out[pos:end] += (piece * w[:, None])[: end - pos]
                pos += len(piece) - fade
                if pos >= n_out:
                    break
        tone, how = out[fade:n_out + fade], "stitched"
    else:                                     # too little pause: shape noise to the quietest frames
        m = chans.mean(1)
        _, _, z = signal.stft(m, SR, nperseg=2048)
        lv = np.abs(z).mean(0)
        q = np.abs(z)[:, lv <= np.percentile(lv, 10)]
        mag = np.median(q, 1) if q.size else np.abs(z).mean(1)
        frames = n_out // 1024 + 4
        spec = mag[:, None] * np.exp(2j * np.pi * rng.random((len(mag), frames)))
        _, y = signal.istft(spec, SR, nperseg=2048)
        tone = np.repeat(y[:n_out, None], chans.shape[1], 1)
        how = "synthesized"
    mono = tone.mean(1)
    info = {"how": how, "pause_s": _r(total / SR, 2), "pauses": len(segs),
            "level_dbfs": _r(10 * math.log10(float(np.mean(mono ** 2)) + 1e-20), 1),
            "octaves_db": {str(c): _r(10 * math.log10(float(np.mean(_band(mono, c) ** 2)) + 1e-20), 1)
                           for c in OCT}}
    if len(mono) > 2 * SR:
        from .dialogue import _mains
        # on the recording itself: the loop's own repeats look like lines in a stitched tone
        f0, harm, _ = _mains(chans.mean(1) if len(chans) > 2 * SR else mono, SR)
        if harm:
            info["hum"] = {"hz": _r(f0, 2), "harmonics": harm}
    return (tone if x.ndim == 2 else tone[:, 0]), info


# ------------------------------------------------------------------------------------------------ words
def words(rt: float | None, by: dict, drr: float | None = None) -> str:
    if rt is None:
        return "Not enough free decays to read the room (no pauses, or a dense mix): give it a recording with gaps."
    size = ("a very dry space (a booth or a treated room)" if rt < 0.25 else
            "a small room" if rt < 0.5 else "a medium room" if rt < 0.9 else
            "a large room" if rt < 1.6 else "a hall or a large reverberant space")
    s = f"It sounds like {size}: RT60 {rt:.2f} s at 500 Hz-1 kHz"
    lo = by.get("125", {}).get("rt60_s")
    hi = by.get("4000", {}).get("rt60_s")
    if lo and hi:
        if hi < 0.7 * rt:
            s += ", darker at the top (highs die away faster)"
        elif hi > 1.1 * rt:
            s += ", bright (highs ring as long as the mids or longer)"
        if lo > 1.4 * rt:
            s += ", with a boomy low end"
    if drr is not None:
        s += (f"; the source is close to the mic (DRR {drr:+.1f} dB)" if drr > 6 else
              f"; the mic hears about as much room as source (DRR {drr:+.1f} dB)" if drr > -3 else
              f"; the mic is far from the source (DRR {drr:+.1f} dB)")
    return s + "."


# ------------------------------------------------------------------------------------------------ command
def write(src: Path | None, out: Path, *, dry: Path | None = None, tone_s: float = 30.0,
          make: bool = False) -> dict:
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new output folder: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    if make:
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            stage = Path(tmp) / "result"
            stage.mkdir()
            save_wav(stage / "Sweep.wav", make_sweep(), SR)
            write_text(stage / "SWEEP.md", "# Sweep\n\nPlay Sweep.wav through a speaker where the source would be, "
                       "record it with the mic you want to match, then run\n`rea-audio room recording.wav --dry "
                       "Sweep.wav -o room`.\n")
            publish_folder(stage, out)
        return {"folder": str(out), "format": "audio-room/1", "sweep": "Sweep.wav"}
    if src is None or not src.is_file():
        raise ValueError(f"Provide a local audio file: {src}")
    if dry is not None and not dry.is_file():
        raise ValueError(f"Provide a local audio file: {dry}")
    if not 0 <= tone_s <= 600:
        raise ValueError("--tone-s is 0-600 seconds")
    x = decode(src.resolve(), sr=SR).astype(np.float64)
    rate = max(8000, file_rate(src))                    # read at 44.1 kHz; the files come back at the session's rate
    if np.allclose(x[:, 0], x[:, 1], atol=1e-7):
        x = x[:, 0]
    info = {"format": "audio-room/1", "source": src.name, "rate_hz": rate, "blind": blind(x)}
    tone = None
    if tone_s:
        tone, tinfo = room_tone(x, tone_s)
        info["room_tone"] = tinfo
    ir = None
    if dry is not None:
        from . import proof
        d = decode(dry.resolve(), sr=SR).astype(np.float64)
        xs = np.stack([x, x], 1) if x.ndim == 1 else x
        yal, lag, _ = proof.align(d, xs)
        dm, wm = d.mean(1), yal.mean(1)
        n = min(len(dm), len(wm))
        h, pre = estimate_ir(dm[:n], wm[:n])
        ir, _ = trim(h, subtract=False)
        model = through(dm[:n], h, pre)
        fit = 10 * math.log10(float(np.sum((wm[:n] - model) ** 2)) / (float(np.sum(wm[:n] ** 2)) + 1e-20) + 1e-20)
        gain = float(np.abs(ir).max())
        info["ir"] = {"dry": dry.name, "alignment_samples": int(lag), "fit_db": _r(fit, 1), **ir_metrics(h),
                      "file": "IR.wav", "normalized_by_db": _r(-20 * math.log10(gain + 1e-20), 1)}
        ir = ir / (gain + 1e-20) * 10 ** (-1 / 20)
    b = info["blind"]
    timed = ir is not None and info["ir"]["rt60_s"] is not None
    poor_fit = ir is not None and info["ir"]["fit_db"] > -15
    lead = (words(info["ir"]["rt60_s"], info["ir"]["by_octave"], info["ir"]["drr_db"]) if timed
            else words(b["rt60_s"], b["by_octave"]))
    returns = info["ir"]["isolated_returns_ms"] if ir is not None else []
    if returns:
        times = ", ".join(f"{ms:g}" for ms in returns)
        lead = f"Isolated returns at {times} ms after the strongest impulse. Check IR.wav for the spacing."
    elif ir is not None and not timed:
        lead = "No reliable mid-band decay time from the paired recordings."
    if poor_fit:
        lead = ("Poor match between the dry and recorded takes. Check alignment and compare the "
                "export by ear before interpreting any decay or room estimate.")
    md = ["# Room", "", f"{src.name}", "", lead, "",
          "| Octave (Hz) | Blind RT60 (s) | Blind EDT (s) | Decays |" + (" IR RT60 (s) | IR EDT (s) |" if ir is not None
                                                                     else ""),
          "|---|---|---|---|" + ("---|---|" if ir is not None else "")]
    for c in OCT:
        bo = b["by_octave"].get(str(c), {})
        row = f"| {c} | {bo.get('rt60_s', '-')} | {bo.get('edt_s', '-') or '-'} | {b['decays_used'].get(str(c), 0)} |"
        if ir is not None:
            io = info["ir"]["by_octave"][str(c)]
            row += f" {io['rt60_s'] or '-'} | {io['edt_s'] or '-'} |"
        md.append(row)
    nd = sum(b["decays_used"].values())
    md += ["", f"Blind confidence: {b['confidence']} (from {nd} free decay{'' if nd == 1 else 's'})."]
    if ir is not None:
        i = info["ir"]
        if returns:
            said = (f"Fit error with {dry.name} through the response is {i['fit_db']} dB. "
                    "Spaced impulses can give misleading decay times.")
        elif timed:
            measures = ", ".join(f"{label} {i[key]} {unit}" for key, label, unit in (
                ("rt60_s", "RT60", "s"), ("edt_s", "EDT", "s"), ("drr_db", "DRR", "dB"),
                ("c50_db", "C50", "dB"), ("c80_db", "C80", "dB"), ("predelay_ms", "pre-delay", "ms"))
                if i[key] is not None)
            said = (f"IR from {dry.name}: {measures}. The dry take "
                    f"through IR.wav explains the recording to {i['fit_db']} dB (lower is better; -15 dB or under "
                    "is a good fit).")
        elif i['clear_of_noise_db'] >= CLEAR_DB:
            said = (f"The response has no usable decay slope in the required bands. "
                    f"Fit error with {dry.name} is {i['fit_db']} dB.")
        else:
            said = (f"The impulse response from {dry.name} is too noisy to time: {i['clear_of_noise_db']} dB of its "
                    f"decay stands clear of the noise, and timing it takes about {CLEAR_DB:g} in every octave. The dry "
                    f"take through it explains the recording to {i['fit_db']} dB. Use the blind numbers above, or play "
                    "a sweep in the room (`--make-sweep`) for an IR worth loading in a reverb.")
        md += ["", said]
    if tone is not None:
        t = tinfo
        md += ["", f"RoomTone.wav: {tone_s:g} s, {t['how']} from {t['pause_s']} s of pauses, {t['level_dbfs']} dBFS"
               + (f", with {t['hum']['hz']} Hz hum" if "hum" in t else "") + "."]
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        if tone is not None:
            save_wav(stage / "RoomTone.wav", resample(tone, SR, rate), rate)
        if ir is not None:
            save_wav(stage / "IR.wav", resample(ir, SR, rate), rate)
        write_json(stage / "room.json", info)
        write_text(stage / "ROOM.md", "\n".join(md) + "\n")
        publish_folder(stage, out)
    return {"folder": str(out), **info}
