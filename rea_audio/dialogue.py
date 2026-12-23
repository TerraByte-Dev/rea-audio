"""rea-audio dialogue: an open voice-cleanup chain where every stage shows what it took.

The order runs from the most local problem to the most diffuse, as dialogue editors work:

  hum        DC, subsonic rumble and mains hum: the exact mains frequency (to 0.002 Hz) is found from the take,
             only harmonics that stand as sharp lines are removed, each tracked in half-second windows
  clicks     mouth clicks and ticks (0.3-6 ms): short bursts that jump far above the high band's local level,
             rebuilt from the audio around them with autoregressive interpolation (Janssen / LSAR)
  plosives   low-frequency pops (detected under 70 Hz, below any speaking pitch) at a "p" or "b": a short
             120 Hz high-pass with crossfades, only there
  noise      steady hiss and room noise: a spectral gain from a minimum-statistics noise floor, never deeper
             than --noise-db, so the voice never sits in a gate
  reverb     the late room tail: the take's decay time is measured from how words die away, and the tail that
             decay predicts is taken out (never deeper than 15 dB); skipped when the room is already dry
  sibilance  harsh "s" and "sh": a split-band de-esser that turns down 4.5-10 kHz only in frames where it
             rises well above the voice's own body (300 Hz-3 kHz) compared with the rest of the take

Each stage writes Removed-<stage>.wav and its own proof (rea-audio proof's numbers). Nothing generative runs:
a stage can only take away or rebuild a few milliseconds, so words cannot be invented. Listen to every Removed
file, because a stage can still take too much.

    rea-audio dialogue take.wav -o clean
    rea-audio dialogue take.wav --skip reverb,plosives --noise-db 9 -o clean
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
from scipy import linalg, ndimage, signal

from . import proof
from .util import decode_native, publish_folder, resample, save_wav, write_json, write_text

SR = 48000
STAGES = ("hum", "clicks", "plosives", "noise", "reverb", "sibilance")


# ---------------------------------------------------------------- hum

def _refine_line(spec, hz, f0, ks):
    """Re-centre f0 on its strongest harmonic's peak (parabolic), where nothing else pulls it."""
    best_k, best_v, best_f = 1, -1.0, f0
    for k in ks[:8]:
        c = round(k * f0 / hz)
        w = max(2, int(0.02 * k / hz))
        seg = spec[c - w: c + w + 1]
        i = int(np.argmax(seg))
        if 0 < i < len(seg) - 1 and seg[i] > best_v:
            a, b, d = np.log(seg[i - 1: i + 2] + 1e-12)
            off = 0.5 * (a - d) / (a - 2 * b + d) if a - 2 * b + d else 0.0
            best_k, best_v, best_f = k, float(seg[i]), (c - w + i + off) * hz
    return best_f / best_k


def _mains(x: np.ndarray, sr: int, *, line_ratio: float = 8.0) -> tuple[float, list[int], dict]:
    """The mains fundamental to 0.002 Hz and which harmonics stand as sharp lines."""
    fs = 2000
    g = math.gcd(sr, fs)
    d = signal.resample_poly(x[: 120 * sr], fs // g, sr // g)
    if len(d) < fs:
        return 0.0, [], {}
    n_fft = 1 << max(20, math.ceil(math.log2(len(d))))
    spec = np.abs(np.fft.rfft(d * np.hanning(len(d)), n_fft))
    hz = fs / n_fft
    best = (0, -1.0, 0.0, [], {})
    for base in (50, 60):
        ks = np.arange(1, int(950 // base) + 1)
        grid = base + np.arange(-0.4, 0.4, 0.002)
        score = np.log(spec[np.rint(np.outer(grid, ks) / hz).astype(int)] + 1e-12).sum(1)
        f0 = float(grid[int(np.argmax(score))])
        f0 = _refine_line(spec, hz, f0, ks)
        ratios = {}
        for k in ks:
            c = k * f0 / hz
            w = max(2, int(0.01 * k / hz))
            pk = spec[int(c) - w: int(c) + w + 1].max()
            near = np.r_[int(c - 4 / hz): int(c - 0.5 / hz), int(c + 0.5 / hz): int(c + 4 / hz)]
            ratios[int(k)] = float(pk / (np.median(spec[near]) + 1e-12))
        lines = [k for k, r in ratios.items() if r > line_ratio]
        if 1 in lines or len(lines) >= 2:
            # once the family is certain, weaker members count from a lower bar (a voice can sit on them)
            lines = [k for k, r in ratios.items() if r > 3.0]
        strength = sum(math.log(ratios[k]) for k in lines)
        if (1 in lines or len(lines) >= 2) and (len(lines), strength) > (best[0], best[1]):
            best = (len(lines), strength, f0, lines, ratios)
    return best[2], best[3], best[4]


def dehum(x: np.ndarray, sr: int = SR, *, key: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """key: the signal the mains lines are found in (the mid of a stereo take, so both sides get the same)."""
    b, a = signal.butter(2, 10, "high", fs=sr)
    y = signal.filtfilt(b, a, x.astype(np.float64))
    f0, lines, _ratios = _mains(y if key is None else signal.filtfilt(b, a, key.astype(np.float64)), sr)
    info = {"dc_rumble_highpass_hz": 10, "mains_hz": round(float(f0), 3) if lines else None,
            "harmonics_removed": [round(float(k * f0), 2) for k in lines]}
    if not lines:
        return y, info
    L = int(0.5 * sr)
    hop = L // 2
    win = np.hanning(L + 1)[:L]
    n = len(y)
    starts = np.arange(-hop, n, hop)
    pad = np.pad(y, (L, 2 * L))
    t = np.arange(-L, n + 2 * L) / sr
    hum = np.zeros(len(pad))
    for k in lines:
        w = 2 * np.pi * k * f0
        ph = np.exp(-1j * w * t)
        c = np.array([2 * np.sum(win * pad[s + L: s + 2 * L] * ph[s + L: s + 2 * L]) / win.sum() for s in starts])
        # hum is steady: a running median ignores the moments a voice harmonic crosses the line
        c = ndimage.median_filter(c.real, 7, mode="nearest") + 1j * ndimage.median_filter(c.imag, 7, mode="nearest")
        for s, ck in zip(starts, c):
            seg = slice(s + L, s + 2 * L)
            hum[seg] += win * np.real(ck * np.conj(ph[seg]))
    return y - hum[L: L + n], info


# ---------------------------------------------------------------- clicks

def _ar(x: np.ndarray, p: int) -> np.ndarray:
    """AR coefficients a (a[0] = 1) by the autocorrelation method."""
    r = np.correlate(x, x, "full")[len(x) - 1: len(x) + p]
    if r[0] <= 0:
        return np.r_[1.0, np.zeros(p)]
    r = r.copy()
    r[0] *= 1.0001
    a = linalg.solve_toeplitz(r[:p], -r[1:p + 1])
    return np.r_[1.0, a]


def interpolate(x: np.ndarray, lo: int, hi: int, *, p: int = 32, ctx: int = 960) -> np.ndarray:
    """Least-squares AR interpolation of x[lo:hi] from the context on both sides (Janssen et al. 1986)."""
    s, e = max(0, lo - ctx), min(len(x), hi + ctx)
    seg = x[s:e].astype(np.float64)
    u = np.arange(lo - s, hi - s)
    known = np.ones(len(seg), bool)
    known[u] = False
    fit = np.concatenate([seg[: u[0]], seg[u[-1] + 1:]])
    if len(fit) < 4 * p or len(u) == 0:
        return x
    a = _ar(fit - fit.mean(), p)
    n = len(seg)
    # prediction-error rows t = p..n-1: sum_k a_k seg[t-k]
    rows = np.arange(p, n)
    A = np.zeros((len(rows), n))
    for k in range(p + 1):
        A[np.arange(len(rows)), rows - k] = a[k]
    Au, Ak = A[:, ~known], A[:, known]
    xu, *_ = np.linalg.lstsq(Au, -Ak @ seg[known], rcond=None)
    out = x.copy()
    out[lo:hi] = xu
    return out


def find_clicks(x: np.ndarray, sr: int = SR, *, ratio_db: float = 12.0, max_ms: float = 6.0) -> list[tuple[int, int]]:
    """Short high-band bursts far above the 30 ms on both sides of them."""
    b, a = signal.butter(4, 2500, "high", fs=sr)
    h = signal.filtfilt(b, a, x)
    w = max(1, int(0.0005 * sr))
    env = np.sqrt(np.maximum(ndimage.uniform_filter1d(h ** 2, w), 0))
    # a click stands far above the loud moments (90th percentile) of the 30 ms before it AND after it, so the
    # regular pulses of a voice don't count (each has neighbours as loud), and neither does a word out of silence
    q = max(1, sr // 4000)
    ec = env[::q]
    m = max(3, int(0.03 * sr / q))
    g = max(1, int(0.001 * sr / q))
    c = np.pad(ndimage.percentile_filter(ec, 90, size=m, mode="nearest"), m + g, mode="edge")
    i = np.arange(len(ec)) + m + g
    ref = np.maximum(c[i - g - m // 2], c[i + g + m // 2])
    local = np.repeat(ref, q)[: len(env)]
    floor = max(float(np.percentile(env, 20)), float(np.percentile(env, 99)) * 10 ** (-50 / 20)) + 1e-9
    hot = env > np.maximum(local, floor) * 10 ** (ratio_db / 20)
    lab, _n = ndimage.label(hot)
    out = []
    for sl in ndimage.find_objects(lab):
        lo, hi = sl[0].start, sl[0].stop
        if (hi - lo) / sr * 1000 <= max_ms:
            pad = int(0.0004 * sr)
            out.append((max(0, lo - pad), min(len(x), hi + pad)))
    return out


def declick(x: np.ndarray, sr: int = SR) -> tuple[np.ndarray, dict]:
    y = x.astype(np.float64).copy()
    ev = find_clicks(y, sr)
    for lo, hi in ev:
        y = interpolate(y, lo, hi)
    return y, {"clicks": len(ev), "longest_ms": round(max((h - l for l, h in ev), default=0) / sr * 1000, 2)}


# ---------------------------------------------------------------- plosives

def deplosive(x: np.ndarray, sr: int = SR, *, cutoff: float = 120.0, detect_hz: float = 70.0, rise_db: float = 12.0
               ) -> tuple[np.ndarray, dict]:
    """A pop is a burst below detect_hz (under any speaking pitch) that rises far above its usual level and
    rivals the voice's body; only there is the take high-passed at cutoff, with 10 ms crossfades."""
    b, a = signal.butter(2, detect_hz, "low", fs=sr)
    low = signal.filtfilt(b, a, x)
    hop = int(0.005 * sr)
    env = np.sqrt(np.maximum(ndimage.uniform_filter1d(low ** 2, int(0.02 * sr)), 0))[::hop]
    base = ndimage.median_filter(env, size=int(1.0 * sr / hop) | 1, mode="nearest")
    vb, va = signal.butter(2, (300, 3000), "band", fs=sr)
    body = np.sqrt(np.maximum(ndimage.uniform_filter1d(signal.filtfilt(vb, va, x) ** 2, int(0.02 * sr)), 0))[::hop]
    # a pop: low band jumps well above its usual level and above the voice's own body at that moment
    hot = (env > base * 10 ** (rise_db / 20)) & (env > 0.7 * body) & (env > np.percentile(env, 50) * 2)
    lab, _ = ndimage.label(ndimage.binary_dilation(hot, iterations=2))
    y = x.astype(np.float64).copy()
    hb, ha = signal.butter(2, cutoff, "high", fs=sr)
    hp = signal.filtfilt(hb, ha, x)
    fade = int(0.01 * sr)
    count = 0
    for sl in ndimage.find_objects(lab):
        lo, hi = sl[0].start * hop, min(len(x), sl[0].stop * hop + int(0.02 * sr))
        if (hi - lo) > 0.25 * sr:
            continue
        lo2, hi2 = max(0, lo - fade), min(len(x), hi + fade)
        w = np.ones(hi2 - lo2)
        w[: lo - lo2] = np.linspace(0, 1, lo - lo2, endpoint=False)
        if hi2 - hi:
            w[-(hi2 - hi):] = np.linspace(1, 0, hi2 - hi)
        y[lo2:hi2] = (1 - w) * y[lo2:hi2] + w * hp[lo2:hi2]
        count += 1
    return y, {"plosives": count, "cutoff_hz": cutoff, "detect_below_hz": detect_hz}


# ---------------------------------------------------------------- noise

N_FFT, HOP = 1024, 256


def denoise(x: np.ndarray, sr: int = SR, *, max_db: float = 12.0, over: float = 1.5) -> tuple[np.ndarray, dict]:
    _f, _t, z = signal.stft(x, sr, nperseg=N_FFT, noverlap=N_FFT - HOP)
    p = np.abs(z) ** 2
    ps = ndimage.uniform_filter(p, size=(1, 5), mode="nearest")
    # the room tone: each bin's median over the quietest 15% of frames (the pauses between words);
    # a plain low percentile would sit well under the true level and leave half the hiss
    e = p.sum(0)
    quiet = e <= np.percentile(e, 15)
    noise = np.median(ps[:, quiet], axis=1, keepdims=True)
    floor = 10 ** (-max_db / 20)
    g = np.clip(1 - over * noise / np.maximum(ps, 1e-30), 0, 1)
    g = np.maximum(np.sqrt(g), floor)
    g = ndimage.median_filter(g, size=(3, 3), mode="nearest")
    y = signal.istft(z * g, sr, nperseg=N_FFT, noverlap=N_FFT - HOP)[1][: len(x)]
    y = np.pad(y, (0, len(x) - len(y)))
    snr = 10 * math.log10(float(np.sum(p)) / max(float(np.sum(noise) * p.shape[1]), 1e-30))
    return y, {"max_reduction_db": max_db, "estimated_snr_db": round(snr, 1),
               "room_tone_dbfs": round(10 * math.log10(float(np.sum(noise)) * 2 + 1e-30), 1)}


# ---------------------------------------------------------------- reverb

def decay_time(x: np.ndarray, sr: int = SR) -> float | None:
    """Blind RT60: the steepest sustained 150 ms decays after words stop (a room can't decay faster)."""
    hop = int(0.01 * sr)
    e = 10 * np.log10(ndimage.uniform_filter1d(x.astype(np.float64) ** 2, int(0.02 * sr))[::hop] + 1e-12)
    w = 15
    if len(e) <= w:
        return None
    win = np.lib.stride_tricks.sliding_window_view(e, w)
    ok = (win[:, 0] > e.max() - 35) & (np.diff(win, axis=1) < 0.5).all(1)
    if ok.sum() < 5:
        return None
    tt = np.arange(w) * 0.01
    slope = ((win[ok] - win[ok].mean(1, keepdims=True)) @ (tt - tt.mean())) / np.sum((tt - tt.mean()) ** 2)
    return float(np.clip(-60 / min(np.percentile(slope, 10), -1e-3), 0.05, 3.0))


def dereverb(x: np.ndarray, sr: int = SR, *, late_ms: float = 50.0, floor_db: float = -15.0, over: float = 1.5,
             key: np.ndarray | None = None
             ) -> tuple[np.ndarray | None, dict]:
    """Late-reverb suppression (Lebart et al. 2001, Habets 2007): the tail expected late_ms after each moment,
    from the take's own decay time, is taken out of the spectrum, never deeper than floor_db."""
    rt = decay_time(x if key is None else key, sr)
    if rt is None or rt < 0.25:
        return None, {"skipped": f"the room is already dry (decay time {rt and round(rt, 2)} s)"}
    _f, _t, z = signal.stft(x, sr, nperseg=N_FFT, noverlap=N_FFT - HOP)
    ps = ndimage.uniform_filter(np.abs(z) ** 2, size=(5, 5), mode="nearest")
    d = max(1, round(late_ms / 1000 * sr / HOP))
    delta = 3 * math.log(10) / rt
    lam = np.zeros_like(ps)
    lam[:, d:] = math.exp(-2 * delta * late_ms / 1000) * ps[:, :-d]
    g = np.sqrt(np.maximum(1 - over * lam / np.maximum(ps, 1e-30), 10 ** (floor_db / 10)))
    g = ndimage.uniform_filter(g, size=(3, 3), mode="nearest")
    y = signal.istft(z * g, sr, nperseg=N_FFT, noverlap=N_FFT - HOP)[1][: len(x)]
    return np.pad(y, (0, len(x) - len(y))), {"method": "late-reverb suppression", "decay_time_s": round(rt, 2),
                                             "late_after_ms": late_ms, "deepest_db": floor_db}


# ---------------------------------------------------------------- sibilance

def deess(x: np.ndarray, sr: int = SR, *, band=(4500, 10000), threshold_db: float = -6.0, max_db: float = 10.0,
          key: np.ndarray | None = None
          ) -> tuple[np.ndarray, dict]:
    """Turn the s band down where it climbs past the take's loud vowels (their 90th percentile) + threshold_db,
    and only in frames where the s band outweighs the voice's body: a bright vowel is left alone."""
    f, _t, z = signal.stft(x, sr, nperseg=N_FFT, noverlap=N_FFT - HOP)
    p = np.abs(signal.stft(key, sr, nperseg=N_FFT, noverlap=N_FFT - HOP)[2] if key is not None else z) ** 2
    sb = (f >= band[0]) & (f < band[1])
    bd = (f >= 300) & (f < 3000)
    es = 10 * np.log10(p[sb].sum(0) + 1e-20)
    eb = 10 * np.log10(p[bd].sum(0) + 1e-20)
    vowels = float(np.percentile(eb, 90))
    excess = np.clip(es - (vowels + threshold_db), 0, max_db) * (es > eb - 3)
    # attack fast, release slower: a max filter then a short smoothing
    excess = ndimage.uniform_filter1d(ndimage.maximum_filter1d(excess, 3), 3)
    g = np.ones_like(p)
    g[sb] = 10 ** (-excess / 20)[None, :]
    y = signal.istft(z * g, sr, nperseg=N_FFT, noverlap=N_FFT - HOP)[1][: len(x)]
    y = np.pad(y, (0, len(x) - len(y)))
    frames = int(np.sum(excess > 0.5))
    return y, {"frames_reduced": frames, "seconds_reduced": round(frames * HOP / sr, 2),
               "deepest_db": round(float(excess.max()), 1) if len(excess) else 0.0, "band_hz": list(band),
               "threshold_db_vs_loud_vowels": threshold_db}


# ---------------------------------------------------------------- chain

def _per_channel(fn, y, sr, linked=False):
    """Run fn on each channel; linked stages decide from the mid, so both sides of a stereo take move together."""
    key = y.mean(1) if linked and y.shape[1] > 1 else None
    outs, infos = [], []
    for c in range(y.shape[1]):
        o, i = fn(y[:, c], sr, key=key) if key is not None else fn(y[:, c], sr)
        if o is None:
            return None, i
        outs.append(o)
        infos.append(i)
    return np.stack(outs, 1).astype(np.float32), infos[0] if len(infos) == 1 or linked else infos


def chain(y: np.ndarray, sr: int = SR, *, skip=(), noise_db: float = 12.0) -> tuple[np.ndarray, list[dict], dict]:
    """Returns (cleaned, stages, removed) where each stage has its settings, findings and proof."""
    fns = {"hum": lambda v, r: _per_channel(dehum, v, r, linked=True),
           "clicks": lambda v, r: _per_channel(declick, v, r),
           "plosives": lambda v, r: _per_channel(deplosive, v, r),
           "noise": lambda v, r: _per_channel(lambda a, s: denoise(a, s, max_db=noise_db), v, r),
           "reverb": lambda v, r: _per_channel(dereverb, v, r, linked=True),
           "sibilance": lambda v, r: _per_channel(deess, v, r, linked=True)}
    cur = y.astype(np.float32)
    stages, removed = [], {}
    for name in STAGES:
        if name in skip:
            stages.append({"stage": name, "skipped": "by request"})
            continue
        out, found = fns[name](cur, sr)
        if out is None:
            stages.append({"stage": name, **found})
            continue
        out = out[: len(cur)].astype(np.float32)
        if np.sum((cur - out).astype(np.float64) ** 2) <= 1e-9 * np.sum(cur.astype(np.float64) ** 2):  # -90 dB
            stages.append({"stage": name, "found": found, "changed": "nothing"})
            continue
        p = proof.measure(cur, out, sr=sr)
        removed[name] = cur - out
        stages.append({"stage": name, "found": found,
                       "removed_relative_db": p["removed"]["relative_db"],
                       "loudness_change_lu": p["change"]["loudness_lu"],
                       "bands_db": p["change"]["bands_db"],
                       "flags": [f.replace("Removed.wav", f"Removed-{name}.wav") for f in p["flags"]]})
        cur = out
    return cur, stages, removed


def _stage_line(s: dict) -> str:
    if "skipped" in s:
        return f"- **{s['stage']}**: skipped, {s['skipped']}"
    found = s["found"] if isinstance(s["found"], list) else [s["found"]]
    parts = []
    for c, f in enumerate(found):
        text = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in f.items())
        parts.append(f"channel {c + 1}: {text}" if len(found) > 1 else text)
    tail = (" Changed nothing." if s.get("changed") == "nothing"
            else f" Removed-{s['stage']}.wav is {s['removed_relative_db']} dB of what went in.")
    return f"- **{s['stage']}**: " + "; ".join(parts) + "." + tail


def write(src: Path, out: Path, *, skip=(), noise_db: float = 12.0, ref: Path | None = None, at=None):
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new output folder: {out}")
    if not src.is_file():
        raise ValueError(f"Provide a local audio file: {src}")
    bad = set(skip) - set(STAGES)
    if bad:
        raise ValueError(f"Unknown stage(s): {', '.join(sorted(bad))}. Stages: {', '.join(STAGES)}.")
    if not 3 <= noise_db <= 30:
        raise ValueError("--noise-db must be between 3 and 30.")
    x, sr = decode_native(src.resolve())
    channels = x.shape[1]
    if channels == 2 and np.array_equal(x[:, 0], x[:, 1]):
        x = x[:, :1]                                    # two identical channels are cleaned once
    cleaned, stages, removed = chain(resample(x, sr, SR), SR, skip=skip, noise_db=noise_db)
    if sr != SR:
        # the stages listen at 48 kHz; what they took out is taken out of the file as recorded, at its own rate
        removed = {k: resample(v, SR, sr, n=len(x)) for k, v in removed.items()}
        cleaned = (x - sum(removed.values(), np.zeros_like(x))).astype(np.float32)
    r = None
    if ref:
        r, sr_ref = decode_native(ref.resolve())
        r = resample(r, sr_ref, sr)[:, : x.shape[1]]
    overall = proof.measure(x, cleaned, ref=r, sr=sr)
    overall["flags"] = [f.replace("Removed.wav", "Removed-all.wav") for f in overall["flags"]]
    overall.update(before_file=src.name, after_file="Cleaned.wav", reference_file=ref.name if ref else None)
    info = {"format": "audio-dialogue/1", "rate_hz": sr, "source": src.name, "stages": stages, "proof": overall}
    from . import difference
    pinfo = {"changes": overall["removed"]["loudest_moments"], "time_map": {"global_offset_samples": 0},
             "warnings": overall["flags"]}
    total = (x - cleaned).astype(np.float32)
    player = difference._robust_preview((x, cleaned, total), pinfo, at, sr)
    player = player.replace("Robust estimate: B is shown on A\\'s clock; A − B plays what is only in A.",
                            "Dialogue: A is the take, B is Cleaned, A − B plays everything the chain removed.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        for name, v in {"Cleaned": cleaned, "Removed-all": total,
                        **{f"Removed-{k}": v for k, v in removed.items()}}.items():
            save_wav(stage / f"{name}.wav", np.repeat(v, channels // v.shape[1], 1), sr, like=src)
        write_json(stage / "dialogue.json", info)
        write_text(stage / "PROOF.md", proof.summary(overall).replace("Removed.wav", "Removed-all.wav")
                   + "\n## Stages\n\n" + "\n".join(_stage_line(s) for s in stages) + "\n")
        write_text(stage / "Listen.html", player)
        publish_folder(stage, out)
    return dict(folder=str(out), **info)
