"""rea-audio qc: what is wrong with this file, where, and the command that fixes it.

Give it a file or a folder. It reads each file at its own sample rate and reports, with timestamps:

  format     rate, bit depth and the depth really used (a 24-bit file holding 16-bit audio), a lossy or low-rate
             past (the spectrum stops at a cliff), a polyphonic file
  levels     integrated loudness, loudness range, true peak, crest factor, clipped stretches (at full scale or
             flattened below it), DC offset
  faults     clicks, dropouts (the signal vanishes for a moment), mains hum, a start or an end that cuts sound
  stereo     a side with its polarity flipped, what the mix loses in mono, bass out of phase, a dead or a weaker
             side, two identical channels
  delivery   --spec: pass or fail against a published delivery spec, line by line

Every finding has a severity (fault, warning, note) and, where one exists, the exact command that fixes it. Nothing
is written unless you ask with -o. With --spec the exit code is 1 when any file fails, so it works in a script.

    rea-audio qc take.wav
    rea-audio qc master.wav --spec spotify --spec apple-music
    rea-audio qc episode.wav --spec apple-podcasts
    rea-audio qc chapters/ --spec acx -o report
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

from . import config, proof
from .util import publish_folder, write_json, write_text

AUDIO = {".wav", ".wave", ".bwf", ".w64", ".rf64", ".flac", ".aif", ".aiff", ".caf", ".mp3", ".m4a", ".aac", ".ogg",
         ".opus", ".wma", ".mp4", ".mov", ".mkv", ".webm"}
ORDER = {"fault": 0, "warning": 1, "note": 2}

# Published delivery specs. Each value is what the document says, not a house opinion; `source` is where it says it.
SPECS = {
    "spotify": {"name": "Spotify", "lufs": (-14.0, None), "tp": -1.0, "tp_loud": (-14.0, -2.0),
                "advice": True, "source": "support.spotify.com/artists: loudness normalization"},
    "apple-music": {"name": "Apple Music", "lufs": (-16.0, None), "tp": -1.0, "advice": True,
                    "source": "Apple Digital Masters: 1 dB of true-peak headroom; Sound Check plays at -16"},
    "youtube": {"name": "YouTube", "lufs": (-14.0, None), "tp": -1.0, "advice": True,
                "source": "measured playback level; YouTube publishes no number"},
    "apple-podcasts": {"name": "Apple Podcasts", "lufs": (-16.0, 1.0), "tp": -1.0,
                       "source": "podcasters.apple.com/support/893: -16 LKFS +/- 1 dB, true peak -1 dBFS"},
    "ebu-r128": {"name": "EBU R 128 broadcast", "lufs": (-23.0, 0.5), "tp": -1.0,
                 "source": "EBU R 128: -23.0 LUFS, +/- 0.5 LU (1.0 live), -1 dBTP"},
    "atsc-a85": {"name": "ATSC A/85 (US TV)", "lufs": (-24.0, 2.0), "tp": -2.0,
                 "source": "ATSC A/85: -24 LKFS +/- 2 dB, -2 dBTP"},
    "netflix": {"name": "Netflix near-field stereo", "lufs": (-27.0, 2.0), "tp": -2.0, "rate": (48000,), "bits": 24,
                "pcm": True, "ungated": True,
                "source": "Netflix sound mix specification: -27 LKFS +/- 2 LU dialogue-gated, -2 dBTP, 48 kHz/24-bit"},
    "acx": {"name": "ACX / Audible audiobook", "rms": (-23.0, -18.0), "peak": -3.0, "floor": -60.0,
            "rate": (44100,), "head": (0.5, 1.0), "tail": (1.0, 5.0), "mp3_kbps": 192,
            "source": "ACX submission requirements: RMS -23 to -18 dB, peak -3 dB, noise floor -60 dB, 44.1 kHz"},
    "cd": {"name": "Red Book CD", "rate": (44100,), "bits": 16, "peak": 0.0, "tp": 0.0, "pcm": True,
           "source": "44.1 kHz, 16-bit; no overs"},
}


# ------------------------------------------------------------------------------------------------ reading
def probe(path: Path) -> dict:
    p = subprocess.run([config.ffprobe(), "-v", "error", "-select_streams", "a:0", "-show_entries",
                        ("stream=codec_name,sample_rate,channels,channel_layout,bits_per_raw_sample,bits_per_sample,"
                        "bit_rate,sample_fmt:format=duration,bit_rate"), "-of", "json", str(path)],
                       capture_output=True, text=True, check=False)
    d = json.loads(p.stdout or "{}")
    if not d.get("streams"):
        raise ValueError(f"No audio in {path.name}")
    s = d["streams"][0]
    bits = int(s.get("bits_per_raw_sample") or 0) or int(s.get("bits_per_sample") or 0) or None
    kbps = s.get("bit_rate") or d.get("format", {}).get("bit_rate")
    return {"codec": s["codec_name"], "rate_hz": int(s["sample_rate"]), "channels": int(s["channels"]),
            "bits": bits, "float": s.get("sample_fmt", "").startswith("flt") and s["codec_name"].startswith("pcm"),
            "kbps": round(int(kbps) / 1000) if kbps else None}


def _read(path: Path, ch: int) -> np.ndarray:
    raw = subprocess.run([config.ffmpeg(), "-v", "error", "-i", str(path), "-map", "0:a:0", "-f", "f32le", "-acodec",
                          "pcm_f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, ch)


def _used_bits(x: np.ndarray, bits: int) -> int:
    """How many of an integer file's bits ever move: a padded 24-bit file keeps its lowest 8 at zero."""
    v = np.rint(x[: 40_000_000].astype(np.float64) * (1 << (bits - 1))).astype(np.int64)
    allbits = int(np.bitwise_or.reduce(np.abs(v), axis=None))
    if not allbits:
        return bits
    return bits - ((allbits & -allbits).bit_length() - 1)


# ------------------------------------------------------------------------------------------------ detectors
def _db(p: float) -> float:
    return 10 * math.log10(max(p, 1e-20))


def _runs(mask: np.ndarray, least: int) -> np.ndarray:
    d = np.diff(np.r_[False, mask, False].astype(np.int8))
    a, b = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    keep = b - a >= least
    return np.stack([a[keep], b[keep]], 1)


def clipping(x: np.ndarray) -> np.ndarray:
    """Flattened peaks of one channel as (start, stop) samples: three or more samples on the channel's own ceiling,
    at full scale or below it (recorded hot, turned down later), reached by a corner and not a curve: the round top of
    a bass note also holds a few equal samples. A square-ish synth has flat tops all the time: when they
    are the waveform rather than its accidents, they don't count."""
    peak = float(np.abs(x).max()) if len(x) else 0.0
    if peak < 0.01:
        return np.zeros((0, 2), int)
    tol = 4.6e-5                                                     # a step and a half of 16-bit, for dither
    full = 0.9995 <= peak <= 1 + tol                                 # a float file can go over: then 0 dBFS is no ceiling
    lim = 0.9995 * peak if full else peak * (1 - 2e-4)
    top = peak
    runs = []
    for side in (x, -x):
        at = side >= top - tol                                       # on the ceiling itself
        for a, b in _runs(side >= lim, 3):
            hits = np.flatnonzero(at[a:b])
            if len(hits) < 3:
                continue
            step = max(abs(float(x[a] - x[a - 1])) if a else 0.0, abs(float(x[b - 1] - x[b])) if b < len(x) else 0.0)
            rippled = hits[-1] - hits[0] + 1 > len(hits)             # leaves the ceiling and comes back: a filter's
            if rippled or step > 6 * tol:                            # ripple on a plateau, never a round top
                runs.append((a, b))
    if not runs:
        return np.zeros((0, 2), int)
    runs = np.array(sorted(runs))
    n = int((runs[:, 1] - runs[:, 0]).sum())
    if n > 0.2 * len(x):
        return np.zeros((0, 2), int)
    if not full:
        # below full scale one plateau proves nothing: ask for several, and for a pile-up of samples on the ceiling
        # that the levels just under it don't have
        near = int(((np.abs(x) > 0.985 * peak) & (np.abs(x) < lim)).sum())
        if len(runs) < 4 or n < 2 * near:
            return np.zeros((0, 2), int)
    return runs


def dropouts(x: np.ndarray, sr: int) -> list[tuple[int, int]]:
    """Moments where every sample holds one value (usually zero) for 0.7 ms to 0.4 s in the middle of sound that
    was running on both sides: a lost buffer, a bad edit, a failing card."""
    flat = np.all(np.diff(x, axis=0) == 0, axis=1)
    out = []
    w = int(0.01 * sr)
    for a, b in _runs(flat, max(16, int(0.0007 * sr))):
        if (b - a) > 0.4 * sr or a < w or b + w > len(x):
            continue
        before = _db(float(np.mean(x[a - w:a + 1].astype(np.float64) ** 2)))
        after = _db(float(np.mean(x[b + 1:b + 1 + w].astype(np.float64) ** 2)))
        held = float(np.abs(x[a]).max())
        jump = max(float(np.abs(x[a] - x[a - 1]).max()), float(np.abs(x[b + 1] - x[b]).max()) if b + 1 < len(x) else 0)
        loud = 10 ** (max(before, after) / 20)
        # a gate or an edit fades to nothing first; a dropout falls off a cliff
        if min(before, after) > -55 and (jump > 0.25 * loud or held > 0.25 * loud):
            out.append((int(a), int(b) + 1))
    return out


FAINT = -40.0                                 # a click this far under the peak is a note, not a fault
OVER = 5.0                    # how far (x) a click's excitation stands over the loudest within 40 ms


def clicks(x: np.ndarray, sr: int) -> list[tuple[int, int]]:
    """Single discontinuities: an excitation (what an order-32 linear predictor can't explain) that stands far over
    everything within 40 ms on both sides and lasts under 3 ms, while the sound itself carries on unchanged. A note
    or a drum hit fails that last test: what follows it is not what came before. x: one channel."""
    if len(x) < sr // 4 or not np.any(x):
        return []
    from scipy.linalg import solve_toeplitz
    out = []
    step, over = 2 * sr, sr // 5
    hop = max(1, sr // 8000)
    for s0 in range(0, len(x), step):
        lo, hi = max(0, s0 - over), min(len(x), s0 + step + over)
        seg = x[lo:hi].astype(np.float64)
        scale = float(np.abs(seg).max())
        if len(seg) < sr // 8 or scale < 1e-4:
            continue
        nfft = 1 << math.ceil(math.log2(2 * len(seg)))
        r = np.fft.irfft(np.abs(np.fft.rfft(seg * np.hanning(len(seg)), nfft)) ** 2)[:33]
        r[0] *= 1 + 1e-7
        try:
            a = solve_toeplitz(r[:32], r[1:33])
        except np.linalg.LinAlgError:                                # a perfectly predictable (synthetic) stretch
            continue
        e = np.abs(signal.lfilter(np.r_[1.0, -a], [1.0], seg))
        n = len(e) // hop
        env = e[: n * hop].reshape(n, hop).max(1)
        k = max(3, int(0.04 * sr / hop))
        g = max(1, int(0.0015 * sr / hop))
        # the loudest excitation in the 40 ms before and the 40 ms after, 1.5 ms away from the spike
        m = ndimage.maximum_filter1d(np.pad(env, k + g, mode="reflect"), k)
        i = np.arange(n) + k + g
        ref = np.maximum(m[i - g - k // 2 - 1], m[i + g + k // 2 + 1])
        hot = (env > OVER * ref) & (env > 0.004 * scale) & (env > 3e-4)
        for a0, b0 in _runs(hot, 1):
            p = lo + a0 * hop + int(np.argmax(e[a0 * hop:b0 * hop]))
            if s0 <= p < s0 + step and (b0 - a0) * hop <= 0.003 * sr and _carries_on(x, p, sr):
                pad = int(0.0006 * sr)
                out.append((max(0, p - pad), min(len(x), p + pad)))
    return out


def _sizes(x: np.ndarray, places: list[tuple[int, int]], sr: int) -> list[float]:
    """How loud the snap of each click is, above 2 kHz, in dB against the peak of the file."""
    from scipy import signal
    high = signal.butter(4, 2000, "highpass", fs=sr, output="sos")
    peak = float(np.abs(x).max()) + 1e-12
    out = []
    for a, b in places:
        i, j = max(0, a - sr // 20), min(len(x), b + sr // 20)
        y = signal.sosfiltfilt(high, x[i:j, :2].astype(np.float64), axis=0, padlen=min(60, j - i - 1))
        out.append(20 * math.log10(float(np.abs(y[max(0, a - i - 20):b - i + 20]).max()) / peak + 1e-12))
    return out


def _carries_on(x: np.ndarray, p: int, sr: int) -> bool:
    """Whether the sound after p is the sound before it: in the 10 ms on both sides, 1.5 ms away from the event, the
    level holds within 8 dB and the top end (the second difference) within 6 dB. A hit raises both and rings on."""
    g, w = int(0.0015 * sr), int(0.010 * sr)
    if p - g - w < 2 or p + g + w > len(x):
        return False
    near = x[p - g - w - 2:p + g + w].astype(np.float64)
    top = np.diff(near, 2)
    near = near[2:]
    event = _db(float(np.max(np.abs(near[w:-w]))) ** 2)
    for v, most in ((near, 8), (top, 6)):
        a, b = _db(float(np.mean(v[:w] ** 2))), _db(float(np.mean(v[-w:] ** 2)))
        if abs(a - b) > most and max(a, b) > event - 45:             # 45 dB under the event is as good as silence
            return False
    return True


def alike(x: np.ndarray, places: list[tuple[int, int]], sr: int) -> bool:
    """Whether these events are mostly one sound played again and again (a rim, a tick, a glitch that is the part)."""
    if len(places) < 6:
        return False
    w = int(0.004 * sr)
    cuts = []
    for a, b in places[:60]:
        c = (a + b) // 2
        if c - w >= 0 and c + w <= len(x):
            v = x[c - w:c + w].astype(np.float64)
            v = v - v.mean()
            if np.sum(np.abs(v) > 0.3 * np.abs(v).max()) > 4:        # a lone-sample spike looks like any other
                cuts.append(np.fft.rfft(v / (np.linalg.norm(v) + 1e-12), 4 * w))
    if len(cuts) < 0.5 * min(len(places), 60):
        return False
    z = np.array(cuts)
    best = [np.partition(np.abs(np.fft.irfft(z * np.conj(q), axis=1)).max(1), -3)[-3] for q in z]
    return float(np.median(best)) > 0.8                               # each has at least two near-twins


def hum(x: np.ndarray, sr: int) -> dict | None:
    """Mains hum: lines at exact multiples of 50 or 60 Hz that never move and never stop. A bass note can sit on
    60 Hz for a while; it has to be there in nearly every second to count."""
    from .dialogue import _mains
    if len(x) < 4 * sr:
        return None
    f0, lines, _ = _mains(x, sr)
    # grids hold 60 Hz to about 0.1 Hz and 50 Hz to about 0.2; a line further off is a note or a beat
    if not lines or min(abs(f0 - 50) - 0.25, abs(f0 - 60) - 0.15) > 0:
        return None
    fs = 2000
    g = math.gcd(sr, fs)
    d = signal.resample_poly(x[: 180 * sr], fs // g, sr // g)
    n = len(d) // fs
    t = np.arange(fs) / fs
    blocks = d[: n * fs].reshape(n, fs) * np.hanning(fs) * 2 / fs * 2
    amp, steady = [], []
    for k in lines[:12]:
        c = np.abs(blocks @ np.exp(-2j * np.pi * k * f0 * t))
        off = np.maximum(np.abs(blocks @ np.exp(-2j * np.pi * (k * f0 - 4) * t)),
                         np.abs(blocks @ np.exp(-2j * np.pi * (k * f0 + 4) * t)))
        q = float(np.percentile(c, 20))                             # what is still there in the quiet seconds
        amp.append(q)
        steady.append(float(np.mean((c > 0.6 * q) & (c > 2 * np.percentile(off, 20)))))
    ok = [i for i, s in enumerate(steady) if s >= 0.75 and amp[i] > 0]
    if not ok:
        return None
    level = _db(sum(amp[i] ** 2 for i in ok) / 2)
    if level < -85:
        return None
    return {"hz": round(f0, 2), "harmonics": [lines[i] for i in ok], "level_dbfs": round(level, 1)}


def edges(x: np.ndarray, sr: int) -> dict:
    """Silence before and after the sound, and whether either edge cuts into it."""
    m = np.abs(x).max(1)
    top = float(m.max()) if len(m) else 0.0
    if top <= 0:
        return {"silent": True}
    w = max(1, int(0.005 * sr))
    n = len(m) // w
    e = np.sqrt((x[: n * w].astype(np.float64) ** 2).mean(1).reshape(n, w).mean(1))
    loud = float(np.percentile(e, 95))
    on = np.flatnonzero(e > max(loud * 10 ** (-40 / 20), 10 ** (-70 / 20)))
    if not len(on):
        return {"silent": False, "head_s": 0.0, "tail_s": 0.0, "cut_start_db": None, "cut_end_db": None}
    first, last = float(np.abs(x[0]).max()), float(np.abs(x[-1]).max())
    return {"silent": False, "head_s": round(on[0] * w / sr, 3), "tail_s": round((len(m) - (on[-1] + 1) * w) / sr, 3),
            "cut_start_db": round(20 * math.log10(first / loud + 1e-9), 1),
            "cut_end_db": round(20 * math.log10(max(last, float(e[-1])) / loud + 1e-9), 1)}


def noise_floor(x: np.ndarray, sr: int) -> float | None:
    """RMS of the quietest half second that isn't digital silence (what ACX measures as the noise floor)."""
    w, h = sr // 2, sr // 20
    if len(x) < w:
        return None
    p = np.r_[0.0, np.cumsum((x.astype(np.float64) ** 2).mean(1))]
    lv = (p[w::h] - p[:-w:h]) / w
    lv = lv[lv > 1e-10]
    return round(_db(float(lv.min())), 1) if len(lv) else None


def stereo(x: np.ndarray, sr: int) -> dict:
    a, b = x[:, 0].astype(np.float64), x[:, 1].astype(np.float64)
    ea, eb, ab = float(a @ a), float(b @ b), float(a @ b)
    out = {"identical": bool(np.array_equal(x[:, 0], x[:, 1])),
           "balance_db": round(_db(ea / len(a)) - _db(eb / len(b)), 1) if ea and eb else None,
           "dead": "left" if not ea or ea < 1e-6 * eb else "right" if not eb or eb < 1e-6 * ea else None}
    if ea and eb:
        out["correlation"] = round(ab / math.sqrt(ea * eb), 3)
        mid = (a + b) / 2
        out["mono_loss_db"] = round(_db(float(mid @ mid)) - _db((ea + eb) / 2), 1)
        sos = signal.butter(4, 120, "low", fs=sr, output="sos")
        la, lb = signal.sosfilt(sos, a), signal.sosfilt(sos, b)
        pa, pb = float(la @ la), float(lb @ lb)
        if pa + pb > 1e-3 * (ea + eb) and pa and pb:
            out["bass_correlation"] = round(float(la @ lb) / math.sqrt(pa * pb), 3)
    return out


def _top_end(x: np.ndarray, sr: int) -> dict:
    """Where the spectrum ends (look's cliff detector, at the file's own rate)."""
    from .look import top_end
    m = x.mean(1).astype(np.float64)
    if len(m) < 8192 or sr < 32000:
        return {"top_end_hz": None, "cliff": False}
    f, _t, z = signal.stft(m[: 240 * sr], sr, nperseg=4096, noverlap=2048)
    p = np.abs(z) ** 2
    e = p.sum(0)
    keep = e >= np.percentile(e, 60)
    return top_end(10 * np.log10(p[:, keep].mean(1) + 1e-20), f)


# ------------------------------------------------------------------------------------------------ one file
def _stamp(s: float) -> str:
    return f"{int(s // 60)}:{s % 60:06.3f}"


def _places(runs, sr: int, most: int = 6) -> list[float]:
    """Start times (s), one per quarter second."""
    out: list[float] = []
    for a, _b in runs:
        t = a / sr
        if not out or t - out[-1] >= 0.25:
            out.append(t)
    return [round(float(t), 3) for t in out[:most]]


def _cmd(*args) -> str:
    args = [str(a) for a in args]
    if sys.platform.startswith("win"):
        return subprocess.list2cmdline(args)
    import shlex
    return " ".join(shlex.quote(a) for a in args)


def analyse(path: Path, *, shown: str | None = None) -> dict:
    """Everything qc knows about one file. `shown` is how the path is written in the suggested commands."""
    path = Path(path)
    f = probe(path)
    sr, ch = f["rate_hz"], f["channels"]
    x = _read(path, ch)
    name = shown or str(path)
    stem = path.stem
    out: dict = {"file": path.name, "format": f, "seconds": round(len(x) / sr, 3), "findings": []}

    def add(severity, what, at=(), fix=None, **more):
        out["findings"].append({"severity": severity, "what": what, **({"at_s": list(at)} if len(at) else {}),
                                **({"fix": fix} if fix else {}), **more})
    if not len(x) or not np.any(x):
        add("fault", "The file is silent." if len(x) else "The file holds no samples.")
        return out
    if not np.isfinite(x).all():
        at = np.flatnonzero(~np.isfinite(x).all(1))
        add("fault", f"{len(at)} invalid sample{'s' if len(at) > 1 else ''} (NaN or infinity): players mute or crash on "
                     "them, and a plugin upstream is broken. Export it again.", [round(float(at[0]) / sr, 3)])
        x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)

    # ---- format
    lossless = f["codec"].startswith("pcm") or f["codec"] in ("flac", "alac", "wavpack", "ape", "tta")
    if lossless and f["bits"] and not f["float"] and f["bits"] > 16:
        used = _used_bits(x, f["bits"])
        out["format"]["bits_used"] = used
        if used <= 16:
            add("note", f"A {f['bits']}-bit file holding {used}-bit audio: it went through a {used}-bit stage.")
    top = _top_end(x, sr)
    out["top_end_hz"] = top["top_end_hz"]
    if lossless and top["cliff"] and top["top_end_hz"]:
        hz = top["top_end_hz"]
        if sr >= 80000 and hz > 19000:
            add("note", f"A {sr / 1000:g} kHz file with nothing above {hz / 1000:.1f} kHz: recorded or bounced at a "
                        "lower rate first.")
        elif hz < 20600:
            add("warning", f"The spectrum stops dead at {hz / 1000:.1f} kHz, the way an MP3, an AAC or a low-rate "
                           "file does: ask whether a better original exists.")
    if ch > 2:
        add("note", f"{ch} channels in one file. Levels are for all of them together; split it to work on a channel.",
            fix=_cmd("ffmpeg", "-i", name, "-af", "pan=mono|c0=c0", f"{stem}-ch1.wav"))

    # ---- levels
    lv = proof.loudness(x[:, :5] if ch > 5 else x, sr)
    rms = _db(float(np.mean(x.astype(np.float64) ** 2)))
    out["levels"] = {"integrated_lufs": lv["integrated_lufs"], "loudness_range_lu": lv["loudness_range_lu"],
                     "true_peak_dbtp": lv["true_peak_dbtp"], "sample_peak_dbfs": lv["sample_peak_dbfs"],
                     "rms_dbfs": round(rms, 1), "crest_db": lv["crest_db"], "noise_floor_dbfs": noise_floor(x, sr)}
    clips = [clipping(x[:, c]) for c in range(ch)]
    runs = np.concatenate(clips)
    runs = runs[np.argsort(runs[:, 0])] if len(runs) else runs
    if len(runs):
        n = int((runs[:, 1] - runs[:, 0]).sum())
        longest = float((runs[:, 1] - runs[:, 0]).max()) / sr * 1000
        out["clipping"] = {"peaks": len(runs), "samples": n, "longest_ms": round(longest, 2)}
        add("fault" if n > 20 else "warning",
            f"Clipped: {len(runs)} flattened peak{'s' if len(runs) > 1 else ''}, the longest {longest:.2f} ms"
            + ("" if (lv["sample_peak_dbfs"] or 0) > -0.1 else
               f", at {lv['sample_peak_dbfs']:.1f} dBFS (it was clipped first and turned down later)") + ".",
            _places(runs, sr), _cmd("rea-audio", "declip", name, "-o", f"{stem}-declipped"))
    elif lv["true_peak_dbtp"] is not None and lv["true_peak_dbtp"] > 0.05:
        over = (lv["sample_peak_dbfs"] or 0) > 0.01
        add("warning", (f"Samples reach {lv['sample_peak_dbfs']:+.1f} dBFS. Float keeps them; any 16 or 24-bit export "
                        "clips them." if over else
                        f"True peak is {lv['true_peak_dbtp']:+.1f} dBTP: no sample clips, but a converter or an encoder "
                        "will."),
            fix=_cmd("ffmpeg", "-i", name, "-af", f"volume={-1.1 - lv['true_peak_dbtp']:.1f}dB", "-c:a", "pcm_f32le",
                     f"{stem}-trimmed.wav"), kind="level")
    dc = [float(v) for v in x.astype(np.float64).mean(0)]
    worst = max(dc, key=abs)
    if abs(worst) > 0.003:
        add("warning", f"DC offset of {20 * math.log10(abs(worst)):.0f} dBFS: it eats headroom and clicks at edits.",
            fix=_cmd("ffmpeg", "-i", name, "-af", "highpass=f=10", "-c:a", "pcm_f32le", f"{stem}-nodc.wav"))

    # ---- faults
    drops = dropouts(x, sr)
    if drops:
        boxes = [v for a, b in drops[:12] for v in ("--box", f"{max(0, a - 8) / sr:.4f}-{(b + 8) / sr:.4f}")]
        long = max(b - a for a, b in drops) / sr
        add("fault", f"{len(drops)} dropout{'s' if len(drops) > 1 else ''}: the signal vanishes mid-sound, for up to "
                     f"{long * 1000:.0f} ms.", _places(drops, sr),
            _cmd("rea-audio", "inpaint", name, *boxes, *(["--method", "replace"] if long > 0.03 else []),
                 "-o", f"{stem}-repaired"))
    found = sorted({p for c in range(min(ch, 2)) for p in clicks(x[:, c], sr)})
    merged: list[tuple[int, int]] = []
    for a, b in found:                       # the same click in both channels is one click; edges of dropouts are not
        if any(a <= d1 + sr // 200 and b >= d0 - sr // 200 for d0, d1 in drops):
            continue
        if len(runs) and np.any((runs[:, 0] < b + 32) & (runs[:, 1] > a - 32)):
            continue
        if merged and a <= merged[-1][1] + sr // 500:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    if merged and alike(x[:, 0], merged, sr):
        add("note", f"{len(merged)} click-like hits that are one sound repeated: taken for part of the music.",
            _places(merged, sr))
    elif merged:
        boxes = [v for a, b in merged[:20] for v in ("--box", f"{a / sr:.4f}-{b / sr:.4f}")]
        loud = sum(v > FAINT for v in _sizes(x, merged, sr))
        few = "" if len(merged) == 1 else "s"
        add("note" if not loud else "fault" if loud > 2 else "warning",
            f"{len(merged)} click{few}." if loud else
            f"{len(merged)} faint click{few}, more than {-FAINT:.0f} dB under the peak: heard solo, hidden in a mix.",
            _places(merged, sr), _cmd("rea-audio", "inpaint", name, *boxes, "-o", f"{stem}-repaired"))
    h = hum(x.mean(1), sr)
    if h:
        out["hum"] = h
        loud = h["level_dbfs"] > rms - 45
        add("warning" if loud else "note",
            f"Mains hum at {h['hz']:g} Hz and {len(h['harmonics']) - 1} harmonic"
            f"{'s' if len(h['harmonics']) != 2 else ''}, {h['level_dbfs']:.0f} dBFS.",
            fix=_cmd("rea-audio", "dialogue", name, "--skip", "clicks,plosives,noise,reverb,sibilance", "-o",
                     f"{stem}-nohum"))
    ed = edges(x, sr)
    out["edges"] = ed
    if ed.get("cut_start_db") is not None and ed["cut_start_db"] > -20 and ed["head_s"] == 0:
        add("note", "The first sample is already loud: it will click when it plays. A 1 ms fade-in fixes it.", [0.0])
    if ed.get("cut_end_db") is not None and ed["cut_end_db"] > -20 and ed["tail_s"] < 0.01:
        add("warning", "The file ends mid-sound: the tail is cut off.", [out["seconds"]])
    for side, what in (("head_s", "starts"), ("tail_s", "ends")):
        if ed.get(side, 0) > 3:
            add("note", f"{ed[side]:.1f} s of silence before it {what}." if side == "head_s" else
                f"{ed[side]:.1f} s of silence after it ends.")

    # ---- stereo
    if ch == 2:
        st = stereo(x, sr)
        out["stereo"] = st
        flip = _cmd("ffmpeg", "-i", name, "-af", "pan=stereo|c0=c0|c1=-1*c1", "-c:a", "pcm_f32le", f"{stem}-flipped.wav")
        if st["dead"]:
            add("fault", f"The {st['dead']} channel is dead.",
                fix=_cmd("ffmpeg", "-i", name, "-af", f"pan=mono|c0=c{1 if st['dead'] == 'left' else 0}", "-c:a",
                         "pcm_f32le", f"{stem}-mono.wav"))
        elif st["identical"]:
            add("note", "Both channels are identical: a mono recording in a stereo file.")
        else:
            if st["correlation"] < -0.5:
                add("fault", f"Left and right are out of polarity (correlation {st['correlation']:+.2f}): in mono it "
                             f"loses {-st['mono_loss_db']:.0f} dB. Flip one side.", fix=flip)
            elif st["mono_loss_db"] < -5:
                add("warning", f"In mono this loses {-st['mono_loss_db']:.1f} dB: phones, clubs and many speakers are "
                               "mono.")
            elif st.get("bass_correlation", 1) < -0.2:
                add("warning", f"The bass (under 120 Hz) is out of phase between left and right (correlation "
                               f"{st['bass_correlation']:+.2f}): it thins out in mono and can't be cut to vinyl.")
            if st["balance_db"] is not None and abs(st["balance_db"]) >= 3:
                add("note", f"The {'left' if st['balance_db'] > 0 else 'right'} side is {abs(st['balance_db']):.1f} dB "
                            "louder.")
    out["findings"].sort(key=lambda r: ORDER[r["severity"]])
    return out


# ------------------------------------------------------------------------------------------------ delivery
def against(rep: dict, spec: str, name: str = "FILE") -> dict:
    """The file against one published spec: each line with what was asked, what was found, and pass or fail."""
    s, f, lv = SPECS[spec], rep["format"], rep.get("levels", {})
    rows = []
    stem = Path(rep["file"]).stem

    def row(what, asked, found, ok):
        rows.append({"what": what, "asked": asked, "found": found, "ok": ok})
    if not lv:
        return {"spec": spec, "name": s["name"], "ok": False, "source": s["source"],
                "rows": [{"what": "sound", "asked": "some", "found": "none", "ok": False}], "fix": []}
    lu = lv["integrated_lufs"]
    tp, sp = lv["true_peak_dbtp"], lv["sample_peak_dbfs"]
    if "lufs" in s:
        target, tol = s["lufs"]
        if tol is not None:
            ok = lu is not None and abs(lu - target) <= tol + 0.05
            row("Integrated loudness", f"{target:g} LUFS ±{tol:g}", "too quiet or short" if lu is None else f"{lu:.1f}", ok)
        elif lu is not None:                 # a playback level, not a delivery limit: louder is turned down
            d = target - lu
            plays = ("plays as delivered" if abs(d) < 0.5 else f"will be turned down {-d:.1f} dB" if d < 0 else
                     f"plays {d:.1f} dB under the target" if spec != "spotify" else
                     f"turned up {min(d, max(0.0, -1 - (tp or 0))):.1f} dB, as far as its peaks allow")
            row("Integrated loudness", f"plays at {target:g} LUFS", f"{lu:.1f}: {plays}", True)
    if "tp" in s:
        limit = s["tp"]
        if "tp_loud" in s and lu is not None and lu > s["tp_loud"][0]:
            limit = s["tp_loud"][1]
        ok = tp is not None and tp <= limit + 0.05
        row("True peak", f"{limit:g} dBTP or lower" + (" (louder than -14 LUFS)" if limit != s["tp"] else ""),
            f"{tp:.1f}", ok)
    if "rms" in s:
        lo, hi = s["rms"]
        ok = lo <= lv["rms_dbfs"] <= hi
        row("RMS", f"{lo:g} to {hi:g} dBFS", f"{lv['rms_dbfs']:.1f}", ok)
    if "peak" in s:
        ok = sp is not None and sp <= s["peak"] + 0.01
        row("Peak", f"{s['peak']:g} dBFS or lower", f"{sp:.1f}", ok)
    if "floor" in s:
        nf = lv["noise_floor_dbfs"]
        ok = nf is None or nf <= s["floor"]
        row("Noise floor", f"{s['floor']:g} dBFS or lower", "digital silence" if nf is None else f"{nf:.1f}", ok)
    if "rate" in s:
        row("Sample rate", " or ".join(f"{r / 1000:g}" for r in s["rate"]) + " kHz", f"{f['rate_hz'] / 1000:g} kHz",
            f["rate_hz"] in s["rate"])
    if "bits" in s:
        row("Bit depth", f"{s['bits']}-bit", f"{f['bits'] or '?'}-bit" + (" float" if f["float"] else ""),
            f["bits"] == s["bits"] and not f["float"])
    if s.get("pcm"):
        row("Codec", "uncompressed PCM", f["codec"], f["codec"].startswith("pcm"))
    if "mp3_kbps" in s:
        if f["codec"] == "mp3":
            row("MP3 bit rate", f"{s['mp3_kbps']} kbps or higher", f"{f['kbps']} kbps", (f["kbps"] or 0) >= s["mp3_kbps"] - 1)
        else:
            row("File type", "MP3, 192 kbps or higher, constant", f"{f['codec']} (export last)", True)
    ed = rep.get("edges", {})
    for key, what in (("head", "Room tone before"), ("tail", "Room tone after")):
        if key in s and ed.get(f"{key}_s") is not None:
            lo, hi = s[key]
            row(what, f"{lo:g} to {hi:g} s", f"{ed[f'{key}_s']:.1f} s", lo - 0.05 <= ed[f"{key}_s"] <= hi + 0.05)
    # the fixes, in the order they are run, each on what the one before it wrote
    bad = {r["what"] for r in rows if not r["ok"]}
    fixes, cur = [], name
    if "Noise floor" in bad:
        fixes.append(_cmd("rea-audio", "dialogue", cur, "-o", f"{stem}-clean"))
        cur = f"{stem}-clean/Cleaned.wav"
    if bad & {"Integrated loudness", "True peak", "RMS", "Peak"}:
        target = s["lufs"][0] if s.get("lufs", (0, None))[1] else -20.0 if "rms" in s else lu
        if target is not None:
            fixes.append(_cmd("rea-audio", "master", cur, "--lufs", f"{target:.4g}", "--ceiling",
                              f"{min(limit if 'tp' in s else 0, s.get('peak', 0)):g}", "-o", f"{stem}-{spec}"))
            cur = f"{stem}-{spec}/Master.wav"
    if bad & {"Sample rate", "Bit depth", "Codec"} or (fixes and "bits" in s):
        depth = {16: ["-sample_fmt", "s16"], 24: ["-c:a", "pcm_s24le"]}.get(s.get("bits"), [])
        fixes.append(_cmd("ffmpeg", "-i", cur, "-af", f"aresample={s['rate'][0]}"
                          + (":dither_method=triangular_hp" if s.get("bits") == 16 else ""), *depth, f"{stem}-{spec}.wav"))
    if bad & {"Room tone before", "Room tone after"}:
        fixes.append(_cmd("rea-audio", "room", name, "-o", f"{stem}-room") + "   (RoomTone.wav to pad the ends with)")
    note = ("Measured over the whole programme. The spec gates on dialogue: a mix with long quiet or loud stretches "
            "without speech will read differently there.") if s.get("ungated") else None
    return {"spec": spec, "name": s["name"], "ok": all(r["ok"] for r in rows), "source": s["source"], "rows": rows,
            "fix": fixes, **({"note": note} if note else {})}


# ------------------------------------------------------------------------------------------------ folder
def _one(args) -> dict:
    path, shown = args
    try:
        return analyse(Path(path), shown=shown)
    except (ValueError, OSError, subprocess.CalledProcessError) as e:
        return {"file": Path(path).name, "error": str(e).splitlines()[0], "findings": [
            {"severity": "fault", "what": f"Can't be read: {str(e).splitlines()[0]}"}]}


def files_in(folder: Path) -> list[Path]:
    return sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in AUDIO
                   and not p.name.startswith("._")), key=lambda p: p.name.lower())


def together(reps: list[dict]) -> list[dict]:
    """What only shows when the files are side by side: a wrong rate, one chapter louder than the rest."""
    ok = [r for r in reps if "error" not in r]
    out = []
    for key, what, unit in (("rate_hz", "sample rate", lambda v: f"{v / 1000:g} kHz"),
                            ("channels", "channel count", str), ("bits", "bit depth", lambda v: f"{v}-bit")):
        seen: dict = {}
        for r in ok:
            seen.setdefault(r["format"][key], []).append(r["file"])
        seen.pop(None, None)
        if len(seen) > 1:
            common = max(seen, key=lambda k: len(seen[k]))
            odd = [f"{n} ({unit(k)})" for k, v in seen.items() if k != common for n in v]
            out.append({"severity": "warning" if key == "rate_hz" else "note",
                        "what": f"Mixed {what}: most are {unit(common)}, but not " + ", ".join(odd[:6])
                                + (f" and {len(odd) - 6} more" if len(odd) > 6 else "") + "."})
    lu = [(r["levels"]["integrated_lufs"], r["file"]) for r in ok if r.get("levels", {}).get("integrated_lufs") is not None]
    if len(lu) > 1:
        mid = float(np.median([v for v, _ in lu]))
        far = [f"{n} ({v:.1f})" for v, n in lu if abs(v - mid) > 2] if len(lu) > 2 else []
        out.append({"severity": "note", "what": f"Loudness runs from {min(lu)[0]:.1f} to {max(lu)[0]:.1f} LUFS (median "
                    f"{mid:.1f})" + (f"; more than 2 LU from it: {', '.join(far[:6])}" if far else "") + "."})
    return out


# ------------------------------------------------------------------------------------------------ words
def _headline(rep: dict) -> str:
    n = {k: sum(1 for f in rep["findings"] if f["severity"] == k) for k in ORDER}
    bits = [f"{n[k]} {k}{'s' if n[k] > 1 else ''}" for k in ORDER if n[k]]
    return ", ".join(bits) if bits else "nothing wrong found"


def text(rep: dict, specs: list[dict]) -> str:
    L = [rep["file"]]
    if "error" in rep:
        return "\n".join([*L, f"  can't be read: {rep['error']}"])
    f, lv = rep["format"], rep.get("levels")
    depth = f"{f['bits']}-bit{' float' if f['float'] else ''}" if f["bits"] else f["codec"]
    kind = {1: "mono", 2: "stereo"}.get(f["channels"], f"{f['channels']} channels")
    L.append(f"  {f['rate_hz'] / 1000:g} kHz, {depth}, {kind}, {_stamp(rep['seconds'])}")
    if lv:
        lu = "n/a" if lv["integrated_lufs"] is None else f"{lv['integrated_lufs']:.1f} LUFS"
        lra = "" if lv["loudness_range_lu"] is None else f", range {lv['loudness_range_lu']:.1f} LU"
        L.append(f"  {lu}{lra}, true peak {lv['true_peak_dbtp']:.1f} dBTP, crest {lv['crest_db']:.1f} dB")
    L.append(f"  {_headline(rep)}")
    for r in rep["findings"]:
        L.append(f"\n  {r['severity'].upper():8}{r['what']}")
        if r.get("at_s"):
            L.append("          at " + ", ".join(_stamp(t) for t in r["at_s"]))
        if r.get("fix"):
            L.append(f"          fix: {r['fix']}")
    for s in specs:
        L.append(f"\n  {s['name']}: {'PASS' if s['ok'] else 'FAIL'}")
        for r in s["rows"]:
            L.append(f"    {'ok  ' if r['ok'] else 'FAIL'}  {r['what']}: {r['found']}  (asks for {r['asked']})")
        if s.get("note"):
            L.append(f"    {s['note']}")
        L += [f"    fix: {c}" for c in s["fix"]]
    return "\n".join(L)


def markdown(info: dict) -> str:
    L = ["# QC", ""]
    reps = info["files"]
    if len(reps) > 1:
        L += ["| File | Format | LUFS | True peak | Faults | Warnings | " +
              " | ".join(SPECS[s]["name"] for s in info["specs"]) + (" |" if info["specs"] else ""),
              "|---|---|---|---|---|---|" + "---|" * len(info["specs"])]
        for r in reps:
            n = {k: sum(1 for f in r["findings"] if f["severity"] == k) for k in ORDER}
            if "error" in r:
                L.append(f"| {r['file']} | can't be read | | | 1 | | " + " | ".join("" for _ in info["specs"]) + " |")
                continue
            f, lv = r["format"], r.get("levels", {})
            L.append(f"| {r['file']} | {f['rate_hz'] / 1000:g} kHz, {f['bits'] or f['codec']}, {f['channels']} ch | "
                     f"{lv.get('integrated_lufs', '')} | {lv.get('true_peak_dbtp', '')} | {n['fault'] or ''} | "
                     f"{n['warning'] or ''} | " + " | ".join("pass" if d["ok"] else "**fail**" for d in r["delivery"])
                     + (" |" if info["specs"] else ""))
        L += [""] + [f"- {t['what']}" for t in info["together"]] + [""]
    for r in reps:
        if len(reps) > 1 and not r["findings"] and all(d["ok"] for d in r.get("delivery", [])):
            continue
        body = text(r, r.get("delivery", [])).split("\n", 1)
        L += [f"## {body[0]}", "", "```text", body[1] if len(body) > 1 else "", "```", ""]
    return "\n".join(L).rstrip() + "\n"


# ------------------------------------------------------------------------------------------------ command
def run(paths: list[Path], specs=()) -> dict:
    bad = [s for s in specs if s not in SPECS]
    if bad:
        raise ValueError(f"Unknown spec {', '.join(bad)}. Specs: {', '.join(SPECS)}")
    todo: list[Path] = []
    for p in paths:
        if p.is_dir():
            inside = files_in(p)
            if not inside:
                raise ValueError(f"No audio files in {p}")
            todo += inside
        elif p.is_file():
            todo.append(p)
        else:
            raise ValueError(f"No such file or folder: {p}")
    jobs = [(str(p), str(p)) for p in todo]
    if len(jobs) == 1:
        reps = [_one(jobs[0])]
    else:
        import multiprocessing
        import os
        with ProcessPoolExecutor(max(1, min(len(jobs), os.cpu_count() or 2, 8)),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            reps = list(pool.map(_one, jobs))
    for r, (_p, shown) in zip(reps, jobs):
        r["delivery"] = [] if "error" in r else [against(r, s, shown) for s in specs]
    return {"format": "audio-qc/1", "specs": list(specs), "files": reps,
            "together": together(reps) if len(reps) > 1 else [],
            "ok": all(d["ok"] for r in reps for d in r["delivery"]) and not any("error" in r for r in reps)}


def write(info: dict, out: Path) -> None:
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new output folder: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        write_json(stage / "qc.json", info)
        write_text(stage / "QC.md", markdown(info))
        publish_folder(stage, out)


def show(info: dict) -> str:
    blocks = [text(r, r["delivery"]) for r in info["files"]]
    if len(info["files"]) > 1:
        bad = [r for r in info["files"] if any(f["severity"] == "fault" for f in r["findings"])]
        blocks.append(f"{len(info['files'])} files, {len(bad)} with faults"
                      + (f", {sum(1 for r in info['files'] if not all(d['ok'] for d in r['delivery']))} failing a spec"
                         if info["specs"] else "") + "\n" + "\n".join(f"  {t['what']}" for t in info["together"]))
    return "\n\n".join(blocks)
