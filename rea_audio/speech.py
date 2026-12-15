"""Speech and broadcasts (kind "speech"): a speech, an address, a radio report, a recorded talk.

The spine is DELIVERY, not bars and not events: where the speaker talks and where they stop, how
fast, how high, how loud, what gets leaned on, and what the room does back. The rule this module
lives by: rebuild the CHAIN and the DELIVERY, never the voice. Nothing here clones a voice, drives a
text-to-speech imitation of a person, or names a person from how they sound. The remake is a
delivery script (remake/delivery.md) that a human reads aloud.

Inputs (written by decompose): work/bandit/{speech,music,effects}.wav (BandIt's three tracks) and
work/master.wav. Without the split the whole clip is measured as the voice and that is flagged.

What is measured (bare), on the speech track at 16 kHz in 10 ms frames:
  phrases / pauses   a phrase is a stretch of voice between pauses of PAUSE_S or more (an inter-pausal
                     unit); a stretch with no pitched frame in it is not counted as speech
  syllable nuclei    peaks of the level contour with a dip of DIP_DB around them, on a pitched frame
                     (after de Jong & Wempe 2009). An acoustic count: it runs low on fast or reduced
                     speech; with a transcript the count is checked against the written syllables
  pitch              f0 by windowed autocorrelation with a path search (Boersma 1993), 60-450 Hz
  loudness           frame level in dB; emphasis = a nucleus well above its own phrase in level + pitch
  layers             level, energy share and the time ranges each BandIt track is present
  crowd events       rises of the effects track over its own floor that last (applause, cheers, noise)
  call and response  each crowd event against the pause it sits in: who waits for whom
  overload           on the original: voice energy above the programme edge and the harmonics-to-noise
                     ratio in the loudest 10% of pitched frames against the clip's own level trend
What is inferred (~): the kind of a crowd event, the contour word of a phrase, speaker groups and turns of a
different voice (a speaker-embedding model, optional, else timbre), a register shift, distortion, the words
(faster-whisper, optional), and every trend word. When a turn of a different voice is found (an announcer
before the speaker) its phrases stay in the phrase list and the script, marked, and every delivery number is
of the main voice.

Entry points:
  finalize_speech(out, state) -> track   the track dict (schema rea_audio.track.v1, kind "speech");
                                         writes track.json and remake/delivery.md
  transcribe(out)                        optional words pass (work/words.json), cached, never fatal; CUDA
                                         under the GPU lock when there is a GPU, else CPU
  embed_phrases(out, phrases)            optional speaker-model pass (work/speakers.json), cached, never fatal
  subtitles(track, "srt" | "vtt")        the transcript~ as captions (audiomd writes audio/words.srt / .vtt)
  write(track, out)                      remake/delivery.md again from a track (a cli writer)
  analyse(speech, music, effects, ...)   the measurements alone, on arrays (tests call this)
"""

from __future__ import annotations

import math
import os
import re
import time
from pathlib import Path

import numpy as np

from . import __version__, config
from .util import log, read_json, write_json, write_text

SCHEMA = "rea_audio.track.v1"
SR = 16000            # analysis rate: speech lives under 8 kHz
HOP = 160             # 10 ms
FPS = SR // HOP
WIN = 400             # 25 ms level window
F0_WIN = 1024         # 64 ms pitch window: three periods of a 60 Hz voice
F0_MIN, F0_MAX = 60.0, 450.0
VOICED = 0.45         # autocorrelation strength a frame needs to count as pitched (Praat's default)
PAUSE_S = 0.25        # a gap this long or longer is a pause; shorter gaps are stops inside words
MIN_PHRASE_S = 0.12
VOICE_RANGE_DB = 25.0  # the voice is "on" within this many dB of its own loud level (p95)
DIP_DB = 1.5          # a syllable nucleus needs this much dip around it. De Jong & Wempe use 2 dB; 1.5 on a
NUC_SIGMA = 1.5       # 15 ms-smoothed contour gave 0.92-0.98 nuclei per written syllable (r 0.91 per phrase) on
#                       the three speeches it was tuned on, 2 dB gave 0.83-0.87
CROWD_RANGE_DB = 20.0  # a crowd event is within this many dB of the effects track's loud level (p99)
CROWD_OVER_FLOOR_DB = 10.0
CROWD_MIN_S = 0.7
CROWD_JOIN_S = 0.5
BED_MIN_S = 1.0
ABSENT_SHARE = 0.02   # a BandIt track under this share of the energy is residue, not a layer
FAINT_SHARE = 0.08
APPLAUSE_FLAT = 0.10  # effects-track flatness (300-3400 Hz) at or over this, with no pitch = applause-like
SINGLE_PITCHED = 0.40  # an effects-track event pitched this much of the time, with flatness under
SINGLE_FLAT = 0.10     # SINGLE_FLAT, is one voice, not a crowd
MOVE_BACK_SHARE = 0.10  # single-voice sound in the effects track is added back to the voice when it is
#                         at least this much of the speech track's own speaking time
CONTOUR_ST = 2.0      # a phrase rises or falls when its pitch moves this many semitones
LONG_PAUSE_S = 1.5
WORDS_FILE = "work/words.json"
DELIVERY_MD = "remake/delivery.md"
WORDS_SRT = "audio/words.srt"
WORDS_VTT = "audio/words.vtt"
WHISPER_PKG = "faster-whisper==1.2.1"  # MIT; `rea-audio setup` step "whisper" installs it into envs/torch
GPU_WAIT_S = 120.0    # wait this long for the GPU lock, then transcribe on the CPU instead (CPU int8 takes 2-4 min)
# Speaker turns: a stretch of voice between two strong boundaries (a crowd event in the pause, or a pause of
# TURN_PAUSE_S or more) is compared with the rest of the clip by a speaker embedding (ECAPA-TDNN, optional).
SPEAKER_FILE = "work/speakers.json"
SPEAKER_PKG = "speechbrain==1.1.2"  # Apache-2.0, weights speechbrain/spkrec-ecapa-voxceleb Apache-2.0; envs/torch
TURN_PAUSE_S = 2.5
TURN_MIN_S = 1.5      # a turn needs this much voice to be judged
TURN_MAX_SHARE = 0.4  # ... and at most this share of the speaking time: the main voice is the one that talks most
SAME_VOICE = 0.45     # cosine of a turn's embedding against the rest: under it = a different voice~. On the corpus
#                       the announcer before FDR reads 0.27; turns of the same speaker 0.65-0.94 (FDR, JFK), and the
#                       Hindenburg reporter calm against shouting 0.59
CUE_BONUS = 0.10      # words~ that read like an introduction raise the bar for that turn by this much; never alone
DSP_APART = 1.1       # no-model fallback: a turn's MFCC profile this many phrase spreads from the rest's. FDR's
DSP_CUE = 0.2         # announcer reads 1.22, the same speaker's turns 0.31-0.77 (FDR, JFK); a cue lowers it by DSP_CUE
DSP_MIN_SPREAD = 0.3  # the phrase-to-phrase spread is never taken under this (z units): a very even voice must not
#                       turn every small difference into a "different voice"
INTRO_CUES = re.compile(r"\b(presenting|present to you|introduc\w*|please welcome|i give you|ladies and gentlemen,? "
                        r"the|it is my (?:honou?r|privilege)|has the floor|the chair recognizes)\b", re.I)
OVERLOAD_EDGE_DB = 6.0   # voice energy above the programme edge this far over the level trend in the loudest 10%
OVERLOAD_HNR_DB = 4.0    # or a harmonics-to-noise ratio this far under it: level-dependent distortion~
RULE = ("Rebuild the chain and the delivery, never the voice: no voice cloning and no text-to-speech "
        "imitation of a real person. The delivery script is for a human to read aloud.")


def r(x, n: int = 3):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), n)


# ------------------------------------------------------------------ signal helpers --------------------------------

def read_audio(path: Path, sr: int = SR) -> np.ndarray:
    """A WAV -> mono float32 at `sr` (soundfile + polyphase resampling; no ffmpeg needed)."""
    import soundfile as sf
    from scipy.signal import resample_poly
    y, sr0 = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr0 != sr:
        g = math.gcd(int(sr0), sr)
        y = resample_poly(y, sr // g, int(sr0) // g).astype(np.float32)
    return y


def n_frames(n: int) -> int:
    return n // HOP + 1


def frame_db(y: np.ndarray, win: int = WIN) -> np.ndarray:
    """Level in dB (re full scale) of a `win` window centred on every 10 ms."""
    e = np.concatenate([np.zeros(win // 2 + 1), y.astype(np.float64) ** 2, np.zeros(win)])
    c = np.cumsum(e)
    i = np.arange(n_frames(len(y))) * HOP
    return 10 * np.log10((c[i + win] - c[i]) / win + 1e-12)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[(first, one past last)] of every run of True."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.flatnonzero(m[1:] != m[:-1])
    return list(zip(d[::2].tolist(), d[1::2].tolist()))


def close_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    out = np.array(mask, bool)
    rr = runs(out)
    for (_, a1), (b0, _) in zip(rr, rr[1:]):
        if b0 - a1 < max_gap:
            out[a1:b0] = True
    return out


def drop_short(mask: np.ndarray, min_len: int) -> np.ndarray:
    out = np.array(mask, bool)
    for a, b in runs(out):
        if b - a < min_len:
            out[a:b] = False
    return out


def mean_db(db: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(10 ** (np.asarray(db, float) / 10)) + 1e-12)) if len(db) else -120.0


def _frames(y: np.ndarray, win: int, n: int) -> np.ndarray:
    """(n, win) view of windows centred on every hop (the signal is zero-padded)."""
    pad = np.concatenate([np.zeros(win // 2, np.float32), y.astype(np.float32), np.zeros(win, np.float32)])
    return np.lib.stride_tricks.sliding_window_view(pad, win)[::HOP][:n]


def track_f0(y: np.ndarray, quiet: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(f0 in Hz, 0 where unpitched; autocorrelation strength 0-1) per 10 ms frame.

    Boersma's method: the autocorrelation of a Hann-windowed frame divided by the window's own
    autocorrelation, up to four candidate periods per frame, and a least-cost path through them
    (octave jumps and pitched/unpitched switches cost). `quiet` frames are forced unpitched."""
    n = n_frames(len(y))
    nfft = 2048
    lo, hi = int(SR / F0_MAX), int(math.ceil(SR / F0_MIN))
    w = np.hanning(F0_WIN).astype(np.float32)
    rw = np.fft.irfft(np.abs(np.fft.rfft(w, nfft)) ** 2)[:hi + 2]
    rw = rw / rw[0]
    k = 4
    cand_f = np.zeros((n, k), np.float32)
    cand_s = np.full((n, k), -1.0, np.float32)
    fr_all = _frames(y, F0_WIN, n)
    lags = np.arange(lo, hi + 1)
    bonus = -0.01 * np.log2(F0_MIN * lags / SR)  # equal peaks: prefer the shorter period
    for a in range(0, n, 4096):
        fr = fr_all[a:a + 4096]
        fr = (fr - fr.mean(axis=1, keepdims=True)) * w
        ac = np.fft.irfft(np.abs(np.fft.rfft(fr, nfft, axis=1)) ** 2, axis=1)[:, :hi + 2]
        e0 = ac[:, :1]
        rr = np.where(e0 > 1e-9, ac / np.maximum(e0, 1e-9), 0.0) / rw
        seg = rr[:, lo - 1:hi + 2]
        mid = seg[:, 1:-1]
        peak = (mid > seg[:, :-2]) & (mid >= seg[:, 2:])
        s = np.where(peak, np.minimum(mid, 1.0) + bonus, -1.0)
        top = np.argsort(-s, axis=1)[:, :k]
        rows = np.arange(len(fr))[:, None]
        ya, yb, yc = seg[rows, top], seg[rows, top + 1], seg[rows, top + 2]
        den = ya - 2 * yb + yc
        off = np.where(np.abs(den) > 1e-9, 0.5 * (ya - yc) / np.where(np.abs(den) > 1e-9, den, 1.0), 0.0)
        cand_f[a:a + 4096] = SR / (lags[top] + np.clip(off, -0.5, 0.5))
        cand_s[a:a + 4096] = s[rows, top]
    # path search: state k = unpitched
    S = np.concatenate([cand_s, np.full((n, 1), VOICED, np.float32)], axis=1).astype(np.float64)
    if quiet is not None:
        S[np.asarray(quiet, bool)[:n], :k] = -1.0
    S[:, :k][S[:, :k] < 0] = -1.0
    lf = np.concatenate([np.log2(np.maximum(cand_f, 1.0)), np.zeros((n, 1), np.float32)], axis=1).astype(np.float64)
    back = np.zeros((n, k + 1), np.int8)
    cost = -S[0]
    for i in range(1, n):
        tr = 0.35 * np.abs(lf[i][None, :k] - lf[i - 1][:k, None])          # pitched -> pitched
        full = np.empty((k + 1, k + 1))
        full[:k, :k] = tr
        full[k, :], full[:, k] = 0.14, 0.14
        full[k, k] = 0.0
        tot = cost[:, None] + full
        j = np.argmin(tot, axis=0)
        back[i] = j
        cost = tot[j, np.arange(k + 1)] - S[i]
    path = np.empty(n, np.int64)
    path[-1] = int(np.argmin(cost))
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    idx = np.arange(n)
    voiced = (path < k) & (S[idx, np.minimum(path, k - 1)] > 0)
    f0 = np.where(voiced, cand_f[idx, np.minimum(path, k - 1)], 0.0)
    strength = np.clip(np.where(voiced, cand_s[idx, np.minimum(path, k - 1)], 0.0), 0.0, 1.0)
    return f0.astype(np.float32), strength.astype(np.float32)


def spectra(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(flatness 0-1 of the 300-3400 Hz band, spectral centre in Hz) per 10 ms frame. White noise reads
    about 0.56 on a single frame, a steady tone or a vowel under 0.1. The band is the telephone band on
    purpose: an old disc or an AM broadcast has nothing above it, and an empty top would read as 'tonal'."""
    n = n_frames(len(y))
    nfft = 512
    w = np.hanning(nfft).astype(np.float32)
    fr_all = _frames(y, nfft, n)
    freqs = np.fft.rfftfreq(nfft, 1 / SR)
    band = (freqs >= 300) & (freqs <= 3400)
    flat = np.zeros(n, np.float32)
    cen = np.zeros(n, np.float32)
    for a in range(0, n, 8192):
        p = np.abs(np.fft.rfft(fr_all[a:a + 8192] * w, axis=1)) ** 2 + 1e-14
        pb = p[:, band]
        flat[a:a + 8192] = np.exp(np.mean(np.log(pb), axis=1)) / np.mean(pb, axis=1)
        cen[a:a + 8192] = (p * freqs).sum(axis=1) / p.sum(axis=1)
    return flat, cen


def _smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(np.asarray(x, float), sigma, mode="nearest")


def st(hz) -> float:
    """Semitones above 55 Hz (A1)."""
    return 12 * math.log2(float(hz) / 55.0)


def _ranges(mask: np.ndarray, digits: int = 2) -> list[list[float]]:
    return [[round(a / FPS, digits), round(b / FPS, digits)] for a, b in runs(mask)]


def _pcts(x, qs=(10, 50, 90)) -> list[float]:
    return [float(v) for v in np.percentile(np.asarray(x, float), qs)] if len(x) else [0.0] * len(qs)


# ------------------------------------------------------------------ voice: phrases, nuclei, pitch ------------------

def voice_activity(db: np.ndarray) -> tuple[np.ndarray, float]:
    """(frames where the voice is on, the threshold used). The threshold sits VOICE_RANGE_DB under the
    track's own loud level (p95 of the frames that are not digital silence), and never within 8 dB of
    its floor: on an unsplit, noisy clip the floor is the hiss and the voice has to clear it."""
    live = db[db > -80.0]
    if len(live) < FPS // 2:
        return np.zeros(len(db), bool), -80.0
    top = float(np.percentile(live, 95))
    floor = float(np.percentile(db, 10))
    thr = max(top - VOICE_RANGE_DB, floor + 8.0, -70.0)
    return db > thr, thr


def nuclei(db: np.ndarray, f0: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Frame indices of syllable nuclei: peaks of the smoothed level with DIP_DB of prominence, inside
    the voice, on (or within 30 ms of) a pitched frame."""
    from scipy.signal import find_peaks
    sm = _smooth(np.maximum(db, -90.0), NUC_SIGMA)
    pk, _ = find_peaks(sm, prominence=DIP_DB, distance=6)
    v = f0 > 0
    near = v.copy()
    for s in (1, 2, 3):
        near[s:] |= v[:-s]
        near[:-s] |= v[s:]
    return pk[active[pk] & near[pk]]


def contour_of(t: np.ndarray, s: np.ndarray) -> tuple[str, float | None]:
    """A phrase's pitch shape from its pitched frames (t seconds, s semitones): (word, change in st).
    rising / falling when the fitted line moves CONTOUR_ST or more over the phrase; rise-fall when the
    middle sits that far above both ends; flat otherwise; unpitched with too few pitched frames."""
    if len(s) < 8 or t[-1] - t[0] < 0.2:
        return "unpitched", None
    slope, icpt = np.polyfit(t, s, 1)
    change = float(slope * (t[-1] - t[0]))
    k = max(2, len(s) // 4)
    head, mid, tail = np.median(s[:k]), np.median(s[k:-k]) if len(s) > 2 * k else np.median(s), np.median(s[-k:])
    if mid - head >= CONTOUR_ST and mid - tail >= CONTOUR_ST:
        return "rise-fall", change
    if change >= CONTOUR_ST:
        return "rising", change
    if change <= -CONTOUR_ST:
        return "falling", change
    return "flat", change


def measure_voice(y: np.ndarray) -> dict:
    """Everything measured on the voice alone. Arrays are per 10 ms frame; times are seconds."""
    db = frame_db(y)
    n = len(db)
    on, thr = voice_activity(db)
    f0, strength = track_f0(y, quiet=~on)
    on = drop_short(close_gaps(on, int(PAUSE_S * FPS)), int(MIN_PHRASE_S * FPS))
    for a, b in runs(on):  # a stretch with no pitch in it is a click, a breath or separator residue
        if int((f0[a:b] > 0).sum()) < 3:
            on[a:b] = False
    f0 = np.where(on, f0, 0.0)
    nuc = nuclei(db, f0, on)
    spans = runs(on)
    v_all = f0[f0 > 0]
    f0_med = float(np.median(v_all)) if len(v_all) else None
    phrases = []
    for i, (a, b) in enumerate(spans, 1):
        seg_f = f0[a:b]
        vi = np.flatnonzero(seg_f > 0)
        s_st = np.array([st(h) for h in seg_f[vi]])
        word, change = contour_of((a + vi) / FPS, s_st)
        k = nuc[(nuc >= a) & (nuc < b)]
        length = (b - a) / FPS
        phrases.append({
            "id": f"p{i:03d}", "start": r(a / FPS, 2), "end": r(b / FPS, 2), "len_s": r(length, 2),
            "syllables": int(len(k)), "rate": r(len(k) / length, 2) if length >= 0.5 else None,
            "f0_hz": r(np.median(seg_f[vi]), 1) if len(vi) else None,
            "f0_range_st": r(np.percentile(s_st, 95) - np.percentile(s_st, 5), 1) if len(vi) >= 8 else None,
            "contour": word, "contour_st": r(change, 1), "level_db": r(mean_db(db[a:b]), 1),
            "peak_db": r(float(db[a:b].max()), 1), "pitched": r(len(vi) / max(1, b - a), 2)})
    pauses = []
    for (p0, (_, a1)), (p1, (b0, _)) in zip(enumerate(spans), list(enumerate(spans))[1:]):
        pauses.append({"start": r(a1 / FPS, 2), "end": r(b0 / FPS, 2), "len_s": r((b0 - a1) / FPS, 2),
                       "after": phrases[p0]["id"], "before": phrases[p1]["id"]})
    for p, q in zip(phrases, pauses):
        p["pause_after"] = q["len_s"]
    return {"db": db, "on": on, "f0": f0, "strength": strength, "nuclei": nuc, "threshold_db": thr,
            "phrases": phrases, "pauses": pauses, "f0_median": f0_med, "n": n}


def emphasis(v: dict, cap_per_min: float = 12.0) -> list[dict]:
    """Nuclei the speaker leans on: louder and higher than the rest of their own phrase. Score =
    dB over the phrase's median nucleus / 3 + semitones over the phrase's median pitch / 3; a nucleus
    counts at 1.5 or more when it is the strongest within 0.4 s. The strongest `cap_per_min` per minute
    of speech are kept."""
    db, f0, nuc = _smooth(v["db"], 1.5), v["f0"], v["nuclei"]
    out = []
    for p in v["phrases"]:
        a, b = int(p["start"] * FPS), int(p["end"] * FPS)
        k = nuc[(nuc >= a) & (nuc < b)]
        if len(k) < 3:
            continue
        lv = db[k]
        seg = f0[a:b]
        f_med = np.median(seg[seg > 0]) if (seg > 0).any() else None
        for i, lvl in zip(k, lv):
            w = f0[max(0, i - 3):i + 4]
            w = w[w > 0]
            up = 12 * math.log2(float(np.median(w)) / f_med) if len(w) and f_med else 0.0
            over = float(lvl - np.median(lv))
            score = over / 3.0 + up / 3.0
            if score >= 1.5 and over > 0:
                out.append({"t": r(i / FPS, 2), "phrase": p["id"], "db_over": r(over, 1), "st_over": r(up, 1),
                            "score": r(score, 2)})
    out.sort(key=lambda e: e["t"])
    kept: list[dict] = []
    for e in out:  # one per 0.4 s: keep the stronger
        if kept and e["t"] - kept[-1]["t"] < 0.4:
            if e["score"] > kept[-1]["score"]:
                kept[-1] = e
        else:
            kept.append(e)
    speech_min = sum(p["len_s"] for p in v["phrases"]) / 60.0
    cap = max(3, int(round(cap_per_min * speech_min)))
    if len(kept) > cap:
        keep = {id(e) for e in sorted(kept, key=lambda e: -e["score"])[:cap]}
        kept = [e for e in kept if id(e) in keep]
    return kept


# ------------------------------------------------------------------ the other layers -------------------------------

def presence(db: np.ndarray, range_db: float, min_s: float, join_s: float, over_floor: float = 0.0) -> tuple[np.ndarray, float]:
    live = db[db > -80.0]
    if len(live) < FPS // 2:
        return np.zeros(len(db), bool), -80.0
    thr = max(float(np.percentile(live, 99)) - range_db, float(np.percentile(db, 20)) + over_floor, -70.0)
    m = drop_short(close_gaps(db > thr, int(join_s * FPS)), int(min_s * FPS))
    return m, thr


def crowd_kind(length: float, flat: float, pitched: float) -> tuple[str, str]:
    """(kind word, why) for one event on the effects track. An inference from measured numbers; never a fact.
      applause      noise-like (flatness APPLAUSE_FLAT or more), hardly any pitch, lasts a second or more
      single voice  one clear pitch most of the time and no noise in it: one person. In a speech that is
                    usually the speaker's own voice (shouted, distorted, off-microphone) that the separator
                    moved out of the speech track, or one person calling out
      crowd voices  pitched but noisy: many voices at once (cheers, shouts, laughter, a murmur). Laughter
                    is not told apart from cheering: no rule for it has been checked against a recording
      noise         none of those: a bang, a rumble, a crash, wind, a machine"""
    if pitched >= SINGLE_PITCHED and flat < SINGLE_FLAT:
        return "single voice", f"pitched {pitched:.0%} of the time with a clean tone (flatness {flat:.2f}): one voice"
    if pitched >= 0.25:
        return "crowd voices", f"pitched {pitched:.0%} of the time but noisy (flatness {flat:.2f}): many voices"
    if flat >= APPLAUSE_FLAT and length >= 1.0:
        return "applause", f"noise-like (flatness {flat:.2f}), pitched {pitched:.0%} of the time, {length:.1f} s long"
    return "noise", f"flatness {flat:.2f}, pitched {pitched:.0%} of the time, {length:.1f} s: not clapping, not voices"


def measure_crowd(y: np.ndarray, voice_on: np.ndarray, music_db: np.ndarray | None = None) -> dict:
    """Events on the effects track: stretches that rise over the track's own floor and last."""
    db = frame_db(y)
    n = min(len(db), len(voice_on))
    db = db[:n]
    m, thr = presence(db, CROWD_RANGE_DB, CROWD_MIN_S, CROWD_JOIN_S, CROWD_OVER_FLOOR_DB)
    floor = float(np.percentile(db, 20))
    events = []
    if m.any():
        f0, _ = track_f0(y, quiet=~m)
        flat, cen = spectra(y)
        from scipy.signal import find_peaks
        sm = _smooth(np.maximum(db, -90.0), 2.0)
        for i, (a, b) in enumerate(runs(m), 1):
            length = (b - a) / FPS
            loud = db[a:b] > thr
            pitched = float((f0[a:b] > 0).sum() / max(1, b - a))
            fl = float(np.median(flat[a:b][loud])) if loud.any() else 0.0
            pk, _ = find_peaks(sm[a:b], prominence=3.0, distance=8)
            bursts = len(pk) / length
            kind, why = crowd_kind(length, fl, pitched)
            e = {"id": f"c{i:02d}", "start": r(a / FPS, 2), "end": r(b / FPS, 2), "len_s": r(length, 2),
                 "level_db": r(mean_db(db[a:b]), 1), "peak_db": r(float(db[a:b].max()), 1),
                 "kind": kind, "why": why, "flatness": r(fl, 2), "pitched": r(pitched, 2),
                 "bursts_per_s": r(bursts, 1), "centre_hz": r(float(np.median(cen[a:b][loud])) if loud.any() else 0, 0),
                 "over_voice": r(float(voice_on[a:b].mean()), 2)}
            if music_db is not None and len(music_db) >= b:
                e["music_db"] = r(mean_db(music_db[a:b]), 1)
            events.append(e)
    return {"db": db, "on": m, "threshold_db": thr, "floor_db": floor, "events": events}


def respond(phrases: list[dict], pauses: list[dict], events: list[dict]) -> dict:
    """Call and response: every crowd event (single voices excluded) against the speech around it.
      after         the phrase the room answers: the last one that started before the event did
      lag_s         event start - that phrase's end. Negative: the room came in over the last words
      hold_s        the pause the event mostly sits in: how long the speaker stayed silent
      resume_s      speech restart - event end. Negative: the speaker came back in before it died away
      voice_during  share of the event with the voice on
      how           waited (voice_during 0.2 or less and back in no earlier than 1 s before the end),
                    spoke over it (the room answered and the speaker came back in early or kept going),
                    under the voice (over half of it has the voice on: not an answer, a sound beneath the
                    speech), opening (before the first words) or closing (nothing said after)"""
    rows = []
    for p in pauses:
        p.pop("crowd", None)
    for e in events:
        if e["kind"] == "single voice":
            continue
        prev = [p for p in phrases if p["start"] <= e["start"]]
        nxt = [p for p in phrases if p["start"] > e["start"]]
        row = {"event": e["id"], "kind": e["kind"], "after": prev[-1]["id"] if prev else None,
               "lag_s": r(e["start"] - prev[-1]["end"], 2) if prev else None, "voice_during": e["over_voice"]}
        best, ov = None, 0.0
        for q in pauses:
            o = min(e["end"], q["end"]) - max(e["start"], q["start"])
            if o > ov:
                best, ov = q, o
        if best is not None and ov >= 0.3:
            best["crowd"] = e["id"]
            row.update(hold_s=best["len_s"], resume_s=r(best["end"] - e["end"], 2), in_pause=r(ov / e["len_s"], 2))
        if not prev:
            row["how"] = "opening"
        elif not nxt or (best is None and e["start"] >= phrases[-1]["end"] - 0.5):
            row["how"] = "closing"
        elif e["over_voice"] > 0.5:
            row["how"] = "under the voice"
        elif row.get("resume_s") is not None and e["over_voice"] <= 0.2 and row["resume_s"] >= -1.0:
            row["how"] = "waited"
        else:
            row["how"] = "spoke over it"
        e["how"] = row["how"]
        rows.append(row)
    mid = [x for x in rows if x["how"] in ("waited", "spoke over it")]
    waited = [x for x in mid if x["how"] == "waited"]
    with_crowd = [q["len_s"] for q in pauses if q.get("crowd")]
    plain = [q["len_s"] for q in pauses if not q.get("crowd")]
    lags = [x["lag_s"] for x in mid if x["lag_s"] is not None]
    out = {"events": len(rows), "answers": len(mid), "waited": len(waited), "spoke_over": len(mid) - len(waited),
           "under_voice": sum(1 for x in rows if x["how"] == "under the voice"),
           "opening": sum(1 for x in rows if x["how"] == "opening"), "closing": sum(1 for x in rows if x["how"] == "closing"),
           "median_lag_s": r(np.median(lags), 2) if lags else None,
           "median_hold_s": r(np.median([x["hold_s"] for x in waited]), 2) if waited else None,
           "median_pause_with_crowd_s": r(np.median(with_crowd), 2) if with_crowd else None,
           "median_pause_without_s": r(np.median(plain), 2) if plain else None, "rows": rows}
    if not rows:
        out["pattern"] = "none: no crowd events"
    elif not mid and out["under_voice"] >= max(1, out["opening"] + out["closing"]):
        out["pattern"] = "no answers: the other sound runs under the voice, not in its pauses"
    elif not mid:
        out["pattern"] = "the room is heard only before the first words or after the last"
    elif len(waited) >= max(2, 0.6 * len(mid)):
        out["pattern"] = (f"call and response: the room answers {len(mid)} times and the speaker waits it out "
                          f"{len(waited)} of them")
    elif len(mid) >= 2:
        out["pattern"] = f"the room answers {len(mid)} times; the speaker talks over it {len(mid) - len(waited)} of them"
    else:
        out["pattern"] = f"one answer from the room; the speaker {mid[0]['how']}"
    return out


def voice_groups(y: np.ndarray, v: dict) -> dict:
    """How many kinds of voice, from pitch and timbre per phrase. Two groups are reported only when the
    split is clean; even then it may be one speaker changing register, or one voice through two
    channels. Never a name."""
    ph = [p for p in v["phrases"] if p["len_s"] >= 0.8 and p["f0_hz"] and p["pitched"] >= 0.2]
    base = {"count": 1 if ph else None, "by": "inferred", "phrases_used": len(ph), "groups": [], "silhouette": None}
    if len(ph) < 8:
        base["note"] = "too few pitched phrases to compare voices: speaker count unconfirmed"
        base["count"] = None
        return base
    import librosa
    mf = librosa.feature.mfcc(y=y.astype(np.float32), sr=SR, n_mfcc=13, n_fft=512, hop_length=HOP)[1:, :v["n"]]
    feats = []
    for p in ph:
        a, b = int(p["start"] * FPS), min(mf.shape[1], int(p["end"] * FPS))
        on = v["on"][a:b]
        feats.append(np.concatenate([[st(p["f0_hz"])], mf[:, a:b][:, on[:b - a]].mean(axis=1)]))
    X = np.array(feats)
    Z = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)
    Z[:, 0] *= 2.0  # pitch counts as much as a few timbre terms together
    c = [Z[int(np.argmax(((Z - Z.mean(axis=0)) ** 2).sum(axis=1)))]]
    c.append(Z[int(np.argmax(((Z - c[0]) ** 2).sum(axis=1)))])
    C = np.array(c)
    for _ in range(25):
        lab = np.argmin(((Z[:, None, :] - C[None]) ** 2).sum(axis=2), axis=1)
        if len(set(lab.tolist())) < 2:
            break
        C2 = np.array([Z[lab == j].mean(axis=0) for j in (0, 1)])
        if np.allclose(C, C2):
            break
        C = C2
    if len(set(lab.tolist())) < 2:
        base["note"] = "one voice group: the phrases do not split by pitch or timbre"
        return base
    D = np.sqrt(((Z[:, None, :] - Z[None]) ** 2).sum(axis=2))
    sil = []
    for i in range(len(Z)):
        same = (lab == lab[i])
        same[i] = False
        if not same.any():
            sil.append(0.0)
            continue
        a_, b_ = D[i][same].mean(), D[i][lab != lab[i]].mean()
        sil.append((b_ - a_) / max(a_, b_, 1e-9))
    sil = float(np.mean(sil))
    dur = np.array([p["len_s"] for p in ph])
    groups = []
    for j in (0, 1):
        sel = lab == j
        groups.append({"share": r(dur[sel].sum() / dur.sum(), 2), "phrases": int(sel.sum()),
                       "f0_hz": r(np.median([p["f0_hz"] for p, s in zip(ph, sel) if s]), 1),
                       "level_db": r(np.median([p["level_db"] for p, s in zip(ph, sel) if s]), 1),
                       "first_s": min(p["start"] for p, s in zip(ph, sel) if s),
                       "last_s": max(p["end"] for p, s in zip(ph, sel) if s),
                       "phrase_ids": [p["id"] for p, s in zip(ph, sel) if s]})
    gap_st = abs(12 * math.log2(groups[0]["f0_hz"] / groups[1]["f0_hz"]))
    switches = int((np.diff(lab) != 0).sum())
    base.update(silhouette=r(sil, 2), groups=groups, pitch_gap_st=r(gap_st, 1), switches=switches)
    if sil >= 0.3 and min(g["share"] for g in groups) >= 0.12 and gap_st >= 3.0:
        base["count"] = 2
        base["note"] = (f"two voice groups {gap_st:.1f} semitones apart (silhouette {sil:.2f}), changing {switches} "
                        "time" + ("" if switches == 1 else "s") + ": two speakers, or one speaker in two registers "
                        "or through two channels. Unconfirmed; no one is named from a voice")
    else:
        base["note"] = (f"one voice group (the best two-way split scores {sil:.2f}, {gap_st:.1f} semitones apart, "
                        "under the bar): one speaker as far as pitch and timbre show. Inferred")
    return base


def _groups_note(g: dict, leak: dict | None, emb: dict | None = None) -> dict:
    if g.get("count") == 2:
        a, b = sorted(g["groups"], key=lambda x: x["first_s"])
        if g.get("switches", 9) <= 3:
            g["note"] += f". The second group starts at {mmss(b['first_s'])}"
        if leak and leak.get("moved_back"):
            g["note"] += ". Part of the voice was measured through the effects track, which alone changes its timbre"
        reg = register_shift(g, emb)
        if reg:
            g["register~"] = reg
            g["note"] += ". " + reg["reading"][0].upper() + reg["reading"][1:]
    return g


def _centroid(vecs: list, weights: list | None = None) -> np.ndarray | None:
    """The length-weighted mean direction of unit vectors (None when there are none)."""
    pairs = [(np.asarray(x, float), w) for x, w in zip(vecs, weights or [1.0] * len(vecs)) if x is not None]
    if not pairs:
        return None
    c = np.sum([x / (np.linalg.norm(x) + 1e-12) * w for x, w in pairs], axis=0)
    return c / (np.linalg.norm(c) + 1e-12)


def register_shift(g: dict, emb: dict | None = None) -> dict | None:
    """Two voice groups that take turns once or twice (not interleaved): is it one speaker whose voice rose
    (shouting, a raised voice) or two people? Read from the later group against the earlier one: its pitch
    change (semitones), its level change (dB) and, with the speaker model, how alike the two groups sound
    (cosine of their mean embeddings; SAME_VOICE is the bar). Inferred; never a name."""
    if g.get("count") != 2 or g.get("switches", 9) > 3 or len(g.get("groups") or []) != 2:
        return None
    a, b = sorted(g["groups"], key=lambda x: x["first_s"])
    if not (a.get("f0_hz") and b.get("f0_hz")):
        return None
    up = 12 * math.log2(b["f0_hz"] / a["f0_hz"])
    lv = (b["level_db"] - a["level_db"]) if a.get("level_db") is not None and b.get("level_db") is not None else None
    sim = None
    if emb:
        ca = _centroid([emb.get(i) for i in a.get("phrase_ids") or []])
        cb = _centroid([emb.get(i) for i in b.get("phrase_ids") or []])
        sim = float(ca @ cb) if ca is not None and cb is not None else None
    out = {"pitch_up_st": r(up, 1), "level_up_db": r(lv, 1), "similarity": r(sim, 2),
           "by": "speaker model + pitch and level" if sim is not None else "pitch and level"}
    lvl = ("" if lv is None else f" and {lv:.1f} dB louder" if lv >= 2 else
           f"; the recording's level does not rise with it ({lv:+.1f} dB): the chain held the level~ "
           "(compression, a limiter, gain riding) or the speaker backed off the microphone")
    if sim is not None and sim < SAME_VOICE:
        out["same_speaker~"] = False
        out["reading"] = (f"the speaker model hears two different voices~ (similarity {sim:.2f}, under {SAME_VOICE}); "
                          "no one is named from a voice")
    elif abs(up) >= 3.0 and (sim is not None or (lv is not None and up > 0 and lv >= 2)):
        out["same_speaker~"] = True
        word = "raised voice" if up > 0 else "lowered voice"
        out["reading"] = (f"likely the same speaker, {word}~: " + (f"the speaker model hears one voice (similarity {sim:.2f}) "
                          if sim is not None else "pitch and level rise together, ") +
                          f"and the later group sits {abs(up):.1f} semitones {'higher' if up > 0 else 'lower'}" + lvl)
    elif sim is not None:
        out["same_speaker~"] = True
        out["reading"] = f"likely the same speaker~: the speaker model hears one voice (similarity {sim:.2f})"
    else:
        return None
    return out


def _segments(phrases: list[dict], pauses: list[dict]) -> list[list[int]]:
    """Phrase indices cut at the strong boundaries: a pause with a crowd event in it (respond() marks it) or a
    pause of TURN_PAUSE_S or more. A new voice starts after such a boundary far more often than mid-flow."""
    if not phrases:
        return []
    segs = [[0]]
    for i, q in enumerate(pauses[:len(phrases) - 1]):
        if q.get("crowd") or q["len_s"] >= TURN_PAUSE_S:
            segs.append([])
        segs[-1].append(i + 1)
    return segs


def phrase_timbre(y: np.ndarray, v: dict) -> dict:
    """Per phrase id: the mean and spread of 19 MFCCs over its pitched frames, each coefficient z-scored over the
    whole clip's pitched frames (None for a phrase with under 10 pitched frames). The no-model fallback for
    speaker_turns."""
    import librosa
    vo = v["on"] & (v["f0"] > 0)
    if vo.sum() < 50:
        return {}
    mf = librosa.feature.mfcc(y=y.astype(np.float32), sr=SR, n_mfcc=20, n_fft=512, hop_length=HOP)[1:, :v["n"]]
    vo = vo[:mf.shape[1]]
    z = (mf - mf[:, vo].mean(axis=1, keepdims=True)) / (mf[:, vo].std(axis=1, keepdims=True) + 1e-9)
    out = {}
    for p in v["phrases"]:
        a, b = int(p["start"] * FPS), min(mf.shape[1], int(p["end"] * FPS))
        m = vo[a:b]
        out[p["id"]] = np.concatenate([z[:, a:b][:, m].mean(axis=1), z[:, a:b][:, m].std(axis=1)]) if m.sum() >= 10 else None
    return out


def speaker_turns(phrases: list[dict], pauses: list[dict], emb: dict | None, timbre: dict | None = None) -> dict:
    """Short stretches of a different voice (an announcer, a chairman introducing the speaker, a question from
    the floor) that a whole-clip two-way split averages away. The clip is cut into segments at the strong
    boundaries (_segments); each segment of TURN_MIN_S to TURN_MAX_SHARE of the speaking time is compared with
    the rest of the clip:
      speaker model  the cosine of its length-weighted mean ECAPA embedding against the rest's; under SAME_VOICE
                     = `a different voice~`
      no model       the distance of its mean MFCC profile (phrase_timbre) from the rest's, in units of the rest's
                     phrase-to-phrase spread; over DSP_APART = `a different voice~`. Weaker: a change of microphone
                     or room moves it as much as a change of person
    Words~ that read like an introduction (INTRO_CUES) loosen the bar for that segment (CUE_BONUS), never enough
    alone. Flagged turns are left out of the rest and the check is redone until nothing changes; flagged turns
    that sound alike are one other voice. Returns {"method", "segments", "checked", "turns", "other_voices"};
    never a name."""
    use = "model" if emb else "timbre" if timbre else None
    out: dict = {"method": {"model": "speaker model (ECAPA-TDNN)", "timbre": "pitch-free timbre (MFCC profile)",
                            None: None}[use], "segments": 0, "checked": 0, "turns": [], "other_voices": 0}
    segs = _segments(phrases, pauses)
    out["segments"] = len(segs)
    if use is None or len(segs) < 2:
        out["note"] = ("nothing to compare voices with: short turns of another voice are not checked" if use is None else
                       "one stretch of voice with no strong boundary in it: no turn to check")
        return out
    total = sum(p["len_s"] for p in phrases)
    src = emb if use == "model" else timbre
    info = []
    for s in segs:
        ids = [phrases[i]["id"] for i in s]
        sec = sum(phrases[i]["len_s"] for i in s)
        text = " ".join(phrases[i].get("text") or "" for i in s).strip()
        vecs = [(src.get(i), phrases[k]["len_s"]) for i, k in zip(ids, s) if src.get(i) is not None]
        if use == "model":
            vec = _centroid([x for x, _ in vecs], [w for _, w in vecs])
        else:
            vec = np.mean([x for x, _ in vecs], axis=0) if vecs else None
        cue = INTRO_CUES.search(text) if text else None
        info.append({"idx": s, "ids": ids, "sec": sec, "vec": vec, "n": len(vecs), "cue": cue.group(0) if cue else None,
                     "judge": vec is not None and TURN_MIN_S <= sec <= TURN_MAX_SHARE * total})

    def score(j: int, flagged: set) -> tuple[float | None, bool]:
        x = info[j]
        rest_ids = [i for k, y in enumerate(info) if k != j and k not in flagged for i in y["ids"]]
        if use == "model":
            rest = [y for k, y in enumerate(info) if k != j and k not in flagged and y["vec"] is not None]
            c = _centroid([y["vec"] for y in rest], [y["sec"] for y in rest])
            if c is None:
                return None, False
            v_ = float(x["vec"] @ c)
            return v_, v_ < SAME_VOICE + (CUE_BONUS if x["cue"] else 0.0)
        R = np.array([src[i] for i in rest_ids if src.get(i) is not None])
        if len(R) < 5:
            return None, False
        v_ = float(np.sqrt(np.mean(((x["vec"] - R.mean(axis=0)) / np.maximum(R.std(axis=0), DSP_MIN_SPREAD)) ** 2)))
        return v_, v_ > DSP_APART - (DSP_CUE if x["cue"] else 0.0)

    flagged: set[int] = set()
    vals: dict[int, float] = {}
    for _ in range(4):
        new = set()
        for j, x in enumerate(info):
            if x["judge"]:
                v_, apart = score(j, flagged)
                if v_ is not None:
                    vals[j] = v_
                if apart:
                    new.add(j)
        if new == flagged:
            break
        flagged = new
    out["checked"] = sum(1 for x in info if x["judge"])
    labels: list[int] = []
    reps: list = []
    for j in sorted(flagged):
        if use == "model":
            k = next((n for n, c in enumerate(reps) if float(info[j]["vec"] @ c) >= SAME_VOICE), None)
        else:
            k = 0 if reps else None   # the fallback cannot tell two other voices apart: one "other"
        if k is None:
            reps.append(info[j]["vec"])
            k = len(reps) - 1
        labels.append(k)
    key = "similarity" if use == "model" else "distance"
    for n, (j, k) in enumerate(zip(sorted(flagged), labels), 1):
        x = info[j]
        first, last = phrases[x["idx"][0]], phrases[x["idx"][-1]]
        bar = (SAME_VOICE + (CUE_BONUS if x["cue"] else 0.0)) if use == "model" else (DSP_APART - (DSP_CUE if x["cue"] else 0.0))
        out["turns"].append({"id": f"t{n}", "start": first["start"], "end": last["end"], "phrases": x["ids"],
                             "speech_s": r(x["sec"], 2), key: r(vals.get(j), 2), "bar": r(bar, 2), "cue~": x["cue"],
                             "voice": "other" if len(reps) == 1 else f"other {k + 1}", "label": "a different voice~"})
    out["other_voices"] = len(reps)
    out["scores"] = {key: [r(vals[j], 2) for j in sorted(vals)]}   # every judged segment, in time order
    return out


def _turns_note(t: dict) -> str:
    tt = t["turns"]
    where = ", ".join(f"{mmss(x['start'])}-{mmss(x['end'])}" for x in tt)
    n = sum(len(x["phrases"]) for x in tt)
    cue = next((x["cue~"] for x in tt if x.get("cue~")), None)
    how = (f"the speaker model puts it apart from the rest (similarity {min(x['similarity'] for x in tt):.2f}, under "
           f"{SAME_VOICE})" if "similarity" in tt[0] else
           f"its timbre sits {max(x['distance'] for x in tt):.2f} spreads from the rest's (over {DSP_APART}; without the "
           "speaker model, so a change of microphone or room reads the same)")
    return (f"a different voice~ at {where} ({n} phrase{'s' if n != 1 else ''}, {sum(x['speech_s'] for x in tt):.1f} s): "
            + how + (f"; the words~ there read like an introduction (\"{cue}\")" if cue else "") +
            ". Those phrases are left out of the delivery numbers. No one is named from a voice")


# ------------------------------------------------------------------ summaries ---------------------------------------

def _cv(x) -> float | None:
    x = np.asarray(x, float)
    return float(x.std() / x.mean()) if len(x) >= 3 and x.mean() > 0 else None


def _regular_words(cv: float | None) -> str:
    if cv is None:
        return "too few to say"
    return "even" if cv < 0.4 else "varied" if cv < 0.8 else "very uneven"


def timeline(v: dict, crowd_on: np.ndarray, duration: float) -> tuple[list[dict], float]:
    """The delivery in windows (about 12 across the clip, 10-30 s each): how it changes over time."""
    w = float(min(30.0, max(10.0, round(duration / 12.0 / 5.0) * 5.0))) if duration > 30 else max(5.0, duration / 4)
    rows = []
    t = 0.0
    while t < duration - 0.5:
        a, b = int(t * FPS), min(v["n"], int(min(duration, t + w) * FPS))
        on = v["on"][a:b]
        sp = on.sum() / FPS
        f = v["f0"][a:b]
        f = f[f > 0]
        k = int(((v["nuclei"] >= a) & (v["nuclei"] < b)).sum())
        rows.append({"start": r(t, 1), "end": r(min(duration, t + w), 1), "speech_share": r(on.mean() if len(on) else 0, 2),
                     "rate": r(k / sp, 2) if sp >= 2.0 else None, "f0_hz": r(np.median(f), 1) if len(f) >= 20 else None,
                     "level_db": r(mean_db(v["db"][a:b][on]), 1) if sp >= 1.0 else None,
                     "crowd_share": r(crowd_on[a:b].mean() if b > a and len(crowd_on) >= b else 0, 2)})
        t += w
    return rows, w


def trends(rows: list[dict]) -> dict:
    """First third against last third of the windows, and the most intense window (highest pitch +
    fastest + loudest, each as a z-score over the windows)."""
    out: dict = {}
    words = {"rate": ("faster", "slower", 0.15, "ratio"), "f0_hz": ("higher", "lower", 1.5, "st"),
             "level_db": ("louder", "quieter", 3.0, "db")}
    k = max(1, len(rows) // 3)
    for key, (up, down, bar, how) in words.items():
        a = [x[key] for x in rows[:k] if x[key] is not None]
        b = [x[key] for x in rows[-k:] if x[key] is not None]
        if not a or not b or len(rows) < 3:
            out[key] = {"first": None, "last": None, "change": None, "word": "unconfirmed"}
            continue
        fa, fb = float(np.median(a)), float(np.median(b))
        ch = fb / fa - 1 if how == "ratio" else 12 * math.log2(fb / fa) if how == "st" else fb - fa
        out[key] = {"first": r(fa, 2), "last": r(fb, 2), "change": r(ch, 2), "unit": {"ratio": "ratio", "st": "st", "db": "dB"}[how],
                    "word": up if ch >= bar else down if ch <= -bar else "steady"}
    full = [x for x in rows if all(x[k_] is not None for k_ in words)]
    if len(full) >= 4:
        z = np.zeros(len(full))
        for key in words:
            vals = np.array([st(x[key]) if key == "f0_hz" else x[key] for x in full], float)
            z += (vals - vals.mean()) / (vals.std() + 1e-9)
        top = full[int(np.argmax(z))]
        out["peak"] = {"start": top["start"], "end": top["end"], "rate": top["rate"], "f0_hz": top["f0_hz"],
                       "level_db": top["level_db"], "z": r(float(z.max()) / 3.0, 2)}
    return out


def _layer(name: str, stem: str, db: np.ndarray, on: np.ndarray, share: float | None, what: str) -> dict:
    present = float(on.sum()) / FPS
    lay = {"id": name, "stem": stem, "what": what, "share": r(share, 3) if share is not None else None,
           "level_db": r(mean_db(db[on]), 1) if on.any() else None, "present_s": r(present, 1),
           "present_share": r(on.mean(), 3) if len(on) else 0.0, "present": _ranges(on, 1)}
    if share is not None and share < ABSENT_SHARE:
        lay["status"] = "absent"
        lay["note"] = f"under {ABSENT_SHARE:.0%} of the clip's energy: separator residue, not a layer"
    elif share is not None and share < FAINT_SHARE:
        lay["status"] = "faint"
        lay["note"] = "a small share: may be residue of the voice or the crowd, not confirmed as its own layer"
    else:
        lay["status"] = "present"
    return lay


def analyse(speech: np.ndarray, music: np.ndarray | None = None, effects: np.ndarray | None = None,
            master: np.ndarray | None = None, duration: float | None = None) -> dict:
    """The measurements, from 16 kHz mono arrays. Returns the `speech` block of the track dict."""
    return _analyse(speech, music, effects, master, duration)[0]


def _analyse(speech: np.ndarray, music: np.ndarray | None = None, effects: np.ndarray | None = None,
             master: np.ndarray | None = None, duration: float | None = None) -> tuple[dict, np.ndarray, dict]:
    """(the `speech` block, the audio the delivery was measured on: the speech track, plus the single-voice
    stretches of the effects track when those were moved back, and the context assign_speakers needs to redo
    the speaker check and the delivery numbers: the frame arrays, the crowd frames, the timbre profiles)."""
    if music is not None and effects is not None:   # one length for every layer
        n_all = min(len(speech), len(music), len(effects))
        speech, music, effects = speech[:n_all], music[:n_all], effects[:n_all]
    duration = float(duration if duration is not None else len(speech) / SR)
    v = measure_voice(speech)
    n = v["n"]
    split = music is not None and effects is not None
    shares: dict = {}
    if split:
        en = {k: float(np.mean(np.asarray(a, np.float64) ** 2)) for k, a in (("speech", speech), ("music", music), ("effects", effects))}
        tot = sum(en.values()) or 1e-12
        shares = {k: e / tot for k, e in en.items()}
    layers = [_layer("voice", "speech" if split else "master", v["db"], v["on"], shares.get("speech"),
                     "the voice or voices")]
    crowd = {"events": [], "on": np.zeros(n, bool), "floor_db": None, "threshold_db": None}
    leak = None
    voice = speech
    if split:
        mdb = frame_db(music)[:n]
        crowd = measure_crowd(effects, v["on"], mdb)
        single = [e for e in crowd["events"] if e["kind"] == "single voice"]
        sec = sum(e["len_s"] for e in single)
        speech_s0 = sum(p["len_s"] for p in v["phrases"])
        if single:
            leak = {"seconds": r(sec, 1), "ranges": [[e["start"], e["end"]] for e in single], "moved_back": False,
                    "note": "one clear voice in the effects track: the speaker's own voice (shouted, distorted or "
                            "off-microphone) moved there by the separator, or one person calling out"}
        if single and sec >= MOVE_BACK_SHARE * max(speech_s0, 1e-9):
            # put that voice back: the delivery is measured on speech + those stretches of the effects track
            gate = np.zeros(len(effects), np.float32)
            for e in single:
                gate[int(e["start"] * SR):int(e["end"] * SR)] = 1.0
            k = int(0.02 * SR)
            gate = np.convolve(gate, np.ones(k, np.float32) / k, mode="same")
            voice = (speech + effects * gate).astype(np.float32)
            v = measure_voice(voice)
            for e in crowd["events"]:   # the same events, against the repaired voice
                a_, b_ = int(e["start"] * FPS), int(e["end"] * FPS)
                e["over_voice"] = r(float(v["on"][a_:b_].mean()), 2)
            leak["moved_back"] = True
            leak["note"] += (f". {sec:.1f} s of it was added back to the voice before measuring the delivery, with "
                             "whatever noise sat under it")
        m_on, _ = presence(mdb, 25.0, BED_MIN_S, 0.5)
        c_on = np.zeros(n, bool)   # the room: every event that is not one voice
        for e in crowd["events"]:
            if e["kind"] != "single voice":
                c_on[int(e["start"] * FPS):int(e["end"] * FPS)] = True
        crowd["on"] = c_on
        layers = [_layer("voice", "speech", v["db"], v["on"], shares.get("speech"), "the voice or voices")]
        bed = _layer("music bed", "music", mdb, m_on, shares.get("music"), "anything with notes under or between the voice")
        if m_on.any():
            bed["inside_crowd_events"] = r(float((m_on & c_on).sum() / m_on.sum()), 2)
            if bed["status"] != "absent" and bed["inside_crowd_events"] >= 0.6:
                bed["note"] = (f"{bed['inside_crowd_events']:.0%} of it sounds during crowd events: likely crowd sound the "
                               "separator filed under music, not a music bed. Inferred")
                bed["status"] = "likely crowd residue"
        layers.append(bed)
        fx = _layer("crowd / room / noise", "effects", crowd["db"], c_on, shares.get("effects"),
                    "everything that is neither voice nor music: applause, the room, hiss, noise")
        fx["floor_db"] = r(crowd["floor_db"], 1)
        fx["events"] = sum(1 for e in crowd["events"] if e["kind"] != "single voice")
        if leak and leak["moved_back"]:
            fx["note"] = (f"most of this track's energy is the single voice that was added back to the voice layer "
                          f"({leak['seconds']} s); level and presence here are of what is left: the room")
        layers.append(fx)
    resp = respond(v["phrases"], v["pauses"], crowd["events"])
    noise = None
    ph = v["phrases"]
    if master is not None and ph:
        mdb_ = frame_db(master)[:n]
        gap = ~close_gaps(v["on"], 1)
        gap[:int(ph[0]["start"] * FPS)] = False
        gap[int(ph[-1]["end"] * FPS):] = False
        gap &= ~crowd["on"]
        if gap.sum() >= FPS and v["on"].any():
            noise = {"voice_db": r(mean_db(mdb_[v["on"][:len(mdb_)]]), 1), "pauses_db": r(mean_db(mdb_[gap[:len(mdb_)]]), 1),
                     "quietest_db": r(float(np.percentile(mdb_[gap[:len(mdb_)]], 10)), 1)}
            noise["voice_over_pauses_db"] = r(noise["voice_db"] - noise["pauses_db"], 1)
    ev = crowd["events"]
    kinds: dict = {}
    for e in ev:
        kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
    room = [e for e in ev if e["kind"] != "single voice"]
    sp = {
        "measured_on": ("the speech track plus the single-voice stretches of the effects track (BandIt split; the "
                        "separator had moved part of the voice)" if leak and leak["moved_back"] else
                        "the speech track (BandIt: music and effects removed)") if split else
                       "the whole clip (no speech/music/effects split): crowd, music and noise count as voice",
        "split": bool(split), "duration": r(duration, 3),
        "layers": layers,
        "crowd": {"events": ev, "n": len(room), "kinds": kinds, "total_s": r(sum(e["len_s"] for e in room), 1),
                  "floor_db": r(crowd["floor_db"], 1), "threshold_db": r(crowd["threshold_db"], 1)},
        "response": resp,
        "delivery": {"phrases": ph, "pauses": v["pauses"], "emphasis": emphasis(v), "voice_threshold_db": r(v["threshold_db"], 1)},
        "noise": noise, "leak": leak,
        "words": None,
    }
    ctx = {"v": v, "voice": voice, "crowd_on": crowd["on"], "duration": duration, "leak": leak, "timbre": None}
    try:
        ctx["timbre"] = phrase_timbre(voice, v)
    except Exception as e:  # the fallback voice check is a nicety: never fatal
        log(f"   speech: timbre profile skipped ({type(e).__name__}: {e})")
    assign_speakers(sp, ctx, emb=None)
    return sp, voice, ctx


def _delivery_numbers(v: dict, crowd_on: np.ndarray, duration: float) -> dict:
    """The summary, timeline (windows) and trend of one voice's phrases (v as measure_voice returns it, or the
    main voice alone from _main_only)."""
    rows, win = timeline(v, crowd_on, duration)
    ph, pa = v["phrases"], v["pauses"]
    emph = emphasis(v)
    speech_s = sum(p["len_s"] for p in ph)
    span = (ph[-1]["end"] - ph[0]["start"]) if ph else 0.0
    syl = int(len(v["nuclei"]))
    v_f0 = v["f0"][v["f0"] > 0]
    f_p = _pcts(v_f0, (5, 50, 95)) if len(v_f0) else None
    lens = [p["len_s"] for p in ph]
    plens = [p["len_s"] for p in pa]
    rates = [p["rate"] for p in ph if p["rate"] is not None and p["len_s"] >= 1.0]
    lv = v["db"][v["on"]]
    cont = {w: sum(1 for p in ph if p["contour"] == w) for w in ("falling", "rising", "rise-fall", "flat", "unpitched")}
    summary = {
        "phrases": len(ph), "pauses": len(pa), "speech_s": r(speech_s, 1), "span_s": r(span, 1),
        "lead_in_s": r(ph[0]["start"], 2) if ph else None, "tail_s": r(duration - ph[-1]["end"], 2) if ph else None,
        "speech_share": r(speech_s / duration, 3) if duration else None,
        "pause_share_of_span": r(sum(plens) / span, 3) if span else None,
        "syllables": syl,
        "articulation_rate": r(syl / speech_s, 2) if speech_s >= 1 else None,   # nuclei per second of voice
        "speaking_rate": r(syl / span, 2) if span >= 1 else None,               # nuclei per second, pauses included
        "phrase_rate": dict(zip(("p10", "p50", "p90"), (r(x, 2) for x in _pcts(rates)))) if rates else None,
        "phrase_len_s": dict(zip(("p10", "p50", "p90"), (r(x, 2) for x in _pcts(lens)))) if lens else None,
        "phrase_len_max_s": r(max(lens), 2) if lens else None,
        "phrase_len_cv": r(_cv(lens), 2), "phrase_rhythm": _regular_words(_cv(lens)),
        "pause_len_s": dict(zip(("p10", "p50", "p90"), (r(x, 2) for x in _pcts(plens)))) if plens else None,
        "pause_len_max_s": r(max(plens), 2) if plens else None,
        "pauses_long": sum(1 for x in plens if x >= LONG_PAUSE_S), "pause_len_cv": r(_cv(plens), 2),
        "pauses_per_min": r(len(pa) / (span / 60), 1) if span >= 10 else None,
        "f0_hz": r(f_p[1], 1) if f_p else None,
        "f0_range_hz": [r(f_p[0], 1), r(f_p[2], 1)] if f_p else None,
        "f0_range_st": r(12 * math.log2(f_p[2] / f_p[0]), 1) if f_p else None,
        "pitched_share": r(len(v_f0) / max(1, int(v["on"].sum())), 2),
        "pitch_strength": r(float(np.median(v["strength"][v["f0"] > 0])), 2) if len(v_f0) else None,
        "contours": cont,
        "level_db": r(mean_db(lv), 1) if len(lv) else None,
        "level_range_db": r(float(np.percentile(lv, 95) - np.percentile(lv, 10)), 1) if len(lv) else None,
        "emphasis": len(emph), "emphasis_per_min": r(len(emph) / (speech_s / 60), 1) if speech_s >= 10 else None,
    }
    return {"summary": summary, "timeline": rows, "window_s": r(win, 1), "trend": trends(rows)}


def _main_only(v: dict, leave_out: set) -> dict:
    """v with the phrases in `leave_out` (ids) removed: their frames are off, their nuclei gone, and every pause
    that touches one of them is dropped (a pause belongs to a voice only when both sides are that voice)."""
    if not leave_out:
        return v
    on, f0 = v["on"].copy(), v["f0"].copy()
    for p in v["phrases"]:
        if p["id"] in leave_out:
            a, b = int(p["start"] * FPS), int(p["end"] * FPS)
            on[a:b] = False
            f0[a:b] = 0.0
    nuc = v["nuclei"][on[v["nuclei"]]] if len(v["nuclei"]) else v["nuclei"]
    return {**v, "on": on, "f0": f0, "nuclei": nuc, "phrases": [p for p in v["phrases"] if p["id"] not in leave_out],
            "pauses": [q for q in v["pauses"] if q["after"] not in leave_out and q["before"] not in leave_out]}


def assign_speakers(sp: dict, ctx: dict, emb: dict | None = None) -> dict:
    """Who talks where, and the delivery numbers of the main voice. Runs speaker_turns (with the speaker model's
    embeddings when there are any, else the timbre fallback); phrases of a different voice~ get "voice": "other~"
    and "turn", and are left out of the summary, timeline and trend (the phrase list, the pauses and the script
    keep them). The voice groups (voice_groups, pitch + timbre two-way split) are then read on the main voice
    alone, and a two-group split is checked for a register shift (register_shift). Idempotent: finalize calls
    it again once the transcript and the embeddings are in. Writes sp["speakers"] and the delivery numbers."""
    v = ctx["v"]
    d = sp["delivery"]
    for p in d["phrases"]:
        p.pop("voice", None)
        p.pop("turn", None)
    t = speaker_turns(d["phrases"], d["pauses"], emb, ctx.get("timbre"))
    left = {i: x for x in t["turns"] for i in x["phrases"]}
    for p in d["phrases"]:
        if p["id"] in left:
            p["voice"], p["turn"] = "other~", left[p["id"]]["id"]
    vm = _main_only(v, set(left))
    nums = _delivery_numbers(vm, ctx["crowd_on"], ctx["duration"])
    s = nums["summary"]
    ph = d["phrases"]
    if ph:   # the clip's own edges: "no voice for the first N s" counts every voice
        s["lead_in_s"], s["tail_s"] = r(ph[0]["start"], 2), r(ctx["duration"] - ph[-1]["end"], 2)
    if left:
        s["main_voice"] = {"phrases": len(vm["phrases"]), "left_out": len(left), "turns": [x["id"] for x in t["turns"]],
                           "note": f"every rate, length, pitch, level and trend here is of the main voice: {len(left)} phrase"
                                   f"{'s' if len(left) != 1 else ''} of a different voice~ are left out"}
    d.update(summary=s, timeline=nums["timeline"], window_s=nums["window_s"], trend=nums["trend"])
    g = _groups_note(voice_groups(ctx["voice"], vm), ctx.get("leak"), emb)
    if t["turns"]:
        main = [p for p in ph if p["id"] not in left]
        tot = sum(p["len_s"] for p in ph) or 1.0

        def grp(ps: list[dict]) -> dict:
            f = [p["f0_hz"] for p in ps if p.get("f0_hz")]
            return {"share": r(sum(p["len_s"] for p in ps) / tot, 2), "phrases": len(ps),
                    "f0_hz": r(np.median(f), 1) if f else None, "first_s": ps[0]["start"], "last_s": ps[-1]["end"],
                    "phrase_ids": [p["id"] for p in ps]}
        others = sorted({x["voice"] for x in t["turns"]})
        g["pitch_groups"] = {k: g.get(k) for k in ("count", "groups", "silhouette", "pitch_gap_st", "switches", "note")}
        g["groups"] = [grp(main)] + [grp([p for p in ph if p.get("turn") in {x["id"] for x in t["turns"] if x["voice"] == o}])
                                     for o in others]
        g["count"] = (g["pitch_groups"]["count"] or 1) + len(others)
        g["by"] = "inferred"
        g["note"] = _turns_note(t) + (f". The main voice alone: {g['pitch_groups']['note']}" if g["pitch_groups"].get("note") else "")
    g["turns"] = t["turns"]
    g["turn_check"] = {k: t[k] for k in ("method", "segments", "checked", "other_voices", "scores", "note") if k in t}
    g["model"] = (sp.get("speakers") or {}).get("model") or {"status": "not run"}
    sp["speakers"] = g
    return sp


# ------------------------------------------------------------------ words (optional) --------------------------------

_VOWELS = re.compile(r"[aeiouy]+", re.I)


def text_syllables(word: str) -> int:
    """English syllables in a written word, by vowel groups (a silent final e is dropped). A rough count,
    used only to check the acoustic nucleus count against the transcript."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    n = len(_VOWELS.findall(w))
    if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(1, n)


def _env_has(pkg: str) -> bool:
    """True when rea-audio's torch env has the package directory `pkg`. A cheap file check, no import."""
    root = Path(config.env_root(config.TORCH_PY))
    return (root / "Lib" / "site-packages" / pkg).is_dir() or any(root.glob(f"lib/python*/site-packages/{pkg}"))


def whisper_ready() -> bool:
    """True when rea-audio's torch env has faster-whisper."""
    return _env_has("faster_whisper")


def speaker_model_ready() -> bool:
    """True when rea-audio's torch env has SpeechBrain (the ECAPA speaker model) and it is not turned off
    (REA_AUDIO_SPEAKER_MODEL=off)."""
    return os.environ.get("REA_AUDIO_SPEAKER_MODEL", "").lower() not in ("off", "0", "no") and _env_has("speechbrain")


def gpu_present() -> bool:
    """An NVIDIA GPU this machine can use (nvidia-smi on the PATH). REA_AUDIO_WHISPER_DEVICE=cpu overrides."""
    import shutil
    return shutil.which("nvidia-smi") is not None


def transcribe(out: Path, force: bool = False, model: str | None = None, device: str | None = None) -> dict | None:
    """Words with timings into work/words.json (cached; a failure is cached too and returned as
    {"ok": False, "error"}). Returns None when the optional runner is not installed.

    Device: REA_AUDIO_WHISPER_DEVICE (auto | cuda | cpu; default auto). auto = CUDA float16 when there is a GPU
    and the GPU lock (REA_AUDIO_GPU_LOCK) frees up within GPU_WAIT_S, else CPU int8. On CUDA the runner falls
    back to the CPU by itself when CUDA fails, and records why (`cuda_error`). Measured on speech-fdr (4:42):
    CUDA float16 ~10-20 s, CPU int8 on 4 threads ~110 s."""
    out = Path(out)
    dst = out / WORDS_FILE
    work = out / "work"
    src = next((q for q in (work / "voice.wav", work / "bandit" / "speech.wav", work / "master.wav") if q.exists()), None)
    rel = src.relative_to(out).as_posix() if src else None
    old = read_json(dst) if dst.exists() else None
    if old is not None and not force and old.get("source", "work/bandit/speech.wav") == rel:
        return old   # cached (a failure too); redone only when the audio it was read from has changed
    if src is None or not whisper_ready():
        return old
    model = model or os.environ.get("REA_AUDIO_WHISPER_MODEL", "small")
    want = (device or os.environ.get("REA_AUDIO_WHISPER_DEVICE") or "auto").lower()
    lock = None
    dev = "cpu"
    if want in ("auto", "cuda") and gpu_present():
        lock = _gpu_lock(wait_s=GPU_WAIT_S if want == "auto" else 1800.0, give_up=True,
                         who=f"rea-audio speech words ({out.name})")
        dev = "cuda" if lock is not None else "cpu"
    from .util import run_model
    args = [Path(__file__).parent / "runners" / "transcribe.py", src, dst, "--cache", config.MODELS / "whisper",
            "--model", model, "--device", dev, "--threads", min(3, config.MAX_THREADS)]
    try:
        run_model(config.TORCH_PY, args, work, f"words: faster-whisper {model} on {dev}", timeout=3600)
    except Exception as e:  # the words are optional: record why and carry on
        write_json(dst, {"ok": False, "error": f"{type(e).__name__}: {e}"[:400], "model": f"faster-whisper {model}"})
    finally:
        if lock is not None:
            lock.unlink(missing_ok=True)
    res = read_json(dst) or {"ok": False, "error": "the words runner wrote nothing"}
    if dev == "cuda" and not res.get("ok"):   # the CUDA process died outright (a crash, not an exception): CPU
        crash = res.get("error")
        args[args.index("--device") + 1] = "cpu"
        try:
            run_model(config.TORCH_PY, args, work, f"words: faster-whisper {model} on cpu (after CUDA failed)", timeout=3600)
        except Exception as e:
            write_json(dst, {"ok": False, "error": f"{type(e).__name__}: {e}"[:400], "model": f"faster-whisper {model}"})
        res = read_json(dst) or {"ok": False, "error": "the words runner wrote nothing"}
        res["cuda_error"] = str(crash)[:300]
    res["source"] = rel
    if want in ("auto", "cuda") and dev == "cpu" and gpu_present():
        res["gpu_skipped"] = f"the GPU lock stayed held for {GPU_WAIT_S:.0f} s: transcribed on the CPU"
    write_json(dst, res, compact=True)
    return res


def _gpu_lock(wait_s: float = 1800.0, give_up: bool = False, who: str = "rea-audio speech") -> Path | None:
    """Create the one-model-at-a-time GPU lock file exclusively, waiting while another run holds it. After
    `wait_s`: None when `give_up` (the caller runs on the CPU instead), else RuntimeError."""
    p = Path(os.environ.get("REA_AUDIO_GPU_LOCK") or (config.SCRATCH / "rea-gpu.lock"))
    p.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    while True:
        try:
            fd = os.open(str(p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{who} pid {os.getpid()}\n".encode())
            os.close(fd)
            return p
        except FileExistsError:
            if time.monotonic() - t0 > wait_s:
                if give_up:
                    return None
                raise RuntimeError(f"GPU lock {p} held for over {wait_s:.0f} s")
            time.sleep(2.0)


def embed_phrases(out: Path, phrases: list[dict], force: bool = False) -> dict | None:
    """One ECAPA speaker embedding per phrase (runners/speakers.py in rea-audio's torch env, CPU, ~30 s for a
    5-minute speech, mostly loading the model) into work/speakers.json, cached while the phrases and the audio
    are the same. Returns {"ok", "model", "emb": {phrase id: [192 numbers]}} or {"ok": False, "error"}; None
    when the speaker model is not installed or is turned off. Never fatal."""
    out = Path(out)
    dst = out / SPEAKER_FILE
    src = voice_file(out)
    if src is None or not phrases:
        return None
    rel = src.relative_to(out).as_posix()
    spans = [[p["start"], p["end"]] for p in phrases]
    old = read_json(dst) if dst.exists() else None
    if old is not None and not force and old.get("source") == rel and old.get("spans") == spans:
        res = old
    elif not speaker_model_ready():
        return None
    else:
        from .util import run_model
        sp_json = out / "work" / "speakers.spans.json"
        write_json(sp_json, spans, compact=True)
        args = [Path(__file__).parent / "runners" / "speakers.py", src, sp_json, dst, "--cache",
                config.MODELS / "speechbrain", "--device", "cpu", "--threads", min(3, config.MAX_THREADS)]
        try:
            run_model(config.TORCH_PY, args, out / "work", "speakers: ECAPA-TDNN embeddings per phrase", timeout=1800)
        except Exception as e:
            write_json(dst, {"ok": False, "error": f"{type(e).__name__}: {e}"[:400]})
        finally:
            sp_json.unlink(missing_ok=True)
        res = read_json(dst) or {"ok": False, "error": "the speaker runner wrote nothing"}
        res.update(source=rel, spans=spans)
        write_json(dst, res, compact=True)
    if not res.get("ok"):
        return {"ok": False, "error": res.get("error"), "model": res.get("model")}
    emb = {p["id"]: np.asarray(e, float) for p, e in zip(phrases, res.get("emb") or []) if e}
    return {"ok": True, "model": res.get("model"), "emb": emb, "seconds": res.get("seconds")}


def attach_words(sp: dict, res: dict | None) -> None:
    """Put a transcript on the measured phrases. A word goes to the phrase its middle falls in, else the
    nearest phrase within 0.5 s; the rest are `unplaced` (Whisper heard words where no voice was measured:
    often invented over applause or noise). Sets sp["words"] and phrase text / words / wpm / word_times
    ([[t0, t1, word, probability], ...]: what the subtitle export cuts cues from). Words per minute counts the
    main voice only when assign_speakers has marked phrases of a different voice~. Idempotent."""
    d = sp["delivery"]
    ph = d["phrases"]
    if not res:
        sp["words"] = {"status": "not run", "why": "the optional words pass (faster-whisper) is not installed: "
                       "rea-audio setup --with whisper"}
        return
    if not res.get("ok"):
        sp["words"] = {"status": "failed", "why": str(res.get("error") or "unknown error")[:300], "model": res.get("model")}
        return
    words = [w for w in res.get("words") or [] if w.get("w")]
    for p in ph:
        p["_w"] = []
        for k in ("text", "words", "word_p", "wpm", "text_syllables", "word_times"):
            p.pop(k, None)
    placed, unplaced = [], []
    starts = np.array([p["start"] for p in ph]) if ph else np.zeros(0)
    ends = np.array([p["end"] for p in ph]) if ph else np.zeros(0)
    for w in words:
        mid = (w["t0"] + w["t1"]) / 2
        if not len(ph):
            unplaced.append(w)
            continue
        inside = np.flatnonzero((starts <= mid) & (mid < ends))
        if len(inside):
            i = int(inside[0])
        else:
            dist = np.minimum(np.abs(starts - mid), np.abs(ends - mid))
            i = int(np.argmin(dist))
            if dist[i] > 0.5:
                unplaced.append(w)
                continue
        ph[i]["_w"].append(w)
        placed.append((w, ph[i]["id"]))
    lang = res.get("language")
    for p in ph:
        ws = p.pop("_w")
        if ws:
            p["text"] = " ".join(w["w"] for w in ws)
            p["words"] = len(ws)
            p["word_p"] = r(float(np.mean([w["p"] for w in ws])), 2)
            p["word_times"] = [[r(w["t0"], 2), r(w["t1"], 2), w["w"], r(w["p"], 2)] for w in ws]
            if p["len_s"] >= 1.0:
                p["wpm"] = r(len(ws) / p["len_s"] * 60, 0)
            if lang == "en" and not any(ch.isdigit() for w in ws for ch in w["w"]):
                p["text_syllables"] = sum(text_syllables(w["w"]) for w in ws)   # digits are not spelled out: skipped
    for e in d["emphasis"]:
        for w, pid in placed:
            if pid == e["phrase"] and w["t0"] - 0.05 <= e["t"] <= w["t1"] + 0.05:
                e["word"] = re.sub(r"^[^\w']+|[^\w']+$", "", w["w"])
                break
    s = d["summary"]
    n = len(placed)
    other = {p["id"] for p in ph if p.get("voice")}
    n_main = sum(1 for _, pid in placed if pid not in other)
    low = sum(1 for w, _ in placed if w["p"] < 0.5)
    chk = [p for p in ph if p.get("text_syllables") and p["len_s"] >= 1.0 and p["id"] not in other] if lang == "en" else []
    tsyl = sum(p["text_syllables"] for p in chk) or None
    nsyl = sum(p["syllables"] for p in chk)
    sp["words"] = {
        "status": "ok", "by": "inferred", "model": res.get("model"), "device": res.get("device"),
        "language": lang, "language_p": res.get("language_probability"),
        "n": n, "unplaced": len(unplaced), "low_confidence": low,
        "mean_p": r(float(np.mean([w["p"] for w, _ in placed])), 2) if placed else None,
        "n_main": n_main if other else None,   # words of the main voice, when a different voice~ was found
        "wpm_speaking": r(n_main / s["speech_s"] * 60, 0) if s.get("speech_s") and n_main else None,   # per minute of voice
        "wpm_overall": r(n_main / s["span_s"] * 60, 0) if s.get("span_s") and n_main else None,       # pauses included
        "text_syllables": tsyl,
        "nuclei_per_text_syllable": r(nsyl / tsyl, 2) if tsyl else None,
        "unplaced_text": " ".join(w["w"] for w in unplaced)[:400] if unplaced else None,
        "seconds": res.get("seconds"),
    }


# ------------------------------------------------------------------ the voice under load ----------------------------

def _effort_excess(level: np.ndarray, x: np.ndarray, loud: np.ndarray) -> tuple[float | None, float | None]:
    """(slope of x against level over the quieter frames (level p10-p70), median of x minus that trend over the
    `loud` frames). The trend is this clip's own: how far x moves with the level while nothing is overloaded."""
    ok = np.isfinite(x)
    lo, hi = np.percentile(level, [10, 70])
    fit = ok & (level >= lo) & (level <= hi)
    if fit.sum() < 30 or (loud & ok).sum() < 10 or np.ptp(level[fit]) < 1.0:
        return None, None
    a, b = np.polyfit(level[fit], x[fit], 1)
    return float(a), float(np.median(x[loud & ok] - (a * level[loud & ok] + b)))


def voice_overload(master: np.ndarray, sr: int, v: dict, edge_hz: float | None = None,
                   skip: np.ndarray | None = None) -> dict:
    """Level-dependent distortion of the voice: an amplifier, a disc cutter or a line pushed past its limit
    when the speaker gets loud. Measured on the ORIGINAL (`master`, any rate) at the voice's pitched frames
    (from `v`, 10 ms frames), leaving out `skip` frames (crowd events). Two numbers, each for the loudest 10% of
    those frames against the median ones, after taking off the trend the clip's own quieter frames show
    against level (a louder voice is brighter and cleaner by itself; that much is not distortion):
      above_edge_db  voice energy above the programme edge (edge_hz: the band's measured top, -20 dB) relative
                     to the voice inside the band (300 Hz - edge), the steady floor above the edge taken off.
                     Overload made after the band limit puts harmonics where the band has none
      hnr_db         harmonics-to-noise ratio (Boersma: 10 log10(r / (1 - r)) of the pitch tracker's strength on
                     the original). Overload that adds roughness lowers it
    `distorted~` when the loud frames sit OVERLOAD_EDGE_DB over the trend above the edge, or OVERLOAD_HNR_DB under
    it in HNR. Inferred, and blind to overload made BEFORE a band limit (its harmonics are filtered away with
    the rest) and to pure harmonic distortion of one voice (a periodic signal stays periodic)."""
    from scipy.signal import resample_poly
    out: dict = {"by": "measured", "edge_hz": r(edge_hz, 0) if edge_hz else None}
    n = v["n"]
    vo = v["on"] & (v["f0"] > 0)
    if skip is not None:
        vo &= ~np.asarray(skip, bool)[:n]
    idx = np.flatnonzero(vo)
    if len(idx) < 200:
        out.update(status="too little voice", frames=int(len(idx)))
        return out
    y = np.asarray(master, np.float32)
    hop = sr / FPS
    nfft = 1 << int(math.ceil(math.log2(0.064 * sr)))
    w = np.hanning(nfft).astype(np.float32)
    f = np.fft.rfftfreq(nfft, 1 / sr)
    pad = np.concatenate([np.zeros(nfft // 2, np.float32), y, np.zeros(nfft, np.float32)])

    def power(frames: np.ndarray) -> np.ndarray:
        P = np.empty((len(frames), len(f)), np.float32)
        for a in range(0, len(frames), 1024):
            st_ = (frames[a:a + 1024] * hop).astype(np.int64)
            seg = np.stack([pad[s_:s_ + nfft] for s_ in st_])
            P[a:a + 1024] = np.abs(np.fft.rfft(seg * w, axis=1)) ** 2
        return P

    P = power(idx)
    if not edge_hz:   # the band's top from the voice itself: the last 1/3-octave-ish bin within 30 dB of the peak
        lt = 10 * np.log10(P.mean(axis=0) + 1e-20)
        band = (f >= 300) & (f <= 0.45 * sr)
        top = lt[band].max()
        edge_hz = float(f[band][lt[band] >= top - 30.0].max())
        out["edge_hz"], out["edge_from"] = r(edge_hz, 0), "the voice's own long-term spectrum (30 dB under its peak)"
    else:
        out["edge_from"] = "the medium block (bandwidth.high_20db_hz)"
    inb = (f >= 300) & (f < edge_hz)
    level = 10 * np.log10(P[:, inb].sum(axis=1) + 1e-20)
    lo90 = float(np.percentile(level, 90))
    loud = level >= lo90
    mid = (level >= np.percentile(level, 40)) & (level <= np.percentile(level, 60))
    out.update(frames=int(len(idx)), loud_frames=int(loud.sum()))
    ab_hi = min(2.0 * edge_hz, 0.45 * sr)
    above = (f >= 1.15 * edge_hz) & (f < ab_hi)
    out["above_edge_db"] = None
    if above.sum() >= 4 and ab_hi > 1.3 * edge_hz:
        gaps = np.flatnonzero(~close_gaps(v["on"], 1)[:n])
        if len(phr := v["phrases"]):
            gaps = gaps[(gaps >= int(phr[0]["start"] * FPS)) & (gaps < int(phr[-1]["end"] * FPS))]
        floor = float(np.median(power(gaps[:: max(1, len(gaps) // 1500)])[:, above].sum(axis=1))) if len(gaps) >= 50 else 0.0
        pa = P[:, above].sum(axis=1)
        heard = pa > 2.0 * floor                     # 3 dB over the floor: voice energy above the edge at all
        rel = 10 * np.log10(np.maximum(pa - floor, 0.1 * floor + 1e-20) / (P[:, inb].sum(axis=1) + 1e-20))
        slope, ex = _effort_excess(level, rel, loud)
        out["above_edge_db"] = {"median_frames": r(np.median(rel[mid]), 1), "loudest_10": r(np.median(rel[loud]), 1),
                                "trend_db_per_db": r(slope, 2), "excess": r(ex, 1),
                                "loud_heard_share": r(float(heard[loud].mean()), 2),
                                "band_hz": [r(1.15 * edge_hz, 0), r(ab_hi, 0)]}
    m16 = y if sr == SR else resample_poly(y, SR // math.gcd(int(sr), SR), int(sr) // math.gcd(int(sr), SR)).astype(np.float32)
    _, strength = track_f0(m16)
    sv = np.clip(strength[idx[idx < len(strength)]], 0.0, 1.0)
    hnr = np.full(len(idx), np.nan)
    hnr[:len(sv)] = np.where(sv > 0.01, 10 * np.log10(np.clip(sv, 0.01, 0.999) / (1 - np.clip(sv, 0.01, 0.999))), np.nan)
    slope_h, ex_h = _effort_excess(level, hnr, loud)
    out["hnr_db"] = {"median_frames": r(np.nanmedian(hnr[mid]), 1), "loudest_10": r(np.nanmedian(hnr[loud]), 1),
                     "trend_db_per_db": r(slope_h, 2), "shortfall": r(-ex_h, 1) if ex_h is not None else None}
    ae = out["above_edge_db"] or {}
    by_edge = ae.get("excess") is not None and ae["excess"] >= OVERLOAD_EDGE_DB and (ae.get("loud_heard_share") or 0) >= 0.3
    by_hnr = out["hnr_db"]["shortfall"] is not None and out["hnr_db"]["shortfall"] >= OVERLOAD_HNR_DB
    out["distorted~"] = bool(by_edge or by_hnr)
    t_loud = idx[loud] / FPS
    out["loud_at"] = [r(float(np.percentile(t_loud, 10)), 1), r(float(np.percentile(t_loud, 90)), 1)]
    if out["distorted~"]:
        why = []
        if by_edge:
            why.append(f"{ae['excess']:.1f} dB more voice above the {edge_hz / 1000:.1f} kHz edge than the level explains")
        if by_hnr:
            why.append(f"a harmonics-to-noise ratio {out['hnr_db']['shortfall']:.1f} dB under what the level predicts")
        out["reading~"] = "level-dependent distortion~ on the loudest voice: " + "; ".join(why)
    else:
        out["reading~"] = ("no level-dependent distortion measured: the loudest voice has " +
                           (f"{ae['excess']:+.1f} dB above the edge against the level trend and " if ae.get("excess") is not None else "") +
                           (f"an HNR {out['hnr_db']['shortfall']:+.1f} dB off it" if out["hnr_db"]["shortfall"] is not None else
                            "too few frames for an HNR trend") +
                           ". Overload made before a band limit, or pure harmonic distortion of one voice, does not show here")
    return out


def _band_edge(out: Path) -> float | None:
    """The programme's measured top (-20 dB) from work/medium.json, when the medium block was built."""
    m = read_json(Path(out) / "work" / "medium.json") if (Path(out) / "work" / "medium.json").exists() else None
    e = ((m or {}).get("bandwidth") or {}).get("high_20db_hz")
    return float(e) if e else None


# ------------------------------------------------------------------ subtitles ---------------------------------------

CUE_MAX_S = 7.0
CUE_MAX_CHARS = 84    # two lines of 42
LOW_P = 0.5           # a word under this probability carries "(?)"


def _cues(track: dict) -> list[tuple[float, float, str]]:
    """(start, end, text) per cue from the phrase-aligned transcript: one cue per phrase, cut at word
    boundaries when a phrase runs over CUE_MAX_S or CUE_MAX_CHARS. Cue edges are the measured phrase edges
    (word times inside a phrase). A word under LOW_P probability carries "(?)"; phrases of a different voice~
    start with "[a different voice~]". Words that fell where no voice was measured are not in any cue."""
    sp = track.get("speech") or {}
    out = []
    for p in (sp.get("delivery") or {}).get("phrases") or []:
        wt = p.get("word_times") or []
        if not wt:
            continue
        toks = [(w[0], w[1], w[2] + ("(?)" if w[3] < LOW_P else "")) for w in wt]
        chunks, cur = [], []
        for t in toks:
            if cur and (t[1] - cur[0][0] > CUE_MAX_S or len(" ".join(x[2] for x in cur + [t])) > CUE_MAX_CHARS):
                chunks.append(cur)
                cur = []
            cur.append(t)
        chunks.append(cur)
        for k, c in enumerate(chunks):
            a = p["start"] if k == 0 else max(p["start"], c[0][0])
            b = p["end"] if k == len(chunks) - 1 else min(p["end"], chunks[k + 1][0][0])
            text = " ".join(x[2] for x in c)
            if k == 0 and p.get("voice"):
                text = "[a different voice~] " + text
            if b > a:
                out.append((a, b, text))
    return out


def _stamp(t: float, sep: str) -> str:
    ms = int(round(max(0.0, t) * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}{sep}{ms % 1000:03d}"


def subtitles(track: dict, fmt: str = "srt") -> str | None:
    """The transcript~ as timed captions: "srt" (SubRip) or "vtt" (WebVTT), from the phrase-aligned words.
    None when there is no transcript. The text is a speech model's reading (`~`): a "(?)" word is under 0.5
    probability, and nothing is corrected from memory."""
    if ((track.get("speech") or {}).get("words") or {}).get("status") != "ok":
        return None
    cues = _cues(track)
    if not cues:
        return None
    w = track["speech"]["words"]
    if fmt == "vtt":
        L = ["WEBVTT", "",
             f"NOTE transcript~ by {w.get('model')} ({w.get('language')}); a model's reading, not a measurement. "
             f"(?) = a word under {LOW_P} probability. Cue edges are the measured phrase edges.", ""]
        for i, (a, b, text) in enumerate(cues, 1):
            L += [str(i), f"{_stamp(a, '.')} --> {_stamp(b, '.')}", text, ""]
    else:
        L = []
        for i, (a, b, text) in enumerate(cues, 1):
            L += [str(i), f"{_stamp(a, ',')} --> {_stamp(b, ',')}", text, ""]
    return "\n".join(L)


# ------------------------------------------------------------------ the track ---------------------------------------

def confidence(sp: dict) -> float:
    """How cleanly the voice was isolated and tracked, 0-1: the pitch tracker's median strength on the
    pitched frames, scaled down by the share of voice-like sound that stayed in the effects track. Not a
    probability."""
    s = sp["delivery"]["summary"]
    c = float(s.get("pitch_strength") or 0.0)
    lk = sp.get("leak") or {}
    sec = float(s.get("speech_s") or 0.0)
    if lk.get("moved_back"):
        c *= 0.9  # measured, but with the effects track's noise under it
    elif lk.get("seconds") and sec + lk["seconds"] > 0:
        c *= sec / (sec + lk["seconds"])
    if not sp.get("split"):
        c *= 0.7
    return round(max(0.0, min(1.0, c)), 2)


def medium_chain(track: dict, out: Path) -> dict:
    """The hook for the medium chain (what the carrier did to the recording: band, noise floor, hum,
    crackle, wow), built by rea_audio.remake.chain and loaded lazily so speech works without it.
    remake/chain.json is reused when it is newer than the master; else it is built from the breakdown's
    medium block (track.json / work/medium.json, or measured once from work/master.wav). Never fatal."""
    out = Path(out)
    rel = "remake/chain.json"
    try:
        import importlib
        chain = importlib.import_module("rea_audio.remake.chain")
    except ImportError as e:
        return {"status": "not built", "why": f"rea_audio.remake.chain is not available ({e})", "file": rel}
    try:
        dst, master = out / rel, out / "work" / "master.wav"
        ch = read_json(dst) if dst.exists() and (not master.exists() or dst.stat().st_mtime >= master.stat().st_mtime) else None
        if not (isinstance(ch, dict) and ch.get("steps")):
            ch = chain.build(chain.load_medium(out), name=out.name)
            write_json(dst, ch)
        return {"status": "ok", "file": rel, "format": ch.get("format"), "reading": (ch.get("target") or {}).get("reading~"),
                "steps": [s["op"] for s in ch["steps"] if s.get("enabled", True)],
                "omitted": [o["op"] for o in ch.get("omitted") or []],
                "apply": f"rea-audio chain apply {out.name} <your-recording.wav>"}
    except Exception as e:   # the chain is another module's job: a failure there never costs the speech breakdown
        return {"status": "failed", "why": f"{type(e).__name__}: {e}"[:300], "file": rel}


def flags(track: dict) -> list[dict]:
    sp = track["speech"]
    s = sp["delivery"]["summary"]
    fl = []
    if not sp["split"]:
        fl.append({"what": "split", "why": "no speech/music/effects split: the whole clip was measured as the voice, so a "
                   "crowd or a music bed counts as speech", "priority": "high"})
    if sp.get("leak"):
        lk = sp["leak"]
        fl.append({"what": "voice in the effects track", "why": f"{lk['seconds']} s of one clear voice sits in the effects "
                   "track, not the speech track (the separator moved it: a shouted, distorted or off-microphone voice, or "
                   "one person calling out). " + ("It was added back before the delivery was measured, with the noise under "
                   "it: rate, pitch and level there are rougher" if lk["moved_back"] else "It is not in the delivery numbers")
                   + ". Listen to listen/crowd.mp3", "priority": "medium" if lk["moved_back"] else "low"})
    spk = sp["speakers"]
    fl.append({"what": "speakers", "why": spk.get("note") or "speaker count unconfirmed",
               "priority": "medium" if (spk.get("count") or 1) >= 2 else "low"})
    if (spk.get("model") or {}).get("status") == "failed":
        fl.append({"what": "speaker model", "why": f"the speaker model failed ({spk['model'].get('why')}): turns of another "
                   "voice were checked by timbre only", "priority": "low"})
    ov = sp.get("overload") or {}
    if ov.get("distorted~"):
        fl.append({"what": "overload", "why": ov["reading~"] + " (inferred: a raised voice is brighter by itself, and only "
                   "the clip's own trend is taken off)", "priority": "low"})
    w = sp.get("words") or {}
    if w.get("status") != "ok":
        fl.append({"what": "words", "why": f"no transcript ({w.get('status', 'not run')}: {w.get('why', '')}). Rates are in "
                   "syllable nuclei only; the delivery script has no text", "priority": "medium"})
    else:
        if w["n"] and (w["low_confidence"] / w["n"] >= 0.15 or w["unplaced"] / max(1, w["n"]) >= 0.1):
            fl.append({"what": "words", "why": f"{w['low_confidence']} of {w['n']} words are under 0.5 probability and "
                       f"{w['unplaced']} fall where no voice was measured: check the transcript against the audio",
                       "priority": "medium"})
        k = w.get("nuclei_per_text_syllable")
        if k is not None and not 0.75 <= k <= 1.25:
            fl.append({"what": "syllable count", "why": f"the acoustic count finds {k:.2f} nuclei per written syllable: "
                       "syllable rates are " + ("low" if k < 1 else "high") + " by about that factor; words per minute "
                       "is the safer rate", "priority": "low"})
    for e in sp["crowd"]["events"]:
        fl.append({"what": "crowd", "why": "the kind of each crowd event (applause, crowd voices, noise) is inferred from "
                   "how noise-like and how pitched it is; rain or a machine can read as applause, and laughter is not "
                   "told apart from cheering", "priority": "low"})
        break
    if (track.get("probe") or {}).get("lossy"):
        fl.append({"what": "copy", "why": "a lossy upload of an older recording: speed, pitch and level describe this "
                   "copy (transfers of discs and tapes often run fast or slow)", "priority": "low"})
    if s.get("phrases", 0) < 3:
        fl.append({"what": "voice", "why": "fewer than 3 phrases of pitched voice found: this may not be speech",
                   "priority": "high"})
    return fl


def finalize_speech(out: Path, state: dict, words: bool | None = None, speakers: bool | None = None) -> dict:
    """The speech track dict from the cached evidence. `words`: None = use work/words.json when it is
    there, else try the optional transcript pass once; True = force it; False = skip it. `speakers`: the same
    for the speaker model (work/speakers.json, ECAPA embeddings per phrase); without it the turn check falls
    back to timbre. Writes track.json, remake/delivery.md and (with a transcript) audio/words.srt / .vtt,
    returns the track."""
    t0 = time.monotonic()
    out = Path(out)
    work = out / "work"
    bd = work / "bandit"
    duration = float(state["source"]["duration"])
    split = all((bd / f"{k}.wav").exists() for k in ("speech", "music", "effects"))
    master = read_audio(work / "master.wav") if (work / "master.wav").exists() else None
    if split:
        parts = {k: read_audio(bd / f"{k}.wav") for k in ("speech", "music", "effects")}
        n = min(len(a) for a in parts.values())
        sp, voice, ctx = _analyse(parts["speech"][:n], parts["music"][:n], parts["effects"][:n], master, duration)
    elif master is not None:
        sp, voice, ctx = _analyse(master, None, None, master, duration)
    else:
        raise RuntimeError(f"{out}: no work/bandit split and no work/master.wav to measure")
    vw = work / "voice.wav"
    if (sp.get("leak") or {}).get("moved_back"):
        from .util import write_wav
        write_wav(vw, np.clip(voice, -1.0, 1.0), SR)   # what the delivery was measured on; the words pass reads it
    else:
        vw.unlink(missing_ok=True)
    res = None
    if words is not False:
        res = transcribe(out, force=bool(words))
        attach_words(sp, res)
    else:
        sp["words"] = {"status": "skipped", "why": "the words pass was turned off"}
    emb = None
    if speakers is False:
        model = {"status": "skipped", "why": "the speaker-model pass was turned off"}
    elif len(_segments(sp["delivery"]["phrases"], sp["delivery"]["pauses"])) < 2 and sp["speakers"].get("count") != 2:
        model = {"status": "not needed", "why": "no strong boundary (applause, a long pause) to start another voice's turn, "
                                                "and pitch and timbre find one voice group"}
    else:
        er = embed_phrases(out, sp["delivery"]["phrases"], force=bool(speakers))
        if er is None:
            model = {"status": "not run", "why": f"the speaker model is not installed ({SPEAKER_PKG} in rea-audio's torch "
                                                 "env) or REA_AUDIO_SPEAKER_MODEL=off: turns checked by timbre only"}
        elif not er.get("ok"):
            model = {"status": "failed", "why": str(er.get("error"))[:300], "name": er.get("model")}
        else:
            emb = er["emb"]
            model = {"status": "ok", "name": er.get("model"), "phrases": len(emb), "seconds": er.get("seconds")}
    sp["speakers"]["model"] = model
    assign_speakers(sp, ctx, emb)     # again: with the words (introduction cues) and the embeddings
    if sp["words"].get("status") == "ok":
        attach_words(sp, res)        # words per minute of the main voice
    try:
        import soundfile as sf
        if (work / "master.wav").exists():
            y0, sr0 = sf.read(str(work / "master.wav"), dtype="float32", always_2d=True)
            sp["overload"] = voice_overload(y0.mean(axis=1), sr0, ctx["v"], _band_edge(out), skip=ctx["crowd_on"])
    except Exception as e:  # a descriptor, never fatal
        sp["overload"] = {"status": "failed", "why": f"{type(e).__name__}: {e}"[:300]}
    hint = dict(state.get("kind_hint") or {})
    lay = {x["stem"]: x for x in sp["layers"]}
    track = {
        "schema": SCHEMA, "tool": {"name": "rea-audio", "version": __version__}, "kind": "speech",
        "kind_evidence": {**hint, "kind": "speech",
                          "why": f"voice is on for {sp['delivery']['summary']['speech_share']:.0%} of the clip in "
                                 f"{sp['delivery']['summary']['phrases']} phrases"
                                 + (f"; BandIt puts {lay['speech']['share']:.0%} of the energy in the speech track"
                                    if split and lay.get("speech") else ""),
                          "router_said": hint.get("kind"), "router_why": hint.get("why")},
        "source": state["source"], "probe": state["probe"], "mix": state["mix"],
        # song-only fields, present and empty so every writer still runs (same shape as an sfx track)
        "rhythm": {"bpm": None, "meter": None, "beats_per_bar": 4, "beats": [], "downbeats": [], "tempo_map": [],
                   "tempo_stability": "none", "note": "speech: no beat grid; the spine is phrases and pauses"},
        "bars": [{"n": 1, "t0": 0.0, "t1": r(duration, 3), "beats": 4}],
        "sections": [{"id": "sec_01", "bar0": 1, "bar1": 1, "start": 0.0, "end": r(duration, 3), "label": "clip",
                      "label_by": "speech", "pattern": "A", "pattern_sim": None, "energy": 1.0, "energy_db": None,
                      "stems": {}, "transition_in": {"type": "start"}, "tonality": {"tonal": False, "chordness": None,
                      "key_strength": None}, "chords": [], "romans": []}],
        "form": "clip",
        "harmony": {"key": {"name": "none (speech)", "tonic": "C", "tonic_pc": 0, "mode": "major", "confidence": 0.0,
                            "decided_by": "speech", "spell_as": "C", "histogram_top": [], "sheetsage2": None, "relation": None},
                    "chords": [], "readers": [], "agreement": {"full": None, "root": None, "no": None, "segments": 0},
                    "tonal_share": 0.0},
        "stems": {"model": "bandit-v2 (speech/music/effects)" if split else None,
                  "files": {k: f"work/bandit/{k}.wav" for k in ("speech", "music", "effects")} if split else {},
                  "presence": {}, "per_bar_db": {},
                  "split": {x["stem"]: {"share": x["share"]} for x in sp["layers"]} if split else None},
        "mix_per_bar_db": [],
        "speech": sp,
        "notes": {"bass": {}, "drums": {}, "melody": {}},
        "_notes": {"bass": [], "drums": [], "melody": []},
        "readers": ["tools"],
        "rule": RULE,
    }
    track["speech"]["confidence"] = confidence(sp)
    track["chain"] = medium_chain(track, out)
    track["flags"] = flags(track)
    track["analysis"] = {"decompose_seconds": state.get("decompose_seconds"), "finalize_seconds": r(time.monotonic() - t0, 1),
                         "words_seconds": (res or {}).get("seconds") if isinstance(res, dict) else None,
                         "words_device": (res or {}).get("device") if isinstance(res, dict) else None,
                         "speakers_seconds": model.get("seconds")}
    write_json(out / "track.json", track)
    write(track, out)
    log(f"-> speech: {sp['delivery']['summary']['phrases']} phrases, {sp['crowd']['n']} crowd events, "
        f"{track['analysis']['finalize_seconds']} s")
    return track


# ------------------------------------------------------------------ the delivery script ----------------------------

def mmss(t: float) -> str:
    t = max(0.0, float(t))
    return f"{int(t // 60)}:{t % 60:04.1f}"


def pause_mark(len_s: float) -> str:
    """/ a short pause (under 0.6 s), // a full one (under LONG_PAUSE_S), /// a long one."""
    return "/" if len_s < 0.6 else "//" if len_s < LONG_PAUSE_S else "///"


def pace_tags(p: dict, s: dict) -> list[str]:
    """Markers for one phrase, each against this speaker's own middle value: fast / slow (rate 25% over
    or 20% under the median phrase), loud / soft (4 dB over, 6 dB under), and the pitch shape."""
    tags = []
    med = (s.get("phrase_rate") or {}).get("p50")
    if med and p.get("rate") and p["len_s"] >= 1.0:
        if p["rate"] >= 1.25 * med:
            tags.append("fast")
        elif p["rate"] <= 0.8 * med:
            tags.append("slow")
    if s.get("level_db") is not None and p.get("level_db") is not None:
        d = p["level_db"] - s["level_db"]
        if d >= 4:
            tags.append("loud")
        elif d <= -6:
            tags.append("soft")
    if s.get("f0_hz") and p.get("f0_hz"):
        up = 12 * math.log2(p["f0_hz"] / s["f0_hz"])
        if up >= 3:
            tags.append("high")
        elif up <= -3:
            tags.append("low")
    if p.get("contour") in ("rising", "falling", "rise-fall"):
        tags.append(p["contour"])
    return tags


def _marked_text(p: dict, emph: list[dict]) -> str:
    text = p.get("text") or ""
    for w in {e["word"] for e in emph if e.get("phrase") == p["id"] and e.get("word")}:
        text = re.sub(rf"(?<![\w*'])({re.escape(w)})(?![\w*'])", r"**\1**", text, count=1)
    return text


def delivery_script(track: dict, out: Path | None = None) -> str:
    """remake/delivery.md: the speech as a script a person can perform. Text (when there is a
    transcript), a pause mark after every phrase with its length, pace and pitch markers, the leaned-on
    words in bold, and where the room answers."""
    sp = track["speech"]
    d = sp["delivery"]
    s = d["summary"]
    ph, emph = d["phrases"], d["emphasis"]
    ev = {e["id"]: e for e in sp["crowd"]["events"]}
    pauses = {p["after"]: p for p in d["pauses"]}
    w = sp.get("words") or {}
    has_text = w.get("status") == "ok" and any(p.get("text") for p in ph)
    title = (track.get("source") or {}).get("title") or (out.name if out else "speech")
    L = [f"# Delivery script: {title}", "",
         f"> {RULE}", "",
         "This is how the speech was delivered, written so a person can perform it: where to pause and for how "
         "long, where it speeds up, what gets leaned on, and where the room answers. Times and pause lengths are "
         "measured" + ("; the words~ are a transcript by a speech model and can be wrong" if has_text else
                       "; there is no transcript, so each line is a phrase with its length and syllable count") + ".", "",
         "## How to read it", "",
         "- One line per phrase (a stretch of voice between pauses). `[m:ss.s]` is when it starts.",
         f"- `/` a short pause (under 0.6 s), `//` a full pause, `///` a long pause ({LONG_PAUSE_S} s or more); the number "
         "after it is its length in seconds. Hold it that long.",
         "- `(fast)` `(slow)` `(loud)` `(soft)` `(high)` `(low)`: against this speaker's own usual pace, level and pitch, "
         "not against anyone else's.",
         "- `(rising)` `(falling)` `(rise-fall)`: where the pitch goes over the phrase~.",
         "- **bold**: a word the speaker leans on (louder and higher than the rest of its phrase)."
         if has_text else "- `lean xN`: N syllables in the phrase are leaned on (louder and higher than the rest).",
         "- `[applause~ 6.2 s]` and the like: the room answering. Wait for it, or come back in over it, as marked.", "",
         "## The numbers to hit", ""]
    rate = s.get("articulation_rate")
    L.append(f"- Pace: {rate} syllables a second while speaking" + (f" ({w['wpm_speaking']:.0f} words a minute)" if has_text and w.get("wpm_speaking") else "")
             + f"; with the pauses counted, {s.get('speaking_rate')} a second"
             + (f" ({w['wpm_overall']:.0f} words a minute)" if has_text and w.get("wpm_overall") else "") + ".")
    if s.get("phrase_len_s"):
        L.append(f"- Phrases: {s['phrases']}, usually {s['phrase_len_s']['p50']} s long (most between {s['phrase_len_s']['p10']} "
                 f"and {s['phrase_len_s']['p90']} s); their lengths are {s['phrase_rhythm']}.")
    if s.get("pause_len_s"):
        L.append(f"- Pauses: {s['pauses']}, usually {s['pause_len_s']['p50']} s; {s['pauses_long']} of {LONG_PAUSE_S} s or more; "
                 f"the longest {s['pause_len_max_s']} s. Silence is {s['pause_share_of_span']:.0%} of the speech.")
    if s.get("f0_hz"):
        L.append(f"- Pitch: this speaker sits around {s['f0_hz']:.0f} Hz and moves over {s['f0_range_st']} semitones. Use your own "
                 "voice: keep the movement (how far up and down), not the pitch.")
    tr = d.get("trend") or {}
    bits = [f"{tr[k]['word']}" for k in ("rate", "f0_hz", "level_db") if (tr.get(k) or {}).get("word") not in (None, "steady", "unconfirmed")]
    if bits:
        L.append(f"- Over the whole speech it gets {', '.join(bits)}~ (first third against last third).")
    if tr.get("peak"):
        pk = tr["peak"]
        L.append(f"- The most intense stretch is {mmss(pk['start'])}-{mmss(pk['end'])}: {pk['rate']} syllables a second, "
                 f"{pk['f0_hz']:.0f} Hz, {pk['level_db']} dB.")
    turns = (sp.get("speakers") or {}).get("turns") or []
    if turns:
        L.append("- Not this speaker: " + ", ".join(f"{mmss(x['start'])}-{mmss(x['end'])}" for x in turns) +
                 " is a different voice~ (marked below). Every number above leaves it out; read those lines as someone else.")
    rs = sp["response"]
    if rs["events"]:
        L.append(f"- The room: {rs['events']} crowd event" + ("" if rs["events"] == 1 else "s") + f"; {rs['pattern']}~.")
    L += ["", "## Script", ""]
    if s.get("lead_in_s") and s["lead_in_s"] >= 1.0:
        L.append(f"`[0:00.0]` (no voice for {s['lead_in_s']:.1f} s)")
    for p in ph:
        tags = pace_tags(p, s) if not p.get("voice") else []
        n_e = sum(1 for e in emph if e["phrase"] == p["id"])
        body = _marked_text(p, emph) if has_text and p.get("text") else f"(phrase: {p['len_s']} s, {p['syllables']} syllables" + (f", lean x{n_e}" if n_e else "") + ")"
        line = f"`[{mmss(p['start'])}]` " + ("(a different voice~) " if p.get("voice") else "") + body
        if tags:
            line += " (" + ") (".join(tags) + ")"
        q = pauses.get(p["id"])
        if q:
            line += f" {pause_mark(q['len_s'])} {q['len_s']}"
            e = ev.get(q.get("crowd") or "")
            if e:
                row = next((x for x in rs["rows"] if x["event"] == e["id"]), {})
                how = "wait for it" if (row.get("resume_s") or 0) >= -0.3 else "come back in over it"
                line += f" [{e['kind']}~ {e['len_s']} s, {how}]"
        L.append(line)
        if q and q["len_s"] >= LONG_PAUSE_S:
            L.append("")
    if s.get("tail_s") and s["tail_s"] >= 1.0:
        L.append(f"`[{mmss(ph[-1]['end'])}]` (no voice for the last {s['tail_s']:.1f} s)")
    ch = track.get("chain") or {}
    L += ["", "## The medium", "",
          "The sound of the recording itself (microphone, line, disc or tape, radio, the upload) is the chain, and it is "
          "rebuilt separately from the delivery: " +
          (f"`{ch.get('file')}` holds the steps ({', '.join(ch.get('steps') or [])}); reading~: {ch.get('reading') or 'none'}. "
           f"Record your own reading clean, then run `{ch.get('apply')}`." if ch.get("status") == "ok" else
           f"not built for this breakdown ({ch.get('why') or ch.get('status') or 'no chain'}). Until then: record your own "
           "reading clean, and treat the old-recording sound as a second step.")]
    return "\n".join(L) + "\n"


def write(track: dict, out: Path) -> dict | None:
    """Writer for cli.write_outputs: remake/delivery.md for a speech track, nothing for any other kind. The
    captions (audio/words.srt, audio/words.vtt) are NOT written here: audiomd.write clears audio/ and owns it,
    so it writes `subtitles(track, "srt" | "vtt")` itself (None = no transcript = no file)."""
    if track.get("kind") != "speech" or "speech" not in track:
        return None
    out = Path(out)
    write_text(out / DELIVERY_MD, delivery_script(track, out))
    return {"delivery": DELIVERY_MD}


# ------------------------------------------------------------------ listen: the pauses clip ------------------------

PAUSE_CLIP_MAX_S = 45.0
PAUSE_EACH_MAX_S = 6.0


def voice_file(out: Path) -> Path | None:
    """The audio the delivery was measured on: work/voice.wav when part of the voice was moved back from
    the effects track, else BandIt's speech track, else the master."""
    work = Path(out) / "work"
    return next((q for q in (work / "voice.wav", work / "bandit" / "speech.wav", work / "master.wav") if q.exists()), None)


def pauses_clip(track: dict, out: Path) -> tuple[np.ndarray, int, dict] | None:
    """Only the pauses, cut from the ORIGINAL and joined end to end: what is left when the voice stops
    (the room, the hiss, the crowd). Each pause gives at most PAUSE_EACH_MAX_S, the whole clip at most
    PAUSE_CLIP_MAX_S; 30 ms is trimmed off both ends of a pause and the joins are 15 ms fades. Returns
    (audio, sample rate, {"pauses", "seconds"}) or None when there is under 1.5 s of pause."""
    import soundfile as sf
    src = Path(out) / "work" / "master.wav"
    pauses = ((track.get("speech") or {}).get("delivery") or {}).get("pauses") or []
    if not src.exists() or not pauses:
        return None
    info = sf.info(str(src))
    sr = info.samplerate
    fade = int(0.015 * sr)
    parts, total, used = [], 0.0, 0
    for q in pauses:
        a, b = q["start"] + 0.03, min(q["end"] - 0.03, q["start"] + 0.03 + PAUSE_EACH_MAX_S)
        if b - a < 0.15 or total >= PAUSE_CLIP_MAX_S:
            continue
        seg, _ = sf.read(str(src), start=int(a * sr), stop=int(b * sr), dtype="float32", always_2d=True)
        if len(seg) <= 2 * fade:
            continue
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
        seg[:fade] *= ramp
        seg[-fade:] *= ramp[::-1]
        parts.append(seg)
        total += len(seg) / sr
        used += 1
    if total < 1.5:
        return None
    return np.concatenate(parts), sr, {"pauses": used, "seconds": round(total, 1)}
