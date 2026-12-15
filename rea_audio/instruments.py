"""Instruments: what actually plays in the track, as a kit you can load and a patch you can rebuild.

The rest of rea-audio reads a track as music (tempo, key, chords, sections). This module reads it as
SOUNDS, the way a producer would rebuild it: per stem it finds every hit / note, measures each one,
groups hits that sound alike into INSTRUMENTS, cuts the cleanest copies into a one-shot sample, and
fits a small synth (rea_audio.synth) to that sample so the sound can be rebuilt from knobs.

  0. clean       every stem is high-passed at 5 Hz first (causal, so nothing rings before an attack): a
                 DC offset (Demucs carries the master's into every stem) is not a sound. A song stem
                 whose remaining sound sits >= 40 dB
                 under the loudest stem is empty (separation left only the offset) and is skipped.
  1. inventory   per stem: onsets -> events -> features (log-mel shape, attack, length, decay, pitch
                 and periodicity, pitch movement, harmonic density, centroid and its slope) ->
                 agglomerative clusters (Ward, distance threshold, >= 3 hits) -> a role named from the
                 evidence ("kick~", "screech~"...), with where it plays (sections, times, hit count).
                 Risers are found separately: a rising centroid over the bars before a section start.
  1b. dedupe     one sound that separation smeared over several stems is one instrument: every pair of
                 instruments in different stems is compared (hits starting within 20 ms of each other,
                 log-mel shape, waveform correlation over those hits) and merged; it is then measured on
                 the SUM of those stems.
  1c. low end    per section, how the bass stem moves against the beat (pump depth, where it dips and
                 peaks) and how much low kick the drums stem holds; per bass instrument the share of hits
                 on the beat and with a pitch drop: the evidence behind "kick-bass", "reverse bass" and
                 the kick split.
  2. kit         per instrument: hits ranked by isolation (little energy from other stems, no hit of
                 its own stem overlapping, loud enough), aligned by cross-correlation on the attack
                 (40 Hz - 16 kHz band only, so neither DC nor Nyquist junk can line hits up), then
                 sample.wav = median of the aligned hits when they repeat sample-identically (drum
                 machines, one-shots) AND that likeness is not the clipper's (flat clipped tops under 20%
                 of the windows), else the cleanest single hit; best_hit.wav = that hit raw. Each sample
                 is checked (DC share, energy above 20 kHz, crest factor, clipped tops): an artifact is
                 dropped, a doubtful one flagged. Exported at -1 dBFS peak, after the DC is gone.
  3. recreation  per sample (rebuild_one): the hit is taken from 2 ms before its attack (what came
                 before is measured as background and not held against the patch), then synth.fit()
                 from measured starting values; recreated.wav + patch.json + match (0-1).
                 Pitched sounds are fitted twice, as knobs (wave + unison + moving filter + envelope +
                 drive) and as a WAVETABLE (the sound's own cycle, measured at up to six moments):
                 the closer one is the patch, the other is kept as `alternative`; wavetable.wav (one
                 cycle, 2048 samples) and wavetable_frames.wav load into Vital / Serum / LMMS.
                 A sound with no stable pitch is fitted from its measured spectral peaks as partials
                 (additive) and as 2-operator FM, and the closer one is kept.
                 HYBRID: where the synth alone stays under 0.85 and the sample's own first 20 ms in
                 front of it is clearly closer, recreated.wav is that hybrid (flagged; transient.wav
                 and recreated_synth.wav sit next to it).
                 MULTISAMPLE: the synth patch alone at five pitches (multisample/ + multisample.sfz).
                 Vocals are extraction only: a voice is not a synth patch.

Roles are INFERRED (marked ~); every number behind a role is in instruments.json under "evidence".
Outputs: out/<slug>/remake/instruments/ (NN-<role>/{sample,best_hit,recreated}.wav, patch.json,
[recreated_synth.wav, transient.wav], [wavetable.wav, wavetable_frames.wav], multisample/ +
multisample.sfz, instrument.sfz for pitched ones; kit.sfz, instruments.json, README.txt).
Cache: work/instruments.json ("recreation_version": patches older than the code are rebuilt from the
cached samples by refresh(), the inventory and hit_list untouched).

THE REBUILD is a second, separate pass (rebuild(), at the end of this file): rea_audio.dsynth fits a
differentiable synth to many hits of each instrument on the GPU and leaves the result in
NN-<role>/rebuilt/ with the cut sample and the clean stack beside it as reference-*.wav. The LMMS
project and the DAW kit play the rebuild when it exists and this pass's own patch when it does not.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import synth
from .util import SR, decode, log, r, read_json, write_json, write_text, write_wav

VERSION = 3          # 3: every hit exported per instrument (hit_list)
HP_HZ = 5.0         # DC / drift removal on every stem before anything is measured. Not 20 Hz: that
                    # tilted the low end enough to reshuffle Dragonborn's drum clusters (kick 510 -> 83 hits)
CORR_BAND = (40.0, 16000.0)   # hits are compared on this band only: no DC, no Nyquist junk
EMPTY_STEM_DB = 40.0          # a song stem this far under the loudest one (after DC removal) is empty
FLAT_TOP_MAX = 0.2            # windows with more flat clipped tops than this: likeness is the clipper's
COINCIDE_S = 0.02             # two stems' hits starting this close are one event
PEAK = 10 ** (-1 / 20)        # exported samples peak at -1 dBFS
AR = 22050          # detection / features rate
HOP = 256           # ~11.6 ms frames
NFFT = 1024
MAX_INSTRUMENTS = 12
MIN_HITS = 3
MIN_HITS_RARE = 2   # risers / impacts: a song has a handful, structurally
MAX_STACK = 24
FIT_BUDGET = 1200   # synth renders per instrument (two search runs of 600; a pitched sound splits them between
                    # the knobs fit and the wavetable fit). ~2-5 s of CPU per instrument
RECREATION_VERSION = 2   # 2: two-stage kicks, tuned snares, wavetables, hybrids, multisamples. A cache with
                         # another value keeps its inventory and has only its patches rebuilt (refresh())
HYBRID_BELOW = 0.85 # a synth-only match under this ("close") may keep the sample's own transient...
HYBRID_GAIN = 0.03  # ...when that is at least this much closer
LEAD_MS = 2.0       # the fit (and the rebuilt sound) starts this long before the attack
DIR = "remake/instruments"

TONAL = {"bass", "other", "vocals", "guitar", "piano", "speech", "music"}
# where each stem's notes can live (yin range): keeps a lead's pitch off the kick bleed under it
PITCH_RANGE = {"bass": (28.0, 400.0), "other": (65.0, 1600.0), "vocals": (70.0, 1100.0), "guitar": (70.0, 1300.0),
               "piano": (27.0, 2000.0), "speech": (70.0, 600.0), "music": (40.0, 1600.0)}
STEM_ORDER = ["drums", "bass", "other", "guitar", "piano", "vocals", "effects", "clip", "music", "speech"]
ROLE_ORDER = ["kick", "snare-clap", "hat", "ride-crash", "tom", "perc", "pitched kick tail", "kick-bass", "sub bass", "bass",
              "reverse bass", "lead", "screech", "pluck", "stab", "pad", "riser-FX", "impact", "FX", "guitar",
              "piano/keys", "vocal", "vocal chop", "sfx-thump", "sfx-noise", "sfx-click", "sfx-tonal"]
GM = {"kick": [36, 35], "snare": [38, 40], "clap": [39], "hat": [42, 46, 44], "ride-crash": [49, 51, 57],
      "tom": [45, 47, 48, 50], "perc": [37, 56, 54, 70, 75]}
NOTE = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def hz_note(f):
    if not f or f <= 0:
        return None
    m = int(round(69 + 12 * np.log2(f / 440.0)))
    return f"{NOTE[m % 12]}{m // 12 - 1}"


def hz_midi(f):
    return int(round(69 + 12 * np.log2(f / 440.0))) if f and f > 0 else None


def _rn(x, n):
    return None if x is None else r(x, n)


# =========================================================================================== cleaning

def _hp(y: np.ndarray, sr: int, hz: float = HP_HZ) -> np.ndarray:
    """Causal 2nd-order high-pass, started in its steady state on the first sample: removes DC /
    subsonic drift. Causal on purpose: a zero-phase filter rings BEFORE each attack, and a one-shot
    must start on its attack."""
    from scipy.signal import butter, sosfilt, sosfilt_zi
    if len(y) < 64:
        return (y - y.mean()).astype(np.float32)
    sos = butter(2, hz, btype="high", fs=sr, output="sos")
    x = y.astype(np.float64)
    out, _ = sosfilt(sos, x, zi=sosfilt_zi(sos) * x[0])
    return out.astype(np.float32)


def _bandlimit(y: np.ndarray, sr: int, band=CORR_BAND) -> np.ndarray:
    """The band hits are compared on (40 Hz - 16 kHz, zero phase)."""
    from scipy.signal import butter, sosfiltfilt
    hi = min(band[1], sr / 2 * 0.9)
    return sosfiltfilt(butter(4, [band[0], hi], btype="band", fs=sr, output="sos"), y.astype(np.float64)).astype(np.float32)


def flat_top(x: np.ndarray) -> float:
    """Share of samples within 1% of the window's own peak: a clean decaying hit ~0, a sine ~0.09,
    a hard-clipped square / limiter wall ~0.5-1."""
    x = np.asarray(x, np.float64)
    pk = np.abs(x).max() if len(x) else 0.0
    return float(np.mean(np.abs(x) >= 0.99 * pk)) if pk > 0 else 0.0


def clip_mask(master: np.ndarray) -> np.ndarray | None:
    """Per sample (mono time axis), True where the master sits on its clipped ceiling (>= 99.9% of a
    peak that reaches 0.98+). None when the master never reaches the ceiling."""
    a = np.abs(master).max(axis=1) if master.ndim == 2 else np.abs(master)
    pk = float(a.max()) if len(a) else 0.0
    if pk < 0.98:
        return None
    return a >= 0.999 * pk


def sanity(y: np.ndarray, sr: int) -> dict:
    """Is this sample a sound or an artifact? DC share (energy under 20 Hz), share above 20 kHz,
    crest factor (peak over RMS) and flat clipped tops. `reject` = an artifact, `flags` = doubts."""
    y = np.asarray(y, np.float64)
    if len(y) < 64 or not np.any(y):
        return {"reject": "silent", "flags": []}
    S = np.abs(np.fft.rfft(y * np.hanning(len(y)), max(4096, 1 << int(np.ceil(np.log2(len(y))))))) ** 2
    f = np.fft.rfftfreq(2 * (len(S) - 1), 1 / sr)
    tot = float(S.sum()) + 1e-20
    dc = float(S[f < 20].sum() / tot)
    hf = float(S[f > 20000].sum() / tot)
    rms = float(np.sqrt(np.mean(y ** 2)))
    crest = float(20 * np.log10(np.abs(y).max() / (rms + 1e-12)))
    ft = flat_top(y)
    out = {"dc_share": r(dc, 3), "above_20k_share": r(hf, 3), "crest_db": r(crest, 1), "flat_top": r(ft, 3),
           "mean": r(float(y.mean()) / (np.abs(y).max() or 1), 3), "flags": [], "reject": None}
    if dc > 0.5:
        out["reject"] = f"{dc:.0%} of its energy is under 20 Hz: a DC offset / drift, not a sound"
    elif hf > 0.5:
        out["reject"] = f"{hf:.0%} of its energy is above 20 kHz: converter / Nyquist junk, not a sound"
    elif crest < 3 and ft > 0.5:
        out["reject"] = f"a flat block (crest {crest:.1f} dB, {ft:.0%} of samples on a clipped top), not a hit"
    if dc > 0.1:
        out["flags"].append(f"{dc:.0%} of its energy under 20 Hz")
    if hf > 0.1:
        out["flags"].append(f"{hf:.0%} of its energy above 20 kHz")
    if ft > FLAT_TOP_MAX:
        out["flags"].append(f"{ft:.0%} of samples on a flat clipped top")
    if crest < 2.5:  # under a sine's 3 dB: square-like, the shape a clipper leaves
        out["flags"].append(f"crest factor {crest:.1f} dB (squarer than a sine: clipped)")
    return out


# =========================================================================================== sources

def sources(out: Path, track: dict) -> tuple[str, dict[str, Path]]:
    """(kind, {stem name: wav}) to inventory. Songs: the Demucs stems that actually play. Sound
    effects: the BandIt parts that hold >= 15% of the energy, else the whole clip."""
    work = out / "work"
    if track.get("kind") == "sfx":
        split = (track.get("stems") or {}).get("split") or {}
        parts = {k: work / "bandit" / f"{k}.wav" for k, v in split.items()
                 if (v or {}).get("share", 0) >= 0.15 and (work / "bandit" / f"{k}.wav").exists()}
        if len(parts) <= 1:  # one part holds it all: that IS the clip
            return "sfx", {"clip": work / "master.wav"}
        return "sfx", parts
    pres = (track.get("stems") or {}).get("presence") or {}
    files = (track.get("stems") or {}).get("files") or {}
    got = {}
    for name, rel in files.items():
        p = out / rel
        pr = pres.get(name) or {}
        if p.exists() and pr.get("share_db", 0) > -30 and pr.get("bars_on", 1) >= 0.03:
            got[name] = p
    return "song", got


# =========================================================================================== features

class Stem:
    """Frame features of one stem at AR, computed once."""

    def __init__(self, name: str, y22: np.ndarray, tonal: bool, low_aux: np.ndarray | None = None):
        """low_aux: a second stem whose low band counts as this stem's (a hardstyle kick that
        separation split between drums and bass is one sound: its low share is measured on both)."""
        import librosa
        self.name, self.y, self.tonal = name, y22.astype(np.float32), tonal
        S = np.abs(librosa.stft(self.y, n_fft=NFFT, hop_length=HOP)).astype(np.float32)
        P = S ** 2
        f = librosa.fft_frequencies(sr=AR, n_fft=NFFT)
        tot = P.sum(axis=0) + 1e-12
        self.pow = tot
        self.db = 10 * np.log10(tot / NFFT + 1e-12)
        self.cen = (f[:, None] * P).sum(axis=0) / tot
        self.flat = np.exp(np.mean(np.log(P + 1e-12), axis=0)) / (P.mean(axis=0) + 1e-12)
        lowp = P[f < 150].sum(axis=0)
        self.low = lowp / tot
        if low_aux is not None:
            Pa = np.abs(librosa.stft(low_aux.astype(np.float32), n_fft=NFFT, hop_length=HOP))[:, : P.shape[1]] ** 2
            la = np.zeros_like(tot)
            la[: Pa.shape[1]] = Pa[f < 150].sum(axis=0)
            self.low = (lowp + la) / (tot + la)
            lowp = lowp + la
        self.high = P[f > 5000].sum(axis=0) / tot
        # band levels (dB): which band JUMPS at an onset says which drum voice starts there
        self.band_db = {"low": 10 * np.log10(lowp + 1e-10),
                        "mid": 10 * np.log10(P[(f >= 300) & (f < 5000)].sum(axis=0) + 1e-10),
                        "high": 10 * np.log10(P[f >= 5000].sum(axis=0) + 1e-10)}
        self.prange = PITCH_RANGE.get(name, (35.0, 1600.0))
        mel = librosa.filters.mel(sr=AR, n_fft=NFFT, n_mels=40, fmin=30, fmax=AR / 2)
        self.mel = 10 * np.log10(mel @ P + 1e-10)           # (40, F)
        self.f0 = None
        if tonal:
            lo, hi = PITCH_RANGE.get(name, (40.0, 1600.0))
            self.f0 = librosa.yin(self.y, fmin=lo, fmax=hi, sr=AR, frame_length=2048, hop_length=HOP)
            self.f0[(self.f0 <= lo * 1.02) | (self.f0 >= hi * 0.98)] = np.nan
        self.F = P.shape[1]
        self.ref_db = float(np.percentile(self.db, 99.5)) if self.F else -120.0


def _t2f(t):
    return int(round(t * AR / HOP))


def detect(st: Stem) -> list[tuple[float, float]]:
    """Onsets -> (start, end) spans. End = next onset, a 35 dB fall from the event's peak, or 2 s."""
    import librosa
    wait = 3 if st.name in ("drums", "clip", "effects") else 5
    env = librosa.onset.onset_strength(y=st.y, sr=AR, hop_length=HOP)
    # raw envelope, delta from its own p99 (as notes.drums): librosa's normalize=True + delta 0.07
    # kept only the loudest hits and lost the off-beat hats under a hardstyle kick
    on = librosa.onset.onset_detect(onset_envelope=env, sr=AR, hop_length=HOP, backtrack=True, wait=wait,
                                    delta=0.07 * float(np.percentile(env, 99)), normalize=False)
    out = []
    bounds = list(on) + [st.F]
    cap = _t2f(2.0)
    for a, b in zip(bounds[:-1], bounds[1:]):
        b = min(b, a + cap, st.F)
        if b - a < 2:
            continue
        seg = st.db[a:b]
        pk = int(np.argmax(seg[: max(2, min(len(seg), _t2f(0.12)))]))
        if seg[pk] < st.ref_db - 35:
            continue
        below = np.where(seg[pk:] < seg[pk] - 35)[0]
        e = a + pk + (int(below[0]) if len(below) else len(seg) - pk)
        out.append((a * HOP / AR, max(e, a + 2) * HOP / AR))
    return out


def _attack_ms(y, t):
    a = max(0, int((t - 0.005) * AR))
    seg = np.abs(y[a: a + int(0.15 * AR)])
    if len(seg) < 32:
        return 1.0
    from scipy.ndimage import maximum_filter1d
    env = maximum_filter1d(seg, int(0.002 * AR))
    pk = int(np.argmax(env))
    above = np.where(env[: pk + 1] >= 0.1 * env[pk])[0]
    return max(0.2, (pk - (above[0] if len(above) else 0)) / AR * 1000)


def _periodicity(y, t, dur, prange=(35.0, 1600.0)):
    """(f0 Hz, periodicity 0-1) from a normalised autocorrelation of the body of the event."""
    a = int((t + min(0.02, dur * 0.2)) * AR)
    n = int(min(max(dur * 0.8, 0.04), 0.15) * AR)
    x = y[a:a + n].astype(np.float64)
    if len(x) < 256 or not np.any(x):
        return None, 0.0
    x = x - x.mean()
    m = 1 << int(np.ceil(np.log2(2 * len(x))))
    X = np.fft.rfft(x * np.hanning(len(x)), m)
    ac = np.fft.irfft(np.abs(X) ** 2)[: len(x)]
    if ac[0] <= 0:
        return None, 0.0
    ac = ac / ac[0]
    lo, hi = int(AR / prange[1]), min(len(ac) - 1, int(AR / prange[0]))
    if hi <= lo + 2:
        return None, 0.0
    seg = ac[lo:hi]
    # the highest LOCAL maximum: a dull sound's autocorrelation just falls from lag 0, which is not a pitch
    pk = np.where((seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:]))[0] + 1
    if not len(pk):
        return None, 0.0
    j = int(pk[np.argmax(seg[pk])])
    return AR / (lo + j), float(max(0.0, seg[j]))


def _harmonic_density(y, t, dur, f0):
    """Share of the first harmonics (up to 40 or 8 kHz) within 30 dB of the strongest one. A clean
    sine scores ~0, a saw ~0.5+, a hard-clipped / distorted tone close to 1."""
    if not f0:
        return 0.0
    a = int((t + min(0.02, dur * 0.2)) * AR)
    n = int(min(max(dur * 0.8, 0.05), 0.19) * AR)
    x = y[a:a + n].astype(np.float64)
    if len(x) < 512:
        return 0.0
    m = 8192
    S = np.abs(np.fft.rfft(x * np.hanning(len(x)), m))
    fr = np.fft.rfftfreq(m, 1 / AR)
    K = int(min(40, 8000 / f0))
    if K < 3:
        return 0.0
    amps = []
    for k in range(1, K + 1):
        w = (fr > k * f0 * 0.97) & (fr < k * f0 * 1.03)
        amps.append(S[w].max() if w.any() else 0.0)
    amps = 20 * np.log10(np.array(amps) + 1e-12)
    return float(np.mean(amps[1:] > amps.max() - 30))


def features(st: Stem, spans: list[tuple[float, float]]) -> list[dict]:
    evs = []
    for t0, t1 in spans:
        a, b = _t2f(t0), max(_t2f(t1), _t2f(t0) + 1)
        b = min(b, st.F)
        if b <= a:
            continue
        w = st.pow[a:b] + 1e-12
        dur = t1 - t0
        head = slice(a, min(b, a + _t2f(0.14)))
        shape = st.mel[:, head].mean(axis=1)
        shape = shape - shape.max()
        lv = st.db[a:b]
        pk = int(np.argmax(lv[: max(1, min(len(lv), _t2f(0.12)))]))
        tail = lv[pk:]
        decay = 0.0
        if len(tail) >= 3:
            tt = np.arange(len(tail)) * HOP / AR
            decay = float(-np.polyfit(tt, tail, 1)[0])        # dB per second, + = falling
        cen = st.cen[a:b]
        lc = np.log2(np.maximum(cen, 20))
        slope = float(np.polyfit(np.arange(len(lc)) * HOP / AR, lc, 1, w=np.sqrt(w))[0]) if len(lc) >= 4 else 0.0
        # where the event's level peaks within it (a reverse bass swells to the end)
        peak_pos = float(np.argmax(lv) / max(1, len(lv) - 1)) if len(lv) > 3 else 0.0
        f0, per = _periodicity(st.y, t0, dur, st.prange)
        rise = {}
        tot = float(10 * np.log10(st.pow[a:min(st.F, a + 4)].max() + 1e-10))
        for k, bd in st.band_db.items():   # band jump at the onset: peak 0-46 ms after vs the dip 46 ms before
            post = float(bd[a:min(st.F, a + 4)].max())
            pre = float(bd[max(0, a - 4):a + 1].min()) if a > 1 else post - 30  # min: the dip right before a hit
            # a band that stays 20 dB under the whole hit did not start anything (rising out of silence
            # is not a hit); cap at 40 dB so digital silence before does not dominate
            rise[k] = float(np.clip(post - pre, -20, 40)) if post > tot - 20 else 0.0
        move = 0.0
        if st.f0 is not None:
            fz = st.f0[a:b]
            good = fz[np.isfinite(fz)]
            if len(good) >= 3:
                f0 = float(np.median(good))
                st_ = 12 * np.log2(good / f0)
                st_ = (st_ + 6) % 12 - 6          # fold octave jumps (a tracker error, not a glide)
                move = float(np.std(st_))
        evs.append({
            "start": t0, "end": t1, "dur": dur, "shape": shape, "peak_db": float(lv.max()),
            "attack_ms": _attack_ms(st.y, t0), "decay_db_s": decay,
            "centroid": float(np.sum(cen * w) / np.sum(w)), "cen_slope": slope,
            "flat": float(np.sum(st.flat[a:b] * w) / np.sum(w)),
            "low": float(np.sum(st.low[a:b] * w) / np.sum(w)), "high": float(np.sum(st.high[a:b] * w) / np.sum(w)),
            "f0": f0, "periodicity": per, "pitch_move_st": move,
            "density": _harmonic_density(st.y, t0, dur, f0) if (f0 and per > 0.3) else 0.0,
            "peak_pos": peak_pos, "low_rise": rise["low"], "mid_rise": rise["mid"], "high_rise": rise["high"],
        })
    return evs


def _matrix(evs: list[dict], tonal: bool) -> np.ndarray:
    def z(v, floor):
        """z-score, but never divide by less than `floor` (a difference too small to hear): identical
        hits must not be split by blowing their measurement noise up to unit variance."""
        v = np.asarray(v, float)
        return (v - v.mean()) / max(float(v.std()), floor)
    col = lambda k: [e[k] for e in evs]
    la = np.log(np.maximum(col("attack_ms"), 0.2))
    ld = np.log(np.maximum(col("dur"), 0.01))
    lc = np.log2(np.maximum(col("centroid"), 20))
    if tonal:
        f0 = np.array([e["f0"] or 100.0 for e in evs])
        cols = [(z(la, 0.3), 1.2), (z(ld, 0.3), 1.0), (z(col("periodicity"), 0.08), 1.0), (z(col("density"), 0.08), 1.5),
                (z(col("flat"), 0.02), 1.0), (z(lc - np.log2(f0), 0.15), 1.2), (z(col("pitch_move_st"), 0.3), 1.2),
                (z(col("cen_slope"), 0.3), 0.8), (z(np.log2(f0), 0.25), 1.0), (z(col("peak_pos"), 0.1), 0.6)]
        X = np.column_stack([c * w for c, w in cols])
        sh = np.array([e["shape"][::4] for e in evs]) / 10.0   # coarse spectral shape, light weight
        return np.hstack([X, sh * 0.5])
    clip = lambda k: np.clip(col(k), -10, 30)
    cols = [(z(lc, 0.15), 1.5), (z(col("flat"), 0.02), 1.0), (z(la, 0.3), 0.8), (z(col("decay_db_s"), 15), 0.8),
            (z(ld, 0.3), 0.6), (z(col("low"), 0.05), 1.0), (z(col("high"), 0.05), 1.2), (z(clip("low_rise"), 3), 1.5),
            (z(clip("mid_rise"), 3), 1.0), (z(clip("high_rise"), 3), 1.0)]
    X = np.column_stack([c * w for c, w in cols])
    sh = np.array([e["shape"] for e in evs]) / 8.0
    return np.hstack([X, sh])


def cluster(evs: list[dict], tonal: bool, threshold: float = 0.75, max_fit: int = 1500) -> np.ndarray:
    """Ward agglomerative clustering, cut top-down: a merge stays split while the two halves'
    centroids are >= `threshold` apart (RMS per feature, in z units) and both halves hold >= MIN_HITS
    events. (Ward's raw merge height grows with cluster size; the centroid distance does not, so one
    threshold works for a 30-event and a 1500-event stem.) At most `max_fit` events (an even
    subsample) build the tree; the rest join the nearest centroid. Returns a label per event."""
    from scipy.cluster.hierarchy import linkage
    n = len(evs)
    if n < 2 * MIN_HITS:
        return np.zeros(n, int)
    X = _matrix(evs, tonal)
    idx = np.arange(n) if n <= max_fit else np.linspace(0, n - 1, max_fit).astype(int)
    Xf = X[idx]
    m = len(Xf)
    Z = linkage(Xf, method="ward")
    size = lambda i: 1 if i < m else int(Z[int(i) - m, 3])
    root = 2 * m - 2

    def leaves(i):
        got, st = [], [i]
        while st:
            k = st.pop()
            if k < m:
                got.append(k)
            else:
                st += [int(Z[k - m, 0]), int(Z[k - m, 1])]
        return got

    groups, stack = [], [root]
    while stack:
        i = stack.pop()
        if i < m:
            groups.append([i])
            continue
        a, b, h = int(Z[i - m, 0]), int(Z[i - m, 1]), float(Z[i - m, 2])
        n1, n2 = size(a), size(b)
        dc = h / np.sqrt(2 * n1 * n2 / (n1 + n2)) / np.sqrt(X.shape[1])
        if dc >= threshold and min(n1, n2) >= MIN_HITS:
            stack += [a, b]
        else:
            groups.append(leaves(i))
    lab = np.zeros(m, int)
    for j, g in enumerate(groups):
        lab[g] = j
    if n == m:
        return lab
    cent = np.array([Xf[lab == j].mean(axis=0) for j in range(len(groups))])
    return np.argmin(((X[:, None, :] - cent[None]) ** 2).sum(-1), axis=1)


# =========================================================================================== naming

def _med(evs, k):
    v = [e[k] for e in evs if e[k] is not None]
    return float(np.median(v)) if v else None


def summarize(evs: list[dict]) -> dict:
    keys = ["dur", "attack_ms", "decay_db_s", "centroid", "cen_slope", "flat", "low", "high", "periodicity",
            "pitch_move_st", "density", "peak_pos", "peak_db", "low_rise", "mid_rise", "high_rise"]
    s = {k: _med(evs, k) for k in keys}
    f0s = [e["f0"] for e in evs if e["f0"] and e["periodicity"] > 0.4]
    s["f0"] = float(np.median(f0s)) if f0s else None
    s["tonal_share"] = float(np.mean([e["periodicity"] > 0.5 for e in evs]))
    return s


def name_role(stem: str, s: dict, ctx: dict) -> tuple[str, str, str]:
    """(role, label with ~, why). Every word comes from a measured number in `s`."""
    num = lambda k, f="{:.2f}": f.format(s[k]) if s.get(k) is not None else "?"
    if stem in ("clip", "effects"):
        # a sound effect is described, never cast as a drum kit: "a noisy 80 ms burst", not "a clap"
        dur = f"{s['dur'] * 1000:.0f} ms"
        if s["low"] >= 0.5:
            return "sfx-thump", "low thump~", f"{num('low', '{:.0%}')} of its energy below 150 Hz, {dur}"
        if s["periodicity"] >= 0.6 and s["flat"] < 0.05:
            return "sfx-tonal", f"tonal hit~ (~{hz_note(s['f0']) or '?'})", f"pitched (periodicity {num('periodicity')}), {dur}"
        if s["dur"] < 0.06:
            return "sfx-click", "click~", f"very short ({dur}), centroid {num('centroid', '{:.0f}')} Hz"
        return "sfx-noise", "noisy burst~", (f"broadband (flatness {num('flat', '{:.2f}')}), centroid "
                                             f"{num('centroid', '{:.0f}')} Hz, {dur}, decays {num('decay_db_s', '{:.0f}')} dB/s")
    if stem == "drums":
        ks = ctx.get("kick_share") or 0.0
        if s["low"] >= 0.3 and ((s["low_rise"] or 0) >= 6 or ks >= 0.6):
            ev = (f"the low band (< 150 Hz) jumps {num('low_rise', '{:.0f}')} dB at each hit" if (s["low_rise"] or 0) >= 6
                  else f"{ks:.0%} of its hits sit on the drum reader's kick hits")
            return "kick", "kick~", (ev + f"; {num('low', '{:.0%}')} of the energy is below 150 Hz" + (
                " (the bass stem's low end counted with it: separation split the kick)" if ctx.get("low_aux") else ""))
        lr, mr, hr = (s["low_rise"] or 0), (s["mid_rise"] or 0), (s["high_rise"] or 0)
        if s["high"] >= 0.45 or (hr >= 6 and hr > mr + 3 and lr < 3):
            if s["dur"] > 0.35 and s["decay_db_s"] < 60:
                return "ride-crash", "ride / crash~", f"{num('high', '{:.0%}')} above 5 kHz, rings {num('dur', '{:.2f}')} s"
            return "hat", "hat~", (f"the band above 5 kHz jumps {num('high_rise', '{:.0f}')} dB at each hit (low band "
                                   f"{num('low_rise', '{:.0f}')} dB); {num('dur', '{:.2f}')} s long")
        if mr >= 6 and lr < 6 and (600 <= s["centroid"] <= 6000 or s["flat"] >= 0.05):
            return "snare-clap", "snare / clap~", (f"broadband noise burst (flatness {num('flat', '{:.3f}')}), centroid "
                                                   f"{num('centroid', '{:.0f}')} Hz, mid band jumps {num('mid_rise', '{:.0f}')} dB")
        if s["periodicity"] >= 0.6 and s["centroid"] < 900 and s["flat"] < 0.02 and s["f0"] and 60 <= s["f0"] <= 500:
            return "tom", "tom~", f"pitched (periodicity {num('periodicity')}) at ~{num('f0', '{:.0f}')} Hz, centroid {num('centroid', '{:.0f}')} Hz"
        return "perc", "percussion~", f"centroid {num('centroid', '{:.0f}')} Hz, {num('dur', '{:.2f}')} s"
    if stem == "bass":
        kick_share = ctx.get("kick_share", 0.0)
        tail = ctx.get("kick_tail_hz")
        if kick_share >= 0.6:
            why = f"{kick_share:.0%} of its notes start right after a kick (within 120 ms)"
            if s["f0"] and tail and abs(12 * np.log2(s["f0"] / tail)) < 1.0:
                why += f"; its pitch {hz_note(s['f0'])} is the kick's tail note ({hz_note(tail)}): this is the kick's own low end, split into the bass stem"
            return "pitched kick tail", "pitched kick tail~", why
        # the low-end evidence (analyse fills it when the track has a beat grid): on the beat? pitch drop?
        # does the bass stem duck on each beat and swell into the next (a sidechain pump)?
        ob, dsh, dst = ctx.get("on_beat"), ctx.get("drop_share"), ctx.get("drop_st")
        pump = ctx.get("pump") or {}
        facts = []
        if ob is not None:
            facts.append(f"{ob:.0%} of its notes start on a beat (+-40 ms)")
        if dsh is not None:
            facts.append(f"{dsh:.0%} of the {ctx.get('drop_n', '?')} with a measurable pitch open with a drop of 3+ semitones"
                         + (f" (median {dst:+.1f} st)" if dst is not None else ""))
        tail = ("; " + ", ".join(facts)) if facts else ""
        if ob is not None and dsh is not None and dst is not None and ob >= 0.5 and dsh >= 0.5 and dst >= 3:
            dist = "distorted " if (s.get("density") or 0) >= 0.5 else ""
            return "kick-bass", f"{dist}kick-bass~ (808-style)", (
                f"its notes land on the beat and open with a pitch drop: a kick with a long pitched tail, played as the "
                f"bass ({hz_note(s['f0']) or '?'}, harmonic density {num('density')}){tail}")
        if s["peak_pos"] >= 0.6 and s["dur"] > 0.12 and ctx.get("ends_on_kick", 0) >= 0.5:
            return "reverse bass", "reverse bass~", (f"level peaks {num('peak_pos', '{:.0%}')} of the way through each note "
                                                     f"and {ctx['ends_on_kick']:.0%} of them end on a kick: it swells into the next kick{tail}")
        if pump.get("pump_db", 0) >= 10 and pump.get("peak_at", 0) >= 0.6 and (pump.get("dip_at", 1) <= 0.25 or pump.get("dip_at", 0) >= 0.95):
            return "reverse bass", "reverse / pumping bass~", (
                f"where it plays most ({pump['where']}) the bass stem dips {pump['pump_db']:.0f} dB on every beat and swells "
                f"back to its peak {pump['peak_at']:.0%} of the way to the next beat: a sidechain pump / reverse-bass shape "
                f"(notes around {hz_note(s['f0']) or '?'}, harmonic density {num('density')}){tail}")
        if s["f0"] and s["f0"] < 90 and s["density"] < 0.25:
            return "sub bass", "sub bass~", f"notes around {hz_note(s['f0'])}, few harmonics (density {num('density')}): sine-like{tail}"
        return "bass", "bass~", f"notes around {hz_note(s['f0']) or '?'}, harmonic density {num('density')}{tail}"
    if stem in ("vocals", "speech"):
        return "vocal", "vocal~", f"the vocal stem: {num('dur', '{:.2f}')} s syllables / phrases, periodicity {num('periodicity')}"
    if stem in ("guitar", "piano"):
        # The 6-stem separator has a guitar and a piano bin but no synth bin, so synths get filed
        # there. A plucked or strummed string and a struck piano note DECAY; a sound that holds
        # (under 5 dB/s of decay) is a synth however it was filed. Name it by its sound.
        if (s.get("decay_db_s") or 0) < 5:
            role, label, why = name_role("other", s, ctx)
            return (role, label.replace("~", f"~ (filed under the separator's '{stem}' bin)"),
                    why + f"; it holds instead of decaying ({num('decay_db_s', '{:.0f}')} dB/s), so it is a synth, "
                          f"not a real {stem}")
        role = "guitar" if stem == "guitar" else "piano/keys"
        art = "plucked / picked" if s["attack_ms"] < 15 and s["decay_db_s"] > 20 else "strummed / held"
        return role, f"{role}~ ({art})", f"{art}: attack {num('attack_ms', '{:.0f}')} ms, decay {num('decay_db_s', '{:.0f}')} dB/s"
    # 'other' (synths, FX) and sfx music/speech
    if s["flat"] > 0.15 and s["attack_ms"] < 12 and s["dur"] > 0.4 and s["low"] > 0.2:
        return "impact", "impact~", f"noisy (flatness {num('flat', '{:.2f}')}), instant attack, {num('dur', '{:.1f}')} s boom"
    if s["density"] >= 0.6 and (s["pitch_move_st"] >= 0.6 or abs(s["cen_slope"]) >= 1.5):
        return "screech", "distorted moving lead (screech)~", (f"heavily distorted (harmonic density {num('density')}) and moving "
                                        f"(pitch wobble {num('pitch_move_st', '{:.1f}')} st, centroid slope {num('cen_slope', '{:.1f}')} oct/s)")
    if s["dur"] >= 0.8 and s["attack_ms"] >= 40:
        return "pad", "pad~", f"long ({num('dur', '{:.1f}')} s) with a slow attack ({num('attack_ms', '{:.0f}')} ms)"
    if s["periodicity"] < 0.35 and s["flat"] > 0.05:
        return "FX", "FX / texture~", f"mostly unpitched (periodicity {num('periodicity')}, flatness {num('flat', '{:.2f}')})"
    if s["attack_ms"] <= 15 and s["dur"] <= 0.35:
        if s["decay_db_s"] >= 60:
            return "pluck", "pluck~", f"fast attack ({num('attack_ms', '{:.0f}')} ms), decays {num('decay_db_s', '{:.0f}')} dB/s"
        return "stab", "stab~", f"short ({num('dur', '{:.2f}')} s), fast attack, cut off rather than decaying"
    if s["density"] >= 0.6:  # distorted but not moving: a driven lead / stab, not a screech
        return "lead", "distorted lead~", (f"pitched (periodicity {num('periodicity')}), {num('dur', '{:.2f}')} s notes, heavily "
                                           f"distorted (harmonic density {num('density')}) but steady (pitch wobble "
                                           f"{num('pitch_move_st', '{:.1f}')} st, centroid slope {num('cen_slope', '{:.1f}')} oct/s)")
    return "lead", "lead~", f"pitched (periodicity {num('periodicity')}), {num('dur', '{:.2f}')} s notes, harmonic density {num('density')}"


SYNTH_FOR = {"kick": "kick", "tom": "kick", "pitched kick tail": "kick", "kick-bass": "kick", "impact": "kick", "snare-clap": "snare",
             "perc": "snare", "sfx-noise": "snare", "sfx-click": "hat", "sfx-thump": "kick", "sfx-tonal": "tonal", "FX": "snare", "hat": "hat", "ride-crash": "hat", "riser-FX": "riser",
             "sub bass": "tonal", "bass": "tonal", "reverse bass": "tonal", "lead": "tonal", "screech": "tonal",
             "pluck": "tonal", "stab": "tonal", "pad": "tonal", "guitar": "tonal", "piano/keys": "tonal"}


# =========================================================================================== risers

def risers(st: Stem, track: dict) -> list[tuple[float, float, dict]]:
    """Rising sweeps that end on a section start: over the last 1/2/4/8 bars before each boundary,
    the centroid climbs >= 0.8 octave with a strong correlation (r >= 0.7) and the level holds."""
    bpm = (track.get("rhythm") or {}).get("bpm") or 0
    if not bpm or st.F < 10:
        return []
    bar = 4 * 60.0 / bpm
    out = []
    for sec in (track.get("sections") or [])[1:]:
        b = sec["start"]
        best = None
        for nb in (1, 2, 4, 8):
            a = b - nb * bar
            if a < 0:
                continue
            fa, fb = _t2f(a), _t2f(b)
            if fb - fa < 8 or fb > st.F:
                continue
            lv = st.db[fa:fb]
            if np.median(lv) < st.ref_db - 40:
                continue
            c = np.log2(np.maximum(st.cen[fa:fb], 20))
            k = max(3, (fb - fa) // 12)
            cs = np.convolve(c, np.ones(k) / k, mode="valid")
            if len(cs) < 6:
                continue
            q = len(cs) // 4
            rise = float(np.median(cs[-q:]) - np.median(cs[:q]))
            rr = float(np.corrcoef(np.arange(len(cs)), cs)[0, 1])
            lq = len(lv) // 4
            hold = float(np.median(lv[-lq:]) - np.median(lv[:lq]))
            if rise >= 0.8 and rr >= 0.7 and hold > -3:
                sc = rise * rr
                if best is None or sc > best[2]["score"]:
                    best = (a, b, {"rise_oct": r(rise, 2), "r": r(rr, 2), "level_change_db": r(hold, 1), "bars": nb,
                                   "score": sc, "flat": float(np.median(st.flat[fa:fb])), "section": sec["id"]})
        if best:
            out.append(best)
    return out


# =========================================================================================== extraction

def _isolation(hits, L, stems: dict[str, Stem], own: str, onsets_own: np.ndarray, peak_ref: float):
    """Per hit 0..1: own-stem share of all stems' energy over the hit, x no overlapping onset of its
    own stem, x not too quiet, x little left-over sound just before it."""
    others = [s for n, s in stems.items() if n != own]
    me = stems[own]
    out = []
    for t in hits:
        a, b = _t2f(t), min(me.F, _t2f(t + L))
        if b <= a:
            out.append(0.0)
            continue
        e_me = float(me.pow[a:b].sum())
        e_ot = sum(float(o.pow[a:min(o.F, b)].sum()) for o in others)
        share = e_me / (e_me + e_ot + 1e-12)
        j = np.searchsorted(onsets_own, t + 0.03)
        gap = (onsets_own[j] - t) if j < len(onsets_own) else L
        overlap = float(np.clip(1 - gap / L, 0, 1))
        pk = float(me.db[a:min(b, a + _t2f(0.1))].max())
        loud = float(np.clip(1 + (pk - peak_ref) / 12, 0, 1))
        pre = me.db[max(0, a - 3):a]
        clean_pre = float(np.clip((pk - (pre.max() if len(pre) else -120)) / 20, 0, 1))
        out.append(share * (1 - 0.8 * overlap) * loud * (0.5 + 0.5 * clean_pre))
    return np.array(out)


def _trim(y: np.ndarray, sr: int, floor_db: float = 45.0, new_hit_after_ms: float = 50.0) -> np.ndarray:
    """Cut the tail where the level falls 45 dB under the hit's own peak (or back into the background
    it sat on), or where a new hit starts (level jumps 6 dB over its running minimum), with a 10 ms
    fade. The hit's own peak is looked for in the first 80 ms only: a louder hit later in the window
    is the NEXT hit, not this one."""
    hop = int(0.005 * sr)
    n = len(y) // hop
    if n < 4:
        return y
    env = 20 * np.log10(np.sqrt(np.mean(y[: n * hop].reshape(n, hop) ** 2, axis=1)) + 1e-9)
    pk = int(np.argmax(env[: max(2, min(n, int(0.08 / 0.005)))]))
    end = n
    # the background the hit sits on: what was there just before the attack (+3 dB), when that is
    # clearly quieter than the hit (a kick landing on the previous kick's tail has no quiet background)
    bg = float(np.median(env[: max(1, min(pk, 2))])) + 3 if pk >= 1 else -120.0
    if bg > env[pk] - 20:
        bg = -120.0
    below = env[pk:] < max(env[pk] - floor_db, bg)
    gone = np.where(below[:-2] & below[1:-1] & below[2:])[0]    # under the floor for 15 ms: the hit is over
    if len(gone):
        end = pk + int(gone[0]) + 1
    run_min = np.minimum.accumulate(env[pk:])
    late = np.arange(n - pk) >= int(new_hit_after_ms / 5)   # a new hit: 10 dB over the running minimum, loud
    jump = np.where(late & (env[pk:] - run_min > 10) & (env[pk:] > env[pk] - 20))[0]
    if len(jump):
        end = min(end, pk + int(jump[0]))
    return _fade(y[: max(end * hop, int(0.03 * sr))], sr)


def _lead(y: np.ndarray, sr: int) -> np.ndarray:
    """Start 2 ms before the attack (first sample above -40 dB of the peak), so a sampler fires on time."""
    pk = np.abs(y).max()
    if pk <= 0:
        return y
    i = int(np.argmax(np.abs(y) > pk * 0.01))
    return y[max(0, i - int(0.002 * sr)):]


def _fade(y: np.ndarray, sr: int) -> np.ndarray:
    out = y.copy()
    f = min(len(out) // 4, int(0.01 * sr))
    if f > 1:
        out[-f:] *= np.linspace(1, 0, f)
    return out


def extract(y44: np.ndarray, hits: list[float], iso: np.ndarray, L: float, trim: bool = True,
            new_hit_after_ms: float = 50.0, yc: np.ndarray | None = None, clip: np.ndarray | None = None) -> dict:
    """sample.wav = the median of the hits that repeat the same recording, aligned on their attacks;
    best_hit.wav = the cleanest hit, raw.

    Among the cleanest hits (isolation), every pair is cross-correlated over its first 200 ms (+-30
    ms lag) on `yc`, the 40 Hz - 16 kHz band of the source (a DC offset or Nyquist junk would make
    any two windows look alike). The MEDOID is the hit that the most others match (r >= 0.6): a drum
    machine or a sampled one-shot replays one recording, so those hits line up almost perfectly, and
    different notes / layered hits / mis-detections do not. When >= 3 hits match AND their windows
    are not dominated by flat clipped tops (two clipped walls look alike whatever was clipped),
    sample.wav is their level-matched median (bleed from other stems averages out); otherwise the
    cleanest single hit. `clip`: the master's clipped-sample mask, to report how clipped the hit
    windows are."""
    if yc is None:
        yc = _bandlimit(y44, SR)
    order = [int(i) for i in np.argsort(-iso)]
    pre = int(0.012 * SR)   # 12 ms before the onset (the background level for the trim); cut to 3 ms below
    n = int(L * SR)
    ml = int(0.03 * SR)     # backtracked onsets wander by a few 10s of ms: align over +-30 ms

    def cut(t, lag=ml):
        a = int(t * SR) - pre - ml + lag
        if a < 0 or a + n + 2 * ml > len(y44):
            return None
        return y44[a:a + n].astype(np.float64)

    order = [i for i in order if iso[i] > 0 and cut(hits[i]) is not None]
    if not order:
        return {}
    best_i = order[0]
    # candidates: the cleanest hits, plus an even spread over the rest (in a busy drop every hit has
    # bleed, but 20 of them replaying one recording still beat one clean outlier)
    rest = order[MAX_STACK + 8:]
    pool = order[:MAX_STACK + 8] + [rest[int(j)] for j in np.linspace(0, len(rest) - 1, min(len(rest), 32))]
    pool = list(dict.fromkeys(pool))
    nb = min(n, int(0.2 * SR))
    W = np.array([yc[int(hits[i] * SR) - pre - ml: int(hits[i] * SR) - pre - ml + nb + 2 * ml].astype(np.float64)
                  for i in pool])                                      # (k, nb + 2ml): each hit +-30 ms
    W -= W.mean(axis=1, keepdims=True)
    A = W[:, ml:ml + nb]                                               # (k, nb): each hit's own window
    k = len(pool)
    N = 1 << int(np.ceil(np.log2(nb + 2 * ml + nb)))
    FW = np.fft.rfft(W, N)
    FA = np.conj(np.fft.rfft(A, N))
    cs = np.concatenate([np.zeros((k, 1)), np.cumsum(W ** 2, axis=1)], axis=1)
    win = np.sqrt(np.maximum(cs[:, nb:nb + 2 * ml + 1] - cs[:, :2 * ml + 1], 1e-18))   # |W_j[l:l+nb]| per lag
    na = np.linalg.norm(A, axis=1) + 1e-12
    C = np.eye(k)
    LAG = np.full((k, k), ml, int)
    for i in range(k):
        xc = np.fft.irfft(FW * FA[i][None, :], N)[:, : 2 * ml + 1] / (win * na[i])
        jj = np.argmax(xc, axis=1)
        C[i] = xc[np.arange(k), jj]
        LAG[i] = jj
    C[np.arange(k), np.arange(k)] = 1.0
    friends = (C >= 0.6).sum(axis=1) - 1
    m = int(np.argmax(friends + iso[pool] / (iso[pool].max() + 1e-9) * 0.5))      # ties -> the cleaner hit
    members = [m] + [j for j in np.argsort(-C[m]) if j != m and C[m, j] >= 0.6][: MAX_STACK - 1]
    ref = cut(hits[pool[m]])
    stack = [ref] + [cut(hits[pool[j]], int(LAG[m, j])) for j in members[1:]]
    stack = [x for x in stack if x is not None]
    mc = float(np.mean([C[m, j] for j in members[1:]])) if len(members) > 1 else 0.0
    # how much of the matched windows is clipping: flat tops on the source itself, and the master's
    # clipped samples over the same windows
    wins = [(int(hits[pool[j]] * SR) - pre, int(hits[pool[j]] * SR) - pre + nb) for j in members]
    ft = float(np.median([flat_top(y44[max(0, a):b]) for a, b in wins]))
    cs = (float(np.mean(np.concatenate([clip[max(0, a):min(len(clip), b)] for a, b in wins])))
          if clip is not None and len(clip) else 0.0)
    clip_note = f"; {cs:.0%} of the master's samples in these hit windows are clipped" if cs >= 0.05 else ""
    same = len(stack) >= 3 and ft <= FLAT_TOP_MAX
    if len(stack) >= 3:
        S = np.array(stack)
        # level-match before the median so quiet and loud hits weigh the same
        S /= np.maximum(np.sqrt(np.mean(S ** 2, axis=1, keepdims=True)), 1e-9)
        sample = np.median(S, axis=0)
        if same:
            how = (f"median of {len(stack)} hits that replay the same recording ({int(friends[m])} of {k} candidate hits "
                   f"match it at r >= 0.6 on the 40 Hz-16 kHz band, mean {mc:.2f}), aligned on the attack{clip_note}")
        else:  # the likeness may be the clipper's: still a fair average of alike hits, never 'one recording'
            how = (f"median of {len(stack)} hits that look alike ({int(friends[m])} of {k} candidate hits at r >= 0.6, "
                   f"mean {mc:.2f}), but {ft:.0%} of their samples sit on flat clipped tops: clipped walls look alike "
                   f"whatever was clipped, so this is NOT proof they replay one recording{clip_note}")
    else:
        sample = cut(hits[best_i])
        how = (f"the cleanest single hit (of {k} candidate hits, no 3 replay the same recording: each one differs, "
               f"so a median would blur them){clip_note}")
    tr = (lambda x, sr: _trim(x, sr, new_hit_after_ms=new_hit_after_ms)) if trim else (lambda x, sr: _fade(x, sr))
    sample = _lead(tr(sample, SR), SR) if trim else tr(sample, SR)[pre:]
    best = _lead(tr(cut(hits[best_i]), SR), SR) if trim else tr(cut(hits[best_i]), SR)[pre:]
    raw = sample.astype(np.float64)
    norm = lambda x: (x / (np.abs(x).max() or 1) * PEAK).astype(np.float32)
    return {"sample": norm(sample), "best": norm(best), "raw": raw, "how": how, "best_t": float(hits[best_i]),
            "stacked": len(stack), "corr": r(mc, 2), "repeats": int(friends[m]), "candidates": k,
            "same_recording": bool(same), "flat_top": r(ft, 3), "clip_share": r(cs, 3)}


def clap_bursts(y: np.ndarray, sr: int) -> int:
    """Peaks in the first 45 ms of the 1 ms envelope, >= 4 ms apart and >= 3 dB prominent."""
    from scipy.signal import find_peaks
    hop = int(0.001 * sr)
    seg = y[: int(0.045 * sr)]
    n = len(seg) // hop
    if n < 6:
        return 1
    env = 20 * np.log10(np.sqrt(np.mean(seg[: n * hop].reshape(n, hop) ** 2, axis=1)) + 1e-9)
    pk, _ = find_peaks(env, prominence=4, distance=4)
    pk = [p for p in pk if env[p] > env.max() - 12]
    return max(1, len(pk))


def sample_pitch(y: np.ndarray, sr: int, prange=(30.0, 1600.0)) -> float | None:
    import librosa
    seg = y[int(0.03 * sr): int(min(len(y) / sr, 0.6) * sr)]
    if len(seg) < 4096:
        seg = y
    if len(seg) < 2048:
        return None
    lo, hi = prange
    f = librosa.yin(seg.astype(np.float32), fmin=lo, fmax=hi, sr=sr, frame_length=4096 if sr > 30000 else 2048)
    f = f[(f > lo * 1.02) & (f < hi * 0.98)]
    return float(np.median(f)) if len(f) else None


# =========================================================================================== recreation

def _decay_ms(y: np.ndarray, sr: int, band: tuple | None = None) -> float | None:
    """Fade time to -40 dB from the slope of the level after its peak (4 ms steps, the first 35 dB of
    the fall). `band`: ("low" | "high", Hz) to follow one part of the sound."""
    x = np.asarray(y, np.float64)
    if band:
        x = synth._filt(band[0], x, band[1], sr)
    hop = max(1, int(0.004 * sr))
    n = len(x) // hop
    if n < 6:
        return None
    env = 10 * np.log10(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    pk = int(np.argmax(env))
    tail = env[pk:]
    gone = np.where(tail < tail[0] - 35)[0]
    tail = tail[: int(gone[0])] if len(gone) else tail
    if len(tail) < 4:
        return None
    slope = float(np.polyfit(np.arange(len(tail)) * hop / sr, tail, 1)[0])
    return float(np.clip(40.0 / max(-slope, 1e-3) * 1000, 5.0, 4000.0))


def _spectrum(y: np.ndarray, sr: int, seconds: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    seg = np.asarray(y[: max(256, int(seconds * sr))], np.float64)
    m = 1 << 15
    return np.fft.rfftfreq(m, 1 / sr), np.abs(np.fft.rfft(seg * np.hanning(len(seg)), m)) ** 2


def _noise_band(f: np.ndarray, S: np.ndarray, lo: float) -> tuple[float, float]:
    """(centre Hz, width in octaves) of the energy above `lo`: its mean and spread on a log axis."""
    k = (f >= lo) & (S > 0)
    if not k.any() or S[k].sum() <= 0:
        return 3000.0, 2.0
    lf = np.log2(f[k])
    w = S[k] / S[k].sum()
    c = float(np.sum(w * lf))
    return float(2 ** c), float(np.clip(3.0 * np.sqrt(np.sum(w * (lf - c) ** 2)), 0.5, 4.5))


def kick_init(y: np.ndarray, sr: int) -> tuple[dict, dict]:
    """Measured starting values for the kick fit: the pitch track fitted to f1 + (f0-f1)*exp(-t/tau)
    (sweep_ms = the 90% fall time = tau * ln 10), hold/decay from the level envelope. The tail note
    is where the low end's period settles: the median of the last 40 ms of synth.low_pitch() (steps
    within 13 dB of the loudest), which also works on a 130 ms kick whose pitch is still falling at
    its end; the fit may move it only +-6%."""
    from scipy.optimize import curve_fit
    from .sound import pitch_track
    init, bounds = {}, {}
    ts, fs = pitch_track(y[: int(0.4 * sr)], sr, fmin=25.0, fmax=800.0, hop_s=0.002, win_s=0.02)
    ok = ~np.isnan(fs)
    tail = None
    ts_l, fs_l = pitch_track(y[: int(min(len(y) / sr, 0.6) * sr)], sr, fmin=25.0, fmax=300.0)
    F, W = synth.low_pitch(y[: int(0.6 * sr)], sr)
    late = F[W >= 0.05][-5:]
    if len(late) >= 3:
        tail = float(np.clip(np.median(late), 25.0, 160.0))
    else:
        m = (ts_l > min(0.1, 0.5 * len(y) / sr)) & ~np.isnan(fs_l)
        if m.sum() >= 3:
            tail = float(np.median(fs_l[m]))
    if tail:
        init["pitch_end_hz"] = tail
        bounds["pitch_end_hz"] = (tail / 1.06, tail * 1.06)   # the tail note is measured: the fit only fine-tunes it
    if ok.sum() >= 5 and tail:
        def f(t, f0, tau):
            return tail + (f0 - tail) * np.exp(-t / tau)
        try:
            (f0, tau), _ = curve_fit(f, ts[ok], fs[ok], p0=(max(fs[ok][:3].max(), tail * 2), 0.02),
                                     bounds=([tail, 0.001], [2000, 0.3]), maxfev=2000)
            init["pitch_start_hz"] = float(min(max(f0, 50), 1200))
            init["sweep_ms"] = float(min(max(tau * np.log(10) * 1000, 3), 300))
        except Exception:
            pass
    env = np.abs(y)
    from scipy.ndimage import maximum_filter1d
    env = 20 * np.log10(maximum_filter1d(env, int(0.01 * sr)) + 1e-9)
    pk = int(np.argmax(env))
    d6 = np.where(env[pk:] < env[pk] - 6)[0]
    d40 = np.where(env[pk:] < env[pk] - 40)[0]
    hold = (d6[0] if len(d6) else len(env) - pk) / sr
    end = (d40[0] if len(d40) else len(env) - pk) / sr
    init["hold_ms"] = float(min(max(hold * 1000 * 0.7, 0), 600))
    init["decay_ms"] = float(min(max((end - hold * 0.7) * 1000, 20), 2000))
    return init, bounds


def snare_init(y: np.ndarray, sr: int) -> dict:
    """Measured start for a snare / noise-hit fit: the body's note (strongest peak 90-420 Hz), where
    the noise sits and how wide (energy above 700 Hz), how loud the body is against it, both fades."""
    f, S = _spectrum(y, sr)
    lo = (f >= 90) & (f <= 420)
    init: dict = {}
    if lo.any() and S[lo].max() > 0:
        fb = float(f[lo][int(np.argmax(S[lo]))])
        init["body_hz"] = fb
        near = (f >= fb * 0.85) & (f <= fb * 1.15)
        hi = f >= 700
        if S[hi].sum() > 0:
            init["body_db"] = float(np.clip(10 * np.log10(S[near].sum() / S[hi].sum() + 1e-12) + 6, -30.0, 10.0))
    init["noise_hz"], init["noise_width_oct"] = _noise_band(f, S, 700.0)
    init["noise_hz"] = float(np.clip(init["noise_hz"], 400.0, 9000.0))
    d = _decay_ms(y, sr, ("high", 1000.0))
    if d:
        init["noise_decay_ms"] = float(np.clip(d, 20.0, 1000.0))
    d = _decay_ms(y, sr, ("low", 450.0))
    if d:
        init["body_decay_ms"] = float(np.clip(d, 10.0, 500.0))
    return init


def clap_init(y: np.ndarray, sr: int) -> dict:
    f, S = _spectrum(y, sr)
    c, w = _noise_band(f, S, 250.0)
    init = {"noise_hz": float(np.clip(c, 400.0, 7000.0)), "noise_width_oct": w}
    d = _decay_ms(y[int(0.03 * sr):], sr)
    if d:
        init["tail_decay_ms"] = float(np.clip(d, 20.0, 1500.0))
    return init


def hat_init(y: np.ndarray, sr: int) -> dict:
    """Measured start for a hat / cymbal fit: the band holding the middle 90% of its energy, its fade."""
    f, S = _spectrum(y, sr, 0.25)
    cs = np.cumsum(S) / (S.sum() or 1)
    init = {"highpass_hz": float(np.clip(f[int(np.searchsorted(cs, 0.06))], 300.0, 14000.0)),
            "lowpass_hz": float(np.clip(f[min(len(f) - 1, int(np.searchsorted(cs, 0.97)))], 3000.0, 20000.0))}
    d = _decay_ms(y, sr)
    if d:
        init["decay_ms"] = float(np.clip(d, 10.0, 2500.0))
    return init


def tonal_init(y: np.ndarray, sr: int, f0: float | None = None) -> dict:
    env = np.abs(y)
    from scipy.ndimage import maximum_filter1d
    env = maximum_filter1d(env, int(0.01 * sr))
    pk = int(np.argmax(env))
    above = np.where(env[: pk + 1] >= 0.1 * env[pk])[0]
    att = (pk - (above[0] if len(above) else 0)) / sr * 1000
    mid = env[pk + (len(env) - pk) // 3: pk + 2 * (len(env) - pk) // 3]
    sus = float(np.clip(np.median(mid) / (env[pk] or 1), 0, 1)) if len(mid) else 0.5
    S = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    f = np.fft.rfftfreq(len(y), 1 / sr)
    cen = float((f * S).sum() / (S.sum() or 1))
    out = {"attack_ms": float(min(max(att, 0.5), 1500)), "sustain": sus, "cutoff_hz": float(min(max(cen * 3, 200), 16000))}
    # gate: where the note is let go = the last moment the level is within 9 dB of its peak, when the
    # sound then goes on for 40+ ms more (else it is held to the end: gate 0)
    held = np.where(env >= env[pk] * 10 ** (-9 / 20))[0]
    if len(held) and (len(env) - held[-1]) / sr >= 0.04:
        out["gate_ms"] = float(min(held[-1] / sr * 1000, 4000.0))
        rest = env[held[-1] + int(0.03 * sr):]          # what rings on 30 ms after the note is let go
        if len(rest):
            out["tail_db"] = float(np.clip(20 * np.log10(np.median(rest) / (env[pk] or 1) + 1e-9), -60.0, 0.0))
            out["sustain"] = float(np.clip(np.median(env[pk:held[-1] + 1]) / (env[pk] or 1), 0, 1))
    if f0:  # unison spread: how wide the upper harmonics' peaks are (a stack of detuned voices smears them)
        m = 1 << 17
        S = np.abs(np.fft.rfft(y * np.hanning(len(y)), m))
        f = np.fft.rfftfreq(m, 1 / sr)
        spreads = []
        for h in range(6, 21):
            c = h * f0
            if c > sr * 0.45:
                break
            w = (f > c * 0.96) & (f < c * 1.04)
            if not w.any():
                continue
            seg = S[w]
            if seg.max() <= 0:
                continue
            wide = f[w][seg >= seg.max() * 0.3]
            spreads.append(1200 * np.log2(max(wide.max(), c) / max(min(wide.min(), c), 1e-6)) / 2)
        if spreads:
            d = float(np.median(spreads))
            out["detune_cents"] = float(min(max(d, 0.0), 60.0))
            out["voices"] = 7 if d > 4 else 1
    return out


def measure_partials(y: np.ndarray, sr: int, n: int = 4) -> list[dict]:
    """The strongest spectral peaks of a one-shot (first 0.5 s): up to `n` partials that stand >= 12 dB
    out of their neighbourhood and lie within 40 dB of the strongest, each with its frequency
    (parabolic-interpolated), level against the strongest, and its own fade time to -40 dB (from the
    level of a +-3% band around it, frame by frame). Strongest first."""
    from scipy.signal import find_peaks
    y = np.asarray(y, np.float64)
    seg = y[: int(0.5 * sr)]
    if len(seg) < 512 or not np.any(seg):
        return []
    # Welch average (186 ms frames at 22 kHz, 75% overlap): a tone's peak stays, noise's random
    # spikes average down, so a noise burst does not invent partials
    fl = min(len(seg), 4096)
    m = 1 << 15
    P = np.zeros(m // 2 + 1)
    for s0 in range(0, len(seg) - fl + 1, fl // 4):
        P += np.abs(np.fft.rfft(seg[s0:s0 + fl] * np.hanning(fl), m)) ** 2
    S = np.sqrt(P)
    L = 20 * np.log10(S + 1e-12)
    f = np.fft.rfftfreq(m, 1 / sr)
    df = f[1]
    nb = max(3, int(60 / df))                     # neighbourhood: +-60 Hz... at least 3 bins
    from scipy.ndimage import median_filter
    base = median_filter(L, size=2 * nb + 1)
    pk, _ = find_peaks(L, distance=max(1, int(25 / df)))
    pk = pk[(f[pk] >= 30) & (f[pk] <= min(16000, sr * 0.45)) & (L[pk] - base[pk] >= 12)]
    if not len(pk):
        return []
    top = L[pk].max()
    pk = pk[L[pk] >= top - 40]
    pk = pk[np.argsort(-L[pk])][:n]
    hop = int(0.005 * sr)
    win = int(0.04 * sr)
    starts = range(0, max(1, len(y) - win), hop)
    X = np.array([np.abs(np.fft.rfft(np.pad(y[s0:s0 + win], (0, max(0, win - len(y[s0:s0 + win])))) * np.hanning(win), 8192))
                  for s0 in starts])                                   # (frames, bins): level over time
    ff = np.fft.rfftfreq(8192, 1 / sr)
    out = []
    for i in pk:
        a, b, c = L[i - 1], L[i], L[i + 1]
        d = a - 2 * b + c
        off = float(np.clip(0.5 * (a - c) / d, -0.5, 0.5)) if d else 0.0
        fk = float((i + off) * df)
        # fade: level of this partial's band over time, fitted after its own peak
        w = (ff > fk * 0.97) & (ff < fk * 1.03)
        lv = 20 * np.log10(X[:, w].max(axis=1) + 1e-12) if w.any() else np.full(len(X), -240.0)
        decay = 300.0
        if len(lv) >= 4:
            j = int(np.argmax(lv))
            tail = lv[j:]
            ok = tail > tail[0] - 50
            if ok.sum() >= 3:
                tt = np.arange(len(tail))[ok] * hop / sr
                slope = float(np.polyfit(tt, tail[ok], 1)[0])        # dB/s, negative = fading
                decay = float(np.clip(40.0 / max(-slope, 1e-3) * 1000, 5, 4000))
        out.append({"hz": fk, "level_db": float(b - top), "decay_ms": decay})
    return out


def _harmonic_ratios(parts: list[dict]) -> tuple[list[float], bool]:
    """Ratios of every partial to the lowest, and whether they sit on whole numbers (within 3%)."""
    lo = min(p["hz"] for p in parts)
    rat = [p["hz"] / lo for p in sorted(parts, key=lambda p: p["hz"])]
    return rat, all(abs(x - round(x)) <= 0.03 * x for x in rat)


def recreate_inharmonic(y: np.ndarray, fsr: int, budget: int | None = None, floor=None) -> dict:
    """A sound with no stable pitch: measure its partials, fit an additive patch (those partials,
    each fine-tuned within +-3%, with its own level and fade) and a 2-operator FM patch, keep the
    closer one; the other's match is kept as `alternative`."""
    budget = budget or FIT_BUDGET
    parts = measure_partials(y, fsr)
    if not parts:
        return {"skipped": "no stable pitch and no clear spectral peaks (nothing stands 12 dB out of the spectrum): "
                           "a noise-like sound, so no oscillator to tune"}
    target = y / (np.abs(y).max() or 1)
    init, bounds, fixed = {}, {}, {}
    for k in range(1, 5):
        if k <= len(parts):
            p = parts[k - 1]
            init[f"f{k}_hz"], init[f"d{k}_ms"] = p["hz"], p["decay_ms"]
            bounds[f"f{k}_hz"] = (p["hz"] * 0.97, p["hz"] * 1.03)
            if k > 1:
                init[f"l{k}_db"] = max(-59.0, p["level_db"])
        else:
            fixed[f"f{k}_hz"], fixed[f"l{k}_db"], fixed[f"d{k}_ms"] = 1000.0, -60.0, 300.0
    add = synth.fit(target, fsr, "partials", init=init, fixed=fixed, bounds=bounds, budget=budget // 2, floor=floor)
    add["measured_start"] = {k: round(float(v), 2) for k, v in init.items()}
    # FM start: carrier = the strongest partial, modulator ratio from the spacing to the next one
    c = parts[0]["hz"]
    spacing = abs(parts[1]["hz"] - c) if len(parts) > 1 else c
    fm_init = {"carrier_hz": c, "ratio": float(np.clip(spacing / c, 0.25, 12.0)), "index": 2.0,
               "decay_ms": parts[0]["decay_ms"], "index_decay_ms": parts[0]["decay_ms"]}
    fmr = synth.fit(target, fsr, "fm", init=fm_init, bounds={"carrier_hz": (c * 0.97, c * 1.03)}, budget=budget // 2, floor=floor)
    fmr["measured_start"] = {k: round(float(v), 2) for k, v in fm_init.items()}
    best, other = (add, fmr) if add["match"] >= fmr["match"] else (fmr, add)
    best["alternative"] = {"type": other["patch"]["type"], "match": other["match"]}
    best["evals"] = add["evals"] + fmr["evals"]
    best["partials"] = [{"hz": r(p["hz"], 1), "note": hz_note(p["hz"]), "level_db": r(p["level_db"], 1),
                         "decay_ms": r(p["decay_ms"], 0)} for p in parts]
    return best


WT_ENV_KNOBS = ("voices", "detune_cents", "attack_ms", "decay_ms", "sustain", "release_ms", "gate_ms", "tail_db", "glide_st",
                "glide_ms", "noise_db")


def recreate_tonal(y: np.ndarray, fsr: int, f0: float, budget: int | None = None, floor=None,
                   extra_init: dict | None = None) -> dict:
    """A pitched sound, rebuilt two ways; the closer one is the patch, the other is kept whole as
    `alternative` (so there is always a turn-these-knobs recipe next to the measured waveform):
      knobs      a textbook wave (saw / square / sine) + unison + moving filter + envelope + drive;
      wavetable  the sound's own cycle, measured at up to six moments from attack to end
                 (synth.extract_wavetable), played through unison + envelope + glide. Used when at
                 least a quarter of the steady window's energy sits on the harmonics of the note."""
    budget = budget or FIT_BUDGET
    target = y / (np.abs(y).max() or 1)
    wt = synth.extract_wavetable(y, fsr, f0)
    use_wt = bool(wt) and wt["harmonic_share"] >= 0.25
    sub = bool(wt) and bool(wt.get("sub_octave"))
    fk = float(wt["f0_hz"]) if sub else float(f0)     # the pitch the waveform really repeats at
    init = {**tonal_init(y, fsr, fk), **(extra_init or {})}
    ba = int(budget * 0.55)
    knobs = synth.fit(target, fsr, "tonal", init=init, fixed={"f0_hz": fk}, budget=ba, floor=floor)
    knobs["measured_start"] = {k: round(float(v), 2) for k, v in init.items()}
    knobs["patch"]["f0_hz"] = round(fk, 2)
    knobs["patch"]["note"] = hz_note(fk)

    def mark_sub(res):
        if sub and res.get("patch", {}).get("type") == "tonal":
            # the track's notes for this instrument were read an octave above the waveform's own period
            res["patch"]["octave_shift"] = -1
        return res

    if not use_wt:
        # not one clean harmonic series: it may be a few unrelated partials (a bell, a chord stab)
        inh = recreate_inharmonic(y, fsr, budget - knobs["evals"], floor)
        note = {"used": False, "harmonic_share": wt["harmonic_share"] if wt else None,
                "why": ("under a quarter of the steady window's energy sits on the note's harmonics: too noisy / not "
                        "one note for a clean cycle" if wt else "too short for three periods of its note")}
        if "patch" in inh and inh["match"] > knobs["match"]:
            inh["alternative"] = {"type": "tonal", "wave_name": knobs["patch"]["wave_name"], "match": knobs["match"],
                                  "patch": mark_sub(knobs)["patch"]}
            inh["evals"] += knobs["evals"]
            inh["wavetable"] = note
            return inh
        knobs["evals"] += inh.get("evals", 0)
        knobs["wavetable"] = note
        return mark_sub(knobs)
    kp = knobs["patch"]
    table = {k: wt[k] for k in ("harmonics_db", "phases", "frames_db", "frame_times_ms") if k in wt}
    fixed = {"f0_hz": wt["f0_hz"], "wave": 3, "wavetable": table, "drive_db": 0.0, "shape": 0, "cutoff_hz": 16000.0,
             "resonance": 0.7071, "cutoff_env_oct": 0.0, "cutoff_decay_ms": 100.0}
    # start: the envelope as measured on the sample (attack, sustain, where the note is let go), the
    # knob fit's values for the rest; one voice, since the measured cycle already holds the unison's blur
    winit = {k: kp[k] for k in WT_ENV_KNOBS if k in kp}
    winit.update({k: init[k] for k in ("attack_ms", "sustain", "gate_ms", "tail_db") if k in init})
    winit.setdefault("gate_ms", 0.0)
    winit.update(voices=1, glide_st=0.0, noise_db=-60.0)
    wav = synth.fit(target, fsr, "tonal", init=winit, fixed=fixed, budget=budget - knobs["evals"], floor=floor)
    wav["measured_start"] = knobs["measured_start"]
    wav["patch"]["f0_hz"] = round(float(wt["f0_hz"]), 2)
    wav["patch"]["note"] = hz_note(wt["f0_hz"])
    for res in (knobs, wav):      # a gate past the end of the sample is no gate
        if res["patch"].get("gate_ms", 0) >= res["patch"]["length_ms"] - 5:
            res["patch"]["gate_ms"] = 0.0
    best, other = (wav, knobs) if wav["match"] >= knobs["match"] else (knobs, wav)
    best["alternative"] = {"type": "tonal", "wave_name": other["patch"]["wave_name"], "match": other["match"],
                           "patch": other["patch"]}
    best["evals"] = knobs["evals"] + wav["evals"]
    mark_sub(knobs), mark_sub(wav)
    best["wavetable"] = {"used": best is wav, "f0_hz": wt["f0_hz"], "harmonic_share": wt["harmonic_share"],
                         "sub_octave": sub, **({"odd_share": wt["odd_share"]} if sub else {}),
                         "at_s": wt["at_s"], "periods": wt["periods"], "frames": len(wt.get("frames_db") or [1]),
                         **synth.wavetable_shape(wt)}
    best["_wt"] = table
    return best


def recreate(sample: np.ndarray, sr: int, typ: str, f0: float | None = None, budget: int | None = None,
             extra_init: dict | None = None, hybrid: bool = True) -> dict:
    """Fit a synth patch of type `typ` to `sample` (any rate; fitted at 22050, 44100 for hats).

    The fit runs on the hit itself: anything before its attack (pre-roll, the stem's background) is
    cut off and measured as the background floor, so bleed that was there before the hit is not
    something the patch has to copy. `tonal` is fitted as knobs and as a measured wavetable
    (recreate_tonal); with no stable pitch, as partials / FM (recreate_inharmonic).
    HYBRID: when the synth alone stays under HYBRID_BELOW and keeping the sample's own first 20 ms
    in front of the synth body is clearly closer (+HYBRID_GAIN), the result is flagged `hybrid` (its
    match is the hybrid's, `match_synth` the synth's alone).
    Returned keys starting with "_" hold audio at `sr` for the writer and are not stored."""
    import librosa
    budget = budget or FIT_BUDGET          # read at call time: `budget=None` = the module's current value
    fsr = 44100 if typ == "hat" else 22050
    y = np.asarray(sample, np.float64)
    if sr != fsr:
        y = librosa.resample(y, orig_sr=sr, target_sr=fsr)
    y = y[: int((8.0 if typ == "riser" else 2.0) * fsr)]
    # the hit: from 2 ms before its attack; what came before is background
    on = 0 if typ == "riser" else synth.onset(y, fsr)
    a0 = max(0, on - int(LEAD_MS / 1000 * fsr))
    if len(y) - a0 < int(0.015 * fsr):
        a0 = 0
    pre, y = y[:a0], y[a0:]
    floor = synth.background_floor(pre, y / (np.abs(y).max() or 1), fsr) if a0 else None
    init, bounds = {}, {}
    if typ == "tonal":
        res = recreate_tonal(y, fsr, f0, budget, floor, extra_init) if f0 else recreate_inharmonic(y, fsr, budget, floor)
    else:
        if typ == "kick":
            init, bounds = kick_init(y, fsr)
            # the slow pitch stage must land on the tail note inside the sample, or the note is lost
            bounds["punch_ms"] = (20.0, float(np.clip(0.45 * len(y) / fsr * 1000, 40.0, 600.0)))
            bounds["punch_st"] = (0.0, 14.0)
        elif typ == "snare":
            init = snare_init(y, fsr)
        elif typ == "clap":
            init = clap_init(y, fsr)
        elif typ == "hat":
            init = hat_init(y, fsr)
        elif typ == "riser":
            init = {"cutoff_start_hz": 300.0, "sweep_oct": 4.0}
        init.update(extra_init or {})
        res = synth.fit(y / (np.abs(y).max() or 1), fsr, typ, init=init, bounds=bounds, budget=budget, floor=floor)
        res["measured_start"] = {k: round(float(v), 2) for k, v in init.items()}
    if "patch" not in res:
        return res
    res["onset_ms"] = r(a0 / fsr * 1000, 1)
    res["background_ignored"] = floor is not None
    # audio at the sample's own rate: the hit from its attack, the synth alone, and (maybe) the hybrid
    a_full = int(round(a0 * sr / fsr))
    tgt = np.asarray(sample, np.float64)[a_full:]
    syn = synth.render(res["patch"], sr).astype(np.float64)
    res["_synth"] = syn.astype(np.float32)
    res["_recreated"] = res["_synth"]
    if hybrid and typ != "riser" and res["match"] < HYBRID_BELOW:
        hyb, info = synth.hybridize(tgt, syn, sr)
        if not info.get("all_sample"):
            hy = librosa.resample(hyb, orig_sr=sr, target_sr=fsr) if sr != fsr else hyb
            m = min(len(y), len(hy))
            mh = synth.score(y[:m] / (np.abs(y[:m]).max() or 1), hy[:m] / (np.abs(hy[:m]).max() or 1), fsr, floor,
                             pitch_view=res["patch"]["type"] == "kick")
            if mh >= res["match"] + HYBRID_GAIN:
                res["hybrid"] = {**info, "match_synth": res["match"], "transient": "transient.wav"}
                res["match_synth"] = res["match"]
                res["match"] = round(float(mh), 3)
                res["patch"]["hybrid"] = {"transient": "transient.wav", "transient_ms": info["transient_ms"],
                                          "xfade_ms": info["xfade_ms"], "body_lag_ms": info["lag_ms"],
                                          "body_gain_db": info["gain_db"]}
                res["_recreated"] = (hyb / (np.abs(hyb).max() or 1) * 0.9).astype(np.float32)
                nt = int((info["transient_ms"] + info["xfade_ms"]) / 1000 * sr)
                tr = tgt[:nt].copy()
                k = int(info["xfade_ms"] / 1000 * sr)
                tr[-k:] *= np.linspace(1, 0, k)
                res["_transient"] = (tr / (np.abs(tgt).max() or 1) * PEAK).astype(np.float32)
    return res


def _env_words(p: dict) -> str:
    gate = f"; in this sample the note is held {p['gate_ms']:.0f} ms, then let go" if p.get("gate_ms", 0) > 2 else ""
    if gate and p.get("tail_db", -60) > -45:
        gate += f", and a tail {p['tail_db']:.0f} dB under it rings on (reverb / delay send)"
    return (f"attack {p['attack_ms']:.0f} ms, decay {p['decay_ms']:.0f} ms, sustain {p['sustain']:.2f}, "
            f"release {p['release_ms']:.0f} ms{gate}")


def how_to(patch: dict) -> str:
    """The patch in plain words, for any synth (Vital, Serum, FL 3xOsc / Sytrus, LMMS)."""
    p, t = {**synth.DEFAULTS.get(patch["type"], {}), **patch}, patch["type"]
    hyb = ""
    if patch.get("hybrid"):
        h = patch["hybrid"]
        hyb = (f" HYBRID: synthesis alone does not reach this hit's attack, so the first {h['transient_ms']:.0f} ms are the real "
               f"transient ({h['transient']}, layer it on top) and the patch takes over from there.")
    if t == "kick":
        punch = (f" A second, slower fall rides under it: from {p['punch_st']:.0f} semitones above the tail note down to it "
                 f"over {p['punch_ms']:.0f} ms (the 'punch')." if p.get("punch_st", 0) >= 0.5 else "")
        shape = {0: "a soft clipper", 1: "a hard clipper", 2: "a wavefolder"}[int(p.get("shape", 0))]
        tone = (f", a tilt EQ of {p['tone_db_oct']:+.1f} dB per octave around 200 Hz" if abs(p.get("tone_db_oct", 0)) >= 0.5 else "")
        click = (f" and a noise click (noise above {p['click_hz']:.0f} Hz, {p['click_ms']:.0f} ms long) {p['click_db']:.0f} dB "
                 f"under the body" if p["click_db"] > -59 else "")
        air = (f" A noise layer {p['air_db']:.0f} dB under the body follows its volume (the hiss / grit of the distortion)."
               if p.get("air_db", -60) > -45 else "")
        swell = f"swells in over {p['body_attack_ms']:.0f} ms, stays full for" if p.get("body_attack_ms", 0.8) >= 5 else "full for"
        return (f"One sine oscillator. Pitch envelope: start at {p['pitch_start_hz']:.0f} Hz and fall to "
                f"{p['pitch_end_hz']:.0f} Hz ({hz_note(p['pitch_end_hz'])}) within {p['sweep_ms']:.0f} ms.{punch} Volume: {swell} "
                f"{p['hold_ms']:.0f} ms, then fade over {p['decay_ms']:.0f} ms. Then distortion: {shape} with "
                f"{p['drive_db']:.0f} dB of drive{tone}, a low-pass at {p['lowpass_hz']:.0f} Hz{click}.{air} "
                f"(FL: Kick plugin or 3xOsc + pitch envelope + Fruity Soft Clipper / Fruity WaveShaper; LMMS: Kicker.)" + hyb)
    if t == "snare":
        bend = f", starting {p['body_bend_st']:.0f} semitones higher and dropping in ~30 ms" if p.get("body_bend_st", 0) >= 0.5 else ""
        b2 = (f" plus a second tone at {p['body_hz'] * p['body2_ratio']:.0f} Hz ({p['body2_ratio']:.2f}x, {p['body2_db']:.0f} dB)"
              if p.get("body2_db", -60) > -45 else "")
        col = p.get("noise_color_db_oct", 0.0)
        colw = "white" if abs(col) < 0.75 else (f"darker than white ({col:+.1f} dB/octave)" if col < 0 else f"brighter than white ({col:+.1f} dB/octave)")
        snap = f" A bright 4 ms click on the attack, {p['snap_db']:+.0f} dB against the noise." if p.get("snap_db", -60) > -45 else ""
        return (f"Two layers. Body: a sine at {p['body_hz']:.0f} Hz{bend}{b2}, fading over {p['body_decay_ms']:.0f} ms, "
                f"{p['body_db']:+.0f} dB against the noise. Noise: {colw} noise band-passed around {p['noise_hz']:.0f} Hz "
                f"({p['noise_width_oct']:.1f} octaves wide), fading over {p['noise_decay_ms']:.0f} ms.{snap} Drive (soft clip) "
                f"{p['drive_db']:.0f} dB." + hyb)
    if t == "clap":
        return (f"White noise band-passed around {p['noise_hz']:.0f} Hz ({p['noise_width_oct']:.1f} octaves wide), "
                f"played as {int(p['bursts'])} quick bursts {p['spacing_ms']:.0f} ms apart (each {p['burst_decay_ms']:.0f} ms long); "
                f"the last one fades over {p['tail_decay_ms']:.0f} ms." + hyb)
    if t == "hat":
        sq = ", ".join(f"{p['metal_hz'] * x:.0f}" for x in synth.METAL_RATIOS)
        metal = (f"Metallic layer: six square waves at {sq} Hz (the 808 cymbal ratios), {p['metal_db']:+.0f} dB against the "
                 f"noise." if p["metal_db"] > -39 else "No metallic layer.")
        return (f"White noise through a high-pass at {p['highpass_hz']:.0f} Hz and a low-pass at {p['lowpass_hz']:.0f} Hz; "
                f"attack {p['attack_ms']:.1f} ms, fade {p['decay_ms']:.0f} ms. {metal}" + hyb)
    if t == "riser":
        return (f"White noise through a resonant low-pass (Q {p['resonance']:.1f}) whose cutoff sweeps "
                f"{p['cutoff_start_hz']:.0f} -> {p['cutoff_start_hz'] * 2 ** p['sweep_oct']:.0f} Hz ({p['sweep_oct']:.1f} octaves) over the riser (curve {p['curve']:.1f}: "
                f">1 = most of the rise at the end); volume swells from {p['level_start_db']:.0f} dB to full.")
    if t == "partials":
        act = [(p[f"f{k}_hz"], 0.0 if k == 1 else p[f"l{k}_db"], p[f"d{k}_ms"]) for k in range(1, 5)
               if k == 1 or p[f"l{k}_db"] > -59.5]
        act.sort(key=lambda x: x[0])
        rat, harm = _harmonic_ratios([{"hz": f} for f, _, _ in act])
        words = {1: "One sine tone", 2: "Two sine tones", 3: "Three sine tones", 4: "Four sine tones"}[len(act)]
        tones = ", ".join(f"{f:.0f} Hz ({hz_note(f)}) at {l:+.0f} dB fading over {d:.0f} ms" for f, l, d in act)
        if len(act) == 1:
            kind = "a plain sine ping"
        elif harm:
            kind = (f"ratios {' : '.join(f'{x:.2f}' for x in rat)} are whole numbers: one harmonic note "
                    f"({hz_note(act[0][0])}) with its overtones, a pitched chop / pluck / bell-like ping")
        else:
            kind = (f"ratios {' : '.join(f'{x:.2f}' for x in rat)} are not whole numbers: metal-like, a cowbell / "
                    f"bell / struck-metal family hit")
        return (f"{words}: {tones}; attack {p['attack_ms']:.1f} ms. The {kind}. (FL: 3xOsc with sine oscillators tuned to "
                f"those pitches, or Sytrus; a {'bell / cowbell' if not harm else 'bell or pluck'} sample also works. "
                f"Vital / Serum: one sine oscillator per tone, each with its own envelope.)" + hyb)
    if t == "fm":
        mod = p["carrier_hz"] * p["ratio"]
        harm = abs(p["ratio"] - round(p["ratio"])) <= 0.03 * p["ratio"] or abs(1 / p["ratio"] - round(1 / p["ratio"])) <= 0.03 / p["ratio"]
        return (f"Two-operator FM: a sine carrier at {p['carrier_hz']:.0f} Hz ({hz_note(p['carrier_hz'])}) modulated by a sine at "
                f"{mod:.0f} Hz (ratio {p['ratio']:.2f}: {'whole number, so it stays harmonic' if harm else 'not a whole number, so it sounds metallic / bell-like'}). "
                f"FM amount {p['index']:.1f} at the attack, fading over {p['index_decay_ms']:.0f} ms (the brightness dying away); "
                f"volume attack {p['attack_ms']:.1f} ms, fade {p['decay_ms']:.0f} ms. (FL: Sytrus, or 3xOsc phase modulation; "
                f"Vital / Serum: FM from oscillator B into A.)" + hyb)
    if t == "tonal":
        v = int(p["voices"])
        uni = f"{v} unison voices detuned {p['detune_cents']:.0f} cents" if v > 1 else "one voice"
        glide = (f" Each note starts {p['glide_st']:+.1f} semitones off and glides in over {p['glide_ms']:.0f} ms."
                 if abs(p.get("glide_st", 0)) >= 0.5 else "")
        noise = f" Noise layer at {p['noise_db']:.0f} dB." if p.get("noise_db", -60) > -45 else ""
        if int(p.get("octave_shift", 0)) < 0:
            noise += (f" NOTE: this waveform repeats at {p['f0_hz']:.1f} Hz, an octave BELOW the note the track's MIDI uses for "
                      f"this instrument ({hz_note(p['f0_hz'] * 2)}): there is a sub-octave in the sound. Play the MIDI as written "
                      f"and tune the oscillator down an octave (the multisample already does).")
        if int(p.get("wave", 0)) == 3:
            wt = p.get("wavetable") or {}
            nfr = len(wt.get("frames_db") or [1])
            like = synth.wavetable_shape(wt) if wt else {}
            lk = (f" Its harmonics look like a {like['like']} (they fall {abs(like['slope_db_oct']):.0f} dB per octave, even ones "
                  f"{like['even_db']:+.0f} dB against the odd ones)." if like.get("slope_db_oct") is not None else "")
            morph = (f" wavetable_frames.wav holds {nfr} cycles measured from the attack to "
                     f"{wt['frame_times_ms'][-1]:.0f} ms: load it as a wavetable (frame size {synth.WT_SIZE}) and sweep the "
                     f"wavetable position from first to last frame over that time." if nfr > 1 else "")
            return (f"Wavetable oscillator playing the sound's own measured cycle (wavetable.wav, a single-cycle waveform of "
                    f"{synth.WT_SIZE} samples: drag it into Vital / Serum as a wavetable, or into LMMS's Audio File Processor / a "
                    f"sampler with a loop over the whole file), {uni}, at {p['f0_hz']:.1f} Hz ({p.get('note')}).{lk}{morph} "
                    f"Envelope: {_env_words(p)}.{glide}{noise} No extra filter or distortion: both are already in the measured "
                    f"cycle." + hyb)
        fenv = (f" Filter envelope: the cutoff starts {abs(p['cutoff_env_oct']):.1f} octaves "
                f"{'above' if p['cutoff_env_oct'] > 0 else 'below'} ({p['cutoff_hz'] * 2 ** p['cutoff_env_oct']:.0f} Hz) and moves to "
                f"rest in {p['cutoff_decay_ms']:.0f} ms." if abs(p.get("cutoff_env_oct", 0)) >= 0.25 else "")
        res = f" (resonance Q {p['resonance']:.1f})" if p.get("resonance", 0.7) >= 1.0 else ""
        shape = {0: "soft clip", 1: "hard clip", 2: "wavefolder"}[int(p.get("shape", 0))]
        dist = f"Distortion ({shape}) {p['drive_db']:.0f} dB." if p["drive_db"] >= 1 else "Distortion 0 dB (none)."
        return (f"{p['wave_name']} wave, {uni}, at {p['f0_hz']:.1f} Hz ({p.get('note')}). Low-pass {p['cutoff_hz']:.0f} Hz{res}.{fenv} "
                f"Envelope: {_env_words(p)}. {dist}{glide}{noise} "
                f"(Vital / Serum: one oscillator, unison = voices, detune = spread; FL 3xOsc: stack the oscillators and "
                f"detune them by hand; LMMS: TripleOscillator.)" + hyb)
    return ""


# ---- recreation files: what one instrument's folder gets besides sample.wav / best_hit.wav

def _note_name(m: int) -> str:
    return f"{NOTE[m % 12].replace('#', 's')}{m // 12 - 1}"


def multisample(patch: dict, hit_f0: list[float] | None = None, center_midi: int | None = None) -> list[dict]:
    """The pure synth patch at five pitches, for a sampler. Pitched patches: five notes spread over
    the range the instrument plays in the track (5th-95th percentile of its hits' pitches, at least
    an octave, at most three), 1.5 s held when it sustains. Drums: -4 -2 0 +2 +4 semitones (every
    pitched part of the patch moved together); partials / FM hits: -12 -5 0 +7 +12.
    Returns [{"file", "midi", "lokey", "hikey", "audio"}] ordered low to high."""
    typ = patch["type"]
    out = []
    if typ == "riser":
        return out
    if typ == "tonal":
        f0 = float(patch.get("f0_hz") or 220.0)
        c = 69 + 12 * np.log2(f0 / 440.0)
        fs = np.array([f for f in (hit_f0 or []) if f and f0 / 4 <= f <= f0 * 4], float)
        lo, hi = (np.percentile(69 + 12 * np.log2(fs / 440.0), [5, 95]) if len(fs) >= 4 else (c - 6, c + 6))
        lo, hi = min(lo, c), max(hi, c)
        if hi - lo < 12:
            pad = (12 - (hi - lo)) / 2
            lo, hi = lo - pad, hi + pad
        if hi - lo > 36:
            lo, hi = max(lo, c - 18), min(hi, c + 18)
        notes = sorted({int(round(x)) for x in np.linspace(lo, hi, 5)})
        sus = float(patch.get("sustain", 0.0)) >= 0.2
        length = max(float(patch.get("length_ms", 500)), 1500.0 if sus else
                     min(3000.0, float(patch.get("attack_ms", 5)) + float(patch.get("decay_ms", 300)) * 1.2 + 60))
        stereo = int(patch.get("voices", 1)) > 1
        shift = int(patch.get("octave_shift", 0))      # keys are the TRACK's notes for this instrument
        notes = sorted({m - 12 * shift for m in notes})
        for m in notes:
            hz = 440.0 * 2 ** ((m + 12 * shift - 69) / 12)
            y = synth.render({**patch, "f0_hz": hz, "length_ms": length, "gate_ms": 0.0 if sus else patch.get("gate_ms", 0.0)},
                             SR, stereo=stereo)
            out.append({"file": f"multisample/{_note_name(m)}_{m:03d}.wav", "midi": m, "audio": y})
    else:
        steps = (-12, -5, 0, 7, 12) if typ in ("partials", "fm") else (-4, -2, 0, 2, 4)
        c = int(center_midi) if center_midi is not None else 60
        for s in steps:
            y = synth.render(synth.transpose(patch, s), SR)
            out.append({"file": f"multisample/{'p' if s >= 0 else 'm'}{abs(s):02d}st.wav", "midi": c + s, "audio": y})
    mids = [o["midi"] for o in out]
    for k, o in enumerate(out):   # each sample owns the keys up to halfway to its neighbours
        o["lokey"] = 0 if k == 0 else (mids[k - 1] + mids[k]) // 2 + 1
        o["hikey"] = 127 if k == len(out) - 1 else (mids[k] + mids[k + 1]) // 2
    return out


def _multi_sfz(iid: str, label: str, ms: list[dict], sustains: bool) -> str:
    L = [f"// {iid}: {label} - the REBUILT patch (synth only, no audio from the track) rendered at {len(ms)} pitches.",
         "// Load this file in any SFZ sampler (sfizz, Sforzando, an SFZ plugin in LMMS / FL Studio).", ""]
    for o in ms:
        L.append(f"<region> sample={o['file']} lokey={o['lokey']} hikey={o['hikey']} pitch_keycenter={o['midi']}"
                 + (" ampeg_release=0.08" if sustains else " loop_mode=one_shot"))
    return "\n".join(L) + "\n"


RECREATION_FILES = ("recreated.wav", "recreated_synth.wav", "transient.wav", "patch.json", "wavetable.wav",
                    "wavetable_frames.wav", "multisample.sfz")


def _drop_multisample(idir: Path, keep: set[str] = frozenset()) -> None:
    d = idir / "multisample"
    if not d.is_dir():
        return
    for f in d.glob("*.wav"):
        if f.name not in keep:
            f.unlink(missing_ok=True)
    try:
        d.rmdir()
    except OSError:
        pass


def write_recreation(rec: dict, idir: Path, iid: str, label: str, role: str, rel: str | None = None,
                     pump: dict | None = None, hit_f0: list[float] | None = None, center_midi: int | None = None) -> dict:
    """Write one instrument's rebuilt files into `idir` and finish `rec` (how_to, knobs, multisample).
    Returns the file map ({"recreated": ..., "patch": ..., ...}, paths relative to the breakdown as
    `rel`/<name>, default DIR/<iid>). Stale files of an earlier recreation are removed."""
    rel = rel or f"{DIR}/{iid}"
    files: dict = {}
    keep: set[str] = set()
    ms_names: set[str] = set()
    idir.mkdir(parents=True, exist_ok=True)
    audio = {k: rec.pop(k) for k in [k for k in rec if k.startswith("_")]}
    if "patch" in rec:
        patch = rec["patch"]
        write_wav(idir / "recreated.wav", audio["_recreated"])
        files["recreated"], files["patch"] = f"{rel}/recreated.wav", f"{rel}/patch.json"
        keep |= {"recreated.wav", "patch.json"}
        if rec.get("hybrid"):
            write_wav(idir / "recreated_synth.wav", audio["_synth"])
            write_wav(idir / "transient.wav", audio["_transient"])
            files["recreated_synth"], files["transient"] = f"{rel}/recreated_synth.wav", f"{rel}/transient.wav"
            keep |= {"recreated_synth.wav", "transient.wav"}
        wt = audio.get("_wt")
        if wt:
            write_wav(idir / "wavetable.wav", synth.wavetable_cycle(wt))
            files["wavetable"] = f"{rel}/wavetable.wav"
            keep.add("wavetable.wav")
            if len(wt.get("frames_db") or []) > 1:
                write_wav(idir / "wavetable_frames.wav", synth.wavetable_cycle(wt, all_frames=True))
                files["wavetable_frames"] = f"{rel}/wavetable_frames.wav"
                keep.add("wavetable_frames.wav")
        rec["how_to"] = how_to(patch)
        if wt and not (rec.get("wavetable") or {}).get("used"):
            rec["how_to"] += (" The sound's own measured cycle is in wavetable.wav too (a single-cycle waveform for Vital / "
                              "Serum / LMMS): here the knob recipe scored closer, so it is the patch.")
        alt = rec.get("alternative") or {}
        if alt.get("patch"):
            alt["how_to"] = how_to(alt["patch"])
            if patch.get("wavetable"):
                rec["how_to"] += f" Closest plain-knob recipe instead (match {alt['match']:.2f}): {alt['how_to']}"
        if (pump or {}).get("pump_db", 0) >= 10:
            # the swell is not in the one-shot's knobs: it is the pump, measured on the stem
            rec["how_to"] += (f" Then the pump, which is most of its shape: duck it about {pump['pump_db']:.0f} dB on every "
                              f"beat and let it swell back to full {pump['peak_at']:.0%} of the way to the next beat "
                              f"(a sidechain compressor keyed from the kick, or a volume LFO synced to 1/4: FL Fruity "
                              f"Limiter sidechain / Peak Controller, Kickstart, LFOTool).")
        rec["knobs"] = synth.describe(patch)
        ms = multisample(patch, hit_f0, center_midi)
        if ms:
            ms_names = {Path(o["file"]).name for o in ms}
            for o in ms:
                write_wav(idir / o["file"], o["audio"])
            sus = patch["type"] == "tonal" and float(patch.get("sustain", 0)) >= 0.2
            write_text(idir / "multisample.sfz", _multi_sfz(iid, label, ms, sus))
            files["multisample"] = f"{rel}/multisample.sfz"
            keep.add("multisample.sfz")
            rec["multisample"] = {"sfz": "multisample.sfz", "synth_only": True,
                                  "notes": [{"file": o["file"], "midi": o["midi"], "lokey": o["lokey"], "hikey": o["hikey"]} for o in ms]}
        write_json(idir / "patch.json", {"instrument": iid, "role": label, **patch, "match": rec["match"],
                                         **({"match_synth": rec["match_synth"]} if "match_synth" in rec else {}),
                                         "how_to": rec["how_to"], "knobs": rec["knobs"],
                                         **({"alternative": alt} if alt.get("patch") else {}),
                                         **({"multisample": rec["multisample"]} if rec.get("multisample") else {})})
    for name in RECREATION_FILES:
        if name not in keep:
            (idir / name).unlink(missing_ok=True)
    _drop_multisample(idir, ms_names)
    return files


REC_KEYS = ("patch", "match", "match_synth", "distance_db", "evals", "how_to", "skipped", "measured_start",
            "alternative", "partials", "hybrid", "wavetable", "multisample", "onset_ms", "background_ignored")
REC_FILE_KEYS = ("recreated", "recreated_synth", "transient", "patch", "wavetable", "wavetable_frames", "multisample")


def synth_type(role: str, label: str) -> str | None:
    """Which synth model rebuilds this role (None = extraction only)."""
    if role in ("vocal", "vocal chop"):
        return None
    return "clap" if role == "snare-clap" and label.startswith("clap") else SYNTH_FOR.get(role)


def rebuild_one(inst: dict, sample: np.ndarray, sr: int, idir: Path, rel: str | None = None,
                budget: int | None = None) -> dict:
    """Rebuild ONE instrument from its sample and its inventory entry (id, role, label, pitch,
    hit_list, low_end): fit, write the files into `idir`, return the finished recreation dict (as
    stored under "recreation", plus "_files" = the file map and "_pitch" = a kick's measured tail
    note, else None). Used by analyse(), by refresh() (new recreation code on an existing inventory)
    and by scripts/eval_recreation.py (which points `idir` at a scratch folder)."""
    role, label = inst["role"], inst["label"]
    typ = synth_type(role, label)
    if typ is None:
        rec = {"skipped": "a voice is not a synth patch: use the sample (extraction only)"}
    elif role == "riser-FX" and "tone" in label:
        rec = {"skipped": "a rising TONE (pitched, not noise): the noise-sweep synth here cannot model it; use the sample"}
    else:
        extra = {"bursts": clap_bursts(sample, sr)} if typ == "clap" else None
        rec = recreate(sample, sr, typ, f0=(inst.get("pitch") or {}).get("hz"), budget=budget, extra_init=extra)
    pitch = None
    if "patch" in rec and rec["patch"]["type"] == "kick" and role in ("kick", "pitched kick tail", "kick-bass"):
        # the kick's note is its tail: measured on the sample (the fit refines within +-6%)
        fe = rec["measured_start"].get("pitch_end_hz") or rec["patch"]["pitch_end_hz"]
        pitch = {"hz": r(fe, 1), "note": hz_note(fe), "midi": hz_midi(fe)}
    pump = ((inst.get("low_end") or {}).get("pump") or {}) if role == "reverse bass" else {}
    hit_f0 = [h.get("f0") for h in inst.get("hit_list") or [] if h.get("f0")]
    center = (pitch or inst.get("pitch") or {}).get("midi") if (rec.get("patch") or {}).get("type") == "kick" else None
    files = write_recreation(rec, idir, inst["id"], label, role, rel, pump, hit_f0, center)
    out = {k: v for k, v in rec.items() if k in REC_KEYS}
    out["_files"], out["_pitch"] = files, pitch
    return out


def refresh(out: Path, res: dict) -> dict:
    """New recreation code on an existing inventory: every instrument is rebuilt from its sample.wav;
    the inventory itself (roles, hits, hit_list, samples) is left exactly as cached."""
    import soundfile as sf
    t0 = time.monotonic()
    log(f"-> instruments: rebuilding {len(res.get('instruments', []))} patches (recreation v{RECREATION_VERSION})")
    for i in res.get("instruments", []):
        p = Path(out) / i["sample"]["sample"]
        y, sr = sf.read(str(p), dtype="float32", always_2d=True)
        got = rebuild_one(i, y.mean(axis=1), sr, p.parent)
        files, pitch = got.pop("_files"), got.pop("_pitch")
        if pitch:
            i["pitch"] = pitch
        for k in REC_FILE_KEYS:
            i["sample"].pop(k, None)
        i["sample"].update(files)
        i["recreation"] = got
    res["recreation_version"] = RECREATION_VERSION
    res["fit_seconds"] = r(time.monotonic() - t0, 1)
    write_json(Path(out) / "work" / "instruments.json", res)
    return res


# =========================================================================================== where

def where(times: list[float], track: dict) -> dict:
    secs = track.get("sections") or []
    per = []
    ts = np.array(sorted(times))
    for s in secs:
        n = int(np.sum((ts >= s["start"]) & (ts < s["end"])))
        if n:
            per.append({"id": s["id"], "label": s.get("label"), "hits": n})
    spans = []
    for t in ts:
        if spans and t - spans[-1][1] <= 4.0:
            spans[-1][1] = float(t)
        else:
            spans.append([float(t), float(t)])
    return {"sections": per, "spans": [[r(a, 2), r(b, 2)] for a, b in spans[:12]], "n_spans": len(spans),
            "first": r(ts[0], 2) if len(ts) else None, "last": r(ts[-1], 2) if len(ts) else None}


# =========================================================================================== low end

def _near(times, ref, tol) -> np.ndarray:
    """Per time: is there a `ref` point within `tol` s?"""
    times = np.asarray(times, float)
    ref = np.asarray(ref, float)
    if not len(ref) or not len(times):
        return np.zeros(len(times), bool)
    j = np.clip(np.searchsorted(ref, times), 1, max(1, len(ref) - 1))
    return np.minimum(np.abs(ref[np.minimum(j, len(ref) - 1)] - times), np.abs(ref[j - 1] - times)) < tol


def low_end(stems: dict, track: dict) -> dict:
    """Per section: the bass stem's level, the drums stem's low band (< 150 Hz), and the bass stem's
    beat-folded envelope (10 ms RMS over every beat, averaged in 16 steps): how deep it dips on the
    beat (pump_db) and where in the beat it dips and peaks (0 = on the beat, 0.9 = just before the
    next). A bass that dips 10+ dB on each beat and peaks late is ducked by the beat: a sidechain
    pump / reverse-bass shape. `layers_env_r`: per other stem, the correlation of its 10 ms envelope
    with the bass stem's (near +1 = one layer moving together; negative = they take turns, one filling
    the other's gaps). Empty without a bass stem or a beat grid."""
    beats = np.asarray((track.get("rhythm") or {}).get("beats") or [], float)
    if "bass" not in stems or len(beats) < 8:
        return {}
    from scipy.signal import butter, sosfiltfilt
    yb = stems["bass"].y.astype(np.float64)
    yd = (sosfiltfilt(butter(4, 150, btype="low", fs=AR, output="sos"), stems["drums"].y.astype(np.float64))
          if "drums" in stems else None)
    db = lambda x: float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)) if len(x) else -120.0
    out = []
    for sec in track.get("sections") or []:
        bs = beats[(beats >= sec["start"]) & (beats < sec["end"])]
        if len(bs) < 8:
            continue
        a, b = int(sec["start"] * AR), int(sec["end"] * AR)
        rows = []
        for b0, b1 in zip(bs[:-1], bs[1:]):
            i0, i1 = int(b0 * AR), int(b1 * AR)
            if i1 - i0 < 160 or i1 > len(yb):
                continue
            edges = np.linspace(i0, i1, 17).astype(int)
            rows.append([db(yb[edges[k]:edges[k + 1]]) for k in range(16)])
        if not rows:
            continue
        prof = np.mean(rows, axis=0)
        h = int(0.01 * AR)
        env = lambda x: 20 * np.log10(np.sqrt(np.mean(x[: len(x) // h * h].reshape(-1, h).astype(np.float64) ** 2, axis=1)) + 1e-9)
        eb = env(yb[a:b])
        layers = {}
        for n, st in stems.items():
            if n == "bass" or len(st.y) < b:
                continue
            eo = env(st.y[a:b])
            if len(eo) == len(eb) and eo.std() > 0 and eb.std() > 0:
                layers[n] = r(float(np.corrcoef(eo, eb)[0, 1]), 2)
        out.append({"layers_env_r": layers, "id": sec["id"], "label": sec.get("label"), "_span": [sec["start"], sec["end"]], "bass_db": r(db(yb[a:b]), 1),
                    "drums_low_db": r(db(yd[a:b]), 1) if yd is not None else None,
                    "pump_db": r(float(prof.max() - prof.min()), 1), "dip_at": r(float(np.argmin(prof)) / 16, 2),
                    "peak_at": r(float(np.argmax(prof)) / 16, 2), "profile_db": [r(float(v - prof.max()), 1) for v in prof]})
    return {"sections": out} if out else {}


def _pump_where(times, lowend: dict) -> dict | None:
    """The low_end() row of the section holding most of these hits (where the instrument mostly plays)."""
    rows = (lowend or {}).get("sections") or []
    if not rows or not len(times):
        return None
    ts = np.asarray(times, float)
    best, nbest = None, 0
    for row in rows:
        sec = row["_span"]
        k = int(np.sum((ts >= sec[0]) & (ts < sec[1])))
        if k > nbest:
            best, nbest = row, k
    if best is None:
        return None
    return {"where": f"{best['label'] or 'section'} {best['id']}", "hits_there": nbest,
            **{k: best[k] for k in ("pump_db", "dip_at", "peak_at", "bass_db", "drums_low_db")}}


def pitch_drops(y44: np.ndarray, hits: list[float], n: int = 40) -> list[float]:
    """Per hit (the first `n`): semitones from the pitch in its first 35 ms to the pitch 80-200 ms in
    (+ = falls, as a kick / 808 does). Hits with no pitch in either window are left out."""
    from .sound import pitch_track
    out = []
    for t in hits[:n]:
        i = int(t * SR)
        seg = y44[i:i + int(0.25 * SR)]
        if len(seg) < int(0.22 * SR):
            continue
        ts, fs = pitch_track(seg.astype(np.float64), SR, fmin=25.0, fmax=600.0, hop_s=0.004, win_s=0.025)
        e, l_ = fs[ts < 0.035], fs[(ts > 0.08) & (ts < 0.2)]
        e, l_ = e[np.isfinite(e)], l_[np.isfinite(l_)]
        if len(e) and len(l_):
            out.append(float(12 * np.log2(np.median(e) / np.median(l_))))
    return out


# =========================================================================================== dedupe

def dedupe(insts: list[dict], yc: dict, protect=(("kick", "pitched kick tail"),)) -> tuple[list[dict], list[dict]]:
    """One sound that separation smeared across stems -> one instrument. Every pair of instruments in
    different stems is compared on (1) how many of the smaller one's hits start within 20 ms of a hit
    of the other (the strongest tell: two different sounds rarely start together over and over),
    (2) the Pearson r of their median log-mel shapes, (3) the waveform correlation of the two stems
    (40 Hz - 16 kHz) over those coinciding hits. Merged when (1) >= 60% and ((2) >= 0.9 or (3) >= 0.5).
    `yc(stem)` returns the band-limited 44.1 kHz stem. `protect`: role pairs modelled on purpose as
    two (a kick and its pitched tail in the bass stem). Returns (instruments, pair evidence)."""
    n = len(insts)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    shape = [np.maximum(np.median(np.array([e["shape"] for e in c["events"] if "shape" in e]), axis=0), -60.0)
             if any("shape" in e for e in c["events"]) else None for c in insts]
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = insts[i], insts[j]
            if a["stem"] == b["stem"] or "riser-FX" in (a["role"], b["role"]) or shape[i] is None or shape[j] is None:
                continue
            if (a["role"], b["role"]) in protect or (b["role"], a["role"]) in protect:
                continue
            ta = np.array(sorted(e["start"] for e in a["events"]))
            tb = np.array(sorted(e["start"] for e in b["events"]))
            small, big = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
            hit = _near(small, big, COINCIDE_S)
            co = float(hit.mean()) if len(small) else 0.0
            if co < 0.3:
                continue
            sr_ = float(np.corrcoef(shape[i], shape[j])[0, 1]) if np.std(shape[i]) > 0 and np.std(shape[j]) > 0 else 0.0
            ts = small[hit]
            ts = ts[np.linspace(0, len(ts) - 1, min(len(ts), 32)).astype(int)] if len(ts) else ts
            ya, yb = yc(a["stem"]), yc(b["stem"])
            L = int(0.15 * SR)
            wa = [ya[int(t * SR): int(t * SR) + L] for t in ts if int(t * SR) + L <= min(len(ya), len(yb))]
            wb = [yb[int(t * SR): int(t * SR) + L] for t in ts if int(t * SR) + L <= min(len(ya), len(yb))]
            wr = 0.0
            if wa:
                xa, xb = np.concatenate(wa).astype(np.float64), np.concatenate(wb).astype(np.float64)
                if xa.std() > 0 and xb.std() > 0:
                    wr = float(np.corrcoef(xa, xb)[0, 1])
            merge = co >= 0.6 and (sr_ >= 0.9 or wr >= 0.5)
            pairs.append({"a": f"{a['stem']}:{a['role']}", "b": f"{b['stem']}:{b['role']}", "coincide": r(co, 2),
                          "shape_r": r(sr_, 2), "wave_r": r(wr, 2), "merged": merge})
            if merge:
                parent[root(j)] = root(i)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    out = []
    for g in groups.values():
        if len(g) == 1:
            out.append(insts[g[0]])
            continue
        energy = lambda c: float(np.sum([10 ** (e["peak_db"] / 10) for e in c["events"]]))
        g = sorted(g, key=lambda k: -energy(insts[k]))
        prim = insts[g[0]]
        evs = list(prim["events"])
        have = np.array(sorted(e["start"] for e in evs))
        for k in g[1:]:
            extra = [e for e in insts[k]["events"] if not _near([e["start"]], have, COINCIDE_S)[0]]
            evs += extra
            have = np.array(sorted(e["start"] for e in evs))
        stems_ = sorted({insts[k]["stem"] for k in g}, key=lambda s: STEM_ORDER.index(s) if s in STEM_ORDER else 99)
        ev = [p for p in pairs if p["merged"] and {p["a"], p["b"]} <= {f"{insts[k]['stem']}:{insts[k]['role']}" for k in g}]
        co = min(p["coincide"] for p in ev) if ev else 0.0
        out.append({**prim, "events": evs, "hits": len(evs), "stems_merged": stems_,
                    "why": prim["why"] + (f"; separation spread it across the {'/'.join(stems_)} stems (the same onsets within "
                                          f"20 ms for {co:.0%}+ of hits, spectral shape r up to "
                                          f"{max(p['shape_r'] for p in ev):.2f}, waveform r up to {max(p['wave_r'] for p in ev):.2f}): "
                                          f"one instrument, measured on their sum")})
    return out, pairs


# =========================================================================================== main pass

def analyse(out: Path, track: dict, force: bool = False) -> dict:
    """The whole pass (inventory -> kit -> recreation); cached in work/instruments.json. Writes the
    audio into remake/instruments/ as it goes."""
    out = Path(out)
    cache = out / "work" / "instruments.json"
    kind, srcs = sources(out, track)
    sig = {k: [p.stat().st_size, int(p.stat().st_mtime)] for k, p in sorted(srcs.items())}
    got = read_json(cache)
    if not force and got and got.get("version") == VERSION and got.get("sources") == sig and all(
            (out / i["sample"]["sample"]).exists() for i in got.get("instruments", [])):
        # same inventory; patches from older recreation code are rebuilt from the cached samples
        return got if got.get("recreation_version") == RECREATION_VERSION else refresh(out, got)
    t0 = time.monotonic()
    log(f"-> instruments: {kind}, stems {sorted(srcs)}")
    snd = track.get("sound") or {}
    kick_meas = snd.get("kick") or {}
    kick_split = "bass" in (kick_meas.get("measured_on") or "") and "drums" in srcs and "bass" in srcs
    stems: dict[str, Stem] = {}
    y44: dict[str, np.ndarray] = {}
    dropped: list[dict] = []
    # clean: a DC offset is not a sound (Demucs carries the master's offset into every stem, and an
    # empty stem is then nothing but that offset, which every later step would read as one huge hit)
    y22s, clean = {}, {}
    for name, p in srcs.items():
        raw = decode(p, AR, mono=True)
        y22s[name] = _hp(raw, AR)
        clean[name] = {"dc": float(raw.mean()),
                       "ac_db": float(20 * np.log10(np.sqrt(np.mean(y22s[name].astype(np.float64) ** 2)) + 1e-12))}
    loudest = max((c["ac_db"] for c in clean.values()), default=-120.0)
    for name, p in srcs.items():
        c = clean[name]
        if c["ac_db"] < -100:
            continue
        if kind == "song" and c["ac_db"] < loudest - EMPTY_STEM_DB:
            dc_db = 20 * np.log10(abs(c["dc"]) + 1e-12)
            dropped.append({"stem": name, "role": "(whole stem)", "hits": 0,
                            "why": (f"empty: after removing a DC offset of {c['dc']:+.4f} ({dc_db:.0f} dBFS) the stem holds only "
                                    f"{c['ac_db']:.0f} dBFS of sound, {loudest - c['ac_db']:.0f} dB under the loudest stem; "
                                    f"separation left nothing here, and what looked like hits was the offset")})
            continue
        aux = y22s.get("bass") if (name == "drums" and kick_split) else None
        stems[name] = Stem(name, y22s[name], name in TONAL, low_aux=aux)
        y44[name] = _hp(decode(p, SR, mono=True), SR)
    del y22s
    mpath = out / "work" / "master.wav"
    clip = clip_mask(decode(mpath, SR, mono=False)) if mpath.exists() else None
    band_cache: dict[str, np.ndarray] = {}

    def yc(name):
        """The 40 Hz - 16 kHz band of a stem at 44.1 kHz (what hits are compared on), made once."""
        if name not in band_cache:
            band_cache[name] = _bandlimit(y44[name], SR)
        return band_cache[name]

    beats = np.asarray((track.get("rhythm") or {}).get("beats") or [], float)
    lowend = low_end(stems, track) if kind == "song" else {}

    def bass_ctx(evs: list[dict]) -> dict:
        """Low-end evidence for bass-stem events: on the beat? opening pitch drop? pumped?"""
        if len(beats) < 8 or "bass" not in y44:
            return {}
        times = [e["start"] for e in evs]
        got = {"on_beat": float(_near(times, beats, 0.04).mean()), "pump": _pump_where(times, lowend)}
        drops = pitch_drops(y44["bass"], [e["start"] for e in sorted(evs, key=lambda e: -e["peak_db"])])
        if len(drops) >= 5:
            got["drop_share"] = float(np.mean(np.array(drops) >= 3))
            got["drop_st"] = float(np.median(drops))
            got["drop_n"] = len(drops)
        return got

    cands: list[dict] = []
    onsets: dict[str, np.ndarray] = {}
    kick_times = np.array(sorted(n["start"] for n in ((track.get("_notes") or {}).get("drums") or []) if n.get("voice") == "kick"))

    def near_share(times, ref, tol):
        if not len(ref) or not len(times):
            return 0.0
        times = np.asarray(times)
        j = np.clip(np.searchsorted(ref, times), 1, max(1, len(ref) - 1))
        d = np.minimum(np.abs(ref[np.minimum(j, len(ref) - 1)] - times), np.abs(ref[j - 1] - times))
        return float(np.mean(d < tol))

    def after_share(times, ref, lo, hi):
        """Share of `times` that fall within [kick + lo, kick + hi] of some kick."""
        if not len(ref) or not len(times):
            return 0.0
        times = np.asarray(times)
        j = np.clip(np.searchsorted(ref, times - hi), 0, len(ref) - 1)
        ok = np.zeros(len(times), bool)
        for dj in (0, 1, 2):
            k = np.clip(j + dj, 0, len(ref) - 1)
            dt = times - ref[k]
            ok |= (dt >= lo) & (dt <= hi)
        return float(np.mean(ok))

    for name in sorted(stems, key=lambda s: STEM_ORDER.index(s) if s in STEM_ORDER else 99):
        st = stems[name]
        spans = detect(st)
        onsets[name] = np.array([a for a, _ in spans])
        evs = features(st, spans)
        if len(evs) < MIN_HITS:
            continue
        lab = cluster(evs, st.tonal)
        groups = [[evs[i] for i in np.where(lab == j)[0]] for j in range(lab.max() + 1)]
        for g in groups:
            s = summarize(g)
            times = [e["start"] for e in g]
            ctx = {"hits": len(g), "kick_tail_hz": kick_meas.get("tail_hz"), "low_aux": name == "drums" and kick_split}
            if name in ("drums", "bass"):
                # onsets here are backtracked (a few 10s of ms early); the bass stem's share of a split
                # kick starts after the sweep (~40 ms late): so 'on a kick' = from 60 ms before to 120 ms after
                ctx["kick_share"] = after_share(times, kick_times, -0.06, 0.12 if name == "bass" else 0.06)
            if name == "bass":
                ctx["ends_on_kick"] = near_share([e["end"] for e in g], kick_times, 0.06)
                ctx.update(bass_ctx(g))
            role, label, why = name_role(name, s, ctx)
            cands.append({"stem": name, "role": role, "label": label, "why": why, "summary": s, "events": g,
                          "hits": len(g)})
        if name == "drums":  # the kick as heard here beats the band-onset sketch: use it for the bass stem
            kt = [e["start"] for c in cands if c["stem"] == "drums" and c["role"] == "kick" for e in c["events"]]
            if kt:
                kick_times = np.array(sorted(set(kt) | set(kick_times.tolist())))
        log(f"   {name}: {len(evs)} events -> {len(groups)} clusters")
    # risers (songs): from the 'other' stem, where synth FX live
    if kind == "song" and "other" in stems:
        rs = risers(stems["other"], track)
        if rs:
            evs = [{"start": a, "end": b, "dur": b - a, "riser": m, "peak_db": float(stems["other"].db[_t2f(a):_t2f(b)].max()),
                    "f0": None, "periodicity": 0.0} for a, b, m in rs]
            rise = float(np.median([m["rise_oct"] for _, _, m in rs]))
            noisy = float(np.median([m["flat"] for _, _, m in rs]))
            cands.append({"stem": "other", "role": "riser-FX",
                          "label": "riser~ (noise sweep)" if noisy > 0.05 else "riser~ (rising tone)",
                          "why": f"before {len(rs)} section starts the sound climbs a median {rise:.1f} octaves (centroid), "
                                 f"level holding or rising", "summary": {"dur": float(np.median([e['dur'] for e in evs]))},
                          "events": evs, "hits": len(evs)})
    # merge same-role clusters within a stem (two 'hat' clusters = one hat with open/closed variety;
    # a kick alone and a kick layered with a clap = one kick). The purest cluster is the CORE: its
    # hits are the ones cut into the sample; the others still count as hits.
    purity = {
              "hat": lambda c: c["summary"].get("high", 0)}
    merged: dict[tuple, dict] = {}
    for c in cands:
        k = (c["stem"], c["role"])
        distinct = c["role"] in ("lead", "screech", "pad", "pluck", "stab", "riser-FX")
        if k in merged and (not distinct or track.get("analysis", {}).get("quick")) and not c["role"].startswith("sfx"):
            m = merged[k]
            score = purity.get(c["role"], lambda x: x["hits"])
            if score(c) > score({"summary": m["core_summary"], "hits": len(m["core"])}):
                m["core"], m["core_summary"], m["why"] = c["events"], c["summary"], c["why"]
            m["events"] = m["events"] + c["events"]
            m["hits"] = len(m["events"])
            m["parts"] += 1
        else:
            if k in merged:
                k = (*k, len(merged))
            merged[k] = {**c, "core": c["events"], "core_summary": c["summary"], "parts": 1}
    for m in merged.values():
        if m["parts"] > 1 and m["role"] != "riser-FX":
            m["summary"] = summarize(m["events"])
            m["why"] += f" (merged from {m['parts']} similar clusters; the sample is cut from the purest, {len(m['core'])} hits)"
    insts = list(merged.values())
    keep = []
    for c in insts:
        need = MIN_HITS_RARE if c["role"] in ("riser-FX", "impact") else MIN_HITS
        if c["hits"] < need:
            dropped.append({"stem": c["stem"], "role": c["role"], "hits": c["hits"], "why": f"fewer than {need} hits"})
        else:
            keep.append(c)
    # one sound smeared across stems -> one instrument (before the cap, so a duplicate never costs a slot)
    keep, pairs = dedupe(keep, yc)
    # importance: how often x how loud (relative to its own stem); cap the track at MAX_INSTRUMENTS
    for c in keep:
        lv = np.median([e["peak_db"] for e in c["events"]]) - stems[c["stem"]].ref_db
        c["importance"] = float(np.log1p(c["hits"]) + lv / 20 + (3 if c["role"] in ("kick", "snare-clap", "hat") else 0)
                                + (1 if c["role"] in ("riser-FX", "ride-crash", "pitched kick tail", "kick-bass", "vocal") else 0))
    keep.sort(key=lambda c: -c["importance"])
    for c in keep[MAX_INSTRUMENTS:]:
        dropped.append({"stem": c["stem"], "role": c["role"], "hits": c["hits"],
                        "why": f"over the cap of {MAX_INSTRUMENTS} instruments (least hits x level)"})
    keep = keep[:MAX_INSTRUMENTS]
    keep.sort(key=lambda c: (STEM_ORDER.index(c["stem"]) if c["stem"] in STEM_ORDER else 99,
                             ROLE_ORDER.index(c["role"]) if c["role"] in ROLE_ORDER else 99, -c["hits"]))
    d = out / DIR
    result = []
    fit_secs = 0.0
    for c in keep:
        slug = c["role"].replace("/", "-").replace(" ", "-")
        iid = f"{len(result) + 1:02d}-{slug}"
        idir = d / iid
        times = sorted(e["start"] for e in c["events"])
        ev_sorted = sorted(c["core"], key=lambda e: e["start"])   # the hits the sample is cut from
        hits = [e["start"] for e in ev_sorted]
        stem = c["stem"]
        measured_on = f"{stem} stem"
        src44, src_c, iso_stems = y44[stem], yc(stem), stems
        if c.get("stems_merged"):
            src44 = sum(y44[s_] for s_ in c["stems_merged"])
            src_c = sum(yc(s_) for s_ in c["stems_merged"])
            iso_stems = {n: s_ for n, s_ in stems.items() if n == stem or n not in c["stems_merged"]}
            measured_on = " + ".join(c["stems_merged"]) + " stems summed (separation spread this one sound across them)"
        if c["role"] == "kick" and kick_split:
            src44 = y44["drums"] + y44["bass"]
            src_c = yc("drums") + yc("bass")
            measured_on = "drums + bass stems (the kick's low end was split into the bass stem)"
        if c["role"] == "riser-FX":
            L = float(max(e["dur"] for e in ev_sorted)) + 0.05
            iso = np.array([1.0 - 0.1 * i for i in range(len(hits))])  # risers: the first, cleanest is as good as any
        else:
            durs = np.array([e["dur"] for e in ev_sorted])
            if stem in ("drums", "clip", "effects"):   # one-shots: about one typical hit long
                L = float(np.clip(np.median(durs) * 1.2, 0.08, 1.0))
            else:
                L = float(np.clip(np.percentile(durs, 75) * 1.5, 0.08, 2.0))
            if c["role"] in ("kick", "pitched kick tail", "kick-bass"):
                # a kick lasts until the next kick at most (hardstyle tails are cut there): when most
                # kicks are followed by another within a second, the sample is one kick-to-kick gap long
                # ... or until the next hit of anything in its stem: that gap, not a level jump, ends the
                # sample (a hardstyle tail dips and swells on its own)
                on = onsets[stem]
                j = np.searchsorted(on, np.array(hits) + 0.03)
                gaps = (on[np.minimum(j, len(on) - 1)] - np.array(hits))[j < len(on)]
                gaps = gaps[(gaps > 0.12) & (gaps < 1.0)]
                L = float(np.clip(np.median(gaps) * 0.95, 0.15, 1.0)) if len(gaps) >= 0.5 * len(hits) else float(np.clip(L, 0.5, 1.0))
            peak_ref = float(np.median([e["peak_db"] for e in ev_sorted]))
            iso = _isolation(hits, L, iso_stems, stem, onsets[stem], peak_ref)
        ex = extract(src44, hits, iso, L, trim=c["role"] != "riser-FX",
                     # sound effects: the span is already onset-to-onset, and gravel / debris is made of
                     # micro-transients that are part of the one sound
                     new_hit_after_ms=1e4 if (c["role"] in ("kick", "pitched kick tail", "kick-bass") or stem in ("clip", "effects")) else 50.0,
                     yc=src_c, clip=clip)
        if not ex:
            dropped.append({"stem": stem, "role": c["role"], "hits": c["hits"], "why": "no hit could be cut cleanly"})
            continue
        chk = sanity(ex["raw"], SR)
        if chk["reject"]:
            dropped.append({"stem": stem, "role": c["role"], "hits": c["hits"], "why": f"sample rejected: {chk['reject']}"})
            continue
        label = c["label"]
        role = c["role"]
        why = c["why"]
        typ = SYNTH_FOR.get(role)
        if role == "snare-clap":
            nb = clap_bursts(ex["sample"], SR)
            if 3 <= nb <= 5:
                label, typ = "clap~", "clap"
                why += f"; {nb} quick bursts in the first 45 ms (a clap's signature)"
            else:
                label = "snare~" if nb < 3 else "snare / clap~"
                why += (f"; {nb} burst(s) in the first 45 ms (no clap flutter)" if nb < 3 else
                        f"; {nb} level peaks in the first 45 ms: too many for a clap's 3-4 bursts (noisy / layered)")
        if role == "vocal":
            share = ex["repeats"] / max(1, ex["candidates"] - 1)
            if ex["same_recording"] and share >= 0.15:
                role, label = "vocal chop", "vocal chop~"
                why += (f"; {ex['repeats']} of {ex['candidates']} sampled hits replay the same recording (r >= 0.6): "
                        f"a chopped vocal sample triggered again and again")
            else:
                why += (f"; only {ex['repeats']} of {ex['candidates']} sampled hits replay the same recording: sung / "
                        f"spoken phrases, not one chop replayed")
        if role == "kick" and lowend.get("sections"):
            # the kick split: loud sections with no kick of their own, where the bass is ducked on the beat
            # sections where it really plays (a stray mis-detected hit or two does not count)
            ks = {s_["id"] for s_ in where(times, track)["sections"] if s_["hits"] >= max(3, 0.05 * len(times))}
            gone = [x for x in lowend["sections"] if x["id"] not in ks and x["drums_low_db"] is not None
                    and x["bass_db"] - x["drums_low_db"] >= 15 and x["pump_db"] >= 10
                    and (x["dip_at"] <= 0.25 or x["dip_at"] >= 0.95)]   # ducked ON the beat, not sparse notes
            if gone:
                names = ", ".join(f"{x['label'] or 'section'} {x['id']}" for x in gone)
                lo = min(x["bass_db"] - x["drums_low_db"] for x in gone)
                pump = min(x["pump_db"] for x in gone)
                why += (f"; it does not play in {names}: there the drums stem has no low kick (its low band sits {lo:.0f}+ dB "
                        f"under the bass stem) and the bass dips {pump:.0f}+ dB on every beat, so the beat's weight in those "
                        f"sections is the ducked bass, not a separate kick")
        le = bass_ctx(c["events"]) if stem == "bass" else {}
        pitch = None
        if typ == "tonal" or role in ("kick", "tom", "pitched kick tail", "kick-bass", "vocal", "vocal chop", "sub bass", "bass", "sfx-thump"):
            f = sample_pitch(ex["sample"], SR, PITCH_RANGE.get(stem, (30.0, 1600.0)))
            if role in ("kick", "pitched kick tail") and kick_meas.get("tail_hz"):
                f = f or kick_meas["tail_hz"]
            if f:
                pitch = {"hz": r(f, 1), "note": hz_note(f), "midi": hz_midi(f)}
        files = {"sample": f"{DIR}/{iid}/sample.wav", "best_hit": f"{DIR}/{iid}/best_hit.wav"}
        write_wav(idir / "sample.wav", ex["sample"])
        write_wav(idir / "best_hit.wav", ex["best"])
        tf = time.monotonic()
        rec = rebuild_one({"id": iid, "role": role, "label": label, "pitch": pitch,
                           "low_end": {"pump": le.get("pump")} if le else {},
                           "hit_list": [{"f0": e.get("f0")} for e in c["events"]]}, ex["sample"], SR, idir,
                          budget=64 if track.get("analysis", {}).get("quick") else None)
        fit_secs += time.monotonic() - tf
        files.update(rec.pop("_files"))
        pitch = rec.pop("_pitch") or pitch
        smp = ex["sample"]
        s = c["summary"]
        ev_keys = ("dur", "attack_ms", "decay_db_s", "centroid", "cen_slope", "flat", "low", "high", "periodicity",
                   "pitch_move_st", "density", "peak_pos", "f0", "tonal_share")
        result.append({
            "id": iid, "role": role, "label": label, "stem": stem, "measured_on": measured_on, "why": why,
            **({"stems": c["stems_merged"]} if c.get("stems_merged") else {}),
            "hits": c["hits"], "where": where(times, track), "pitch": pitch,
            # every hit of this instrument (all clustered events, not only the clean ones the sample
            # is cut from): onset, end, peak level and pitch. Drives patterns.py and the remakes.
            "hit_list": [{"t": r(e["start"], 4), "end": r(e["end"], 4), "db": r(e.get("peak_db", 0.0), 1),
                          "f0": (r(e["f0"], 2) if e.get("f0") else None)}
                         for e in sorted(c["events"], key=lambda e: e["start"])],
            "evidence": {k: r(s[k], 3) for k in ev_keys if s.get(k) is not None},
            **({"low_end": {"on_beat": r(le["on_beat"], 2), "pitch_drop_share": _rn(le.get("drop_share"), 2),
                            "pitch_drop_st": _rn(le.get("drop_st"), 1), "pitch_drop_n": le.get("drop_n", 0),
                            "pump": le.get("pump")}} if le else {}),
            **({"riser": [e["riser"] for e in ev_sorted]} if role == "riser-FX" else {}),
            "sample": {**files, "from": ex["how"], "stacked": ex["stacked"], "best_hit_at_s": r(ex["best_t"], 2),
                       "length_ms": r(len(smp) / SR * 1000, 0),
                       "rms_db": r(20 * np.log10(np.sqrt(np.mean(smp.astype(np.float64) ** 2)) + 1e-9), 1),
                       "peak_dbfs": -1.0, "same_recording": ex["same_recording"], "flat_top": ex["flat_top"],
                       "master_clip_share": ex["clip_share"], "sanity": chk},
            "recreation": rec,
        })
    res = {"version": VERSION, "recreation_version": RECREATION_VERSION, "kind": kind, "sources": sig, "stems": sorted(stems), "n": len(result), "instruments": result,
           "dropped": dropped, "seconds": r(time.monotonic() - t0, 1), "fit_seconds": r(fit_secs, 1), "dir": DIR,
           "stem_levels": {k: {"dc": r(v["dc"], 4), "sound_dbfs": r(v["ac_db"], 1)} for k, v in clean.items()},
           "dedupe": pairs,
           "low_end": [{k: v for k, v in x.items() if not k.startswith("_")} for x in lowend.get("sections", [])]}
    for k, i in zip(_keys(result), result):
        i["sfz_key"] = k
    _prune(d, {i["id"] for i in result})
    write_json(cache, res)
    return res


OWN_FILES = ("sample.wav", "best_hit.wav", "instrument.sfz", *RECREATION_FILES)


def _prune(d: Path, keep: set[str]) -> None:
    """Remove the files this module wrote into NN-role folders of an earlier, different inventory
    (and the folder once empty). Nothing else is touched."""
    import re
    if not d.exists():
        return
    for sub in d.iterdir():
        if sub.is_dir() and re.match(r"^\d\d-", sub.name) and sub.name not in keep:
            for f in OWN_FILES:
                (sub / f).unlink(missing_ok=True)
            _drop_multisample(sub)
            try:
                sub.rmdir()
            except OSError:
                pass


def _keys(insts: list[dict]) -> list[int]:
    """Drums on GM keys (kick 36, snare 38, clap 39, closed hat 42...); everything else from 60 up."""
    used, out, nxt = set(), [], 60
    for i in insts:
        lab = i["label"]
        fam = ("clap" if lab.startswith("clap") else "snare" if i["role"] == "snare-clap" else i["role"])
        k = next((g for g in GM.get(fam, []) if g not in used), None)
        if k is None:
            while nxt in used:
                nxt += 1
            k = nxt
        used.add(k)
        out.append(k)
    return out


# =========================================================================================== outputs

def summary(res: dict) -> dict:
    """The compact block for track.json["instruments"]."""
    return {"n": res.get("n", 0), "dir": res.get("dir", DIR), "kind": res.get("kind"), "seconds": res.get("seconds"),
            "dropped": len(res.get("dropped", [])),
            "list": [{"id": i["id"], "role": i["label"], "stem": i["stem"], "hits": i["hits"],
                      "sections": [s["id"] for s in i["where"]["sections"]], "first": i["where"]["first"],
                      "last": i["where"]["last"], "pitch": (i.get("pitch") or {}).get("note"),
                      "patch": ((i["recreation"].get("patch") or {}).get("type")),
                      "match": i["recreation"].get("match"), "sample": i["sample"]["sample"], "sfz_key": i.get("sfz_key"),
                      "why": i["why"]} for i in res.get("instruments", [])]}


def attach(track: dict, out: Path) -> None:
    """Pipeline hook: run (or reuse) the pass and put the summary on the track. Never raises."""
    try:
        track["instruments"] = summary(analyse(out, track))
    except Exception as e:  # an inventory never breaks a breakdown
        track["instruments"] = {"n": 0, "error": f"{type(e).__name__}: {e}"}


def _sfz(res: dict) -> str:
    lines = ["// kit.sfz - every instrument rea-audio cut from this track, one key each.",
             "// Drums sit on General MIDI keys (kick 36, snare 38, clap 39, closed hat 42, crash 49...);",
             "// everything else from MIDI 60 up. Pitched instruments also have their own instrument.sfz",
             "// (play them across the keyboard).", "<control> default_path=./", ""]
    for i in res["instruments"]:
        k = i["sfz_key"]
        lines.append(f"// {i['id']}: {i['label']} ({i['hits']} hits, {i['stem']} stem)")
        lines.append(f"<region> sample={i['id']}/sample.wav key={k} pitch_keycenter={k} loop_mode=one_shot")
    return "\n".join(lines) + "\n"


def _inst_sfz(i: dict) -> str:
    c = i["pitch"]["midi"]
    return (f"// {i['id']}: {i['label']}. The sample plays {i['pitch']['note']} ({i['pitch']['hz']} Hz) = MIDI {c};\n"
            f"// other keys pitch it up / down.\n<region> sample=sample.wav lokey=0 hikey=127 pitch_keycenter={c}\n")


def _readme(res: dict, track: dict, out: Path | None = None) -> str:
    slug = Path((track.get("source") or {}).get("path", "track")).stem
    L = [f"INSTRUMENTS - the sounds in this track, as a kit you can load and patches you can rebuild",
         "", "Every role name ends in ~ : it is INFERRED from measurements (the numbers are in instruments.json,",
         "under 'evidence'). 'match' is how close the rebuilt synth sound gets to the extracted sample:",
         "1.0 = identical, 0.85 = close (about 2 dB average difference), 0.6 = same family, clearly different.",
         "", "HOW TO USE",
         "  FL Studio: drag a sample.wav onto the Channel Rack (it opens in Sampler / Audio Clip), or load",
         "    kit.sfz in DirectWave (all instruments on one keyboard). For a pitched instrument, set the",
         "    Sampler's root note to the note given below so the keys play in tune.",
         "  LMMS: drag sample.wav into a new AudioFileProcessor track; for kit.sfz use the sf2/sfz player",
         "    (or load each sample.wav into its own AudioFileProcessor).",
         "  Rebuild in a synth: patch.json lists every knob with its unit; 'how_to' says it in plain words for",
         "    any synth (Vital is free; Serum; FL 3xOsc / Sytrus; LMMS TripleOscillator). recreated.wav is what",
         "    those knobs sound like here, so you can A/B it against sample.wav before you start.",
         "", "FILES PER INSTRUMENT (NN-role/)",
         "  sample.wav     the instrument, cut from the stem (how: see 'from' below)",
         "  best_hit.wav   the single cleanest hit, raw",
         "  recreated.wav  the rebuilt sound (not for vocals): the fitted synth patch rendered, starting on the attack.",
         "                 When the folder also holds transient.wav it is a HYBRID: the real first 20 ms of the hit",
         "                 + the synth from there on (recreated_synth.wav = the synth alone)",
         "  patch.json     the fitted knobs + match score + plain-words recipe (+ 'alternative': the other way it was",
         "                 rebuilt, e.g. the plain-knob saw recipe next to a wavetable patch)",
         "  wavetable.wav  pitched instruments: ONE CYCLE of the sound's own waveform (2048 samples). Drag it into",
         "                 Vital / Serum as a wavetable, or loop it in any sampler: that is the oscillator",
         "  wavetable_frames.wav  the same cycle measured at up to 6 moments from attack to end (frames of 2048",
         "                 samples): import as a wavetable and sweep the position to get the sound's movement",
         "  multisample.sfz + multisample/   the rebuilt patch (synth only) rendered at 5 pitches, mapped across the",
         "                 keyboard: a playable instrument made of no audio from the track",
         "  instrument.sfz pitched instruments only: the sample mapped across the keyboard",
         "  rebuilt/       THE REBUILD (python -m rea_audio.instruments rebuild): a synth fitted to MANY hits at once,",
         "                 so it holds no audio from the track and none of the stem's bleed. params.json = every knob;",
         "                 drums: oneshot/ (velocity layers x round robins) + NN-role.sfz; pitched: cycle.wav (the",
         "                 oscillator), note.wav, demo-on-the-song.wav, multisample/ + multisample.sfz, NN-role.sf2",
         "  reference-from-song.wav / reference-clean-stack.wav   what a rebuild is compared WITH (the cut sample; the",
         "                 stack of every hit with the bleed averaged out). References only: they are never what plays", ""]
    rb = rebuilt_of(Path(out)) if out is not None else {}
    for i in res["instruments"]:
        w = i["where"]
        secs = ", ".join(f"{s['label']} ({s['id']}, {s['hits']})" for s in w["sections"][:6])
        more = f" +{len(w['sections']) - 6} more" if len(w["sections"]) > 6 else ""
        L.append(f"{i['id']}  {i['label']}   [{i['stem']} stem, {i['hits']} hits, key {i['sfz_key']}]")
        L.append(f"  why: {i['why']}")
        L.append(f"  plays: {w['first']}s - {w['last']}s" + (f"; sections: {secs}{more}" if secs else ""))
        if i.get("pitch"):
            L.append(f"  pitch: {i['pitch']['note']} ({i['pitch']['hz']} Hz, MIDI {i['pitch']['midi']}) - the sampler root note")
        L.append(f"  sample: {i['sample']['from']}; {i['sample']['length_ms']:.0f} ms; measured on the {i['measured_on']}")
        flags = ((i["sample"].get("sanity") or {}).get("flags")) or []
        if flags:
            L.append(f"  check: {'; '.join(flags)} - listen before you trust it")
        le = i.get("low_end") or {}
        if le.get("pump"):
            pm = le["pump"]
            L.append(f"  low end: in {pm['where']} the bass stem's level over each beat swings {pm['pump_db']:.0f} dB, lowest "
                     f"{pm['dip_at']:.0%} and highest {pm['peak_at']:.0%} of the way through the beat; {le['on_beat']:.0%} of its "
                     f"notes start on a beat")
        rc = i["recreation"]
        if rc.get("skipped"):
            L.append(f"  rebuild: none - {rc['skipped']}")
        elif rc.get("how_to"):
            alt = rc.get("alternative")
            hyb = f", synth alone {rc['match_synth']:.2f}" if rc.get("hybrid") else ""
            L.append(f"  rebuild (match {rc['match']:.2f}{hyb}): {rc['how_to']}"
                     + (f" [{alt.get('wave_name') or alt['type']} fit scored {alt['match']:.2f}]" if alt else ""))
        e = rb.get(i["id"])
        if e:
            L.append(f"  rebuilt/ ({e.get('engine')}): {e.get('words') or 'see rebuilt/params.json'}")
        L.append("")
    if res.get("dropped"):
        L.append("LEFT OUT")
        for x in res["dropped"]:
            L.append(f"  {x['stem']}: {x['role']} ({x['hits']} hits) - {x['why']}")
    return "\n".join(L) + "\n"


def write(track: dict, out: Path) -> dict:
    """Writer (cli.write_outputs): makes sure the kit exists, then writes instruments.json, kit.sfz,
    instrument.sfz files and README.txt into remake/instruments/."""
    out = Path(out)
    res = analyse(out, track)
    if not track.get("instruments") or track["instruments"].get("n") != res.get("n"):
        track["instruments"] = summary(res)  # later writers (AUDIO.md, report) see it this run
    d = out / DIR
    d.mkdir(parents=True, exist_ok=True)
    rb = rebuilt_of(out)
    write_json(d / "instruments.json", dict(res, instruments=[dict(i, rebuild=rb[i["id"]]) if i["id"] in rb else i
                                                              for i in res["instruments"]]))
    write_text(d / "kit.sfz", _sfz(res))
    for i in res["instruments"]:
        if i.get("pitch") and i["pitch"].get("midi") is not None and i["role"] not in ("kick", "snare-clap", "hat", "ride-crash", "perc"):
            write_text(d / i["id"] / "instrument.sfz", _inst_sfz(i))
    write_text(d / "README.txt", _readme(res, track, out))
    return {"dir": DIR, "n": res["n"], "manifest": f"{DIR}/instruments.json", "sfz": f"{DIR}/kit.sfz",
            "readme": f"{DIR}/README.txt"}


# =========================================================================================== the rebuild (dsynth)
#
# The lab's own patches (above) are fitted to ONE cut sample by a small numpy synth. The rebuild is
# the stronger pass: rea_audio.dsynth fits a differentiable synth jointly to MANY hits (torch, GPU,
# minutes per instrument), so what it renders holds no audio from the song and none of the stem's
# bleed. It is a separate, cached step because of what it costs:
#
#     python -m rea_audio.instruments rebuild out/<slug> [--only 05-sub-bass] [--no-fit] [--force]
#
# Per instrument it leaves, next to the lab's files:
#     remake/instruments/NN-role/rebuilt/          MADE BY rea-audio, nothing cut from the song
#         params.json                              every knob in real units (+ "words")
#         pitched: cycle.wav (the oscillator), note.wav, demo-on-the-song.wav (the song's own notes),
#                  multisample/ + multisample.sfz (every key its own render), NN-role.sf2 (the same,
#                  one file: LMMS Sf2 Player, FL, Ableton)
#         drums:   oneshot/*_v<layer>_rr<n>.wav (velocity layers x round robins) + NN-role.sfz
#         rebuild.json                             what was fitted, on what, the judge's numbers
#     remake/instruments/NN-role/reference-from-song.wav     = sample.wav, the hit cut from the stem
#     remake/instruments/NN-role/reference-clean-stack.wav   the stacked clean target (rea_audio.clean)
# The two reference files are what a rebuild is compared WITH; they are never what plays.
# Cache: work/rebuild.json {version, instruments: {id: {...}}}; an instrument is fitted again when
# REBUILD_VERSION, its role or its hit count changed. No torch env / no GPU / a failed fit: the entry
# says why ("skipped") and everything downstream falls back to the lab's own patch.

REBUILD_VERSION = 2            # 2: the entry carries lmms_level (the TripleOscillator level LMMS itself was checked at)
REBUILT = "rebuilt"


def rebuild_kind(inst: dict) -> str | None:
    """'pitched' | 'drum' | None: which differentiable synth can rebuild this role."""
    from .dsynth import drums as dd, pitched as dp
    if inst.get("role") in dd.DRUM_ROLES:
        return "drum"
    if inst.get("role") in dp.PITCHED_ROLES and (inst.get("pitch") or {}).get("hz") and len(inst.get("hit_list") or []) >= 4:
        return "pitched"
    return None


def _put(src: Path, dst: Path) -> None:
    """src -> dst without doubling the bytes when both are on one volume (hard link), else a copy."""
    import os
    import shutil
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.unlink(missing_ok=True)
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _rebuild_sig(inst: dict) -> list:
    return [REBUILD_VERSION, inst.get("role"), len(inst.get("hit_list") or [])]


def _fitted_dir(slug: str, inst: dict, kind: str) -> Path:
    from .dsynth import drums as dd, pitched as dp
    return (dp.DEFAULT_DEST if kind == "pitched" else dd.DEST) / slug / inst["id"]


def _fit_is_usable(d: Path, inst: dict, kind: str) -> bool:
    job = read_json(d / "job.json") or {}
    if not (d / "params.json").exists() or len(job.get("hits") or []) != len(inst.get("hit_list") or []):
        # a kick fitted on the note it plays most keeps fewer hits than the inventory lists
        if not ((d / "params.json").exists() and job.get("pitched_kick")):
            return False
    if kind == "pitched":
        return (d / "cycle.wav").exists() and (d / "notes.json").exists()
    return any((d / "oneshot").glob("*.wav")) if (d / "oneshot").is_dir() else False


def _import_rebuild(out: Path, inst: dict, kind: str, src: Path) -> dict:
    """Copy a fitted folder's products into remake/instruments/<id>/rebuilt/ and describe them."""
    import shutil
    iid = inst["id"]
    idir = out / DIR / iid
    dst = idir / REBUILT
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    rel = lambda p: str(Path(p).relative_to(out)).replace("\\", "/")
    params = read_json(src / "params.json") or {}
    e: dict = {"kind": kind, "engine": f"dsynth.{'pitched' if kind == 'pitched' else 'drums'}", "signature": _rebuild_sig(inst),
               "dir": rel(dst), "fitted_in": str(src).replace("\\", "/"), "files": {}}
    _put(src / "params.json", dst / "params.json")
    e["files"]["params"] = rel(dst / "params.json")
    if kind == "pitched":
        from .dsynth import sf2
        for a, b in (("cycle.wav", "cycle.wav"), ("note.wav", "note.wav"), ("notes.json", "notes.json"),
                     ("demo_song.wav", "demo-on-the-song.wav"), ("multisample.sfz", "multisample.sfz")):
            if (src / a).exists():
                _put(src / a, dst / b)
                e["files"][b.split(".")[0].replace("-", "_")] = rel(dst / b)
        for f in sorted((src / "multisample").glob("*.wav")) if (src / "multisample").is_dir() else []:
            _put(f, dst / "multisample" / f.name)
        if (dst / "multisample.sfz").exists():
            try:
                info = sf2.from_sfz(dst / "multisample.sfz", dst / f"{iid}.sf2", iid, max(0.02, float(params.get("release_ms") or 100.0) / 400.0))
                e["files"]["sf2"] = rel(dst / f"{iid}.sf2")
                e["sf2"] = info
            except Exception as ex:
                e["sf2_error"] = f"{type(ex).__name__}: {ex}"
        rep = read_json(src / "report.json") or {}
        fit = read_json(src / "fit.json") or {}
        ear_ = ((rep.get("judge") or {}).get("ear") or {})
        tri = (rep.get("lmms") or {}).get("tripleoscillator") or {}
        # the linear level at which LMMS's TripleOscillator plays this patch as loud as our own render of
        # it at the song's level (dsynth.pitched.lmms_check, corrected by a second render)
        lv = tri.get("level") if tri.get("rendered") and not tri.get("silent") else None
        e["lmms_level"] = round(float(lv), 4) if lv else round(10 ** (float(params.get("level_db") or 0.0) / 20), 4)
        e.update(words=params.get("words"), loss_db=fit.get("loss_db"), device=fit.get("device"),
                 pump=({k: params["pump"][k] for k in ("depth_db", "dip_at", "peak_at")} if params.get("pump") else None),
                 not_in_lmms=(((rep.get("lmms") or {}).get("tripleoscillator") or {}).get("not_in_lmms")),
                 ear={k: {"score": v.get("score"), "verdict": v.get("verdict")} for k, v in ear_.items() if isinstance(v, dict)})
    else:
        for f in sorted((src / "oneshot").glob("*.wav")):
            _put(f, dst / "oneshot" / f.name)
        shots = sorted(p.name for p in (dst / "oneshot").glob("*.wav"))
        if (src / f"{iid}.sfz").exists():
            _put(src / f"{iid}.sfz", dst / f"{iid}.sfz")
            e["files"]["sfz"] = rel(dst / f"{iid}.sfz")
        n_layers = len(params.get("layers") or [{}])
        hard = dst / "oneshot" / f"{iid}_v{n_layers}_rr1.wav"
        e["files"]["oneshot"] = rel(hard if hard.exists() else dst / "oneshot" / shots[-1])
        lm = read_json(src / "lmms.json") or {}
        num = read_json(src / "numbers.json") or {}
        ear_ = num.get("ear") or {}
        e.update(words=" ".join(params.get("describe") or []) if isinstance(params.get("describe"), list) else params.get("describe"),
                 one_shots=len(shots), layers=n_layers, round_robins=len(params.get("round_robins") or [{}]),
                 lmms={"how": lm.get("how"), "afp_score": lm.get("afp_score"), "why": lm.get("why"),
                       "kicker": (lm.get("kicker") or {}).get("xml") if lm.get("how") == "kicker" else None},
                 ear={k: {"score": v.get("score"), "verdict": v.get("verdict")} for k, v in ear_.items()
                      if isinstance(v, dict) and "score" in v})
    # the references, named for what they are
    smp = out / (inst.get("sample") or {}).get("sample", "-")
    if smp.is_file():
        _put(smp, idir / "reference-from-song.wav")
        e["files"]["reference_from_song"] = rel(idir / "reference-from-song.wav")
    try:
        from . import clean
        tgt = clean.clean_root() / out.name / iid / "target.wav"
        if tgt.is_file():
            _put(tgt, idir / "reference-clean-stack.wav")
            e["files"]["reference_clean_stack"] = rel(idir / "reference-clean-stack.wav")
    except Exception:
        pass
    write_json(dst / "rebuild.json", e)
    return e


def rebuild(out: Path, only: list[str] | None = None, fit: bool = True, force: bool = False, log_=log) -> dict:
    """Rebuild every instrument the differentiable synths can (see the block comment above); cached
    in work/rebuild.json. `fit=False`: only take fits that already exist in the scratch folders.
    Never raises for one instrument: its entry carries "skipped" and the lab's patch stays in use."""
    from . import config
    out = Path(out).absolute()
    lab = read_json(out / "work" / "instruments.json") or {}
    cache = out / "work" / "rebuild.json"
    got = read_json(cache) or {}
    res = {"version": REBUILD_VERSION, "instruments": dict((got.get("instruments") or {}) if got.get("version") == REBUILD_VERSION else {})}
    ids = {i["id"] for i in lab.get("instruments") or []}
    res["instruments"] = {k: v for k, v in res["instruments"].items() if k in ids}
    torch_ok = Path(config.TORCH_PY).is_file()
    for inst in lab.get("instruments") or []:
        iid = inst["id"]
        if only and iid not in only:
            continue
        kind = rebuild_kind(inst)
        if kind is None:
            res["instruments"][iid] = {"skipped": f"no differentiable synth for the role {inst.get('role')!r}"}
            continue
        old = res["instruments"].get(iid) or {}
        if not force and old.get("signature") == _rebuild_sig(inst) and (out / old.get("dir", "-") / "params.json").exists():
            continue
        src = _fitted_dir(out.name, inst, kind)
        try:
            if force or not _fit_is_usable(src, inst, kind):
                if not fit:
                    res["instruments"][iid] = {"skipped": "not fitted yet (run without --no-fit)"}
                    continue
                if not torch_ok:
                    res["instruments"][iid] = {"skipped": f"no torch env ({config.TORCH_PY}): rea-audio setup"}
                    continue
                t0 = time.monotonic()
                log_(f"-> rebuild {out.name}/{iid}: fitting ({kind})")
                if kind == "pitched":
                    from .dsynth import pitched as dp
                    dp.fit_instrument(out, iid)          # the runner takes the GPU lock itself (dsp.gpu_lock)
                else:
                    from .dsynth import drums as dd
                    for d in dd.run_fits(dd.jobs_for(out, only=iid)):
                        dd.finish(d)
                log_(f"   fitted in {time.monotonic() - t0:.0f} s")
            if not _fit_is_usable(src, inst, kind):
                raise RuntimeError(f"the fit left no usable products in {src}")
            res["instruments"][iid] = _import_rebuild(out, inst, kind, src)
        except Exception as ex:
            res["instruments"][iid] = {"skipped": f"{type(ex).__name__}: {ex}"}
            log_(f"   rebuild {iid} failed: {type(ex).__name__}: {ex}")
        write_json(cache, res)
    write_json(cache, res)
    return res


def rebuilt_of(out: Path) -> dict[str, dict]:
    """{instrument id: rebuild entry} for the instruments whose rebuilt files are on disk."""
    out = Path(out)
    got = read_json(out / "work" / "rebuild.json") or {}
    if got.get("version") != REBUILD_VERSION:
        return {}
    return {k: v for k, v in (got.get("instruments") or {}).items()
            if v.get("dir") and (out / v["dir"] / "params.json").exists()}


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m rea_audio.instruments")
    sub = ap.add_subparsers(dest="cmd", required=True)
    rb = sub.add_parser("rebuild", help="rebuild every instrument with the differentiable synths (GPU, minutes each)")
    rb.add_argument("out", nargs="+", help="breakdown folder(s), e.g. out/the-sun-will-rise")
    rb.add_argument("--only", action="append", help="an instrument id (repeatable)")
    rb.add_argument("--no-fit", action="store_true", help="only import fits that already exist")
    rb.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    for o in a.out:
        res = rebuild(Path(o), a.only, fit=not a.no_fit, force=a.force)
        for iid, e in res["instruments"].items():
            print(f"{Path(o).name}/{iid}: " + (f"skipped - {e['skipped']}" if e.get("skipped") else f"{e['kind']} -> {e['dir']}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
