"""Pitch as data: the recording's reference pitch, the scale it actually uses, drones, voice ranges
and drums that hold a pitch (docs/LAYERS.md R6).

Everything here is MEASURED in Hz and cents; the words built on it are inferred and carry `~`.

- reference(): the offset of the whole recording from A4 = 440 Hz at 1-cent resolution. Spectral
  peaks are folded onto one semitone (cents mod 100) and read as a CIRCULAR histogram, so -50 and
  +50 are one place and a record that sits a quarter tone off is not split in two (librosa's
  estimate_tuning stops at -50: old-bessie read exactly -50.0, its limit).
- speed_flag(): an offset over 30 cents is a recording that was played off speed or tuned to an old
  pitch standard; the key then reads between two neighbouring keys, and each key is named with the
  speed it implies ("3.0% fast if they played in D major; 2.7% slow if in Eb major").
- f0_track() / degrees() / pitch_set(): YIN fundamentals (steady frames only) of the melodic stems (never spectral
  peaks: the 5th harmonic sits 14 cents flat and would read as an inflected degree), each frame's
  distance from the nearest step on the measured reference, per pitch class: share of voiced time,
  median cents, spread. A degree whose median sits 15+ cents off is INFLECTED and printed in cents,
  not snapped to a note. The pitch set is stored as cents above the centre's step on the measured
  reference (the same reference as the degree table), so a scale that is not 12 equal steps is
  still data.
- grid_fit(): whether the music uses 12 equal steps is decided from the degrees' CENTRES (median
  cents per pitch class, weighted by share), never from single frames: vibrato and scoops spread a
  sung note 15-25 cents around a centre that sits on the grid (anime-unravel: frame median 17.7 c,
  every degree centre within 10 c). The spread is reported on its own.
- low_register() / drone(): the lowest strong pitch per frame of the instrumental part. One pitch
  class (with its fifth) holding more than 60% of that time is a drone; chords and roman numerals are
  then a translation the music does not ask for (harmony.analyse suppresses them).
- over_drone(): over a drone, YIN on any one stem locks onto the drone (fiddle-stepp: the separator
  split one fiddle three ways and every stem read C# 58-81%), so the melody is measured on
  work/master.wav as the strongest harmonic series that is NOT the drone's: the drone's harmonics are
  masked out of the spectrum first. Notes that coincide with them (the drone note and its fifth in
  every octave) cannot be told from the drone, so they count with the drone row.
- third(): over a drone there are no chords to carry a mode, so major or minor is printed only when
  the melody's third has a real share and sits within 15 cents of a 12-step third; otherwise the key
  reads "Db + Ab drone, no third" or "..., third between minor and major (~372 c)".
- voice_range(): a voice is a range and a centre (the median and 10th-90th percentile of its
  pYIN-voiced frames, voice_f0), never one sampler root note.
- tuned_drums(): low percussive hits whose spectrum keeps one narrow peak for 300 ms or more are a
  drum tuned to a note (timpani-like when the pitch is steady).

attach(track, out) puts it all on track.json (track["tuning"], track["voice_ranges"],
track["tuned_drums"]), cached in work/pitch.json.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .util import r

VERSION = 3               # 2: grid fit from degree centres, pitch measured over the drone; 3: voice top note,
                          # tuned-drum groups within 50 c merged
SPEED_CENTS = 30.0        # |offset| above this: off speed or an old pitch standard (old-bessie -48)
INFLECTED_CENTS = 15.0    # a degree whose median sits this far off its step is printed in cents
FITS_12_CENTS = 10.0      # degree centres sit on average within this of the grid: 12 equal steps (unravel 5.3, caruso 5.6; old-bessie's blue thirds 12.9)
THIRD_MIN_SHARE = 0.05    # over a drone, the third needs this share of the melody's held notes to carry a mode
THIRD_STEP_CENTS = 15.0   # ... and to sit this close to 300 (minor) or 400 (major) cents above the centre
DRONE_MASK_CENTS = 50.0   # over_drone(): spectrum bins this close to a drone harmonic are the drone's
DEGREE_MIN_SHARE = 0.03   # a pitch class needs this share of voiced time to be a member of the set
DRONE_SHARE = 0.60        # one pitch class + its fifth over this share of low-register time = drone
DRONE_TOP_MIN = 0.55      # ... and the drone note alone at least this much: a bass walking I-V-I (Em Am B Em: E 50%, B 25%) is not a drone (folk-tuva 0.64, fiddle-stepp 0.74, pop 0.18-0.27)
MOVES_MIN = 0.08          # a second low note this common is where the drone moves to
SUNG_GRID_CENTS = 23.0    # a voice stem whose held pitches sit further than this off the grid is talk/bleed
VOICE_MIN_S = 10.0        # a voice range needs this many seconds of held pitch (a residue stem has ~4)
VOICE_TOP_S = 1.0         # the top of a voice: the highest note with this much held pitch on it in all (stray
                          # octave jumps and scoops are a few frames; a sung high note in two choruses is seconds)
TUNED_HOLD_S = 0.30       # a low hit holding one narrow peak this long is a tuned drum
TUNED_SHARE = 0.70        # ... on this share of all low hits (anthem-mongolia 0.89; folk-tuva 0.64, rock kits 0.1-0.3)
TUNED_PROM_DB = 12.0      # ... peak over the 30-400 Hz median by this much
TUNED_MERGE_CENTS = 50.0  # two tuned-hit groups whose median pitches sit this close are one drum's ring
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
DEGREE = ["1", "b2", "2", "b3", "3", "4", "#4", "5", "b6", "6", "b7", "7"]


def midi_of(hz):
    return 69.0 + 12.0 * np.log2(np.asarray(hz, float) / 440.0)


def note(midi: float) -> str:
    m = int(round(midi))
    return f"{NAMES[m % 12]}{m // 12 - 1}"


def note_with_cents(hz: float, ref_cents: float = 0.0) -> dict:
    """{'note', 'hz', 'cents'}: the nearest step on the measured reference and the distance from it."""
    m = float(midi_of(hz)) - ref_cents / 100.0
    return {"note": note(m), "hz": r(hz, 1), "cents": r((m - round(m)) * 100, 0)}


# ---------------------------------------------------------------- reference pitch

def _circular_peak(dev: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """dev: cents in [0, 100); w: weights. -> (offset in (-50, 50], resultant length 0..1).
    Circular histogram (1-cent bins, 3-cent Gaussian smoothing), peak, then the weighted circular
    mean of the samples within 20 cents of the peak."""
    if len(dev) == 0 or float(w.sum()) <= 0:
        return 0.0, 0.0
    hist = np.bincount(np.floor(dev).astype(int) % 100, weights=w, minlength=100)
    k = np.arange(-10, 11)
    g = np.exp(-0.5 * (k / 3.0) ** 2)
    sm = sum(g[i] * np.roll(hist, int(k[i])) for i in range(len(k)))
    pk = int(np.argmax(sm)) + 0.5
    d = (dev - pk + 50) % 100 - 50
    near = np.abs(d) <= 20
    ang = 2 * np.pi * dev / 100.0
    if near.any():
        a = ang[near]
        pk = (np.degrees(np.arctan2((w[near] * np.sin(a)).sum(), (w[near] * np.cos(a)).sum())) / 3.6) % 100
    R = float(np.hypot((w * np.sin(ang)).sum(), (w * np.cos(ang)).sum()) / w.sum())
    off = pk if pk <= 50 else pk - 100
    return float(off), R


def reference(y: np.ndarray, sr: int, max_s: float = 120.0) -> dict:
    """The recording's reference pitch. {'cents': offset of A from 440 Hz (-50, 50], 'ref_hz': A4,
    'concentration': 0 (no grid) .. 1 (every peak on one grid), 'peaks': n}. Spectral peaks 60-2000
    Hz of the harmonic part, weighted by magnitude."""
    import librosa
    y = np.asarray(y[: int(sr * max_s)], dtype=np.float32)
    if y.size < sr // 2 or np.abs(y).max() < 1e-6:
        return {"cents": 0.0, "ref_hz": 440.0, "concentration": 0.0, "peaks": 0}
    h = librosa.effects.harmonic(y, margin=1.0)
    p, m = librosa.piptrack(y=h, sr=sr, n_fft=4096, hop_length=1024, fmin=60.0, fmax=2000.0, threshold=0.05)
    sel = (p > 0) & (m > 0)
    if sel.sum() < 20:
        return {"cents": 0.0, "ref_hz": 440.0, "concentration": 0.0, "peaks": int(sel.sum())}
    mags = m[sel]
    keep = mags >= np.median(mags)
    f, w = p[sel][keep], mags[keep]
    dev = (1200.0 * np.log2(f / 440.0)) % 100.0
    off, R = _circular_peak(dev, w)
    return {"cents": r(off, 0), "ref_hz": r(440.0 * 2 ** (off / 1200.0), 1), "concentration": r(R, 2),
            "peaks": int(len(f))}


def speed_flag(cents: float, key: dict | None = None) -> dict | None:
    """An offset over SPEED_CENTS: the copy was likely played off speed (or tuned to an old pitch
    standard), and the key reads between two neighbours. None when the offset is ordinary."""
    if cents is None or abs(cents) <= SPEED_CENTS:
        return None
    # the copy sits between two steps: dist_up cents under the upper one, dist_down over the lower one
    dist_up, dist_down = (-cents, 100 + cents) if cents < 0 else (100 - cents, cents)
    out = {"cents": r(cents, 0),
           "rate_to_upper": r(2 ** (dist_up / 1200.0), 3), "rate_to_lower": r(2 ** (-dist_down / 1200.0), 3),
           "why": f"every pitch sits {abs(cents):.0f} cents off the A440 grid, close to halfway between two notes. "
                  "Players tune to a standard, so a whole copy this far off was likely played off speed (or tuned "
                  "to an old pitch standard)~"}
    between = (key or {}).get("between")
    text = f"this copy sits ~{abs(cents):.0f} c {'under' if cents < 0 else 'over'} A440: likely played off speed"
    if between:
        # between is [lower, upper]: the copy sounds dist_down cents over the lower key and dist_up under the
        # upper one. Played in the lower key, the copy runs fast; in the upper key, slow. Named outright, never
        # "the key as read" (old-bessie: the readers chose the LOWER key, D, and the medium line said slow for it)
        fast = (2 ** (dist_down / 1200.0) - 1) * 100
        slow = (2 ** (-dist_up / 1200.0) - 1) * 100
        out["key_between"] = between
        out["if_played_in"] = [{"key": between[0], "speed_pct~": r(fast, 2)}, {"key": between[1], "speed_pct~": r(slow, 2)}]
        out["sounding"] = f"between {between[0]} and {between[1]} ({between[0].split()[0]} {dist_down:+.0f} c)"
        text += (f"; key reads between {between[0]} and {between[1]}: {abs(fast):.1f}% fast if they played in "
                 f"{between[0]}, {abs(slow):.1f}% slow if they played in {between[1]}~")
    out["text"] = text if between else text + "~"
    return out


# ---------------------------------------------------------------- fundamentals and the scale

def f0_track(y: np.ndarray, sr: int, fmin: float = 65.0, fmax: float = 1100.0, max_s: float = 240.0,
             hop_s: float = 0.02, floor_db: float = 30.0, steady_cents: float = 30.0) -> np.ndarray:
    """Fundamentals in Hz of the frames that hold a pitch. YIN (fast; pYIN's Viterbi took minutes per
    stem) at 11025 Hz, then a voicing gate: the frame is within floor_db of the loud frames and its
    pitch stays within steady_cents of both neighbours (noise and breath jump; a held note does not).
    Frames under median/1.9 or over median x 2.6 are octave errors and are dropped (old-bessie's
    vocal stem: 10th percentile 113 Hz raw, under anything she sings; 227 Hz after)."""
    import librosa
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0 or np.abs(y).max() < 1e-5:
        return np.zeros(0)
    tsr = 11025
    y = y[: int(sr * max_s)]
    if sr != tsr:
        y = librosa.resample(y, orig_sr=sr, target_sr=tsr)
    hop = int(tsr * hop_s)
    f0 = librosa.yin(y, fmin=fmin, fmax=fmax, sr=tsr, frame_length=1024, hop_length=hop, trough_threshold=0.1)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0][: len(f0)]
    f0 = f0[: len(rms)]
    db = 20 * np.log10(rms + 1e-9)
    loud = db > np.percentile(db, 95) - floor_db
    c = 1200 * np.log2(f0)
    steady = np.zeros(len(f0), bool)
    if len(f0) > 2:
        steady[1:-1] = (np.abs(c[1:-1] - c[:-2]) < steady_cents) & (np.abs(c[1:-1] - c[2:]) < steady_cents)
    edge = (f0 > fmin * 1.02) & (f0 < fmax * 0.98)
    f = f0[loud & steady & edge]
    if len(f) < 20:
        return f
    # octave errors: YIN's period doubling (and a chord's bass in a separated stem) sits an octave under
    # the line; nothing a single voice or melody holds lies 11+ semitones under its own median
    m0 = float(np.median(f))
    return f[(f > m0 / 1.9) & (f < m0 * 2.6)]


def voice_f0(y: np.ndarray, sr: int, fmin: float = 65.0, fmax: float = 1100.0, max_s: float = 240.0) -> np.ndarray:
    """Fundamentals of a voice for its RANGE. pYIN decides which frames are voiced and the octave
    (YIN alone halves high operatic notes: old-caruso's median read 306 Hz, pYIN's 354 = F4), YIN
    gives the value where the two agree within 70 cents, then the octave guard of f0_track. pYIN at
    8 kHz, 40 ms hop, 25 thresholds, semitone states: ~5 s for 4 minutes (the default settings took
    minutes per stem)."""
    import librosa
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0 or np.abs(y).max() < 1e-5:
        return np.zeros(0)
    tsr, hop = 8000, 320
    y = y[: int(sr * max_s)]
    if sr != tsr:
        y = librosa.resample(y, orig_sr=sr, target_sr=tsr)
    if len(y) < 4096:
        return np.zeros(0)
    f0, vflag, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=tsr, frame_length=1024, hop_length=hop, resolution=1.0,
                                n_thresholds=25)
    fy = librosa.yin(y, fmin=fmin, fmax=fmax, sr=tsr, frame_length=1024, hop_length=hop, trough_threshold=0.1)
    k = min(len(f0), len(fy))
    f0, vflag, fy = f0[:k], vflag[:k], fy[:k]
    ok = vflag & np.isfinite(f0) & (fy > 0)
    ok[ok] = np.abs(1200 * np.log2(fy[ok] / f0[ok])) < 70
    f = fy[ok]
    if len(f) < 20:
        return f
    m0 = float(np.median(f))
    return f[(f > m0 / 1.9) & (f < m0 * 2.6)]


def degrees(f0: np.ndarray, ref_cents: float, centre_pc: int | None, total: int | None = None) -> list[dict]:
    """Per pitch class of the voiced frames: share, median cents from its step on the measured
    reference, the spread (IQR), and whether it is inflected. Degrees are counted from centre_pc.
    total: the frames the shares are counted against (default: these frames; over a drone, every
    held frame, the drone's own included)."""
    if f0 is None or len(f0) < 20:
        return []
    m = midi_of(f0) - ref_cents / 100.0
    step = np.round(m)
    dev = (m - step) * 100.0
    pcs = step.astype(int) % 12
    n = max(int(total or 0), len(f0))
    out = []
    for pc in range(12):
        sel = pcs == pc
        share = float(sel.sum()) / n
        if share < DEGREE_MIN_SHARE:
            continue
        d = dev[sel]
        med = float(np.median(d))
        q1, q3 = np.percentile(d, [25, 75])
        row = {"pc": pc, "name": NAMES[pc], "share": r(share, 3), "cents": r(med, 0), "iqr": [r(q1, 0), r(q3, 0)],
               "inflected": bool(abs(med) >= INFLECTED_CENTS)}
        if centre_pc is not None:
            row["degree"] = DEGREE[(pc - centre_pc) % 12]
        out.append(row)
    return out


def pitch_set(degs: list[dict], centre_pc: int | None) -> list[dict]:
    """The members as cents above the centre's STEP on the measured reference (the centre when there is
    one, else the most-held member), sorted upward within one octave: [{'name', 'cents'}]. The same
    reference as the degree table, so the two never disagree (anime-unravel printed Bb 282 in the set and
    Bb -8 in the table: the set was counted from G's own +10 c median). 12-TET C major from C reads 0 200
    400 500 700 900 1100; a centre sung 10 c sharp reads 10."""
    if not degs:
        return []
    origin = centre_pc if centre_pc is not None and any(d["pc"] == centre_pc for d in degs) else \
        max(degs, key=lambda d: d["share"] or 0)["pc"]
    rows = [{"name": d["name"], "cents": r((d["pc"] * 100 + d["cents"] - origin * 100 + 50) % 1200 - 50, 0),
             "share": d["share"], "inflected": d["inflected"], **({"drone": True} if d.get("drone") else {})}
            for d in degs]
    return sorted(rows, key=lambda x: x["cents"])


def melodic_centre(f0: np.ndarray, ref_cents: float) -> dict | None:
    """The pitch the melody sits on most (median register note of the most-held pitch class)."""
    if f0 is None or len(f0) < 20:
        return None
    m = np.round(midi_of(f0) - ref_cents / 100.0).astype(int)
    pcs = np.bincount(m % 12, minlength=12)
    pc = int(np.argmax(pcs))
    reg = int(np.median(m[m % 12 == pc]))
    return {"pc": pc, "name": NAMES[pc], "note": note(reg), "share": r(pcs[pc] / len(m), 3)}


# ---------------------------------------------------------------- drone

def low_register(y: np.ndarray, sr: int, tuning_cents: float, hop: int = 2048, floor_db: float = 20.0,
                 within_db: float = 10.0) -> tuple[np.ndarray, float]:
    """Lowest strong HELD pitch per frame (MIDI ints; -1 = none) of a bass stem or an instrumental
    mix, 41 Hz-1 kHz, and the frame length in seconds. CQT on the measured reference, a 0.65 s
    median along time (a drone is held: hits and plucks drop out; folk-tuva's bass stem carries a
    drum ringing at 64 Hz), frames within floor_db of the loud frames (95th percentile), and in each
    the lowest local maximum within within_db of the frame's loudest bin. Bins within 75 cents of
    50 or 60 Hz are mains hum, never a note (fiddle-stepp: 27-44% of frames read B1, the 61 Hz hum
    under a disc that carries nothing below 168 Hz)."""
    import librosa
    from scipy.ndimage import median_filter
    y = np.asarray(y, dtype=np.float32)
    if y.size < sr or np.abs(y).max() < 1e-6:
        return np.full(0, -1), hop / sr
    fmin = librosa.midi_to_hz(28) * 2 ** (tuning_cents / 1200.0)   # E1, 41 Hz
    # no HPSS (it cost 38 s on a 3-minute song): the median filter below does the same job for held tones
    C = np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=fmin, n_bins=56, bins_per_octave=12))
    C = median_filter(C, size=(1, max(3, int(round(0.65 * sr / hop)) | 1)), mode="nearest")
    D = 20 * np.log10(C + 1e-9)
    hz = fmin * 2 ** (np.arange(D.shape[0]) / 12.0)
    hum = np.zeros(D.shape[0], bool)
    for mains in (50.0, 60.0):
        hum |= np.abs(1200 * np.log2(hz / mains)) < 75   # both bins a hum between two steps leaks into
    mx = D.max(axis=0)
    voiced = mx > np.percentile(mx, 95) - floor_db
    out = np.full(D.shape[1], -1)
    for j in np.flatnonzero(voiced):
        col = D[:, j]
        pk = np.flatnonzero((col >= col.max() - within_db) & ~hum & (col >= np.r_[-1e9, col[:-1]])
                            & (col >= np.r_[col[1:], -1e9]))
        if pk.size:
            out[j] = 28 + int(pk[0])
    return out, hop / sr


def drone(low: np.ndarray, dt: float, sections: list[dict] | None = None) -> dict:
    """The drone test on low_register() output. {'is_drone', 'pc', 'name', 'share' (drone note alone),
    'with_fifth', 'moves_to', 'sections': [ids where it holds], 'per_section': {id: share}}."""
    v = low[low >= 0]
    res = {"is_drone": False, "frames": int(len(v)), "test": f"one pitch class + its fifth > {DRONE_SHARE:.0%} "
           "of the low register's voiced time"}
    if len(v) < 20:
        return res
    hist = np.bincount(v % 12, minlength=12) / len(v)
    pc = int(np.argmax(hist))
    both = float(hist[pc] + hist[(pc + 7) % 12])
    res.update({"pc": pc, "name": NAMES[pc], "share": r(hist[pc], 3), "with_fifth": r(both, 3),
                "fifth_share": r(hist[(pc + 7) % 12], 3),
                "register": note(int(np.median(v[v % 12 == pc])))})
    rest = [(float(hist[k]), k) for k in range(12) if k not in (pc, (pc + 7) % 12) and hist[k] >= MOVES_MIN]
    if rest:
        res["moves_to"] = NAMES[max(rest)[1]]
        res["moves_share"] = r(max(rest)[0], 3)
    holds = lambda h: h[pc] >= DRONE_TOP_MIN and h[pc] + h[(pc + 7) % 12] > DRONE_SHARE
    per, held = {}, []
    for s in sections or []:
        a, b = int(s["start"] / dt), int(s["end"] / dt)
        w = low[a:b]
        w = w[w >= 0]
        if len(w) < 10:
            continue
        hs = np.bincount(w % 12, minlength=12) / len(w)
        per[s["id"]] = r(hs[pc] + hs[(pc + 7) % 12], 3)
        if holds(hs):
            held.append(s["id"])
    res["per_section"] = per
    res["sections"] = held
    # a track-wide drone: it holds over the whole clip and in at least half the sections that have a low register
    res["is_drone"] = bool(holds(hist) and (not per or len(held) >= 0.5 * len(per)))
    return res


def over_drone(y: np.ndarray, sr: int, drone_hz: list[float], start_hz: float, fmax: float = 1400.0,
               max_s: float = 240.0, floor_db: float = 25.0, n_fft: int = 8192, hop: int = 1024,
               steady_cents: float = 30.0) -> dict:
    """The melody over a drone, measured on the whole recording. drone_hz: the held notes (the drone and,
    when it is held too, its fifth) in their register; start_hz: the lowest melody note to look for
    (just over the drone, or over the note it moves to). The drone's harmonics (every multiple up to
    2.6 kHz, +-DRONE_MASK_CENTS) are zeroed in the spectrum; per frame the melody is the candidate
    (10-cent grid) with the strongest harmonic sum (8 harmonics, weights 0.8^h) whose fundamental is
    no drone harmonic, refined to the interpolated spectral peak, kept when it is a true peak and its
    neighbours hold it within steady_cents. A frame HOLDS a pitch when the unmasked harmonic sum is
    within floor_db of its 95th percentile; held frames with no melody left after the mask are the
    drone's (alone, or a melody note on one of its harmonics). Also the drone notes' own cents (median
    interpolated peak where the note stands 10 dB over its neighbourhood; None when that is under 20%
    of the held frames). -> {'f0': Hz of the melody frames, 'held': n, 'drone_cents': [..]}."""
    import librosa
    y = np.asarray(y[: int(sr * max_s)], dtype=np.float32)
    res = {"f0": np.zeros(0), "held": 0, "drone_cents": [None] * len(drone_hz), "drone_iqr": [None] * len(drone_hz)}
    if y.size < n_fft or np.abs(y).max() < 1e-5:
        return res
    top = 2600.0
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    keep = (freqs > 40) & (freqs < top)
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop))[keep]
    fr, df = freqs[keep], freqs[1] - freqs[0]
    harm = np.array([f0 * h for f0 in drone_hz for h in range(1, 200) if f0 * h < top])

    def dist(f):
        return np.min(np.abs(1200 * np.log2(np.maximum(f, 1.0)[:, None] / harm[None, :])), axis=1)

    allc = start_hz * 2 ** (np.arange(max(1, int(1200 * np.log2(fmax / start_hz) / 10))) * 10 / 1200.0)
    w = 0.8 ** np.arange(8)

    def salience(X, cands):
        sal = np.zeros((len(cands), X.shape[1]))
        for h in range(1, 9):
            f = cands * h
            ok = f < top
            i0 = np.floor(np.interp(f[ok], fr, np.arange(len(fr)))).astype(int)
            sal[ok] += w[h - 1] * np.maximum.reduce([X[np.clip(i0 + d, 0, len(fr) - 1)] for d in (-1, 0, 1, 2)])
        return sal

    full = salience(S, allc).max(axis=0)
    floor = 20 * np.log10(np.percentile(full, 95) + 1e-12) - floor_db
    held = 20 * np.log10(full + 1e-12) > floor
    res["held"] = int(held.sum())
    # the drone notes' own pitch, where each stands clear of its neighbourhood
    cols = np.flatnonzero(held)
    for i, f0 in enumerate(drone_hz):
        k = int(round((f0 - fr[0]) / df))
        lo, hi = max(1, k - 4), min(len(fr) - 2, k + 4)
        if hi - lo < 3 or not len(cols):
            continue
        sub = S[lo:hi + 1][:, cols]
        kk = lo + sub.argmax(axis=0)
        a, b, c = (np.log(S[kk + d, cols] + 1e-12) for d in (-1, 0, 1))
        band = np.median(S[max(0, k - 12):k + 13][:, cols], axis=0)
        den = a - 2 * b + c
        ok = (den < 0) & (S[kk, cols] > 10 ** (10 / 20) * (band + 1e-12))
        if ok.sum() >= 0.2 * len(cols):
            fk = fr[kk[ok]] + 0.5 * (a[ok] - c[ok]) / den[ok] * df
            cc = 1200 * np.log2(fk / f0)
            res["drone_cents"][i] = float(np.median(cc))
            res["drone_iqr"][i] = [float(x) for x in np.percentile(cc, [25, 75])]
    # the melody: the drone's harmonics masked out
    S[dist(fr) < DRONE_MASK_CENTS] = 0.0
    cands = allc[dist(allc) >= DRONE_MASK_CENTS + 10]
    if not len(cands):
        return res
    sal = salience(S, cands)
    best = sal.argmax(axis=0)
    val = sal[best, np.arange(sal.shape[1])]
    out = np.full(S.shape[1], np.nan)
    for j in np.flatnonzero(held & (20 * np.log10(val + 1e-12) > floor)):
        f = cands[best[j]]
        k = int(round((f - fr[0]) / df))
        lo, hi = max(3, k - 2), min(len(fr) - 4, k + 2)
        if hi < lo:
            continue
        kk = lo + int(np.argmax(S[lo:hi + 1, j]))
        # a true peak clear of the mask (a drone harmonic's skirt leaks to the mask edge)
        if S[kk - 3:kk + 4, j].min() <= 0 or not (S[kk, j] > S[kk - 1, j] and S[kk, j] > S[kk + 1, j]):
            continue
        a, b, c = np.log(S[kk - 1:kk + 2, j])
        den = a - 2 * b + c
        if den >= 0:
            continue
        fk = fr[kk] + 0.5 * (a - c) / den * df
        if abs(1200 * np.log2(fk / f)) <= 40:
            out[j] = fk
    cc = 1200 * np.log2(out)
    steady = np.zeros(len(out), bool)
    if len(out) > 2:
        steady[1:-1] = (np.abs(cc[1:-1] - cc[:-2]) < steady_cents) & (np.abs(cc[1:-1] - cc[2:]) < steady_cents)
    res["f0"] = out[steady]
    return res


def third(degs: list[dict], centre_pc: int, centre_cents: float = 0.0) -> dict:
    """The third over a centre, from the melody's degrees (shares as fractions of the melody's own held
    notes; drone rows ignored). {'verdict': 'minor' | 'major' | 'both' | 'between' | 'none', 'cents':
    position above the centre's step (a list for 'both') or None, 'share', 'text'}. A degree within
    THIRD_STEP_CENTS of 300 / 400 cents is a minor / major third; the rest of the 3rd-region degrees are one
    cluster between them (a neutral third split across two pitch classes is averaged back together, two
    thirds on their steps never are). Major or minor needs THIRD_MIN_SHARE of the notes: fiddle-stepp's
    third sits ~371 c over Db (between the two, the old-time fiddler's low third) and was printed 'Db major'."""
    mel = [d for d in degs if not d.get("drone")]
    tot = sum(d["share"] for d in mel) or 1.0
    rows = [d for d in mel if (d["pc"] - centre_pc) % 12 in (3, 4)]
    share = sum(d["share"] for d in rows) / tot
    if share < THIRD_MIN_SHARE:
        return {"verdict": "none", "cents": None, "share": r(share, 3), "text": "no third"}
    groups: dict[str, list] = {"minor": [], "major": [], "between": []}
    for d in rows:
        c = ((d["pc"] - centre_pc) % 12) * 100 + d["cents"] - centre_cents
        g = "minor" if abs(c - 300) <= THIRD_STEP_CENTS else "major" if abs(c - 400) <= THIRD_STEP_CENTS else "between"
        groups[g].append((c, d["share"] / tot))
    gs = {g: (sum(c * w for c, w in v) / sum(w for _, w in v), sum(w for _, w in v)) for g, v in groups.items() if v}
    if "minor" in gs and "major" in gs and min(gs["minor"][1], gs["major"][1]) >= THIRD_MIN_SHARE:
        return {"verdict": "both", "cents": [r(gs["minor"][0], 0), r(gs["major"][0], 0)], "share": r(share, 3),
                "text": "minor and major thirds"}
    g = max(gs, key=lambda k: gs[k][1])
    c = gs[g][0]
    if g != "between":
        return {"verdict": g, "cents": r(c, 0), "share": r(share, 3), "text": f"{g} third"}
    return {"verdict": "between", "cents": r(c, 0), "share": r(share, 3),
            "text": f"third between minor and major (~{c:.0f} c)" if 300 < c < 400 else f"third at ~{c:.0f} c"}


# ---------------------------------------------------------------- voice range

def voice_range(f0: np.ndarray, ref_cents: float = 0.0, min_s: float = VOICE_MIN_S, frame_s: float = 0.04) -> dict | None:
    """A voice as a range and a centre: 10th-90th percentile and median of its voiced f0 frames
    (voice_f0), never one sampler root note. None under min_s seconds of voiced frames."""
    if f0 is None or len(f0) * frame_s < min_s:
        return None
    lo, mid, hi = np.percentile(f0, [10, 50, 90])
    L, M, H = (note_with_cents(float(x), ref_cents) for x in (lo, mid, hi))
    # the 90th percentile is where most of the singing sits, not how high it goes (anime-gurenge: B4 at p90, while
    # the sabis hold notes above C5 for half a minute): the top is the highest semitone held VOICE_TOP_S in all
    steps = np.round(midi_of(f0) - ref_cents / 100.0).astype(int)
    vals, counts = np.unique(steps, return_counts=True)
    held = vals[counts * frame_s >= VOICE_TOP_S]
    top = None
    if len(held) and float(held.max()) > float(midi_of(hi)) - ref_cents / 100.0 + 0.5:
        m = int(held.max())
        top = {"note": note(float(m)), "held_s": r(float(counts[vals == m][0]) * frame_s, 1)}
    text = f"{L['note']}-{H['note']} (the middle 80% of its held pitch), centre {M['note']}"
    if top:
        text += f"; it reaches {top['note']} ({top['held_s']} s held on that note in all)"
    return {"low": L["note"], "high": H["note"], "centre": M["note"],
            "low_hz": L["hz"], "centre_hz": M["hz"], "high_hz": H["hz"], "top": top,
            "voiced_s": r(len(f0) * frame_s, 1),
            "text": text,
            "by": "pYIN-voiced frames (YIN value where the two agree), median and 10th-90th percentile, "
                  f"65-1100 Hz voice prior; top = the highest semitone with {VOICE_TOP_S:.0f} s or more of held frames"}


# ---------------------------------------------------------------- tuned drums

def tuned_drums(y: np.ndarray, sr: int, ref_cents: float = 0.0) -> dict:
    """Low percussive hits whose sound settles on one narrow peak and holds it. A hit is LOW when 60%+
    of its first 300 ms is under 200 Hz. Its pitch is the strongest peak 30-400 Hz of one FFT over
    50-600 ms (or up to the next hit); it HOLDS while 200 ms windows stepped by 50 ms still show
    that frequency TUNED_PROM_DB over the band's median, and it is TUNED when it holds TUNED_HOLD_S.
    {'low_hits', 'tuned_hits', 'notes': [{note, hz, cents, hits, hold_ms, prominence_db,
    glide_cents}], 'label', 'text'}. anthem-mongolia: most low hits ring on one Eb (a timpani)."""
    import librosa
    y = np.asarray(y, dtype=np.float32)
    res = {"low_hits": 0, "tuned_hits": 0, "notes": [], "label": None, "text": None,
           "test": f"a low hit whose spectrum keeps one peak {TUNED_PROM_DB:.0f}+ dB over the 30-400 Hz median for "
                   f"{TUNED_HOLD_S * 1000:.0f}+ ms"}
    if y.size < sr or np.abs(y).max() < 1e-4:
        return res
    hop = 256
    on = librosa.onset.onset_detect(y=y, sr=sr, hop_length=hop, units="samples", wait=int(0.1 * sr / hop))
    nfft = 16384
    freqs = np.fft.rfftfreq(nfft, 1 / sr)
    band = (freqs >= 30) & (freqs <= 400)
    fb = freqs[band]
    peak_db = (np.abs(y[:: max(1, sr // 4000)]).max())
    floor = 20 * np.log10(peak_db + 1e-9) - 40      # hits 40 dB under the stem's peak are bleed
    w2 = np.hanning(int(0.2 * sr))
    hits = []

    def spec(seg):
        return 10 * np.log10(np.abs(np.fft.rfft(seg * np.hanning(len(seg)), nfft)) ** 2 + 1e-20)

    for k, s0 in enumerate(on):
        nxt = int(on[k + 1]) if k + 1 < len(on) else len(y)
        head = y[s0: s0 + int(0.3 * sr)]
        if len(head) < int(0.1 * sr) or 20 * np.log10(np.abs(head).max() + 1e-9) < floor:
            continue
        P = np.abs(np.fft.rfft(head * np.hanning(len(head)), nfft)) ** 2
        if P[freqs < 200].sum() < 0.6 * P[freqs >= 20].sum():
            continue
        res["low_hits"] += 1
        end = min(s0 + int(0.6 * sr), nxt)
        if end - s0 < int(0.35 * sr):     # the next hit comes before this one could hold 300 ms
            continue
        S = spec(y[s0 + int(0.05 * sr): end])[band]
        i = int(np.argmax(S))
        if S[i] - np.median(S) < TUNED_PROM_DB:
            continue
        fm = float(fb[i])
        j = int(np.argmin(np.abs(fb - fm)))
        held, prom, t, first = 0.0, [], 0.05, None
        while s0 + int((t + 0.2) * sr) <= min(nxt, s0 + int(1.2 * sr)):
            W = spec(y[s0 + int(t * sr): s0 + int(t * sr) + len(w2)])[band]
            lo, hi = max(0, j - 2), j + 3
            p_ = float(W[lo:hi].max() - np.median(W))
            if p_ < TUNED_PROM_DB:
                break
            if first is None:
                first = float(fb[int(np.argmax(W))])
            prom.append(p_)
            held = t + 0.2
            t += 0.05
        if held < TUNED_HOLD_S:
            continue
        hits.append({"hz": fm, "hold": held, "prom": float(np.median(prom)),
                     "glide": 1200 * math.log2(fm / first) if first else 0.0})
    res["tuned_hits"] = len(hits)
    if not hits:
        return res
    groups: dict[int, list] = {}
    for h in hits:
        groups.setdefault(int(round(float(midi_of(h["hz"])) - ref_cents / 100.0)), []).append(h)
    # one drum ringing on a pitch between two piano notes is split by the rounding (folk-tuva: 64.6 Hz 'C2 -21 c' and
    # 63.3 Hz 'B1 +42 c' are one ring 35 c apart): a group whose median sits within TUNED_MERGE_CENTS of a bigger
    # group's median joins it
    merged: list[list] = []
    for _, g in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        hz = float(np.median([h["hz"] for h in g]))
        home = next((m for m in merged if abs(1200 * math.log2(hz / float(np.median([h["hz"] for h in m])))) <= TUNED_MERGE_CENTS), None)
        if home is None:
            merged.append(list(g))
        else:
            home.extend(g)
    notes = []
    for g in sorted(merged, key=len, reverse=True):
        hz = float(np.median([h["hz"] for h in g]))
        notes.append({**note_with_cents(hz, ref_cents), "hits": len(g),
                      "hold_ms": int(np.median([h["hold"] for h in g]) * 1000),
                      "prominence_db": r(np.median([h["prom"] for h in g]), 1),
                      "glide_cents": r(np.median([h["glide"] for h in g]), 0)})
    res["notes"] = notes
    if res["tuned_hits"] >= 8 and res["tuned_hits"] >= TUNED_SHARE * res["low_hits"]:
        # timpani-like: the main note does not glide and rings half a second or more (anthem-mongolia:
        # Eb2, 700 ms); a shorter ring or a falling pitch is only "a low drum that holds a pitch"
        steady = abs(notes[0]["glide_cents"]) < 50 and notes[0]["hold_ms"] >= 500
        res["label"] = "tuned drum (timpani-like)~" if steady else "low drum that holds a pitch~"
        top = [n for n in notes if n["hits"] >= max(2, 0.05 * res["tuned_hits"])][:3]
        res["text"] = (f"{res['label']} on " + ", ".join(f"{n['note']} ({n['hits']} hits)" for n in top)
                       + f": {res['tuned_hits']} of {res['low_hits']} low hits hold a pitch")
    return res


# ---------------------------------------------------------------- track.json

EMPTY_STEM_DB = 40.0   # a stem this far under the mix is separation residue (pipeline.EMPTY_STEM_DB)


def _centre_fit(degs: list[dict]) -> dict | None:
    """fits_12 from the degrees' centres: the share-weighted mean of |median cents| per degree."""
    w = sum(d["share"] for d in degs)
    if not degs or w <= 0:
        return None
    centre = sum(abs(d["cents"]) * d["share"] for d in degs) / w
    return {"median_abs_cents": r(centre, 1), "fits_12": bool(centre <= FITS_12_CENTS),
            "by": "share-weighted mean of each degree's median offset from the 12-step grid"}


def grid_fit(f0: np.ndarray, ref_cents: float, degs: list[dict] | None = None) -> dict | None:
    """How well the music sits on 12 equal steps of the measured reference, decided from the degrees'
    CENTRES: 'median_abs_cents' = the share-weighted mean of |median cents| per degree (the field keeps
    its old name for the writers; it is a mean of medians), fits_12 when it is FITS_12_CENTS or less.
    'spread_cents' = the median distance of a held frame from its own degree's centre: vibrato and
    scoops, reported apart (anime-unravel: centres 5 c off, frames 17.7 c, which the old frame-level
    test read as 'does not fit 12 equal steps'). 'frame_median_abs_cents' = that old frame-level number."""
    if f0 is None or len(f0) < 20:
        return None
    m = midi_of(f0) - ref_cents / 100.0
    step = np.round(m)
    dev = (m - step) * 100.0
    pcs = step.astype(int) % 12
    degs = degs if degs is not None else degrees(f0, ref_cents, None)
    fit = _centre_fit(degs)
    if fit is None:
        return None
    cent = {d["pc"]: d["cents"] for d in degs}
    sel = np.isin(pcs, list(cent))
    spread = float(np.median(np.abs(dev[sel] - np.array([cent[p] for p in pcs[sel]])))) if sel.any() else None
    fit.update({"spread_cents": r(spread, 1) if spread is not None else None,
                "frame_median_abs_cents": r(float(np.median(np.abs(dev))), 1)})
    fit["by"] += "; spread = median distance of a held frame from its degree's median (vibrato, scoops)"
    return fit


def measure(work: Path, presence: dict | None = None) -> dict:
    """Everything key-independent, from work/master.wav and work/stems (the cache, work/pitch.json)."""
    from .util import decode
    work = Path(work)
    presence = presence or {}
    sr = 22050
    alive = lambda s: (work / "stems" / f"{s}.wav").exists() and \
        (presence.get(s, {}).get("share_db", 0.0) > -EMPTY_STEM_DB)
    ref = reference(decode(work / "master.wav", sr, mono=True), sr)
    rc = float(ref["cents"])
    out = {"format": "pitch/1", "version": VERSION, "reference": ref, "voice": {}, "melodic": None, "tuned_drums": None}
    if alive("vocals"):
        yv = decode(work / "stems" / "vocals.wav", sr, mono=True)
        fv = f0_track(yv, sr)
        g = grid_fit(fv, rc)
        vr = voice_range(voice_f0(yv, sr), rc) if len(fv) * 0.02 >= VOICE_MIN_S else None
        # a stem of talk and bleed holds pitches with no grid (random placement reads 25 c): not a
        # singing line (fiddle-jarrell's vocal stem: 24.5 c; sung lines 10-22 c)
        if vr and g and g["frame_median_abs_cents"] <= SUNG_GRID_CENTS:
            out["voice"]["vocals"] = {**vr, "stem": "vocals"}
            out["melodic"] = {"source": "vocals", "f0": fv}
    if out["melodic"] is None:
        leads = [s for s in ("other", "guitar", "piano") if alive(s)]
        if leads:
            lead = max(leads, key=lambda s: presence.get(s, {}).get("share_db", -99.0))
            out["melodic"] = {"source": lead, "f0": f0_track(decode(work / "stems" / f"{lead}.wav", sr, mono=True), sr)}
    if out["melodic"] is not None:
        f = out["melodic"].pop("f0")
        dg = degrees(f, rc, None)
        out["melodic"].update({"degrees": dg, "centre": melodic_centre(f, rc), "grid": grid_fit(f, rc, dg),
                               "frames": int(len(f))})
    if alive("drums"):
        out["tuned_drums"] = tuned_drums(decode(work / "stems" / "drums.wav", sr, mono=True), sr, rc)
    return out


def _midi_of_note(n: str) -> int:
    """'C#4' -> 61 (sharps, as note() writes them; flats read too)."""
    i = len(n.rstrip("0123456789-"))
    name, octv = n[:i], int(n[i:])
    pc = (NAMES.index(name[0]) + name.count("#") - name.count("b")) % 12
    return pc + 12 * (octv + 1)


def drone_signature(dr: dict) -> dict | None:
    """What over_drone() needs from harmony.drone: the drone note (its register), its fifth when held
    (fifth_share >= 0.15, the rule harmony's drone text uses) and the note it moves to. None = no drone."""
    if not dr or not dr.get("is_drone") or not dr.get("register"):
        return None
    m = _midi_of_note(dr["register"])
    held = [m] + ([m + 7] if (dr.get("fifth_share") or 0) >= 0.15 else [])
    start = m
    if dr.get("moves_to"):
        name = dr["moves_to"]
        pc = (NAMES.index(name[0]) + name.count("#") - name.count("b")) % 12
        start = max(start, m + (pc - m) % 12)
    return {"held_midi": held, "start_midi": start}


def measure_over_drone(work: Path, ref_cents: float, sig: dict) -> dict:
    """over_drone() on work/master.wav for one drone signature, as cacheable data: degrees (shares of
    every held frame), the drone row(s) and the frame counts."""
    from .util import decode
    sr = 22050
    hz = lambda m: 440.0 * 2 ** ((m - 69) / 12.0 + ref_cents / 1200.0)
    got = over_drone(decode(Path(work) / "master.wav", sr, mono=True), sr, [hz(m) for m in sig["held_midi"]],
                     hz(sig["start_midi"]) * 2 ** (60 / 1200.0))
    f, held = got["f0"], got["held"]
    return {"for": sig, "held": held, "melody_frames": int(len(f)),
            "melody_degrees": degrees(f, ref_cents, None),
            "centre": melodic_centre(f, ref_cents), "drone_cents": got["drone_cents"], "drone_iqr": got["drone_iqr"]}


def _spell_note(n: str, tonic_pc: int | None, mode: str) -> str:
    """'D#2' respelled from the key ('Eb2' in Ab major); the octave follows the letter (B#3 = C4)."""
    from . import theory
    if tonic_pc is None or not n:
        return n
    i = len(n.rstrip("0123456789-"))
    name, octv = n[:i], int(n[i:])
    sp = theory.spell_pc(theory.pc_of(name), tonic_pc, mode)
    if sp.startswith("B") and name[0] == "C":
        octv -= 1
    if sp.startswith("C") and name[0] == "B":
        octv += 1
    return f"{sp}{octv}"


def _melody_check(track: dict, pset: list[dict], offset_cents: float) -> dict | None:
    """Cross-check the pitch set against the melody reader (SheetSage2's notes, track._notes.melody): a
    pitch class holding 5%+ of its note time that the set lacks is named (fiddle-stepp: F held 23% of
    the reader's note time, missing from a set measured on a drone-dominated stem). Skipped when the copy
    sits far off A440: the reader rounds raw audio, the set is read on the measured reference."""
    notes = ((track.get("_notes") or {}).get("melody")) or []
    if not notes or abs(offset_cents or 0) > SPEED_CENTS:
        return None
    dur = np.zeros(12)
    for n in notes:
        try:
            dur[int(n["pitch"]) % 12] += max(0.0, float(n["end"]) - float(n["start"]))
        except (KeyError, TypeError, ValueError):
            continue
    if dur.sum() <= 0:
        return None
    share = dur / dur.sum()
    have = {(NAMES.index(x["name"][0]) + x["name"].count("#") - x["name"].count("b")) % 12 for x in pset}
    missing = [{"pc": pc, "share": r(share[pc], 3)} for pc in range(12) if share[pc] >= 0.05 and pc not in have]
    return {"reader": "sheetsage2 melody notes (share of note time)", "missing": missing}


def attach(track: dict, out: Path, cache: bool = True) -> dict:
    """Put track["tuning"], track["voice_ranges"] and track["tuned_drums"] on a finished track
    (songs only: speech and sound effects have no pitch grid to measure against). Measurements are
    cached in work/pitch.json (reused while newer than work/master.wav with this VERSION); the key-
    dependent parts (degrees from the centre, spellings, the speed flag's two keys) are re-derived
    on every call, so a corrected key re-spells them. Never fatal: a failure leaves {"error": ...}.

    Over a drone the pitch set and degree table come from over_drone() on work/master.wav (any one
    stem locks onto the drone), with the drone as its own row, and the third decides whether the key
    may carry a major/minor word: when it may not, harmony.key.name becomes "Db + Ab drone, no third"
    (the readers' label stays in key.readers_name). A key set by the listener or the agent review is never
    renamed. Far off A440 the sounding key is "between D major and Eb major (D +52 c)"."""
    from . import theory
    from .util import read_json, write_json
    if track.get("kind") != "song":
        track["tuning"] = {"skipped": f"{track.get('kind')}: no pitch grid to measure a reference against"}
        return track
    work = Path(out) / "work"
    h = track.get("harmony") or {}
    dr = h.get("drone") or {}
    sig = drone_signature(dr)
    try:
        path, master = work / "pitch.json", work / "master.wav"
        got = read_json(path) if cache else None
        fresh = isinstance(got, dict) and got.get("version") == VERSION and master.exists() \
            and path.stat().st_mtime >= master.stat().st_mtime
        if not fresh:
            got = measure(work, (track.get("stems") or {}).get("presence"))
        if sig and (got.get("over_drone") or {}).get("for") != sig:
            got["over_drone"] = measure_over_drone(work, float(got["reference"]["cents"]), sig)
            fresh = False
        if cache and not fresh:
            write_json(path, got)
    except Exception as e:  # a layer never breaks a breakdown
        track["tuning"] = {"error": f"{type(e).__name__}: {e}"[:300]}
        return track
    key = h.get("key") or {}
    functional = key.get("confidence", 0) > 0 and key.get("functional", True)
    tonic = key.get("tonic_pc") if key.get("confidence", 0) > 0 else None
    mode = key.get("mode", "major")
    if dr.get("is_drone"):
        centre = {"pc": dr["pc"], "from": "drone"}
    elif tonic is not None:
        centre = {"pc": tonic, "from": "key"}
    else:
        centre = None
    spell = (lambda pc: theory.spell_pc(pc, tonic, mode)) if tonic is not None else (lambda pc: NAMES[pc])
    ref = got["reference"]
    mel = got.get("melodic") or {}
    od = got.get("over_drone") if sig else None
    th = None
    if od and od.get("melody_frames", 0) >= 20 and od.get("held"):
        # over a drone: the melody measured above it on the whole recording (members: 3%+ of the melody's
        # own notes), each row's share counted against every held frame; the drone is its own row
        held_pcs = [m % 12 for m in sig["held_midi"]]
        frac = od["melody_frames"] / od["held"]
        mdeg = [d for d in od["melody_degrees"] if d["pc"] not in held_pcs]
        degs = [{**d, "share": r(d["share"] * frac, 3)} for d in mdeg]
        # the drone's own pitch: the stem's YIN locks onto it (that is why the stems cannot carry the melody),
        # so its degree is read there; the spectral peak on the whole recording is the fallback
        stem = {d["pc"]: d for d in (mel.get("degrees") or [])}
        def drone_pitch(i):
            if held_pcs[i] in stem:
                return stem[held_pcs[i]]["cents"], stem[held_pcs[i]]["iqr"]
            c = (od.get("drone_cents") or [None] * 2)[i]
            q = (od.get("drone_iqr") or [None] * 2)[i]
            return (r(c, 0), [r(x, 0) for x in q] if q else None) if c is not None else (None, None)
        c0, q0 = drone_pitch(0)
        degs.append({"pc": held_pcs[0], "share": r(1.0 - sum(d["share"] for d in degs), 3),
                     "cents": c0 if c0 is not None else 0.0, "iqr": q0 or [c0 or 0.0, c0 or 0.0],
                     "inflected": bool(abs(c0 or 0.0) >= INFLECTED_CENTS), "drone": True,
                     "note": "the drone, alone or under a melody note on one of its harmonics"
                             + (" (its fifth's frames count here too)" if len(held_pcs) > 1 else "")})
        fifth = drone_pitch(1) if len(held_pcs) > 1 else (None, None)
        grid = _centre_fit(degs)
        if grid:
            grid["by"] += " (over a drone: measured on the whole recording, the drone as one row)"
        source = "the whole recording above the drone (its harmonics left out)"
        mc_raw = od.get("centre")
        th = third(mdeg, dr["pc"])
        th["over"] = "the melody's held notes above the drone"
    else:
        degs = [dict(d) for d in (mel.get("degrees") or [])]
        grid = mel.get("grid")
        source = mel.get("source")
        mc_raw = mel.get("centre")
        held_pcs, fifth = [], (None, None)
    for d in degs:
        d["name"] = spell(d["pc"])
        if centre:
            d["degree"] = DEGREE[(d["pc"] - centre["pc"]) % 12]
    if centre:
        centre["name"] = spell(centre["pc"])
    pset = pitch_set(degs, centre["pc"] if centre else None)
    if fifth[0] is not None and all(x["name"] != spell(held_pcs[1]) for x in pset):
        # the drone's fifth: a member (it shares the drone row's frames, so it has no share of its own)
        pset.append({"name": spell(held_pcs[1]), "cents": r(700 + fifth[0], 0), "share": None,
                     "inflected": bool(abs(fifth[0]) >= INFLECTED_CENTS), "drone": True})
        pset.sort(key=lambda x: x["cents"])
    mc = dict(mc_raw) if mc_raw else None
    if mc:
        mc["name"] = spell(mc["pc"])
        mc["note"] = _spell_note(mc["note"], tonic, mode)
    sp = speed_flag(ref["cents"], key)
    # over a drone there are no chords to carry a mode: the major/minor word stays only when the third says so
    if th and key.get("confidence", 0) > 0 and key.get("decided_by") not in ("user", "agent"):
        readers = key.get("readers_name") or key.get("name")
        key["readers_name"] = readers
        key["third"] = th
        agrees = th["verdict"] == mode
        if not agrees:
            five = f" + {dr['fifth']}" if dr.get("fifth") and (dr.get("fifth_share") or 0) >= 0.15 else ""
            key["name"] = f"{dr.get('name') or NAMES[dr['pc']]}{five} drone, {th['text']}"
            key["mode_heard"] = False
        else:
            key["name"] = readers
            key["mode_heard"] = True
    sounding = key.get("name") if key.get("confidence", 0) > 0 else None
    if sp and sp.get("sounding") and functional:
        sounding = sp["sounding"]
    track["tuning"] = {
        "ref_hz": ref["ref_hz"], "cents": ref["cents"], "concentration": ref["concentration"],
        "by": "spectral peaks 60-2000 Hz of the first 120 s, circular histogram of cents mod 100 (1-cent bins)",
        "speed_flag": sp,
        "sounding_key": sounding,
        "played_key": None,
        "played_key_note": "the key a player fingers can differ from what this copy sounds (a cross-tuned or "
                           "low-tuned instrument, a transfer off speed); it needs the tune's identity: unconfirmed",
        "functional_harmony": bool(functional),
        "drone": key.get("drone"),
        "centre": centre,
        "third": th,
        "source": source,
        "grid": grid,
        "degrees": degs,
        "pitch_set": pset,
        "melodic_centre": mc,
        "melody_check": _melody_check(track, pset, ref["cents"]),
    }
    if od and mel.get("degrees"):
        # what the single stem said (the voice on folk-tuva): data beside the whole-recording set
        sd = [{**d, "name": spell(d["pc"])} for d in mel["degrees"]]
        track["tuning"]["stem_set"] = {"source": mel.get("source"), "pitch_set": pitch_set(sd, centre["pc"] if centre else None)}
    track["voice_ranges"] = {}
    for sid, v in (got.get("voice") or {}).items():
        v = dict(v)
        for k_ in ("low", "high", "centre"):
            v[k_] = _spell_note(v[k_], tonic, mode)
        if isinstance(v.get("top"), dict):
            v["top"] = {**v["top"], "note": _spell_note(v["top"]["note"], tonic, mode)}
        v["text"] = (f"{v['low']}-{v['high']} (the middle 80% of its held pitch), centre {v['centre']}~"
                     + (f"; it reaches {v['top']['note']}~ ({v['top']['held_s']} s held on that note in all)"
                        if isinstance(v.get("top"), dict) else ""))
        track["voice_ranges"][sid] = v
    td = got.get("tuned_drums")
    if td:
        td = {**td, "notes": [{**n, "note": _spell_note(n["note"], tonic, mode)} for n in td["notes"]]}
        if td.get("label"):
            top = [n for n in td["notes"] if n["hits"] >= max(2, 0.05 * td["tuned_hits"])][:3]
            td["text"] = (f"{td['label']} on " + ", ".join(f"{n['note']} ({n['hits']} hits)" for n in top)
                          + f": {td['tuned_hits']} of {td['low_hits']} low hits hold a pitch")
    track["tuned_drums"] = td
    return track
