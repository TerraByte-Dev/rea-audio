"""The ear: how close does a rebuilt sound come to the instrument in the original, in the way a
listener would say it - and a judge that is refitted from graded listening (rea_audio.grade).

    from rea_audio import ear
    res = ear.compare(candidate_wav, reference, context)      # reference = the separated stem (dirty)
    res["score"]        0-100 (100 = cannot tell it from the instrument)   res["grade"]  1-5, predicted
    res["verdict"]      "great" | "good" | "ok" | "rough" | "bad"
    res["aspects"]      {aspect: {"err", "score", "words", "numbers"}}     res["words"]  the worst faults

WHY NOT LOG-MEL AGAINST THE STEM. A separated stem is the instrument PLUS what separation left in it
(other instruments' bleed, reverb tails, musical noise). A plain spectral distance to the stem rewards a
candidate for copying all of that, so a hit cut out of the stem always beats a clean synth. The ear
instead asks what the INSTRUMENT contributes:

  * it listens where the instrument plays (the hit list) and compares hit against hit at the same time,
    so the candidate is judged on the same notes;
  * per frequency band it takes the MEDIAN difference over many hits: what the instrument does on every
    hit survives, bleed that changes from hit to hit does not;
  * with the master (or the other stems) given, a time-frequency cell counts only where the stem holds
    most of the mix's energy there (dominance), so cells the separator guessed at are not evidence;
  * a clean target (stacked hits, a dry sample) can be passed as reference["clean"] and replaces the stem;
  * faults IN THE CANDIDATE are priced on their own (aspect "grit"): clicks that are not note starts,
    flutter (musical noise), noise between the harmonics, a noise floor between the notes, clipping.
    They are measured against the cleanest quarter of the reference's hits, not its average.

THE ASPECTS (each an error in "dB-like" units: 0 = same, 6 = clearly different, 12+ = another sound):
  notes     plays when the original plays, at the pitch it plays. Pitched parts: per hit, the pitch the
            STEM itself shows (the hit list's f0 only narrows the search; a hit the stem does not
            confirm is not evidence). Wrong notes cost 12 per share, notes an octave off the stem 6 per
            share, and a part that jumps between octaves another 12 per share of the minority
  attack    how each hit starts: rise time, punch (start against body), the bright click on top
  tone      body / tone colour: the consistent spectral difference, split into "extra" and "missing"
  movement  how it moves: level over a note, level over a beat (pump), brightness over a note, dynamics
  width     stereo width against the stem's
  grit      artefacts in the candidate (see above), clipping excepted
  clip      clipping: the share of the 50 ms stretches where the part plays that hold a flat top (four or
            more equal samples at full scale or at the file's own peak), over the reference's own share,
            measured on the candidate as given (its own sample rate, before any resampling)
  level     only when context["judge_level"]: how far its level is from the stem's
  embed     optional: a learned embedding's distance (runners/ear_embed.py, CLAP); weight 0 by default

THE SCORE. distance = sum(beta[a] * err[a] / 6); score = 100 * exp(-distance / TAU); grade = 1 + 4 *
score / 100. `beta` starts from PRIOR (a choice, written down below) and is refitted by `calibrate()`
from every grade in ~/.rea-audio/grades.jsonl: non-negative least squares pulled toward the prior. Until
there are MIN_GRADES_FREE (20) usable grades no beta moves more than MAX_MOVE (50%) from its prior: a
few grades, most of them the same number, cannot carry a fit. The fit is saved to ~/.rea-audio/ear.json
with how much it rests on (grades, blind ones, "anchors" = grades away from the most common one, and
whether it beats always guessing that common grade) and every compare() repeats that in
res["calibration"]. A fit on a few grades is a sketch of one listener on one song.

NEXT TO THE SCORE (never folded into it). res["independent"] holds numbers that use none of the ear's
weights, so a reader can see when the score is not backed:
  envelope_r          level envelope of the candidate against the stem, in the part's own band
  onset_f             onsets of the candidate against the stem's onsets in that band (+-50 ms), F-measure
  logmel_to_clean_db  the candidate's median hit spectrum against the clean target's (rea_audio.clean),
                      mean |dB| where the target sounds; per pitch when per-pitch targets exist
  octave_agreement    of the notes whose pitch class matches the stem's, the share in the stem's octave
res["confidence"] (0-1) falls as these disagree with the score; res["confidence_words"] says which.

THE HIT LIST IS CHECKED FIRST. Before judging, the listed hits are held against the stem's own onsets in
the bands the part lives in: when under HIT_LAND_MIN (70%) land within 25 ms (after the list's own
steady lag) and, for a pitched part, the stem's pitch does not confirm 70% of them either,
res["warnings"] says so and - when the stem has clear onsets of its own that are not another part's -
those onsets are judged instead (res["hit_check"]). context["trust_hits"] skips the check.

INPUTS
  candidate   a wav path, (samples, sr), or a mono/stereo array at 22050 Hz
  reference   the stem the same way, or {"stem": path | [paths], "master": path, "others": path | [paths],
              "clean": path}. "master" or "others" turns dominance on.
  context     {"hits": [{"t", "end", "f0"} | {"start", "end", "pitch"}],   when the instrument plays
               "beats": [seconds],            for the pump            "pitched": bool
               "warp": {"song": [...], "cand": [...]},   candidate time -> reference time (an LMMS render:
                                                          ear.lmms_warp(track)); or "offset": seconds
               "sibling_hits": [{"t", "end"}],  hits of OTHER instruments in the same stem: a hit that starts
                                              with one of theirs is set aside, a window ends where theirs begin
               "span": [t0, t1],              judge only this stretch of the reference
               "clean_target": path, "clean_pitches": {midi: path},   for logmel_to_clean_db
               "trust_hits": bool,            skip the hit-list check
               "judge_level": bool, "embed_cos": float, "weights": {aspect: beta}}
  Without hits: a reference under 4 s is one hit (both sides lined up on their own attack), a longer one
  gets its hits from its onsets.

Helpers: reference_for(out, instrument_id) builds (reference, context) from a breakdown folder;
lmms_warp(track); place(one_shot, hits, ...) plays a one-shot on a hit list (a candidate without LMMS);
pick_moment(...) finds the few seconds where an instrument is most alone; old_logmel(...) is the judge
this replaces, kept for comparison.

    python -m rea_audio.ear compare CAND.wav --out out/<slug> --instrument 05-sub-bass [--lmms] [--oneshot]
    python -m rea_audio.ear calibrate
    python -m rea_audio.ear remeasure      # older grade rows re-scored by this VERSION (overlay file, grades untouched)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import config
from .util import log, read_json, write_json

VERSION = 3                 # bump when an aspect's error changes meaning: older grade rows are then re-measured or skipped
# 3: + "clip" (moved out of grit), notes prices octave disagreement with the stem, hit list checked against stem onsets
MSR = 22050
NFFT = 2048
HOP = 256
NMEL = 64
FINE = 64                   # samples per step of the fine level curve (2.9 ms)
MAX_HITS = 72               # hits judged (spread evenly over the part)
TAU = 4.0
UNIT = 6.0                  # dB-like error that counts as "clearly different"
ASPECTS = ("notes", "attack", "tone", "movement", "width", "grit", "clip", "level", "embed")
# The prior: a choice made before any grade existed. Wrong notes and artefacts are what a listener
# calls "bad" / "rough" first; tone and movement are what makes it "that sound"; width and level are
# fixed with one knob in the DAW. Clipping is an artefact like grit. The embedding has no say until
# grades give it one.
PRIOR = {"notes": 1.0, "attack": 0.6, "tone": 0.8, "movement": 0.8, "width": 0.2, "grit": 1.0, "clip": 1.0,
         "level": 0.2, "embed": 0.0}
PLAIN = {"notes": "pitch / notes", "attack": "attack", "tone": "body / tone colour", "movement": "movement over time",
         "width": "width", "grit": "noise / grit", "clip": "clipping", "level": "level",
         "embed": "overall likeness (learned)"}
PRIOR_STRENGTH = 12.0       # ridge toward PRIOR in calibrate(): the prior counts like a dozen confident grades per aspect
MIN_GRADES_FREE = 20        # under this many usable grades no beta moves more than MAX_MOVE from its prior
MAX_MOVE = 0.5
HIT_LAND_MIN = 0.7          # share of listed hits that must land on a stem onset for the list to be used as is
HIT_TOL = 0.025             # seconds: a listed hit "lands" on a stem onset this close (after the list's steady lag)
ONSET_TOL = 0.05            # seconds: onset_f matching window
CLIP_WIN = 0.05             # seconds: the stretches clipping is counted over
# the bands the independent numbers listen in: the part's own one is picked per part
IND_BANDS = ((20.0, 120.0), (120.0, 400.0), (400.0, 2000.0), (2000.0, 6000.0), (6000.0, 11025.0))
BANDS = (("sub (under 60 Hz)", 0, 60), ("low end (60-150 Hz)", 60, 150), ("low mids (150-600 Hz)", 150, 600),
         ("mids (600 Hz-2.5 kHz)", 600, 2500), ("highs (2.5-7 kHz)", 2500, 7000), ("air (over 7 kHz)", 7000, 1e9))


# ------------------------------------------------------------------------------------------ files

def home() -> Path:
    return Path(config.HOME)


def grades_file() -> Path:
    """The global calibration set: every grade the listener ever gave, one JSON object per line."""
    return home() / "grades.jsonl"


def weights_file() -> Path:
    return home() / "ear.json"


def remeasured_file() -> Path:
    """Errors of older grade rows re-measured by a later VERSION (remeasure()): an overlay keyed by row
    id, so the grades file itself stays exactly what was graded."""
    return home() / "remeasured.jsonl"


_W_CACHE: dict = {}
_NO_FIT = {"grades": 0, "blind": 0, "anchors": 0, "max_move": MAX_MOVE,
           "note": "no grades yet: the weights are the prior, a choice made before anyone listened"}


def _load_fit() -> None:
    p = weights_file()
    try:
        m = p.stat().st_mtime
    except OSError:
        _W_CACHE.clear()
        return
    if _W_CACHE.get("key") != (str(p), m):
        d = read_json(p) or {}
        mine = d.get("version") == VERSION
        beta = d.get("beta") if mine else None
        cal = {k: d.get(k) for k in ("grades", "blind", "from_words", "anchors", "common_grade", "max_move",
                                     "beats_constant", "pair_accuracy_loo", "note")} if mine and d.get("used") else None
        _W_CACHE.update(key=(str(p), m), beta={a: float((beta or PRIOR).get(a, PRIOR[a])) for a in ASPECTS}, cal=cal)


def weights() -> dict:
    """The betas in use: the last calibrate() fit of this VERSION, else PRIOR."""
    _load_fit()
    return dict(_W_CACHE["beta"]) if "beta" in _W_CACHE else dict(PRIOR)


def calibration() -> dict:
    """What the weights in use rest on: {"grades", "blind", "anchors", "max_move", "note", ...}."""
    _load_fit()
    return dict(_W_CACHE.get("cal") or _NO_FIT)


# ------------------------------------------------------------------------------------------ audio

def load(x, warp: dict | None = None, n_out: int | None = None, offset: float = 0.0) -> np.ndarray:
    """Anything -> float32 (n, 2) at MSR. A mono source becomes two equal channels. `warp` maps the
    source's own seconds onto reference seconds (piecewise linear), `offset` shifts it later."""
    from scipy.signal import resample_poly
    if isinstance(x, (str, Path)):
        import soundfile as sf
        y, sr = sf.read(str(x), dtype="float32", always_2d=True)
    elif isinstance(x, tuple):
        y, sr = np.asarray(x[0], np.float32), int(x[1])
    else:
        y, sr = np.asarray(x, np.float32), MSR
    if y.ndim == 1:
        y = y[:, None]
    if y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    y = y[:, :2]
    if warp:
        ws, wc = np.asarray(warp["song"], float), np.asarray(warp["cand"], float)
        n44 = int((n_out if n_out else int(ws[-1] * MSR)) * sr / MSR)
        want = np.interp(np.arange(n44) / sr, ws, wc) * sr
        idx = np.arange(len(y))
        y = np.stack([np.interp(want, idx, y[:, c], left=0.0, right=0.0) for c in range(2)], axis=1).astype(np.float32)
    if sr != MSR:
        g = math.gcd(int(sr), MSR)
        y = resample_poly(y, MSR // g, int(sr) // g, axis=0).astype(np.float32)
    if offset:
        k = int(round(offset * MSR))
        y = np.concatenate([np.zeros((k, 2), np.float32), y]) if k > 0 else y[-k:]
    if n_out is not None:
        y = y[:n_out] if len(y) >= n_out else np.concatenate([y, np.zeros((n_out - len(y), 2), np.float32)])
    return np.ascontiguousarray(y, dtype=np.float32)


_FILES: dict = {}
_FILES_LOCK = __import__("threading").Lock()


def _load_ref(x) -> np.ndarray:
    """load() for a reference: a file is read once and kept (the last four), so judging many stretches
    of one song does not read its stems again each time. Callers must not write into the array."""
    if not isinstance(x, (str, Path)):
        return load(x)
    k = _key(x)
    with _FILES_LOCK:
        if k in _FILES:
            return _FILES[k]
    y = load(x)
    with _FILES_LOCK:
        _FILES[k] = y
        while len(_FILES) > 4:
            _FILES.pop(next(iter(_FILES)))
    return y


def _sum(paths) -> np.ndarray | None:
    tot = None
    for p in ([paths] if isinstance(paths, (str, Path, tuple, np.ndarray)) else list(paths)):
        y = _load_ref(p)
        tot = y if tot is None else tot[:min(len(tot), len(y))] + y[:min(len(tot), len(y))]
    return tot


def _mel(mono: np.ndarray) -> np.ndarray:
    import librosa
    return librosa.feature.melspectrogram(y=mono, sr=MSR, n_fft=NFFT, hop_length=HOP, n_mels=NMEL, fmin=30.0,
                                          power=2.0).astype(np.float64)


_MEL_HZ: np.ndarray | None = None


def mel_hz() -> np.ndarray:
    global _MEL_HZ
    if _MEL_HZ is None:
        import librosa
        _MEL_HZ = librosa.mel_frequencies(n_mels=NMEL + 2, fmin=30.0, fmax=MSR / 2)[1:-1]
    return _MEL_HZ


def _fine(mono: np.ndarray) -> np.ndarray:
    """Level in dB every FINE samples (mean square over a 3-step window)."""
    n = len(mono) // FINE
    e = (mono[:n * FINE].astype(np.float64) ** 2).reshape(n, FINE).mean(axis=1)
    e = np.convolve(e, [0.25, 0.5, 0.25], mode="same")
    return 10 * np.log10(e + 1e-12)


def _db(x) -> np.ndarray:
    return 10 * np.log10(np.maximum(x, 1e-12))


def _hits(ctx: dict) -> list[dict]:
    out = []
    for h in ctx.get("hits") or []:
        t = h.get("t", h.get("start"))
        if t is None:
            continue
        f0 = h.get("f0")
        if not f0 and h.get("pitch") is not None and ctx.get("pitched", True):
            f0 = 440.0 * 2 ** ((float(h["pitch"]) - 69) / 12)
        out.append({"t": float(t), "end": float(h.get("end") or t + 0.2), "f0": float(f0) if f0 else None})
    return sorted(out, key=lambda h: h["t"])


def lmms_warp(track: dict, step: float = 0.25) -> dict:
    """An LMMS render's seconds for each song second (LMMS plays whole BPM and starts with lead-in
    bars): the `warp` that puts such a render on the song's own time."""
    from .remake import lmms, lmms_instruments as li, midi
    clock = midi.Clock(track)
    tmap = lmms.tempo_map(clock)
    dur = float(((track.get("probe") or {}).get("duration")) or (track.get("bars") or [{"t1": 600.0}])[-1]["t1"]) + 2.0
    t = np.arange(0.0, dur + step, step)
    s = np.array([li._lmms_seconds(tmap, clock.tick(x) * li.TPQ / midi.PPQ) for x in t])
    if clock.segs:
        t0 = clock.segs[0][0]
        k = t < t0
        s[k] = li._lmms_seconds(tmap, 0) + (t[k] - t0)
    return {"song": [round(float(v), 4) for v in t], "cand": [round(float(v), 5) for v in s]}


# ------------------------------------------------------------------------------------------ the reference

class _Ref:
    pass


_REF_CACHE: dict = {}


def _key(x):
    if isinstance(x, (str, Path)):
        try:
            return (str(x), Path(x).stat().st_mtime_ns)
        except OSError:
            return str(x)
    if isinstance(x, (list, tuple)) and x and isinstance(x[0], (str, Path)):
        return tuple(_key(v) for v in x)
    if isinstance(x, dict):
        return tuple((k, _key(v)) for k, v in sorted(x.items()))
    return id(x)


def _reference(reference, ctx: dict) -> _Ref:
    span = tuple(ctx.get("span") or ())
    key = (_key(reference), span)
    if key in _REF_CACHE:
        return _REF_CACHE[key]
    spec = reference if isinstance(reference, dict) else {"stem": reference}
    r = _Ref()
    clean = spec.get("clean")
    stem = _sum(clean if clean is not None else spec["stem"])
    others = None
    if clean is None:
        if spec.get("others") is not None:
            others = _sum(spec["others"])
        elif spec.get("master") is not None:
            m = _load_ref(spec["master"])
            n = min(len(m), len(stem))
            others = m[:n] - stem[:n]
    if span:
        a, b = int(span[0] * MSR), int(span[1] * MSR)
        stem = stem[a:b]
        others = others[a:b] if others is not None else None
    r.kind = "clean target" if clean is not None else "stem, judged where it holds most of the mix" if others is not None else "stem"
    r.t0 = float(span[0]) if span else 0.0
    r.st = stem
    r.mono = stem.mean(axis=1)
    r.n = len(stem)
    r.P = _mel(r.mono)
    if others is not None:
        o = others.mean(axis=1)
        o = o[:r.n] if len(o) >= r.n else np.concatenate([o, np.zeros(r.n - len(o), np.float32)])
        Po = _mel(o)
        r.W = r.P / (r.P + Po + 1e-12)
    else:
        r.W = None
    r.fine = _fine(r.mono)
    r.onsets = {}
    # the reference's own clipping, on the files as given (a separated stem rarely has any)
    srcs = clean if clean is not None else spec["stem"]
    srcs = [srcs] if isinstance(srcs, (str, Path, tuple, np.ndarray)) else list(srcs)
    t0, t1 = (float(span[0]), float(span[1])) if span else (None, None)
    st_ = [s_ for s_ in (clip_stats(x, t0, t1) for x in srcs) if s_]
    r.clip = max(st_, key=lambda d: d["share"]) if st_ else None
    if len(_REF_CACHE) > 6:
        _REF_CACHE.pop(next(iter(_REF_CACHE)))
    _REF_CACHE[key] = r
    return r


def _onset_hits(mono: np.ndarray) -> list[dict]:
    import librosa
    on = librosa.onset.onset_detect(y=mono, sr=MSR, hop_length=HOP, backtrack=True, units="time")
    dur = len(mono) / MSR
    return [{"t": float(t), "end": float(min(dur, on[i + 1] if i + 1 < len(on) else t + 0.5)), "f0": None}
            for i, t in enumerate(on)]


def _first_sound(fine: np.ndarray, under: float = 30.0) -> float:
    k = np.nonzero(fine >= fine.max() - under)[0]
    return float(k[0]) * FINE / MSR if len(k) else 0.0


# ------------------------------------------------------------------------------------------ bands, onsets, clipping

def _band_mask(i: int) -> np.ndarray:
    lo, hi = IND_BANDS[i]
    hz = mel_hz()
    return (hz >= lo) & (hz < hi)


def _band_onsets(P: np.ndarray, i: int) -> np.ndarray:
    """Onset frames in band `i` of a mel power matrix: positive level flux in dB (60 dB floor), peaks
    picked the way librosa does."""
    import librosa
    m = _band_mask(i)
    if not m.any() or P.shape[1] < 8:
        return np.array([], int)
    x = _db(P[m])
    x = np.maximum(x, x.max() - 60.0)
    flux = np.r_[0.0, np.maximum(np.diff(x, axis=1), 0.0).mean(axis=0)]
    if flux.max() <= 0:
        return np.array([], int)
    return np.asarray(librosa.onset.onset_detect(onset_envelope=flux, sr=MSR, hop_length=HOP, units="frames"), int)


def _ref_onsets(ref, i: int) -> np.ndarray:
    if i not in ref.onsets:
        ref.onsets[i] = _band_onsets(ref.P, i)
    return ref.onsets[i]


def _mel_of_file(path) -> np.ndarray:
    return _mel(load(path).mean(axis=1))


def _part_shares(ref, hits: list[dict], ctx: dict) -> np.ndarray:
    """The part's energy share per IND_BANDS band: from its clean target when there is one, else the
    stem's band shares where they rise at the listed hits (weighted by the share itself, so a band the
    part barely reaches does not win on a small rise)."""
    nb = len(IND_BANDS)
    clean = ctx.get("clean_target")
    if clean and Path(clean).exists():
        try:
            e = _mel_of_file(clean).sum(axis=1)
            s = np.array([e[_band_mask(i)].sum() for i in range(nb)])
            return s / max(float(s.sum()), 1e-18)
        except Exception:  # an unreadable target: fall back to the stem
            pass
    P = ref.P
    T = P.shape[1]
    Eb = np.array([P[_band_mask(i)].sum(axis=0) for i in range(nb)])
    S = Eb / (Eb.sum(axis=0) + 1e-18)
    starts = [int(round(h["t"] * MSR / HOP)) for h in hits]
    fr = np.unique(np.concatenate([np.arange(a, min(T, a + 4)) for a in starts if 0 <= a < T] or [np.array([], int)]))
    live = Eb.sum(axis=0) >= Eb.sum(axis=0).max() * 1e-5
    if len(fr) < 4 or live.sum() < 8:
        s = np.median(S[:, live] if live.any() else S, axis=1)
    else:
        sh, sa = np.median(S[:, fr], axis=1), np.median(S[:, live], axis=1)
        s = sh * np.clip(sh / np.maximum(sa, 1e-9), 0.5, 4.0)
    return s / max(float(s.sum()), 1e-18)


def _pick_band(ref, hits: list[dict], ctx: dict) -> int:
    """The band the independent numbers listen in: for a pitched part the band of its median f0 (where
    its fundamental is) when that holds at least 15% of the part, else the band holding most of it."""
    s = _part_shares(ref, hits, ctx)
    every = _hits(ctx) or hits                     # the whole part's notes, not only this stretch's
    f0s = [h["f0"] for h in every if h.get("f0")]
    if ctx.get("pitched", True) and len(f0s) >= max(3, len(every) // 2):
        f = float(np.median(f0s))
        b = next((i for i, (lo, hi) in enumerate(IND_BANDS) if lo <= f < hi), None)
        if b is not None and s[b] >= 0.15:
            return b
    return int(np.argmax(s))


_WARNED: set = set()


def _landing(on: np.ndarray, ht: np.ndarray) -> float:
    """Share of hit times within HIT_TOL of an onset, after taking out the list's own steady lag (the
    median signed gap of hits within 80 ms of an onset, at most 30 ms either way)."""
    if len(on) < 2:
        return 0.0
    k = np.clip(np.searchsorted(on, ht), 1, len(on) - 1)
    s = np.where(np.abs(ht - on[k - 1]) < np.abs(ht - on[k]), on[k - 1] - ht, on[k] - ht)
    near = np.abs(s) <= 0.08
    lag = float(np.clip(np.median(s[near]), -0.03, 0.03)) if near.sum() >= 4 else 0.0
    return float(np.mean(np.abs(s - lag) <= HIT_TOL))


def _pitch_confirmed(ref, hits: list[dict]) -> float | None:
    """Share of listed pitched hits whose pitch (or its octave) the stem itself shows, clarity >= 0.5."""
    ok = n = 0
    for h in _pick(hits):
        if not h.get("f0"):
            continue
        s0 = int((h["t"] + 0.012) * MSR)
        s1 = min(ref.n, max(int(min(h["end"], h["t"] + 0.3) * MSR), s0 + min(int(3.2 * MSR / (h["f0"] / 2.3)), int(0.25 * MSR))))
        if s1 - s0 < 256:
            continue
        n += 1
        fr, cr = f0_of(ref.mono[s0:s1], h["f0"] / 2.3, h["f0"] * 2.3)
        if fr is not None and cr >= 0.5:
            cz = abs(_cents(fr, h["f0"]))
            ok += cz <= 70 or abs(cz - 1200) <= 70
    return ok / n if n >= 8 else None


def _check_hits(ref, hits: list[dict], ctx: dict) -> tuple[list[dict], dict]:
    """Hold the hit list against the stem's own onsets: the share of listed hits that land (HIT_TOL,
    after the list's steady lag) in the best of the bands holding >= 10% of the part. A pitched list the
    stem's pitch confirms on >= HIT_LAND_MIN of its hits passes too (held, pumped notes have soft onsets).
    Otherwise: a warning, and - when the part's main band has clear onsets that are not a sibling's (at
    least 8, at least half as many as listed) - those onsets replace the list (f0 kept from a listed hit
    within 60 ms)."""
    band = _pick_band(ref, hits, ctx)
    shares = _part_shares(ref, hits, ctx)
    lo, hi = IND_BANDS[band]
    info = {"band_hz": [lo, hi], "listed": len(hits), "landed": None, "used": "hit list"}
    if len(hits) < 8:
        return hits, info
    ht = np.array([h["t"] for h in hits])
    lands = {i: _landing(_ref_onsets(ref, i) * HOP / MSR, ht) for i in range(len(IND_BANDS)) if shares[i] >= 0.1 or i == band}
    best = max(lands, key=lambda i: lands[i])
    landed = lands[best]
    info.update(landed=round(landed, 3), landed_band_hz=list(IND_BANDS[best]),
                landed_by_band={f"{IND_BANDS[i][0]:.0f}-{IND_BANDS[i][1]:.0f}": round(v, 2) for i, v in lands.items()})
    if landed >= HIT_LAND_MIN:
        return hits, info
    if ctx.get("pitched", True):
        pc = _pitch_confirmed(ref, hits)
        info["pitch_confirmed"] = None if pc is None else round(pc, 3)
        if pc is not None and pc >= HIT_LAND_MIN:
            return hits, info
    msg = (f"only {landed * 100:.0f}% of the {len(hits)} listed hits land on an onset of the stem "
           f"(best band {IND_BANDS[best][0]:.0f}-{IND_BANDS[best][1]:.0f} Hz, within {HIT_TOL * 1000:.0f} ms)")
    on = _ref_onsets(ref, band) * HOP / MSR
    sib = np.array(sorted(float(h.get("t", h.get("start", 0.0))) for h in (ctx.get("sibling_hits") or []))) - ref.t0
    if len(sib) and len(on):
        k = np.clip(np.searchsorted(sib, on), 1, max(1, len(sib) - 1))
        d = np.minimum(np.abs(on - sib[k - 1]), np.abs(on - sib[np.minimum(k, len(sib) - 1)]))
        on = on[d > HIT_TOL]
    info["stem_onsets"] = int(len(on))
    if len(on) >= max(8, len(hits) // 2):
        dur = ref.n / MSR
        new = []
        for i, t in enumerate(on):
            j = int(np.argmin(np.abs(ht - t)))
            f0 = hits[j].get("f0") if abs(ht[j] - t) <= 0.06 else None
            new.append({"t": float(t), "end": float(min(dur, on[i + 1] if i + 1 < len(on) else t + 0.5, t + 1.5)), "f0": f0})
        info.update(used="stem onsets", judged=len(new),
                    warning=msg + f": judged on the stem's own {len(new)} onsets in {lo:.0f}-{hi:.0f} Hz instead "
                                  "(those of the other parts in the stem left out)")
        hits = new
    else:
        info["warning"] = msg + "; the stem has too few clear onsets of its own to judge on instead, so the list is used"
    key = (id(ref), info["warning"])
    if key not in _WARNED:
        _WARNED.add(key)
        log(f"ear: {ctx.get('instrument') or 'part'}: {info['warning']}")
    return hits, info


def clip_stats(x, t0: float | None = None, t1: float | None = None) -> dict | None:
    """Clipping in audio as given (its own sample rate: resampling smears flat tops): the share of the
    50 ms stretches with sound in them (within 40 dB of the loudest) that hold two samples in a row at
    full scale (>= 0.999) or four in a row equal at the file's own peak (clipped, then turned down).
    `t0`/`t1` = seconds in that audio. {"share", "flat_windows", "windows", "clipped_samples", "peak"}."""
    if isinstance(x, (str, Path)):
        import soundfile as sf
        with sf.SoundFile(str(x)) as f:
            sr = f.samplerate
            a = 0 if t0 is None else max(0, int(t0 * sr))
            b = len(f) if t1 is None else min(len(f), int(t1 * sr))
            if b <= a:
                return None
            f.seek(a)
            y = f.read(b - a, dtype="float32", always_2d=True)
    else:
        y, sr = (np.asarray(x[0], np.float32), int(x[1])) if isinstance(x, tuple) else (np.asarray(x, np.float32), MSR)
        y = y[:, None] if y.ndim == 1 else y
        a = 0 if t0 is None else max(0, int(t0 * sr))
        b = len(y) if t1 is None else min(len(y), int(t1 * sr))
        y = y[a:b]
    w = int(CLIP_WIN * sr)
    nw = len(y) // w if w else 0
    if nw < 1:
        return None
    ab = np.abs(y)
    pk = float(ab.max())
    ms = (y[:nw * w].astype(np.float64) ** 2).mean(axis=1).reshape(nw, w).mean(axis=1)
    lv = 10 * np.log10(ms + 1e-20)
    active = lv >= lv.max() - 40.0
    if pk <= 0:
        return {"share": 0.0, "flat_windows": 0, "windows": int(active.sum()), "clipped_samples": 0, "peak": 0.0}
    fs = ab >= 0.999
    hit = (fs[1:] & fs[:-1]).any(axis=1)
    top = ab >= 0.9995 * pk
    eq = np.abs(np.diff(y, axis=0)) <= 1e-7 * pk
    fl = top[1:] & top[:-1] & eq
    hit[:len(fl) - 2] |= (fl[2:] & fl[1:-1] & fl[:-2]).any(axis=1)
    pos = np.nonzero(hit)[0]
    cw = np.zeros(nw, bool)
    cw[np.minimum(pos // w, nw - 1)] = True
    n_on = int((cw & active).sum())
    return {"share": round(n_on / max(1, int(active.sum())), 4), "flat_windows": n_on, "windows": int(active.sum()),
            "clipped_samples": int((ab.max(axis=1) >= 0.999).sum()), "peak": round(pk, 4)}


# ------------------------------------------------------------------------------------------ pitch

def f0_of(seg: np.ndarray, fmin: float, fmax: float) -> tuple[float | None, float]:
    """(Hz, clarity 0-1) of a stretch of audio by the normalised autocorrelation (McLeod): the first
    strong peak, so a fundamental is preferred over its sub-octave."""
    seg = seg.astype(np.float64) - float(np.mean(seg))
    n = len(seg)
    lo, hi = max(2, int(MSR / fmax)), min(int(MSR / fmin) + 1, n // 2)
    if hi <= lo + 2 or float(np.sum(seg ** 2)) < 1e-10:
        return None, 0.0
    f = np.fft.rfft(seg, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:hi + 1]
    cs = np.cumsum(seg ** 2)
    lags = np.arange(hi + 1)
    m = cs[n - 1 - lags] + (cs[-1] - np.concatenate([[0.0], cs[:hi]]))
    nsdf = 2 * ac / np.maximum(m, 1e-12)
    x = nsdf[lo:hi + 1]
    pk = np.nonzero((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:]))[0] + 1
    if not len(pk):
        return None, 0.0
    top = float(x[pk].max())
    if top <= 0.0:
        return None, 0.0
    k = int(pk[np.nonzero(x[pk] >= 0.9 * top)[0][0]])
    a, b, c = x[k - 1], x[k], x[k + 1]
    d = 0.5 * (a - c) / (a - 2 * b + c) if abs(a - 2 * b + c) > 1e-12 else 0.0
    return MSR / (lo + k + d), float(b)


def _cents(a: float, b: float) -> float:
    return 1200.0 * math.log2(a / b)


# ------------------------------------------------------------------------------------------ compare

def compare(candidate, reference, context: dict | None = None) -> dict:
    """How close `candidate` is to what the instrument in `reference` contributes. See the module
    docstring for the inputs. Never raises on silence: a silent candidate scores 0."""
    ctx = dict(context or {})
    ref = _reference(reference, ctx)
    hits = [dict(h, t=h["t"] - ref.t0, end=h["end"] - ref.t0) for h in _hits(ctx)]
    hits = [h for h in hits if 0.0 <= h["t"] < ref.n / MSR - 0.03]
    oneshot = bool(ctx.get("oneshot")) or (not hits and ref.n <= 4 * MSR)
    check = None
    if oneshot:
        c0 = load(candidate)
        t_r, t_c = _first_sound(ref.fine), _first_sound(_fine(c0.mean(axis=1)))
        cand = load(c0, n_out=ref.n, offset=t_r - t_c)
        hits = [{"t": t_r, "end": ref.n / MSR, "f0": (hits[0]["f0"] if hits else ctx.get("f0"))}]
        ctx["_clip"] = _safe_clip(candidate, None, None)
    else:
        n_full = int(round(ref.t0 * MSR)) + ref.n
        warp, off = ctx.get("warp"), float(ctx.get("offset") or 0.0)
        cand = load(candidate, warp=warp, n_out=n_full, offset=off)
        cand = cand[n_full - ref.n:]
        s0, s1 = ref.t0, ref.t0 + ref.n / MSR
        c0_, c1_ = (np.interp([s0, s1], warp["song"], warp["cand"]) if warp else (s0 - off, s1 - off))
        ctx["_clip"] = _safe_clip(candidate, max(0.0, float(c0_)), float(c1_))
        if not hits:
            hits = _onset_hits(ref.mono)
        elif not ctx.get("trust_hits"):
            hits, check = _check_hits(ref, hits, ctx)
    ctx["_band"] = _pick_band(ref, hits, ctx) if check is None else IND_BANDS.index(tuple(check["band_hz"]))
    ctx["_hit_check"] = check
    beats = [float(b) - ref.t0 for b in (ctx.get("beats") or [])]
    return _judge(cand, ref, hits, beats, ctx, oneshot)


def _safe_clip(x, t0, t1) -> dict | None:
    try:
        return clip_stats(x, t0, t1)
    except Exception:  # an odd input (a list of paths, an unreadable file): clipping not measured
        return None


def _pick(hits: list[dict], k: int = MAX_HITS) -> list[dict]:
    if len(hits) <= k:
        return hits
    idx = np.unique(np.linspace(0, len(hits) - 1, k).round().astype(int))
    return [hits[i] for i in idx]


def _frames(h: dict, T: int, nxt: float | None = None) -> tuple[int, int]:
    a = int(round(h["t"] * MSR / HOP))
    end = min(h.get("cut", h["end"]), h["t"] + 1.5)
    b = max(a + 4, int(round(end * MSR / HOP)) + 1)
    return max(0, min(a, T - 1)), max(1, min(b, T))


def _aspect(err, words: str, **numbers) -> dict:
    if err is None:
        return {"err": None, "score": None, "words": words, "numbers": numbers}
    err = float(max(0.0, min(err, 24.0)))
    return {"err": round(err, 2), "score": round(math.exp(-err / UNIT), 3), "words": words,
            "numbers": {k: (round(float(v), 2) if isinstance(v, (int, float, np.floating)) and v is not None else v)
                        for k, v in numbers.items()}}


def _judge(cand: np.ndarray, ref: _Ref, hits: list[dict], beats: list[float], ctx: dict, oneshot: bool) -> dict:
    t_start = time.monotonic()
    cm = cand.mean(axis=1)
    T = ref.P.shape[1]
    all_hits = hits
    # other instruments in the same stem: a hit that starts together with one of theirs is not this
    # instrument alone, and a hit's window stops where the next sound of the stem starts
    sib = np.array(sorted(float(h.get("t", h.get("start", 0.0))) - ref.t0 for h in (ctx.get("sibling_hits") or [])))
    own = np.array([h["t"] for h in all_hits])
    alone = []
    for i, h in enumerate(all_hits):
        cut = own[i + 1] if i + 1 < len(own) else 1e9
        shared = False
        if len(sib):
            k = int(np.searchsorted(sib, h["t"] - 0.03))
            shared = k < len(sib) and sib[k] <= h["t"] + 0.03
            k2 = int(np.searchsorted(sib, h["t"] + 0.03))
            if k2 < len(sib):
                cut = min(cut, sib[k2])
        alone.append(dict(h, cut=max(h["t"] + 0.045, min(h["end"], cut - 0.01)), shared=shared))
    free = [h for h in alone if not h["shared"]]
    hits = _pick(free if len(free) >= max(6, len(alone) // 4) else alone)
    shared_share = 1.0 - len(free) / max(1, len(alone))
    pitched = ctx.get("pitched")
    if pitched is None:
        pitched = sum(1 for h in hits if h["f0"]) >= max(1, len(hits) // 2)
    # --- the lag between the two (an LMMS render sits a few ms off): the fine onset curves, +-60 ms
    lag_ms = 0.0
    cf = _fine(cm)
    if not oneshot and len(cf) > 200:
        n = min(len(cf), len(ref.fine))
        a = np.maximum(np.diff(np.clip(ref.fine[:n], ref.fine.max() - 50, None)), 0)
        b = np.maximum(np.diff(np.clip(cf[:n], cf.max() - 50, None)), 0)
        if a.std() > 0 and b.std() > 0:
            K = int(0.06 * MSR / FINE)
            cc = [float(np.dot(a[K:-K], b[K + k: len(b) - K + k])) for k in range(-K, K + 1)]
            k = int(np.argmax(cc)) - K
            if k and max(cc) > 0:
                sh = k * FINE
                cand = np.concatenate([cand[sh:], np.zeros((sh, 2), np.float32)]) if sh > 0 else \
                    np.concatenate([np.zeros((-sh, 2), np.float32), cand[:sh]])
                cm = cand.mean(axis=1)
                cf = _fine(cm)
                lag_ms = k * FINE / MSR * 1000.0
    Pc = _mel(cm)[:, :T]
    if Pc.shape[1] < T:
        Pc = np.pad(Pc, ((0, 0), (0, T - Pc.shape[1])))
    Pr, W = ref.P, ref.W
    Pw = Pr if W is None else Pr * W                    # the reference's energy that is the instrument's
    spans = [_frames(h, T) for h in hits]
    M = np.zeros(T, bool)
    for h in all_hits:
        a, b = _frames(h, T)
        M[a:b] = True
    J = np.zeros(T, bool)                                # the judged windows: where the gain is set
    for a, b in spans:
        J[a:b] = True
    e_r, e_c = float(Pw[:, J].sum()), float(Pc[:, J].sum())
    if e_c < 1e-10 or e_r < 1e-12 or not hits:
        why = "the candidate is silent where the instrument plays" if hits and e_r >= 1e-12 else "nothing to compare"
        return {"score": 0.0, "grade": 1.0, "verdict": "bad", "distance": None, "aspects": {}, "words": [why],
                "hits": len(all_hits), "judged_hits": 0, "reference": ref.kind, "independent": {}, "confidence": None,
                "confidence_words": why, "hit_check": ctx.get("_hit_check"), "warnings": [], "calibration": calibration(),
                "version": VERSION}
    gain = math.sqrt(e_r / e_c)
    Pc = Pc * gain * gain
    cf = cf + 20 * math.log10(gain)
    hz = mel_hz()
    aspects: dict[str, dict] = {}

    # per-hit levels (dB) of both, over the hit's own frames
    Lr = np.array([_db(Pw[:, a:b].sum(axis=0).mean()) for a, b in spans])
    Lc = np.array([_db(Pc[:, a:b].sum(axis=0).mean()) for a, b in spans])

    # ---------------------------------------------------------------- tone
    D, R, C = [], [], []
    for (a, b), lr, lc in zip(spans, Lr, Lc):
        a2 = a + 2 if b - a >= 6 else a
        r_ = _db(Pr[:, a2:b].mean(axis=1))
        c_ = _db(Pc[:, a2:b].mean(axis=1))
        top = float(r_.max())
        r_n, c_n = np.clip(r_ - top, -50, None), np.clip(c_ - (top + lc - lr), -50, None)
        d = c_n - r_n
        if W is not None:
            w_ = W[:, a2:b].mean(axis=1)
            d = np.where((w_ >= 0.4) | (r_n <= -30.0), d, np.nan)       # a cell the separator guessed at is not evidence
            r_n = np.where((w_ >= 0.4) | (r_n <= -30.0), r_n, np.nan)
        D.append(d), R.append(r_n), C.append(c_n)
    D, R, C = np.array(D), np.array(R), np.array(C)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        medD = np.nanmedian(D, axis=0)
        Rm = np.nanmedian(R, axis=0)
    Cm = np.median(C, axis=0)
    ok = np.isfinite(medD) & (np.isfinite(D).sum(axis=0) >= min(3, len(hits)))
    medD = np.where(ok, np.clip(medD, -30, 30), 0.0)
    Rm = np.where(np.isfinite(Rm), Rm, -50.0)
    wgt = np.clip((np.maximum(Rm, Cm) + 40.0) / 40.0, 0.0, 1.0) * ok
    if wgt.sum() > 0:
        medD = medD - float(np.sum(wgt * medD) / wgt.sum())            # the level is not tone
        tone = float(np.sum(wgt * np.abs(medD)) / wgt.sum())
        extra = float(np.sum(wgt * np.maximum(medD, 0)) / wgt.sum())
        missing = float(np.sum(wgt * np.maximum(-medD, 0)) / wgt.sum())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            per_hit = float(np.nanmedian([np.nansum(wgt * np.abs(np.nan_to_num(d - np.nanmean(d[wgt > 0])))) / wgt.sum() for d in D]))
        by_band = {}
        for name, lo, hi in BANDS:
            k = (hz >= lo) & (hz < hi) & (wgt > 0.15)
            if k.sum():
                by_band[name] = round(float(np.sum(wgt[k] * medD[k]) / wgt[k].sum()), 1)
        worst = sorted(by_band.items(), key=lambda kv: -abs(kv[1]))[:2]
        said = [f"{'too much' if v > 0 else 'missing'} {k} by {abs(v):.0f} dB" for k, v in worst if abs(v) >= 3.0]
        words = "; ".join(said) if said else ("tone colour matches" if tone < 2.5 else "tone colour is off evenly, no one band")
        aspects["tone"] = _aspect(tone, words, db=tone, extra_db=extra, missing_db=missing, per_hit_db=per_hit, by_band=by_band)
    else:
        aspects["tone"] = _aspect(None, "no band where the stem is the instrument: not judged")

    # ---------------------------------------------------------------- attack
    def attack_of(fine: np.ndarray, P: np.ndarray) -> dict:
        rise, punch, hf, tpk = [], [], [], []
        hi = hz >= 4000.0
        for i, h in enumerate(hits):
            nxt = hits[i + 1]["t"] if i + 1 < len(hits) else 1e9
            i0 = int((h["t"] - 0.02) * MSR / FINE)
            i1 = int(min(h["t"] + 0.1, max(h["t"] + 0.03, min(nxt, h.get("cut", 1e9)) - 0.005)) * MSR / FINE)
            i0, i1 = max(0, i0), min(len(fine), i1)
            if i1 - i0 < 8 or not starts_clean[i]:
                continue
            w = fine[i0:i1]
            p = int(np.argmax(w[: int(0.08 * MSR / FINE)]))
            pk = float(w[p])
            j = p
            while j > 0 and w[j] > pk - 3.0:
                j -= 1
            k = j
            while k > 0 and w[k] > pk - 12.0:
                k -= 1
            rise.append((j - k + 1) * FINE / MSR * 1000.0)
            tpk.append((i0 + j) * FINE / MSR - h["t"])
            b0, b1 = p + int(0.03 * MSR / FINE), p + int(0.08 * MSR / FINE)
            if b1 <= len(w):
                punch.append(float(np.mean(w[p: p + int(0.02 * MSR / FINE) + 1]) - np.mean(w[b0:b1])))
            a, b = spans[i]
            if b - a >= 5:
                on = P[:, a:a + 2].sum(axis=1)
                body = P[:, a + 2:b].sum(axis=1)
                hf.append(float(_db(on[hi].sum() / max(on.sum(), 1e-12)) - _db(body[hi].sum() / max(body.sum(), 1e-12))))
        med = lambda v: float(np.median(v)) if len(v) else None
        return {"rise_ms": med(rise), "punch_db": med(punch), "click_db": med(hf), "t": np.array(tpk), "n": len(rise)}

    # a hit "starts" when the reference is at least 10 dB down just before it; notes that run into
    # each other (a held, ducked bass) have no attack to judge - their shape is "movement"
    starts_clean = []
    for h in hits:
        j0, j1, j2 = int((h["t"] - 0.045) * MSR / FINE), int((h["t"] - 0.015) * MSR / FINE), int((h["t"] + 0.08) * MSR / FINE)
        starts_clean.append(j0 >= 0 and j2 <= len(ref.fine) and j1 > j0 and
                            float(np.max(ref.fine[j1:j2])) - float(np.mean(ref.fine[j0:j1])) >= 10.0)
    ar, ac = attack_of(ref.fine, Pr), attack_of(cf, Pc)
    if sum(starts_clean) < max(3, len(hits) // 5) and len(hits) > 1:
        aspects["attack"] = _aspect(None, "the notes run into each other: no separate start to judge (see movement)",
                                    clean_starts=sum(starts_clean))
    elif ar["rise_ms"] is not None and ac["rise_ms"] is not None:
        e_rise = 4.0 * abs(math.log2((ac["rise_ms"] + 2.0) / (ar["rise_ms"] + 2.0)))
        e_punch = 0.5 * abs(ac["punch_db"] - ar["punch_db"]) if ar["punch_db"] is not None and ac["punch_db"] is not None else 0.0
        e_click = 0.3 * abs(np.clip(ac["click_db"], -20, 20) - np.clip(ar["click_db"], -20, 20)) \
            if ar["click_db"] is not None and ac["click_db"] is not None else 0.0
        said = []
        if e_rise >= 2.0:
            said.append(f"{'slower, softer' if ac['rise_ms'] > ar['rise_ms'] else 'harder, faster'} start "
                        f"({ac['rise_ms']:.0f} ms against {ar['rise_ms']:.0f} ms)")
        if e_punch >= 2.0:
            said.append(f"{'less' if ac['punch_db'] < ar['punch_db'] else 'more'} punch at the start "
                        f"({ac['punch_db']:+.0f} dB over the body against {ar['punch_db']:+.0f})")
        if e_click >= 2.0:
            said.append(f"the click on top is {'duller' if ac['click_db'] < ar['click_db'] else 'brighter'}")
        aspects["attack"] = _aspect(e_rise + e_punch + e_click, "; ".join(said) or "starts the way the original does",
                                    rise_ms=ac["rise_ms"], ref_rise_ms=ar["rise_ms"], punch_db=ac["punch_db"],
                                    ref_punch_db=ar["punch_db"], click_db=ac["click_db"], ref_click_db=ar["click_db"])
    else:
        aspects["attack"] = _aspect(None, "hits too close together to measure a start")

    # ---------------------------------------------------------------- notes (timing + pitch)
    med_c = float(np.median(Lc))
    sounding = Lc >= med_c - 20.0
    miss = float(1.0 - sounding.mean())
    jit = None
    if len(ar["t"]) == len(ac["t"]) and len(ar["t"]) >= 3:
        d = (ac["t"] - ar["t"]) * 1000.0
        jit = float(np.median(np.abs(d - np.median(d))))
    pad = int(0.25 * MSR / HOP)
    Mp = np.convolve(M.astype(float), np.ones(2 * pad + 1), mode="full")[pad:pad + T] > 0
    Ms = np.zeros(T, bool)                               # where a sibling sounds: says nothing about this instrument
    for h in ctx.get("sibling_hits") or []:
        a, b = _frames({"t": float(h.get("t", h.get("start", 0.0))) - ref.t0, "end": float(h.get("end", 0.0)) - ref.t0}, T)
        Ms[a:min(T, b + pad)] = True
    quiet = ~Mp & ~Ms
    out_c = float(Pc[:, quiet].sum() / max(Pc[:, quiet | M].sum(), 1e-12)) if quiet.sum() > 8 else 0.0
    out_r = float(Pw[:, quiet].sum() / max(Pw[:, quiet | M].sum(), 1e-12)) if quiet.sum() > 8 else 0.0
    e_time = 12.0 * miss + min(6.0, max(0.0, (jit or 0.0) - 12.0) / 4.0) + 12.0 * max(0.0, out_c - out_r - 0.05)
    said = []
    if miss >= 0.1:
        said.append(f"silent on {miss * 100:.0f}% of the hits")
    if (jit or 0) >= 20:
        said.append(f"hits land unevenly (+-{jit:.0f} ms)")
    if out_c - out_r >= 0.1:
        said.append("sounds where the original is silent")
    e_pitch, pn = None, {}
    seg_c, seg_r = {}, {}
    if pitched:
        ok_n = off = octv = conf = hint_oct = 0
        cents = []
        for i, h in enumerate(hits):
            s0 = int((h["t"] + 0.012) * MSR)
            f_hint = h["f0"]
            need = int(3.2 * MSR / (f_hint / 2.3)) if f_hint else int(0.12 * MSR)
            s1 = min(ref.n, max(int(min(h["end"], h["t"] + 0.3) * MSR), s0 + min(need, int(0.25 * MSR))))
            if s1 - s0 < 256:
                continue
            lo, hi_ = (f_hint / 2.3, f_hint * 2.3) if f_hint else (35.0, 2000.0)
            fr, cr = f0_of(ref.mono[s0:s1], lo, hi_)
            if fr is None or cr < 0.5:
                continue
            if f_hint:
                cz = _cents(fr, f_hint)
                if abs(cz) > 70 and abs(abs(cz) - 1200) > 70:
                    continue                                # the stem does not confirm this hit's pitch: not evidence
                hint_oct += abs(cz) > 70                    # the stem plays the listed note an octave away: the stem wins
            conf += 1
            fc, cc_ = f0_of(cm[s0:s1], fr / 2.3, fr * 2.3)
            seg_r[i] = (s0, s1, fr)
            if fc is None or cc_ < 0.4:
                off += 1
                continue
            cz = _cents(fc, fr)
            if abs(cz) <= 60:
                ok_n += 1
                cents.append(cz)
                seg_c[i] = (s0, s1, fc)
            elif abs(abs(cz) - 1200) <= 60:
                octv += 1
            else:
                off += 1
        pn = {"confirmed_hits": conf, "in_tune": ok_n, "octave_off": octv, "wrong": off,
              "detune_cents": float(np.median(cents)) if cents else None,
              "octave_agreement": round(ok_n / (ok_n + octv), 3) if ok_n + octv >= 5 else None,
              "hit_list_octave_off": hint_oct}
        if conf >= 5:
            # every note the stem confirms an octave away is priced (the part is not where the original
            # is), and a part that jumps between octaves is priced again on its minority: that breaks the tune
            wrong, octs, mixed = off / conf, octv / conf, min(octv, ok_n) / conf
            shifted = octv > ok_n
            det = abs(float(np.median(cents))) if cents else 0.0
            e_pitch = 12.0 * wrong + 6.0 * octs + 12.0 * mixed + min(6.0, det / 8.0)
            pn.update(octave_shifted=shifted, octave_share=octs, octave_jumps_share=mixed)
            if wrong >= 0.15:
                said.append(f"{int(round(wrong * 100))}% of the notes are not the note the original plays")
            if octv and (octs >= 0.1 or mixed >= 0.1):
                said.append(f"{octv} of the {conf} notes the stem confirms sit an octave away from it"
                            + (f", {ok_n} do not: the part jumps between octaves" if mixed >= 0.1 else
                               ": the part sits an octave away from the original" if shifted else ""))
            if det >= 15:
                said.append(f"out of tune by {det:.0f} cents")
        else:
            # too few notes the stem itself confirms (chords, a noisy stem): fall back to the note colours
            import librosa
            ch = lambda y: librosa.feature.chroma_stft(y=y, sr=MSR, n_fft=4096, hop_length=1024, tuning=0.0)
            A, B = ch(ref.mono), ch(cm[:ref.n])
            k = np.nonzero(M[::4][:A.shape[1]])[0]
            if len(k) >= 8:
                A, B = A[:, k] - A[:, k].mean(axis=0), B[:, k] - B[:, k].mean(axis=0)
                rr = np.sum(A * B, axis=0) / (np.linalg.norm(A, axis=0) * np.linalg.norm(B, axis=0) + 1e-9)
                r_ = float(np.median(rr))
                pn["chroma_r"] = r_
                e_pitch = 12.0 * (1.0 - float(np.clip(r_ / 0.85, 0.0, 1.0)))
                if e_pitch >= 4:
                    said.append("the notes do not line up with the original's (judged on note colour: the stem has no single clear pitch)")
    aspects["notes"] = _aspect(e_time + (e_pitch or 0.0), "; ".join(said) or
                               ("plays the original's notes, in time" if pitched else "plays when the original plays"),
                               missing_share=miss, jitter_ms=jit, outside_share=out_c, ref_outside_share=out_r,
                               lag_ms=lag_ms, timing_err=e_time, pitch_err=e_pitch, **pn)

    # ---------------------------------------------------------------- movement
    parts, said, mv = [], [], {}
    # (a) level over a note, (c) brightness over a note: 12 steps over each hit's own length
    def curves(P, weight=None):
        lv, br = [], []
        Pe = P if weight is None else P * weight
        for a, b in spans:
            if b - a < 6:
                continue
            e = _db(Pe[:, a:b].sum(axis=0))
            cen = np.sum(Pe[:, a:b] * np.log2(hz)[:, None], axis=0) / np.maximum(Pe[:, a:b].sum(axis=0), 1e-12)
            live = e >= e.max() - 24.0
            cen = np.interp(np.arange(b - a), np.nonzero(live)[0], cen[live])      # brightness holds where the note has died
            x = np.linspace(0, b - a - 1, 12)
            lv.append(np.interp(x, np.arange(b - a), np.clip(e - e.max(), -24, 0)))
            br.append(np.interp(x, np.arange(b - a), cen))
        return (np.median(lv, axis=0), np.median(br, axis=0)) if len(lv) >= 1 else (None, None)

    lv_r, br_r = curves(Pr, W)
    lv_c, br_c = curves(Pc)
    if lv_r is not None and lv_c is not None:
        e_env = float(np.sqrt(np.mean((lv_r - lv_c) ** 2)))
        e_br = 12.0 * float(np.sqrt(np.mean(((br_r - br_r.mean()) - (br_c - br_c.mean())) ** 2)))
        parts += [(0.35, e_env), (0.2, min(e_br, 12.0))]
        mv.update(note_shape_db=e_env, brightness_move_db=e_br)
        if e_env >= 4:
            half = len(lv_r) // 2
            late = float(np.mean(lv_c[half:]) - np.mean(lv_r[half:]))
            said.append("each note " + ("rings on where the original dies away" if late > 0 else "dies away where the original holds")
                        + f" ({e_env:.0f} dB off over the note)")
        if e_br >= 4:
            sr_, sc_ = float(br_r[-1] - br_r[0]), float(br_c[-1] - br_c[0])
            said.append(f"the brightness moves differently inside a note (original {sr_:+.1f} octaves, this {sc_:+.1f})")
    # (b) the pump: level over a beat, 16 steps, over the beats the part plays through
    if len(beats) >= 9:
        Mh = np.zeros(T, bool)
        padf = int(0.3 * MSR / HOP)
        for h in all_hits:
            a, b = _frames(h, T)
            Mh[a:min(T, b + padf)] = True

        def profile(y):
            rows = []
            for b0, b1 in zip(beats[:-1], beats[1:]):
                i0, i1 = int(b0 * MSR), int(b1 * MSR)
                f0_, f1_ = int(b0 * MSR / HOP), int(b1 * MSR / HOP) + 1
                if i0 < 0 or i1 > len(y) or i1 - i0 < 128 or not Mh[f0_:f1_].all() or Ms[f0_:f1_].any():
                    continue
                e = np.linspace(i0, i1, 17).astype(int)
                rows.append([10 * math.log10(float(np.mean(y[e[k]:e[k + 1]] ** 2)) + 1e-10) for k in range(16)])
            if len(rows) < 6:
                return None, len(rows)
            m_ = np.median(rows, axis=0)
            return np.clip(m_, m_.max() - 30.0, None), len(rows)

        pr_, nb = profile(ref.mono)
        pc_, _ = profile(cm * gain)
        if pr_ is not None and pc_ is not None:
            sm = lambda d: np.convolve(np.r_[d[-1], d, d[0]], [0.25, 0.5, 0.25], mode="valid")
            pr_, pc_ = sm(pr_), sm(pc_)
            dr, dc = float(pr_.max() - pr_.min()), float(pc_.max() - pc_.min())
            rr = float(np.corrcoef(pr_, pc_)[0, 1]) if pr_.std() > 0.3 and pc_.std() > 0.3 else 0.0
            mv.update(pump_db=dc, ref_pump_db=dr, pump_shape_r=rr, pump_beats=nb)
            if max(dr, dc) >= 4.0:
                e_pump = float(np.sqrt(np.mean(((pr_ - pr_.max()) - (pc_ - pc_.max())) ** 2)))
                parts.append((0.45, e_pump))
                mv["pump_err_db"] = e_pump
                ducked = int(np.argmin(pr_)) in (14, 15, 0, 1, 2)      # lowest on the beat = a duck; else hits dying away
                mv["ref_ducked"] = ducked
                if e_pump >= 3 and ducked:
                    said.append(f"the pump is off: it moves {dc:.0f} dB over a beat, the original {dr:.0f} dB"
                                + ("" if rr >= 0.7 else ", and in a different shape"))
                elif e_pump >= 3:
                    said.append((f"falls {dc:.0f} dB between the beats where the original falls {dr:.0f} dB: "
                                 + ("its tail / room is missing" if dc > dr else "it rings on too long"))
                                if rr >= 0.7 else f"its level over a beat has a different shape ({dc:.0f} dB against {dr:.0f} dB)")
                elif dr >= 6 and ducked:
                    said.insert(0, f"pumps with the beat the way the original does ({dc:.0f} dB against {dr:.0f} dB)")
    # (d) dynamics: louder and quieter hits where the original's are
    if len(hits) >= 8 and float(np.std(Lr)) >= 2.0:
        rr = float(np.corrcoef(Lr, Lc)[0, 1]) if float(np.std(Lc)) > 0.05 else 0.0
        e_dyn = (1.0 - max(rr, 0.0)) * min(float(np.std(Lr)), 8.0)
        parts.append((0.15, e_dyn))
        mv.update(dynamics_r=rr, ref_level_spread_db=float(np.std(Lr)), level_spread_db=float(np.std(Lc)))
        if e_dyn >= 3:
            said.append(f"every hit is about as loud as the last; the original's vary by {float(np.std(Lr)):.0f} dB")
    if parts:
        wsum = sum(w for w, _ in parts)
        aspects["movement"] = _aspect(sum(w * e for w, e in parts) / wsum * min(1.0, wsum / 0.55) + 0.0,
                                      "; ".join(said) or "moves the way the original does", **mv)
    else:
        aspects["movement"] = _aspect(None, "hits too short to measure movement")

    # ---------------------------------------------------------------- width
    def side_mid(st):
        k = np.repeat(M, HOP)[:len(st)]
        if k.sum() < 256:
            return None
        mid, side = (st[:len(k)][k, 0] + st[:len(k)][k, 1]) / 2, (st[:len(k)][k, 0] - st[:len(k)][k, 1]) / 2
        return float(np.clip(_db(np.mean(side ** 2)) - _db(np.mean(mid ** 2)), -30.0, 6.0))

    wr, wc = side_mid(ref.st), side_mid(cand)
    if ctx.get("mono_reference") or wr is None or wc is None:
        aspects["width"] = _aspect(None, "not judged")
    else:
        e_w = 0.5 * abs(wr - wc)
        words = "as wide as the original" if e_w < 2 else \
            (f"narrower than the original (sides {wc:.0f} dB under the middle against {wr:.0f} dB)" if wc < wr
             else f"wider than the original (sides {wc:.0f} dB against {wr:.0f} dB)")
        aspects["width"] = _aspect(min(e_w, 9.0), words, side_db=wc, ref_side_db=wr)

    # ---------------------------------------------------------------- grit (artefacts in the candidate)
    said, gn, e_g = [], {}, 0.0
    hi2 = hz >= 2000.0

    def hf_onsets(P, level_floor):
        x = _db(P[hi2] + 1e-9 * P.max())
        fl = np.maximum(np.diff(x, axis=1), 0).mean(axis=0)
        lvl = _db(P.sum(axis=0))
        k = np.nonzero((fl[1:-1] > fl[:-2]) & (fl[1:-1] >= fl[2:]) & (fl[1:-1] >= 6.0))[0] + 2
        return np.array([i for i in k if lvl[i] >= level_floor])

    lvl_floor = float(np.median(Lc)) - 25.0
    oc, orf = hf_onsets(Pc, lvl_floor), hf_onsets(Pr, float(np.median(_db(Pr[:, M].sum(axis=0)))) - 25.0)
    starts = np.array([int(round(h["t"] * MSR / HOP)) for h in all_hits])
    tol = int(0.05 * MSR / HOP) + 1
    near = lambda i, arr: len(arr) and np.min(np.abs(arr - i)) <= tol
    extra_clicks = [i for i in oc if not near(i, starts) and not near(i, orf)]
    n_in = max(1, len(all_hits))
    click_ratio = len(extra_clicks) / n_in
    e_click = min(9.0, 12.0 * click_ratio)
    gn.update(clicks_per_hit=click_ratio, clicks=len(extra_clicks))
    if e_click >= 2:
        said.append(f"clicks that are not note starts ({len(extra_clicks)} over {n_in} hits: notes cut off or retriggered hard)")
    e_g += e_click

    # flutter: frame-to-frame wobble of the loud bands inside a note (second difference: a fade or a sweep is not flutter)
    def flutter(P):
        v = []
        for a, b in spans:
            if b - a < 8:
                continue
            lv_ = _db(P[:, a + 2:b].sum(axis=0))
            up = np.nonzero(lv_ >= lv_.max() - 12.0)[0]
            if len(up) < 6 or up[-1] - up[0] + 1 != len(up):
                up = np.arange(up[0], up[0] + int(np.argmax(np.diff(np.r_[up, 1 << 30]) > 1)) + 1) if len(up) else up
            if len(up) < 6:
                continue
            x = _db(P[:, a + 2 + up[0]: a + 2 + up[-1] + 1])
            act = x.mean(axis=1) >= x.mean(axis=1).max() - 20.0
            d2 = np.abs(x[act, 2:] - 2 * x[act, 1:-1] + x[act, :-2])
            v.append(float(np.mean(np.clip(d2, 0, 30))))
        return np.array(v)

    fl_r, fl_c = flutter(Pr), flutter(Pc)
    if len(fl_r) >= 3 and len(fl_c) >= 3:
        base = float(np.percentile(fl_r, 25))
        fc_ = float(np.median(fl_c))
        e_fl = min(9.0, 1.5 * max(0.0, fc_ - base - 0.5))
        gn.update(flutter_db=fc_, ref_flutter_db=base, ref_flutter_median_db=float(np.median(fl_r)))
        if e_fl >= 2:
            said.append(f"the tone flutters from moment to moment ({fc_:.1f} dB against {base:.1f} dB in the original's cleanest notes)")
        e_g += e_fl

    # noise between the harmonics (pitched notes both sides agree on)
    def nhr(y, s0, s1, f0):
        n = s1 - s0
        if n < 6 * MSR / f0:
            return None
        seg = y[s0:s1] * np.hanning(n)
        nf = 1 << int(math.ceil(math.log2(max(n, 4096))))
        S = np.abs(np.fft.rfft(seg, nf)) ** 2
        fr = np.fft.rfftfreq(nf, 1 / MSR)
        top = min(8000.0, 24 * f0)
        half = np.maximum(np.maximum(1.5 * MSR / nf, 2.0 * MSR / n), fr * (2 ** (35 / 1200) - 1))
        k = np.round(fr / f0)
        harm = (k >= 1) & (np.abs(fr - k * f0) <= half)
        band = (fr >= 0.6 * f0) & (fr <= top)
        if (harm & band).sum() > 0.6 * band.sum():
            return None
        eh, en = float(S[harm & band].sum()), float(S[~harm & band].sum())
        return float(np.clip(_db(en / max(eh, 1e-18)), -60, 20))

    if seg_c:
        nr = [v for v in (nhr(ref.mono, *seg_r[i]) for i in seg_c) if v is not None]
        nc = [v for v in (nhr(cm, *seg_c[i]) for i in seg_c) if v is not None]
        if len(nr) >= 3 and len(nc) >= 3:
            base, mine = float(np.percentile(nr, 25)), float(np.median(nc))
            e_n = min(9.0, 0.75 * max(0.0, mine - base - 1.0))
            gn.update(noise_between_harmonics_db=mine, ref_noise_between_harmonics_db=base,
                      ref_noise_median_db=float(np.median(nr)))
            if e_n >= 2:
                said.append(f"noise between the harmonics ({mine:.0f} dB against the original's {base:.0f} dB)")
            e_g += e_n
            # the other direction is tone, not grit: a bare, static wave where the original has detune,
            # reverb or a noise layer between its harmonics (measured against the original's MEDIAN note)
            thin = float(np.median(nr)) - mine
            if aspects["tone"]["err"] is not None:
                e_thin = min(6.0, 0.5 * max(0.0, thin - 4.0))
                t_ = aspects["tone"]
                w_ = t_["words"] if e_thin < 2 else "; ".join(
                    [x for x in (t_["words"],) if x != "tone colour matches"] +
                    [f"thinner and more static than the original: {thin:.0f} dB less between the harmonics (detune, reverb, noise layer)"])
                aspects["tone"] = _aspect(t_["err"] + e_thin, w_, **t_["numbers"], thin_db=thin, thin_err=e_thin)
    # a floor between the notes
    gap = quiet
    if gap.sum() >= 20:
        g_c = float(np.clip(np.median(_db(Pc[:, gap].sum(axis=0))) - med_c, -60, 0))
        g_r = float(np.clip(np.median(_db(Pw[:, gap].sum(axis=0))) - float(np.median(Lr)), -60, 0))
        e_f = min(6.0, 0.25 * max(0.0, g_c - g_r - 3.0))
        gn.update(floor_db=g_c, ref_floor_db=g_r)
        if e_f >= 2:
            said.append(f"a noise floor between the notes ({g_c:.0f} dB under the notes; the original drops to {g_r:.0f} dB)")
        e_g += e_f
    # a copy of the separated stem carries the separation's guesswork. How much of a copy: the
    # waveform correlation with the stem at the hits (a cut-out is the stem's own waveform; so is a
    # wavetable rebuilt from it, and where the stem IS the instrument that is the best thing to be).
    # How much guesswork: the share of the stem's energy at those hits that is not the instrument's.
    dom = None
    if W is not None:
        dom = float(np.median([float(Pw[:, a:b].sum() / max(Pr[:, a:b].sum(), 1e-12)) for a, b in spans]))
    copies = []
    nwin = int(0.12 * MSR)
    for h in hits[::max(1, len(hits) // 32)]:
        s0 = int(h["t"] * MSR)
        x = ref.mono[s0:s0 + nwin].astype(np.float64)
        seg = cm[max(0, s0 - 660): s0 + nwin + 660].astype(np.float64)
        if len(x) < nwin or len(seg) < nwin + 8 or float(np.linalg.norm(x)) < 1e-6:
            continue
        cc = np.correlate(seg, x, mode="valid")
        en = np.sqrt(np.maximum(np.convolve(seg ** 2, np.ones(nwin), mode="valid"), 1e-18))
        copies.append(float(np.max(np.abs(cc) / en) / np.linalg.norm(x)))
    copy = float(np.median(copies)) if copies else 0.0
    if ctx.get("cut_from_reference"):
        copy = 1.0
    gn.update(copy_of_stem_r=copy, stem_is_instrument=dom)
    if dom is not None:
        e_cut = min(9.0, 18.0 * max(0.0, copy - 0.3) / 0.7 * (1.0 - dom))
        gn["carried_damage"] = e_cut
        if e_cut >= 2:
            said.append(f"its waveform copies the separated stem (r {copy:.2f}), and at these hits only {dom * 100:.0f}% of that stem "
                        f"is this instrument: it carries the separation's smear and bleed")
        e_g += e_cut
    aspects["grit"] = _aspect(e_g, "; ".join(said) or "clean: no artefacts the original does not have", **gn)

    # ---------------------------------------------------------------- clip (on the candidate as given)
    cs, rs = ctx.get("_clip"), ref.clip
    if cs is None:
        aspects["clip"] = _aspect(None, "not measured")
    else:
        base = rs["share"] if rs else 0.0
        excess = max(0.0, cs["share"] - base)
        e_cl = min(9.0, 15.0 * math.sqrt(excess))
        words = (f"clipped: flat tops in {cs['share'] * 100:.0f}% of the stretches where it plays"
                 + (f" ({cs['clipped_samples']} samples at full scale)" if cs["clipped_samples"] else "")
                 + (f"; the original {base * 100:.0f}%" if base >= 0.005 else "")) if e_cl >= 0.5 else "no clipping"
        aspects["clip"] = _aspect(e_cl, words, share=cs["share"], ref_share=base, clipped_samples=cs["clipped_samples"],
                                  flat_windows=cs["flat_windows"], windows=cs["windows"], peak=cs["peak"])

    # ---------------------------------------------------------------- level, embed
    gdb = 20 * math.log10(gain)
    aspects["level"] = _aspect(0.5 * abs(gdb) if ctx.get("judge_level") else None,
                               f"{abs(gdb):.0f} dB too {'quiet' if gdb > 0 else 'loud'}" if abs(gdb) >= 2 else "level matches",
                               gain_db=gdb)
    cos = ctx.get("embed_cos")
    aspects["embed"] = _aspect(None if cos is None else embed_err(cos), "learned likeness" if cos is not None else "not measured",
                               cos=cos)
    res = summarise(aspects, ctx.get("weights"))
    ind = _independent(Pc, ref, hits, ctx, pn, oneshot)
    conf, cwords = _confidence(res["score"], ind, ctx.get("_hit_check"))
    chk = ctx.get("_hit_check")
    res.update(hits=len(all_hits), judged_hits=len(hits), reference=ref.kind, pitched=bool(pitched), lag_ms=round(lag_ms, 1),
               stem_is_instrument=None if dom is None else round(dom, 2), copy_of_stem_r=round(copy, 2),
               shared_hits_share=round(shared_share, 2), independent=ind, confidence=conf, confidence_words=cwords,
               hit_check=chk, warnings=[chk["warning"]] if chk and chk.get("warning") else [],
               calibration=calibration(), seconds=round(time.monotonic() - t_start, 2), version=VERSION)
    return res


def _onset_f(a: np.ndarray, b: np.ndarray, tol: float) -> float:
    """F-measure of onsets `b` against reference onsets `a`, one-to-one within `tol` (same units)."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    i = j = m = 0
    while i < len(a) and j < len(b):
        if abs(a[i] - b[j]) <= tol:
            m, i, j = m + 1, i + 1, j + 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    p, r = (m / len(b) if len(b) else 0.0), (m / len(a) if len(a) else 0.0)
    return 2 * p * r / (p + r) if p + r else 0.0


_CLEAN_SPEC: dict = {}


def _clean_spec(path) -> tuple[np.ndarray, int]:
    """A clean target's mean mel spectrum (dB under its loudest band, floor -50) and its length in frames."""
    k = _key(str(path))
    if k not in _CLEAN_SPEC:
        P = _mel_of_file(path)
        s = _db(P.mean(axis=1))
        _CLEAN_SPEC[k] = (np.clip(s - s.max(), -50.0, 0.0), int(P.shape[1]))
    return _CLEAN_SPEC[k]


def _independent(Pc: np.ndarray, ref, hits: list[dict], ctx: dict, pn: dict, oneshot: bool) -> dict:
    """Numbers that use none of the ear's weights (see the module docstring)."""
    b = int(ctx.get("_band", 2))
    m = _band_mask(b)
    T = ref.P.shape[1]
    out = {"band_hz": list(IND_BANDS[b]), "envelope_r": None, "onset_f": None, "logmel_to_clean_db": None,
           "octave_agreement": (pn or {}).get("octave_agreement")}
    if m.any() and T >= 16:
        er, ec = _db(ref.P[m].sum(axis=0)), _db(Pc[m].sum(axis=0))
        er, ec = np.maximum(er, er.max() - 40.0), np.maximum(ec, ec.max() - 40.0)
        if er.std() > 0.5 and ec.std() > 0.5:
            out["envelope_r"] = round(float(np.corrcoef(er, ec)[0, 1]), 3)
        if not oneshot:
            on_r = _ref_onsets(ref, b)
            if len(on_r) >= 4:
                out["onset_f"] = round(_onset_f(on_r, _band_onsets(Pc, b), ONSET_TOL * MSR / HOP), 3)
    pitches = {int(k): v for k, v in (ctx.get("clean_pitches") or {}).items() if v and Path(v).exists()}
    tgt = ctx.get("clean_target") if ctx.get("clean_target") and Path(ctx["clean_target"]).exists() else None
    if (tgt or pitches) and not ref.kind.startswith("clean"):
        diffs = []
        for h in _pick(hits, 48):
            path = tgt
            if h.get("f0") and pitches:
                mid = 69 + 12 * math.log2(h["f0"] / 440.0)
                near = min(pitches, key=lambda k: abs(k - mid))
                path = pitches[near] if abs(near - mid) <= 1.0 else tgt
            if not path:
                continue
            try:
                S, nf = _clean_spec(path)
            except Exception:  # an unreadable target: no number, not a failure
                continue
            a = int(round(h["t"] * MSR / HOP))
            e = min(T, a + max(2, nf))
            if e - a < 2:
                continue
            c = _db(Pc[:, a:e].mean(axis=1))
            c = np.clip(c - c.max(), -50.0, 0.0)
            k = S >= -40.0
            if k.sum() >= 4:
                diffs.append(float(np.mean(np.abs(c[k] - S[k]))))
        if len(diffs) >= (1 if oneshot else 3):
            out["logmel_to_clean_db"] = round(float(np.median(diffs)), 2)
            out["clean_hits"] = len(diffs)
    return out


def _confidence(score: float, ind: dict, check: dict | None) -> tuple[float, str]:
    """0-1: how far the independent numbers back the score. Each is read as a 0-1 quality (envelope r
    0.1 -> 0 .. 0.9 -> 1; onset F as is; 8 dB from the clean target -> 0.37; the octave share as is) and
    the mean gap to score/100 lowers it; fewer numbers and a replaced hit list lower it too."""
    q_ear = float(score) / 100.0
    qs = {}
    if ind.get("envelope_r") is not None:
        qs["envelope"] = (float(np.clip((ind["envelope_r"] - 0.1) / 0.8, 0.0, 1.0)), f"its level follows the stem at r {ind['envelope_r']:.2f}")
    if ind.get("onset_f") is not None:
        qs["onsets"] = (float(ind["onset_f"]), f"its onsets match the stem's at F {ind['onset_f']:.2f}")
    if ind.get("logmel_to_clean_db") is not None:
        qs["clean"] = (math.exp(-ind["logmel_to_clean_db"] / 8.0), f"its hits sit {ind['logmel_to_clean_db']:.1f} dB from the clean target")
    if ind.get("octave_agreement") is not None:
        qs["octave"] = (float(ind["octave_agreement"]), f"{ind['octave_agreement'] * 100:.0f}% of its notes are in the stem's octave")
    if not qs:
        return 0.3, "nothing independent to check the score against"
    gaps = {k: q - q_ear for k, (q, _) in qs.items()}
    d = float(np.mean([abs(g) for g in gaps.values()]))
    conf = float(np.clip(1.0 - 1.6 * d, 0.05, 1.0)) * (0.6 + 0.4 * min(1.0, len(qs) / 3.0))
    if check and check.get("used") == "stem onsets":
        conf *= 0.8
    off = sorted((k for k in gaps if abs(gaps[k]) >= 0.25), key=lambda k: -abs(gaps[k]))
    if off:
        words = f"the score says {score:.0f}/100, but " + "; ".join(
            f"{qs[k][1]} ({'worse' if gaps[k] < 0 else 'better'} than that)" for k in off[:2])
    else:
        words = "the independent numbers agree with the score"
    return round(conf, 2), words


def embed_err(cos: float) -> float:
    """A CLAP cosine as a dB-like error: 1.0 -> 0, 0.5 -> 12 (two unrelated sounds sit near 0.3-0.5)."""
    return float(np.clip(24.0 * (1.0 - cos), 0.0, 24.0))


def distance(errs: dict, beta: dict | None = None) -> float:
    beta = beta or weights()
    return float(sum(beta.get(a, 0.0) * (errs.get(a) or 0.0) / UNIT for a in ASPECTS))


def grade_of(d: float) -> float:
    return 1.0 + 4.0 * math.exp(-d / TAU)


def verdict_of(g: float) -> str:
    return "great" if g >= 4.5 else "good" if g >= 3.5 else "ok" if g >= 2.75 else "rough" if g >= 1.75 else "bad"


def summarise(aspects: dict, beta: dict | None = None) -> dict:
    """Score, grade, verdict and the worst faults in words, from the aspects' errors and the betas."""
    beta = {**weights(), **(beta or {})}
    errs = {a: (aspects.get(a) or {}).get("err") for a in ASPECTS}
    d = distance(errs, beta)
    g = grade_of(d)
    cost = sorted(((beta.get(a, 0.0) * (errs[a] or 0.0) / UNIT, a) for a in ASPECTS if errs[a]), reverse=True)
    words = [f"{PLAIN[a]}: {aspects[a]['words']}" for c, a in cost[:3] if c >= 0.25 and errs[a] >= 2.5]
    return {"score": round(100.0 * (g - 1.0) / 4.0, 1), "grade": round(g, 2), "verdict": verdict_of(g), "distance": round(d, 3),
            "aspects": aspects, "errs": errs, "words": words or ["nothing stands out against the original"],
            "weights": {a: round(beta[a], 3) for a in ASPECTS}}


# ------------------------------------------------------------------------------------------ the old judge

def old_logmel(candidate, reference, context: dict | None = None) -> dict:
    """The judge this module replaces (lmms_instruments.score + rank): mean |log-mel difference| to the
    stem over the frames the part plays, plus 12 dB for onsets that miss. Kept to report against."""
    from .remake import lmms_instruments as li
    ctx = dict(context or {})
    stem = _sum(reference["stem"] if isinstance(reference, dict) else reference).mean(axis=1)
    cand = load(candidate, warp=ctx.get("warp"), n_out=len(stem), offset=float(ctx.get("offset") or 0.0)).mean(axis=1)
    notes = [{"start": h["t"], "end": h["end"]} for h in _hits(ctx)]
    s = li.score(cand, stem, li.note_mask(notes, len(stem) // li.HOP + 1) if notes else None)
    return {"mel_db": s["mel_db"], "onset_f": s["onset_f"], "rank": round(li.rank(s), 2) if s["mel_db"] is not None else None}


# ------------------------------------------------------------------------------------------ breakdown helpers

def reference_for(out: Path | str, instrument: str, track: dict | None = None) -> tuple[dict, dict]:
    """(reference, context) for one lab instrument of a breakdown folder: its stem and the master
    (dominance on), its measured hit list, the beat grid, pitched or not."""
    out = Path(out)
    lab = read_json(out / "work" / "instruments.json") or read_json(out / "remake" / "instruments" / "instruments.json") or {}
    inst = next((i for i in lab.get("instruments") or [] if i.get("id") == instrument), None)
    if inst is None:
        raise KeyError(f"{instrument}: not in {out}/work/instruments.json")
    track = track or read_json(out / "track.json") or {}
    stems = inst.get("stems") or [inst.get("stem")]
    paths = [str(out / "work" / "stems" / f"{s}.wav") for s in stems if s and (out / "work" / "stems" / f"{s}.wav").exists()]
    ref: dict = {"stem": paths if len(paths) != 1 else paths[0]}
    if (out / "work" / "master.wav").exists():
        ref["master"] = str(out / "work" / "master.wav")
    patch = (inst.get("recreation") or {}).get("patch") or {}
    pat = ((read_json(out / "work" / "patterns.json") or {}).get("patterns") or {}).get(instrument) or {}
    pitched = (pat.get("kind") == "pitched") if pat.get("kind") else (isinstance(patch, dict) and patch.get("type") == "tonal")
    hits = [{"t": h["t"], "end": h["end"], "f0": h.get("f0") if pitched else None} for h in inst.get("hit_list") or []]
    beats = []
    for b in track.get("bars") or []:
        k = int(b.get("beats") or (track.get("rhythm") or {}).get("beats_per_bar") or 4)
        beats += [b["t0"] + i * (b["t1"] - b["t0"]) / k for i in range(k)]
    sibs = [{"t": h["t"], "end": h["end"]} for i in lab.get("instruments") or []
            if i.get("id") != instrument and i.get("stem") in stems for h in i.get("hit_list") or []]
    ctx = {"hits": hits, "sibling_hits": sibs, "beats": [round(float(b), 4) for b in beats], "pitched": bool(pitched),
           "role": inst.get("role"), "instrument": instrument}
    from .clean import clean_root                  # the clean targets (rea_audio.clean), when they were made
    cd = clean_root() / out.name / instrument
    if (cd / "target.wav").exists():
        ctx["clean_target"] = str(cd / "target.wav")
        if pitched:
            ps = {}
            for p in cd.glob("pitch-*.wav"):
                try:
                    ps[int(p.stem.split("-", 1)[1])] = str(p)
                except ValueError:
                    continue
            if ps:
                ctx["clean_pitches"] = ps
    return ref, ctx


def pick_moment(reference, context: dict, seconds: float = 6.0) -> tuple[float, float]:
    """The stretch of `seconds` in which the instrument is most itself: the most of its hits, weighted
    by how much of the mix the stem holds while they sound. (t0, t1) in reference seconds."""
    ctx = dict(context or {})
    ctx.pop("span", None)
    ref = _reference(reference, ctx)
    hits = _hits(ctx) or _onset_hits(ref.mono)
    T = ref.P.shape[1]
    dom = (ref.P * (ref.W if ref.W is not None else 1.0)).sum(axis=0) / np.maximum(ref.P.sum(axis=0) + (
        (ref.P / np.maximum(ref.W, 1e-6) - ref.P).sum(axis=0) if ref.W is not None else 0.0), 1e-12)
    val = np.zeros(T)
    for h in hits:
        a, b = _frames(h, T)
        val[a:b] = dom[a:b] * np.sqrt(np.maximum(ref.P[:, a:b].sum(axis=0), 0))
    val = val / max(val.max(), 1e-12)
    w = max(1, int(seconds * MSR / HOP))
    if T <= w:
        return 0.0, ref.n / MSR
    cs = np.concatenate([[0.0], np.cumsum(val)])
    k = int(np.argmax(cs[w:] - cs[:-w]))
    t0 = k * HOP / MSR
    first = next((h["t"] for h in hits if h["t"] >= t0 - 0.02), t0)
    t0 = max(0.0, min(first - 0.15, ref.n / MSR - seconds)) if first - t0 < 1.0 else t0
    return round(t0, 3), round(min(ref.n / MSR, t0 + seconds), 3)


def place(one_shot, hits: list[dict], seconds: float, root_hz: float | None = None, pitched: bool = False,
          sr: int = 44100, t0: float = 0.0) -> np.ndarray:
    """A one-shot played on a hit list: a candidate on the song's time without LMMS. Stereo (n, 2) at
    `sr`. Unpitched: the whole one-shot at every hit. Pitched (`root_hz` = the one-shot's own pitch):
    resampled to each hit's f0 and let go at the hit's end with a 15 ms fade - the plain sampler a DAW
    would be. `t0` = the reference second at which the output starts."""
    from scipy.signal import resample_poly
    if isinstance(one_shot, (str, Path)):
        import soundfile as sf
        y, osr = sf.read(str(one_shot), dtype="float32", always_2d=True)
    else:
        y, osr = np.asarray(one_shot[0], np.float32), int(one_shot[1])
        y = y[:, None] if y.ndim == 1 else y
    if y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    if osr != sr:
        g = math.gcd(osr, sr)
        y = resample_poly(y, sr // g, osr // g, axis=0).astype(np.float32)
    n = int(seconds * sr)
    out = np.zeros((n, 2), np.float32)
    cache: dict = {}
    for h in hits:
        t = float(h.get("t", h.get("start", 0.0))) - t0
        if t < -0.01 or t >= seconds:
            continue
        f0 = h.get("f0") or (440.0 * 2 ** ((float(h["pitch"]) - 69) / 12) if h.get("pitch") is not None else None)
        v = y
        if pitched and root_hz and f0:
            semis = int(round(12 * math.log2(f0 / root_hz)))
            if semis not in cache:
                ratio = 2 ** (semis / 12)
                m = max(8, int(round(len(y) / ratio)))
                idx = np.arange(m) * ratio
                cache[semis] = np.stack([np.interp(idx, np.arange(len(y)), y[:, c]) for c in range(2)], axis=1).astype(np.float32)
            v = cache[semis]
            keep = int(max(0.03, float(h.get("end", t + t0 + 0.2)) - t0 - t) * sr)
            if keep < len(v):
                f = min(int(0.015 * sr), keep)
                v = v[:keep].copy()
                v[-f:] *= np.linspace(1.0, 0.0, f, dtype=np.float32)[:, None]
        g = 10 ** (float(h["db_rel"]) / 20) if h.get("db_rel") is not None else 1.0
        i = max(0, int(round(t * sr)))
        m = min(len(v), n - i)
        if m > 0:
            out[i:i + m] += g * v[:m]
    return out


# ------------------------------------------------------------------------------------------ learned embedding

def embed_many(items: list[dict], work: Path, device: str = "cpu") -> dict[str, np.ndarray]:
    """{id: (windows, 512)} CLAP embeddings for [{"id", "wav", "windows": [[t0, t1], ...]}], through the
    runner in rea-audio's own torch env. `work` = a scratch folder. On cuda the caller holds the GPU lock."""
    from .util import run_model
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    job, outp = work / "embed_job.json", work / "embed.npz"
    write_json(job, {"items": items})
    run_model(config.TORCH_PY, [config.RUNNERS / "ear_embed.py", job, outp, "--cache", config.MODELS / "hf",
                                "--device", device, "--threads", 2], work, "ear embed (CLAP)", timeout=1800)
    with np.load(outp) as d:
        return {k: d[k] for k in d.files}


# ------------------------------------------------------------------------------------------ calibration

def read_grades(paths=None) -> list[dict]:
    """Every grade row of the calibration set (the global file, plus `paths`), oldest first; a later
    grade of the same candidate file at the same moment by the same person replaces the earlier one.
    Rows of an older VERSION take their re-measured errors from remeasured_file() when there are any."""
    rows, seen = [], set()
    for p in [grades_file()] + [Path(x) for x in (paths or [])]:
        try:
            lines = Path(p).read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for ln in lines:
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if not isinstance(r, dict) or r.get("id") in seen or not isinstance(r.get("grade"), (int, float)):
                continue
            seen.add(r.get("id"))
            rows.append(r)
    rows.sort(key=lambda r: str(r.get("ts") or ""))
    over = _remeasured()
    rows = [dict(r, **over[r["id"]]) if r.get("id") in over and r.get("ear_version") != VERSION else r for r in rows]
    last: dict = {}
    for r in rows:
        c = r.get("candidate") or {}
        mo = tuple(r["moment"]) if isinstance(r.get("moment"), list) else None
        last[(r.get("by"), r.get("slug"), r.get("instrument"), c.get("sha") or c.get("id"), mo)] = r
    return list(last.values())


def _remeasured() -> dict:
    """{row id: {"ear_version", "errs", "ear_score", "remeasured_at"}} of this VERSION, the latest per id."""
    out: dict = {}
    try:
        lines = remeasured_file().read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for ln in lines:
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if isinstance(r, dict) and r.get("ear_version") == VERSION and isinstance(r.get("errs"), dict) and r.get("id"):
            out[r["id"]] = {k: r.get(k) for k in ("ear_version", "errs", "ear_score", "remeasured_at")}
    return out


def remeasure(out_root: Path | str | None = None, rows: list[dict] | None = None) -> dict:
    """Re-score grade rows of an older VERSION with this one, where the graded file and its breakdown
    (out_root/<slug>, default config.OUT) still exist, and append the new errors to remeasured_file()
    (keyed by row id; the grades file is never rewritten). A row whose "moment" is set is judged on that
    stretch, else on the whole song. Returns {"remeasured", "missing", "current"}."""
    out_root = Path(out_root or config.OUT)
    rows = read_grades() if rows is None else rows
    done = _remeasured()
    rep = {"remeasured": 0, "missing": [], "current": 0}
    new = []
    tracks: dict = {}
    for r in rows:
        if r.get("ear_version") == VERSION or r.get("id") in done:
            rep["current"] += 1
            continue
        c = r.get("candidate") or {}
        wav, out = Path(str(c.get("wav") or "")), out_root / str(r.get("slug") or "")
        if not wav.is_file() or not (out / "work").is_dir():
            rep["missing"].append(r.get("id"))
            continue
        try:
            ref, ctx = reference_for(out, str(r.get("instrument")))
        except Exception as e:  # the instrument is gone from that breakdown
            rep["missing"].append(r.get("id"))
            log(f"ear: remeasure {r.get('id')}: {type(e).__name__}: {e}")
            continue
        if c.get("time") == "lmms":
            if r["slug"] not in tracks:
                tracks[r["slug"]] = lmms_warp(read_json(out / "track.json") or {})
            ctx["warp"] = tracks[r["slug"]]
        if r.get("moment"):
            ctx["span"] = list(r["moment"])
        cand = wav
        if c.get("time") == "oneshot":
            import soundfile as sf
            inst = next((i for i in (read_json(out / "work" / "instruments.json") or {}).get("instruments") or []
                         if i.get("id") == r.get("instrument")), {})
            dur = sf.info(ref["master"] if "master" in ref else (ref["stem"] if isinstance(ref["stem"], str) else ref["stem"][0])).duration
            cand = (place(str(wav), ctx["hits"], dur, (inst.get("pitch") or {}).get("hz"), ctx["pitched"]), 44100)
        res = compare(cand, ref, ctx)
        new.append({"id": r["id"], "ear_version": VERSION, "errs": res.get("errs"), "ear_score": res.get("score"),
                    "remeasured_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        rep["remeasured"] += 1
    if new:
        p = remeasured_file()
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8", newline="\n") as f:
            for x in new:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    return rep


def _target(g: float) -> float:
    """The distance a grade stands for (the inverse of grade_of; grade 1 is 'at least this far')."""
    return -TAU * math.log(max(float(g) - 1.0, 0.2) / 4.0)


def _fit(E: np.ndarray, d: np.ndarray, w: np.ndarray, strength: float, max_move: float | None = None) -> np.ndarray:
    """NNLS toward the grades, ridge toward PRIOR; with `max_move` every beta is then held within that
    fraction of its prior (shrinkage while the grades are few)."""
    from scipy.optimize import nnls
    b0 = np.array([PRIOR[a] for a in ASPECTS])
    sw = np.sqrt(w)[:, None]
    A = np.vstack([E * sw, math.sqrt(strength) * np.eye(len(ASPECTS))])
    y = np.concatenate([d * sw[:, 0], math.sqrt(strength) * b0])
    x, _ = nnls(A, y)
    if max_move is not None:
        x = np.clip(x, b0 * (1.0 - max_move), b0 * (1.0 + max_move))
    return x


def _pair_acc(pred: np.ndarray, g: np.ndarray) -> tuple[float | None, int]:
    ok = n = 0
    for i in range(len(g)):
        for j in range(i + 1, len(g)):
            if g[i] != g[j]:
                n += 1
                ok += (pred[i] - pred[j]) * (g[i] - g[j]) > 0
    return (ok / n if n else None), n


def _r3(x):
    return None if x is None else round(float(x), 3)


def calibrate(paths=None, save: bool = True, strength: float = PRIOR_STRENGTH, rows: list[dict] | None = None) -> dict:
    """Refit the betas from every usable grade: rows of this VERSION that carry the aspects' errors
    ("errs"; older rows count once remeasure() has re-scored them). Non-negative least squares on the
    distance each grade stands for, pulled toward PRIOR with `strength`; under MIN_GRADES_FREE grades
    each beta is then held within MAX_MOVE of its prior. Returns (and saves to ~/.rea-audio/ear.json)
    the betas, what they rest on - "grades", "blind" (graded on the page without knowing which was
    which), "from_words" (a number read from something said), "anchors" (grades away from the most
    common one: the only ones that tell the fit anything about order), "by_grade" - and how well they
    do: pairwise order accuracy fitted and leave-one-out, the LOO grade error against always guessing
    the most common grade ("beats_constant"), and a plain "note"."""
    rows = read_grades(paths) if rows is None else rows
    use = [r for r in rows if r.get("ear_version") == VERSION and isinstance(r.get("errs"), dict)]
    rep: dict = {"version": VERSION, "rows": len(rows), "used": len(use), "skipped": len(rows) - len(use),
                 "prior": dict(PRIOR), "strength": strength, "fitted_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if not use:
        rep.update(beta=dict(PRIOR), grades=0, blind=0, anchors=0, max_move=MAX_MOVE,
                   note="no usable grades: the prior stands" + (f" ({len(rows)} older rows not re-measured: "
                                                                 "python -m rea_audio.ear remeasure)" if rows else ""))
        return rep
    E = np.array([[float(r["errs"].get(a) or 0.0) / UNIT for a in ASPECTS] for r in use])
    g = np.array([float(r["grade"]) for r in use])
    d = np.array([_target(x) for x in g])
    w = np.array([float(r.get("weight", 1.0)) for r in use])
    n = len(use)
    move = MAX_MOVE if n < MIN_GRADES_FREE else None
    beta = _fit(E, d, w, strength, move)
    pred = np.array([grade_of(float(E[i] @ beta)) for i in range(n)])
    b0 = np.array([PRIOR[a] for a in ASPECTS])
    prior_pred = np.array([grade_of(float(E[i] @ b0)) for i in range(n)])
    vals, cnt = np.unique(np.round(g).astype(int), return_counts=True)
    common = int(vals[np.argmax(cnt)])
    anchors = int(np.sum(np.round(g).astype(int) != common))
    blind = sum(1 for r in use if str(r.get("source") or "").startswith("grade-page"))
    words = sum(1 for r in use if "reading of the words" in str(r.get("source") or ""))
    loo, const_loo = pred.copy(), np.full(n, float(common))
    if n >= 3:
        for i in range(n):
            k = np.arange(n) != i
            loo[i] = grade_of(float(E[i] @ _fit(E[k], d[k], w[k], strength, move)))
            v_, c_ = np.unique(np.round(g[k]).astype(int), return_counts=True)
            const_loo[i] = float(v_[np.argmax(c_)])
    acc, n_pairs = _pair_acc(pred, g)
    err_loo = float(np.mean(np.abs(loo - g))) if n >= 3 else None
    err_const = float(np.mean(np.abs(const_loo - g))) if n >= 3 else None
    beats = None if err_loo is None else bool(err_loo < err_const)
    held = [a for a, x, p in zip(ASPECTS, beta, b0) if move is not None and p > 0 and abs(x - p) >= move * p - 1e-9]
    note = (f"rests on {n} grade{'s' if n != 1 else ''} ({blind} graded blind, {words} read from words), "
            f"{anchors} of them away from the common grade {common}")
    if n < MIN_GRADES_FREE:
        note += f"; weights held within {int(MAX_MOVE * 100)}% of the prior until {MIN_GRADES_FREE} grades"
    if beats is False:
        note += f"; always guessing {common} predicts the grades as well or better (LOO error {err_const:.2f} against {err_loo:.2f}): the fit is not evidence yet"
    rep.update(beta={a: round(float(b), 4) for a, b in zip(ASPECTS, beta)},
               grades=n, blind=blind, from_words=words, anchors=anchors, common_grade=common,
               by_grade={str(int(v)): int(c) for v, c in zip(vals, cnt)}, max_move=move, held_at_limit=held,
               pairs=n_pairs, pair_accuracy=_r3(acc), pair_accuracy_prior=_r3(_pair_acc(prior_pred, g)[0]),
               pair_accuracy_loo=_r3(_pair_acc(loo, g)[0]) if n >= 3 else None,
               mean_abs_grade_error=round(float(np.mean(np.abs(pred - g))), 2),
               mean_abs_grade_error_loo=None if err_loo is None else round(err_loo, 2),
               mean_abs_grade_error_constant_loo=None if err_const is None else round(err_const, 2),
               beats_constant=beats, note=note)
    if save:
        write_json(weights_file(), rep)
        _W_CACHE.clear()
    return rep


# ------------------------------------------------------------------------------------------ CLI

def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m rea_audio.ear", description="Judge a rebuilt sound against the original; refit the judge.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare", help="score one candidate")
    c.add_argument("candidate")
    c.add_argument("--out", help="breakdown folder (out/<slug>)")
    c.add_argument("--instrument", help="lab instrument id, e.g. 05-sub-bass")
    c.add_argument("--reference", help="a stem / clean target wav (instead of --out/--instrument)")
    c.add_argument("--lmms", action="store_true", help="the candidate is an LMMS render of the whole song")
    c.add_argument("--oneshot", action="store_true", help="the candidate is a one-shot: it is played on the hit list first")
    c.add_argument("--json", action="store_true")
    k = sub.add_parser("calibrate", help="refit the betas from ~/.rea-audio/grades.jsonl")
    k.add_argument("--no-save", action="store_true")
    k.add_argument("paths", nargs="*")
    m = sub.add_parser("remeasure", help="re-score older grade rows with this version (overlay file), then refit")
    m.add_argument("--out-root", help="folder holding the breakdowns (default: the repo's out/)")
    a = ap.parse_args(argv)
    if a.cmd == "calibrate":
        print(json.dumps(calibrate(a.paths, save=not a.no_save), indent=1))
        return 0
    if a.cmd == "remeasure":
        rep = remeasure(a.out_root)
        print(json.dumps(dict(rep, fit=calibrate()), indent=1))
        return 0
    if a.out and a.instrument:
        ref, ctx = reference_for(a.out, a.instrument)
        cand = a.candidate
        if a.lmms:
            ctx["warp"] = lmms_warp(read_json(Path(a.out) / "track.json"))
        if a.oneshot:
            import soundfile as sf
            dur = sf.info(ref["master"] if "master" in ref else (ref["stem"] if isinstance(ref["stem"], str) else ref["stem"][0])).duration
            inst = next(i for i in read_json(Path(a.out) / "work" / "instruments.json")["instruments"] if i["id"] == a.instrument)
            cand = (place(a.candidate, ctx["hits"], dur, (inst.get("pitch") or {}).get("hz"), ctx["pitched"]), 44100)
    elif a.reference:
        ref, ctx, cand = a.reference, {}, a.candidate
    else:
        ap.error("give --out and --instrument, or --reference")
    res = compare(cand, ref, ctx)
    if a.json:
        print(json.dumps(res, indent=1))
    else:
        print(f"{res['score']:.0f}/100  grade {res['grade']:.1f}  {res['verdict']}   ({res.get('reference')}, {res.get('judged_hits')} hits)")
        for name, s in res["aspects"].items():
            if s["err"] is not None:
                print(f"  {PLAIN[name]:<28} {s['err']:5.1f}  {s['words']}")
        ind = res.get("independent") or {}
        print("  independent: " + "   ".join(f"{k} {v}" for k, v in ind.items() if v is not None))
        print(f"  confidence {res.get('confidence')}: {res.get('confidence_words')}")
        for w in res.get("warnings") or []:
            print(f"  warning: {w}")
        print(f"  calibration: {(res.get('calibration') or {}).get('note')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
