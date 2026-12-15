"""Notes, as MIDI-ready lists of {pitch, start, end, vel}. All INFERRED.

- bass: Spotify Basic Pitch (Apache-2.0, ONNX, no TensorFlow) on the separated bass stem, 30-400 Hz,
  reduced to one line (lowest note per moment), octave-checked against the chord roots.
  Pattern from FiddleTutor/backend/transcribe.py notes_basic_pitch (fiddle range there; bass here).
- melody: SheetSage2's melody.mid (Vocal track, then the instrumental lead where the voice rests).
- drums: kick / snare / hat hits from band-limited onset detection on the drum stem. A first
  reader; ADTOF replaces it only if it measures better (plan, phase 2).
"""

from __future__ import annotations

import contextlib
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import config
from .util import r, write_wav

KICK, SNARE, HAT = 36, 38, 42


def basic_pitch_notes(y: np.ndarray, sr: int, fmin: float, fmax: float, onset=0.5, frame=0.3,
                      min_ms: int = 60) -> list[dict]:
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import Model, predict
    config.SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=config.SCRATCH) as tmp:
        wav = Path(tmp) / "in.wav"
        write_wav(wav, y, sr)
        # Basic Pitch prints "Predicting MIDI for ..." to stdout. Keep CLI JSON readable.
        with contextlib.redirect_stdout(sys.stderr):
            _, _, events = predict(str(wav), Model(ICASSP_2022_MODEL_PATH), onset_threshold=onset,
                                   frame_threshold=frame, minimum_note_length=min_ms,
                                   minimum_frequency=fmin, maximum_frequency=fmax)
    return [{"pitch": int(e[2]), "start": float(e[0]), "end": float(e[1]), "amp": float(e[3])} for e in events]


def monophonic_low(notes: list[dict], group_s: float = 0.04) -> list[dict]:
    """One bass line: notes starting within group_s are one moment; keep the lowest (with enough
    amplitude). Each note ends where the next begins."""
    notes = sorted(notes, key=lambda n: (n["start"], n["pitch"]))
    if not notes:
        return []
    top = float(np.percentile([n["amp"] for n in notes], 90)) or 1.0
    groups: list[list[dict]] = []
    for n in notes:
        if groups and n["start"] - groups[-1][0]["start"] < group_s:
            groups[-1].append(n)
        else:
            groups.append([n])
    out = []
    for g in groups:
        strong = [n for n in g if n["amp"] >= 0.25 * top] or g
        low = min(strong, key=lambda n: n["pitch"])
        out.append({"pitch": low["pitch"], "start": r(low["start"]), "end": r(low["end"]),
                    "vel": int(np.clip(40 + 87 * low["amp"] / top, 30, 127)), "conf": r(min(1.0, low["amp"] / top), 2)})
    for a, b in zip(out, out[1:]):
        a["end"] = min(a["end"], b["start"])
    return [n for n in out if n["end"] - n["start"] > 0.03]


def octave_fix(bass: list[dict], chords: list[dict]) -> int:
    """A bass note an octave+ away from its neighbours whose pitch class is the chord root, folded
    back toward the line's median register. Returns how many were moved."""
    if not bass:
        return 0
    med = float(np.median([n["pitch"] for n in bass]))
    moved = 0
    for n in bass:
        if abs(n["pitch"] - med) >= 12:
            c = next((c for c in chords if c["t0"] - 0.05 <= n["start"] < c["t1"]), None)
            if c is None or n["pitch"] % 12 in (c["root_pc"], c["bass_pc"]):
                n["pitch"] += 12 * int(round((med - n["pitch"]) / 12))
                moved += 1
    return moved


def bass(stem: np.ndarray, sr: int, chords: list[dict]) -> dict:
    raw = basic_pitch_notes(stem, sr, fmin=30.0, fmax=400.0, onset=0.45, frame=0.3, min_ms=70)
    line = monophonic_low(raw)
    moved = octave_fix(line, chords)
    agree = 0
    for n in line:
        c = next((c for c in chords if c["t0"] - 0.05 <= n["start"] < c["t1"]), None)
        if c is not None and n["pitch"] % 12 in (c["root_pc"], c["bass_pc"]):
            agree += 1
    with_chord = sum(1 for n in line if any(c["t0"] - 0.05 <= n["start"] < c["t1"] for c in chords))
    pitches = [n["pitch"] for n in line]
    return {"notes": line, "n": len(line), "raw_events": len(raw), "octave_fixed": moved,
            "root_agreement": r(agree / with_chord, 3) if with_chord else None,
            "range": [min(pitches), max(pitches)] if pitches else None, "by": "basic-pitch 0.4.0 (onnx)"}


def melody(sheetsage_dir: Path | None) -> dict:
    if sheetsage_dir is None or not (sheetsage_dir / "melody.mid").exists():
        return {"notes": [], "n": 0, "by": None}
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(str(sheetsage_dir / "melody.mid"))
    get = lambda name: sorted(next((i.notes for i in pm.instruments if i.name == name), []), key=lambda n: n.start)
    voc, ins = get("Vocal"), get("Ins")
    lead = voc or ins
    src = "vocal" if voc else "instrumental lead"
    # instrumental lead fills rests of 2+ s in the vocal line
    if voc and ins:
        gaps = [(a.end, b.start) for a, b in zip(voc, voc[1:]) if b.start - a.end >= 2.0]
        gaps = [(0.0, voc[0].start)] + gaps + [(voc[-1].end, 1e9)]
        lead = sorted(voc + [n for n in ins if any(a <= n.start and n.end <= b for a, b in gaps)], key=lambda n: n.start)
    notes = [{"pitch": int(n.pitch), "start": r(n.start), "end": r(n.end), "vel": int(n.velocity or 90),
              "part": "vocal" if n in voc else "lead"} for n in lead]
    pitches = [n["pitch"] for n in notes]
    return {"notes": notes, "n": len(notes), "by": f"sheetsage2 ({src})",
            "vocal_notes": len(voc), "instrumental_notes": len(ins),
            "range": [min(pitches), max(pitches)] if pitches else None}


DRUM_BANDS = {"kick": (30, 120), "snare": (1500, 5000), "hat": (8000, 16000)}


def _band_env(y: np.ndarray, sr: int, lo: float, hi: float, hop: int) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, [lo, min(hi, sr / 2 * 0.98)], btype="band", fs=sr, output="sos")
    b = sosfiltfilt(sos, y)
    n = len(b) // hop
    return np.sqrt(np.mean(b[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)


def drums(stem: np.ndarray, sr: int) -> dict:
    """Kick / snare / hat hits on the drum stem. Onsets come from the whole stem; each onset is then
    labelled by which bands JUMP right after it (level 0-40 ms after vs 10-40 ms before, in dB) and
    how loud that band is against its own loud hits. Several voices can share one onset (kick+hat).
    A sketch reader: per-voice counts are reported so a reader can sanity-check them."""
    import librosa
    if np.abs(stem).max() < 1e-4:
        return {"notes": [], "n": 0, "by": "band-onsets", "voices": {}}
    hop = 128
    env = librosa.onset.onset_strength(y=stem, sr=sr, hop_length=hop)
    # normalize=False: delta is on env's own scale. With librosa's default (env rescaled to 0-1) a
    # delta of 0.07 x p99 of the RAW env was ~0.6 of the peak, so only the loudest hits survived
    # (synthetic rock beat: 16 of 64 onsets, kicks never found; tests/test_core.py)
    on = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=hop, units="frames", normalize=False,
                                    delta=0.07 * float(np.percentile(env, 99)), wait=int(0.045 * sr / hop))
    bands = {k: 20 * np.log10(_band_env(stem, sr, lo, hi, hop)) for k, (lo, hi) in DRUM_BANDS.items()}
    w = max(1, int(0.04 * sr / hop))
    hits, voices = [], {k: 0 for k in DRUM_BANDS}
    rows = []
    for f in on:
        row = {}
        for k, e in bands.items():
            post = float(e[f:f + w].max()) if f < len(e) else -120.0
            pre = float(e[max(0, f - w):max(1, f - 1)].mean()) if f > 1 else -120.0
            row[k] = (post, post - pre)
        rows.append((f, row))
    p95 = {k: np.percentile([r_[k][0] for _, r_ in rows], 95) if rows else 0 for k in DRUM_BANDS}
    pitch = {"kick": KICK, "snare": SNARE, "hat": HAT}
    for f, row in rows:
        t = f * hop / sr
        for k, (lvl, jump) in row.items():
            rel = lvl - p95[k]
            if rel > -12 and jump > 4:
                voices[k] += 1
                hits.append({"pitch": pitch[k], "start": r(t), "end": r(t + 0.08),
                             "vel": int(np.clip(110 + 4 * rel, 30, 127)), "voice": k})
    hits.sort(key=lambda h: (h["start"], h["pitch"]))
    return {"notes": hits, "n": len(hits), "by": "band-onsets (sketch)", "voices": voices, "onsets": int(len(on))}
