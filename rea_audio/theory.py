"""Music theory from Keys (TerraByte-Dev/Keys backend/music.py): key ranking, chord naming,
enharmonic spelling. Loaded by file path, read-only. Keys' backend/__init__.py changes process
settings (GIL interval, DLL search path), so the package is never imported; music.py itself is pure
(math + typing only). If Keys is missing, a small fallback keeps rea-audio working.
"""

from __future__ import annotations

import importlib.util
import sys

from . import config

_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]


def _load():
    if "_rea_keys_music" in sys.modules:
        return sys.modules["_rea_keys_music"]
    if not config.KEYS_MUSIC.exists():
        return None
    spec = importlib.util.spec_from_file_location("_rea_keys_music", config.KEYS_MUSIC)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_rea_keys_music"] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


KM = _load()
SOURCE = "keys" if KM else "fallback"

MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]


def infer_key(hist12, top: int = 5) -> list[dict]:
    """[{key, mode, name, score, share}], best first. Read the top two as one answer: relative
    major/minor share all seven pitch classes (Keys' own warning)."""
    if KM:
        return KM.infer_key(list(map(float, hist12)), top=top)
    import numpy as np
    h = np.asarray(hist12, float)
    rows = []
    for mode, prof in (("major", MAJOR), ("minor", MINOR)):
        for t in range(12):
            c = float(np.corrcoef(h, np.roll(prof, t))[0, 1])
            rows.append((c, mode, t))
    rows.sort(key=lambda x: -x[0])
    rows = rows[:top]
    s = sum(max(0, x[0]) for x in rows) or 1
    return [{"key": _NAMES_SHARP[t], "mode": m, "name": f"{_NAMES_SHARP[t]} {m}", "score": round(max(0, c), 3),
             "share": round(max(0, c) / s, 3)} for c, m, t in rows]


def pc_name(pc: int, key: str = "C") -> str:
    if KM:
        return KM.pitch_class_name(int(pc) % 12, key)
    return (_NAMES_FLAT if key in ("F", "Bb", "Eb", "Ab", "Db", "Gb", "Dm", "Gm", "Cm", "Fm") else _NAMES_SHARP)[pc % 12]


def note_name(midi: int, key: str = "C") -> str:
    if KM:
        return KM.note_name(int(midi), key)
    return pc_name(midi % 12, key) + str(midi // 12 - 1)


def detect_chord(notes: list[int], key: str = "C") -> dict | None:
    return KM.detect_chord(list(notes), key) if KM else None


_KEYS_LOF = ["Cb", "Gb", "Db", "Ab", "Eb", "Bb", "F", "C", "G", "D", "A", "E", "B", "F#", "C#"]


def spelling_key(tonic_pc: int, mode: str) -> str:
    """The major key whose signature spells this key (A minor -> C). Fewest accidentals wins."""
    pc = (tonic_pc + 3) % 12 if mode == "minor" else tonic_pc % 12
    cands = [(abs(i - 7), name) for i, name in enumerate(_KEYS_LOF) if (7 * (i - 7)) % 12 == pc]
    return min(cands)[1]


LETTER = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _pc(name: str) -> int:
    return (LETTER[name[0].upper()] + name.count("#") - name.count("b")) % 12


pc_of = _pc

ROMAN_MAJOR = ["I", "bII", "II", "bIII", "III", "IV", "#IV", "V", "bVI", "VI", "bVII", "VII"]
# textbook natural-minor degrees (i ii III iv v VI VII); chromatic ones are marked against them
ROMAN_MINOR = ["I", "bII", "II", "III", "#III", "IV", "#IV", "V", "VI", "#VI", "VII", "#VII"]


def roman(root_pc: int, quality: str, tonic_pc: int, mode: str = "major") -> str:
    """Roman numeral of a chord root against the key. Degrees follow the key's own scale (A minor:
    F is VI, G is VII, the textbook form); case comes from the chord's quality."""
    deg = (root_pc - tonic_pc) % 12
    base = (ROMAN_MINOR if mode == "minor" else ROMAN_MAJOR)[deg]
    minorish = quality.startswith(("min", "dim", "hdim"))
    num = base.lstrip("b#")
    pre = base[: len(base) - len(num)]
    num = num.lower() if minorish else num.upper()
    suf = "°" if quality.startswith("dim") else "ø" if quality.startswith("hdim") else ""
    ext = "7" if "7" in quality else ""
    return pre + num + suf + ext


MAJOR_SCALE = [0, 2, 4, 5, 7, 9, 11]
MINOR_SCALE = [0, 2, 3, 5, 7, 8, 10]
_LETTERS = "CDEFGAB"
_ACC = {0: "", 1: "#", 11: "b"}


def _with_letter(pc: int, letter: str) -> str | None:
    """pc spelled on this letter, or None when that needs a double accidental."""
    acc = _ACC.get((pc - LETTER[letter]) % 12)
    return None if acc is None else letter + acc


def spell_pc(pc: int, tonic_pc: int, mode: str = "major") -> str:
    """A pitch class spelled as a degree of the key: scale notes on their own letters, chromatic ones
    on the letter of the degree they are named after (b2 b3 #4 b6 b7; in minor the raised 6th and
    7th: E minor D#, never Eb). Same letters as tuning.DEGREE: interval 6 is #4 (E minor: A#). A
    double accidental, or a chromatic Fb / Cb / E# / B#, falls back to the key signature's name."""
    spell = spelling_key(tonic_pc % 12, mode)
    iv = (pc - tonic_pc) % 12
    got = spell_above(pc_name(tonic_pc % 12, spell), iv, fallback_key=spell)
    diatonic = iv in (MINOR_SCALE + [9, 11] if mode == "minor" else MAJOR_SCALE)
    # a chromatic note never gets Fb / Cb / E# / B# (Ab major's E is E, not Fb): the signature spells it
    if diatonic or got not in ("Fb", "Cb", "E#", "B#"):
        return got
    return (_NAMES_FLAT if "b" in spell or spell == "F" else _NAMES_SHARP)[pc % 12]


# letter steps from a chord root to a note `semitones` above it (C -> E is 2 letters: a third)
_STEPS = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3, 7: 4, 8: 5, 9: 5, 10: 6, 11: 6}


def spell_above(root: str, semitones: int, quality: str = "", fallback_key: str = "C") -> str:
    """A note spelled as an interval above a spelled chord root, so a slash bass that is a chord tone
    gets the chord's own letter (B7 in first inversion: B + major third = D#, never Eb). A diminished
    5th and an augmented 5th keep the 5th's letter."""
    semitones %= 12
    steps = _STEPS[semitones]
    if semitones == 6 and quality.startswith(("dim", "hdim")):
        steps = 4
    if semitones == 8 and quality.startswith("aug"):
        steps = 4
    letter = _LETTERS[(_LETTERS.index(root[0].upper()) + steps) % 7]
    got = _with_letter((pc_of(root) + semitones) % 12, letter)
    return got or pc_name((pc_of(root) + semitones) % 12, fallback_key)
