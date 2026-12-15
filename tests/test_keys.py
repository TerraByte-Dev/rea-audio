"""keys.py: a two-hand piano MIDI that Keys' own importer turns into MusicXML.

Keys' backend package __init__ changes process settings (GIL switch interval, PATH), so its
midi_import.py is loaded by file path under a stub package, with music.py (its one relative import)
loaded the same way. Nothing in the Keys tree is imported as a package or written to.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import mido
import pytest

from rea_audio import config
from rea_audio.remake import keys

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "out" / "crazy-rainbow"
KEYS_BACKEND = config.KEYS_MUSIC.parent
STUB = "_rea_keys_backend_stub"


def _keys_midi_import():
    if not (KEYS_BACKEND / "midi_import.py").exists() or not (KEYS_BACKEND / "music.py").exists():
        pytest.skip("Keys is not on this machine")
    if f"{STUB}.midi_import" in sys.modules:
        return sys.modules[f"{STUB}.midi_import"]
    pkg = types.ModuleType(STUB)
    pkg.__path__ = []  # a package with no search path: only the two modules loaded below exist in it
    sys.modules[STUB] = pkg
    for name in ("music", "midi_import"):
        spec = importlib.util.spec_from_file_location(f"{STUB}.{name}", KEYS_BACKEND / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"{STUB}.{name}"] = mod
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        setattr(pkg, name, mod)
    return sys.modules[f"{STUB}.midi_import"]


def _synthetic_track(bpm: float = 120.0) -> dict:
    """Four bars of 4/4 in C, one chord per bar (C F G C), a vocal line, an instrumental fill, a
    one-beat pickup. Sections: verse (bars 1-2), chorus (bars 3-4)."""
    beat = 60.0 / bpm
    t_first = beat  # one pickup beat
    bars = [{"n": i + 1, "t0": t_first + 4 * beat * i, "t1": t_first + 4 * beat * (i + 1), "beats": 4} for i in range(4)]
    end = bars[-1]["t1"]
    chords = [(0, "maj"), (5, "maj"), (7, "7"), (0, "maj")]
    hc = [{"t0": b["t0"], "t1": b["t1"], "root_pc": r, "quality": q, "bass_pc": r, "label": "x"} for b, (r, q) in zip(bars, chords)]
    mel = []
    for i, p in enumerate([64, 65, 67, 69, 67, 65, 64, 62]):  # bars 1-2, quarter notes
        s = bars[0]["t0"] + i * beat
        mel.append({"pitch": p, "start": s + 0.01, "end": s + beat * 0.9, "vel": 100, "part": "vocal"})
    for i, p in enumerate([72, 71, 69, 67]):  # bar 3: the voice rests, the lead fills
        s = bars[2]["t0"] + i * beat
        mel.append({"pitch": p, "start": s, "end": s + beat, "vel": 100, "part": "lead"})
    mel.append({"pitch": 60, "start": bars[3]["t0"], "end": bars[3]["t1"], "vel": 100, "part": "vocal"})
    return {
        "source": {"title": "source", "duration": end},
        "rhythm": {"bpm": bpm, "beats_per_bar": 4, "meter": "4/4"},
        "bars": bars,
        "sections": [
            {"id": "sec_01", "bar0": 1, "bar1": 2, "start": 0.0, "end": bars[1]["t1"], "label": "verse", "energy": 0.5},
            {"id": "sec_02", "bar0": 3, "bar1": 4, "start": bars[2]["t0"], "end": end, "label": "chorus", "energy": 1.0},
        ],
        "harmony": {"key": {"tonic": "C", "mode": "major"}, "chords": hc},
        "_notes": {"melody": mel},
    }


def _hands(path: Path) -> dict[str, list[tuple[int, int, int]]]:
    mf = mido.MidiFile(str(path))
    out = {}
    for tr in mf.tracks:
        name = next((m.name for m in tr if m.type == "track_name"), "")
        now, on, notes = 0, {}, []
        for m in tr:
            now += m.time
            if m.type == "note_on" and m.velocity:
                on[m.note] = now
            elif m.type in ("note_off", "note_on") and m.note in on:
                notes.append((on.pop(m.note), m.note, now))
        out[name] = notes
    return out


def _metas(path: Path) -> dict[str, list]:
    mf = mido.MidiFile(str(path))
    found: dict[str, list] = {}
    for tr in mf.tracks:
        for m in tr:
            if m.is_meta:
                found.setdefault(m.type, []).append(m)
    return found


def test_synthetic_layout(tmp_path):
    out = tmp_path / "demo-song"
    res = keys.write(_synthetic_track(), out)
    p = out / res["file"]
    assert res["file"] == "remake/keys/demo-song-piano.mid" and p.exists()
    assert res["bpm"] == 120 and not res["half_time"]
    meta = _metas(p)
    assert len(meta["set_tempo"]) == 1 and round(mido.tempo2bpm(meta["set_tempo"][0].tempo)) == 120
    assert [(m.numerator, m.denominator) for m in meta["time_signature"]] == [(4, 4)]
    assert [m.key for m in meta["key_signature"]] == ["C"]
    hands = _hands(p)
    assert set(hands) >= {"Right Hand", "Left Hand"}
    rh, lh = hands["Right Hand"], hands["Left Hand"]
    bar = 4 * mido.MidiFile(str(p)).ticks_per_beat
    # the one-beat pickup becomes a lead-in bar: song bar 1 is written bar 2
    assert res["song_bar1_is_written_bar"] == 2 and min(s for s, _, _ in rh) == bar
    # every onset on the 16th grid
    assert all(s % (bar // 16) == 0 and e % (bar // 16) == 0 for s, _, e in rh + lh)
    # the lead fills the voice's rest in bar 3 (written bar 4); the tune stays monophonic
    assert any(3 * bar <= s < 4 * bar for s, _, _ in rh)
    assert all(a[2] <= b[0] for a, b in zip(sorted(rh), sorted(rh)[1:]))
    # left hand from E2 up, below the tune, never a m2/M7/m9 against it at an onset
    assert min(p for _, p, _ in lh) >= 40
    mel_at = {s: p for s, p, e in rh}
    for s, p, _ in lh:
        if s in mel_at:
            assert p < mel_at[s] - 3 and (mel_at[s] - p) % 12 not in (1, 11)
    # verse = root + 5th held; chorus = a strike on every beat
    verse = [x for x in lh if bar <= x[0] < 3 * bar]
    chorus = [x for x in lh if 3 * bar <= x[0] < 5 * bar]
    assert {p % 12 for s, p, _ in verse if s < 2 * bar} <= {0, 7}
    assert len({s for s, _, _ in chorus}) >= 6


def test_half_time_above_160(tmp_path):
    res = keys.write(_synthetic_track(bpm=190.0), tmp_path / "fast")
    assert res["half_time"] and res["bpm"] == 95
    meta = _metas(tmp_path / "fast" / res["file"])
    assert round(mido.tempo2bpm(meta["set_tempo"][0].tempo)) == 95


def test_keys_importer_reads_it(tmp_path):
    mi = _keys_midi_import()
    res = keys.write(_synthetic_track(), tmp_path / "demo-song")
    xml, rep = mi.convert((tmp_path / "demo-song" / res["file"]).read_bytes())
    assert xml.startswith(b"<?xml") and b"<score-partwise" in xml
    assert rep["time"] == "4/4" and rep["tempo"] == 120.0 and rep["fifths"] == 0 and rep["snapped"] == 0


@pytest.mark.skipif(not (REAL / "track.json").exists(), reason="no real analysis on this machine")
def test_real_song_through_keys(tmp_path):
    """Crazy Rainbow (190 BPM, G major): written at half time, read by Keys without approximation."""
    track = json.loads((REAL / "track.json").read_text(encoding="utf-8"))
    out = tmp_path / "crazy-rainbow"  # same slug, scratch dir: the real out/ is written by `rea-audio outputs`
    res = keys.write(track, out)
    assert res["half_time"] and res["bpm"] == round(track["rhythm"]["bpm"] / 2)
    assert res["right_hand_notes"] > 300 and res["left_hand_notes"] > 200
    mi = _keys_midi_import()
    xml, rep = mi.convert((out / res["file"]).read_bytes())
    assert b"<score-partwise" in xml
    assert rep["fifths"] == 1 and rep["time"] == "4/4" and rep["tempo"] == res["bpm"]
    assert rep["notes"] == res["right_hand_notes"] + res["left_hand_notes"]
    assert rep["snapped"] == 0
