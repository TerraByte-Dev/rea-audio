"""rpp.py: a REAPER project built from the real crazy-rainbow analysis is well formed and lines up.

Structure only (REAPER itself is a GUI app and is never launched): balanced <> chunks, every media
file it points at exists (resolved relative to the .RPP, as REAPER does), one tempo point per Clock
segment, one region per section, time signatures packed the way REAPER stores them.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest

from rea_audio.remake import midi, rpp
from rea_audio.util import read_json

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "out" / "crazy-rainbow"


@pytest.fixture(scope="module")
def real():
    if not (REAL / "track.json").exists():
        pytest.skip("out/crazy-rainbow is not on this machine")
    track = read_json(REAL / "track.json")
    rel = rpp.write(track, REAL)
    path = REAL / rel
    return track, path, path.read_text(encoding="utf-8").splitlines()


def _tokens(line: str) -> list[str]:
    return shlex.split(line, posix=True)


def test_written_where_expected(real):
    track, path, lines = real
    assert path == REAL / "crazy-rainbow.RPP"
    assert lines[0].startswith("<REAPER_PROJECT ")
    assert lines[-1] == ">"


def test_chunks_balanced(real):
    _, _, lines = real
    depth = 0
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith("<"):
            depth += 1
        elif s == ">":
            depth -= 1
        assert depth >= 0, f"unbalanced at line {i + 1}"
        if i < len(lines) - 1:
            assert depth >= 1, f"project chunk closed early at line {i + 1}"
    assert depth == 0


def test_every_referenced_file_exists(real):
    _, path, lines = real
    refs = [_tokens(ln.strip())[1] for ln in lines if ln.strip().startswith("FILE ")]
    assert len(refs) >= 2
    for ref in refs:
        assert not Path(ref).is_absolute(), ref
        assert (path.parent / ref).resolve().exists(), ref


def test_media_tracks(real):
    track, path, lines = real
    text = "\n".join(lines)
    stems = track["stems"]["files"]
    assert sum(1 for ln in lines if ln.strip() == "<SOURCE WAVE") == 1 + len(stems)
    midis = [ln for ln in lines if ln.strip() == "<SOURCE MIDI"]
    assert len(midis) == sum(1 for p in rpp.PART_ORDER if (REAL / "remake" / "midi" / f"{p}.mid").exists())
    assert 'NAME "Original mix"' in text and 'NAME "Stems (guides)"' in text
    # stems are muted children of the folder; the last one closes it
    names = [_tokens(ln.strip())[1] for ln in lines if ln.startswith("    NAME ")]
    mutes = [ln.split()[1] for ln in lines if ln.startswith("    MUTESOLO ")]
    buses = [" ".join(ln.split()[1:]) for ln in lines if ln.startswith("    ISBUS ")]
    assert len(names) == len(set(names)), "two tracks share a name"
    i = names.index("Stems (guides)")
    assert buses[i] == "1 1" and mutes[i] == "0"
    kids = range(i + 1, i + 1 + len(stems))
    assert all(mutes[k] == "1" for k in kids)
    assert buses[i + len(stems)] == "2 -1"
    assert mutes[names.index("Original mix")] == "0"
    # melodic parts carry ReaSynth, drums carry nothing
    assert text.count('<VST "VSTi: ReaSynth (Cockos)"') == len(midis) - 1


def test_tempo_points_match_clock(real):
    track, _, lines = real
    clock = midi.Clock(track)
    pts = [_tokens(ln.strip()) for ln in lines if ln.strip().startswith("PT ")]
    tp = clock.tempo_points()
    assert len(pts) == len(tp)  # one point per tempo/meter change
    for got, want in zip(pts, tp):
        assert abs(float(got[1]) - want["t"]) < 1e-6
        assert got[3] == "1"  # square: tempo holds until the next bar
        assert abs(float(got[2]) - want["bpm"]) / want["bpm"] < 1e-3
    assert len(pts[0]) == 7  # first point carries the time signature
    ts = int(pts[0][4])
    assert (ts & 0xFFFF, ts >> 16) == (tp[0]["num"], tp[0]["den"])
    head = next(ln.split() for ln in lines if ln.startswith("  TEMPO "))
    assert (int(head[2]), int(head[3])) == (tp[0]["num"], tp[0]["den"])
    assert abs(float(head[1]) - float(pts[0][2])) < 1e-5
    # each bar's stored length matches its BPM, so REAPER's grid lands on the next point
    for a, b in zip(pts, pts[1:]):
        beats = (float(b[1]) - float(a[1])) * float(a[2]) / 60.0
        assert abs(beats - round(beats)) < 1e-4


def test_regions_and_chord_markers(real):
    track, _, lines = real
    marks = [_tokens(ln.strip()) for ln in lines if ln.strip().startswith("MARKER ")]
    regions = [m for m in marks if m[4] == "1" and m[3]]
    ends = [m for m in marks if m[4] == "1" and not m[3]]
    assert len(regions) == len(ends) == len(track["sections"])
    s0 = track["sections"][0]
    assert regions[0][3] == f"{s0['label'].title()} [{s0['pattern']}]"
    chords = [m for m in marks if m[4] == "0"]
    assert 0 < len(chords) <= len(track["harmony"]["chords"])
    times = [float(m[2]) for m in marks if m[3]]
    assert times == sorted(times)


def test_timesig_packing():
    assert re.fullmatch(r"PT \S+ \S+ 1 262147 0 1",
                        rpp.tempo_lines({"rhythm": {"beats_per_bar": 3},
                                         "bars": [{"t0": 0.0, "t1": 1.5}, {"t0": 1.5, "t1": 3.0}]})[0])
