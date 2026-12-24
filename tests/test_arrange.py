"""Reusable original keyboard fixture described in references/arranging.md."""

import json


import mido
import pytest

from rea_audio import arrange, cli
from scripts.keyboard_example import example


def notes(path, index):
    t = 0
    out = []
    for msg in mido.MidiFile(path).tracks[index]:
        t += msg.time
        if msg.type == "note_on" and msg.velocity:
            out.append((t, msg.note, msg.velocity))
    return out


def test_band_to_49_keys(scratch):
    band = scratch / "Band.mid"
    example(band)
    root = scratch / "out"
    cli.main(
        [
            "arrange",
            str(band),
            "--track",
            "1",
            "--backing",
            "--range",
            "36",
            "84",
            "-o",
            str(root),
        ]
    )
    doc = json.loads((root / "Arrangement.json").read_text())
    assert [ph["semitones"] for ph in doc["phrases"]] == [-12, -12]
    assert (
        doc["phrases"][1]["entry_interval"]
        == doc["phrases"][1]["source_interval"]
        == -2
    )
    assert [c["chord"] for c in doc["changes"]] == ["C", "G/B", "Am", "F", "G"]
    assert [c["grip"] for c in doc["changes"]] == [
        [48, 52, 55],
        [47, 50, 55],
        [45, 48, 52],
        [41, 48],
        [43, 50],
    ]
    assert [c["velocity"] for c in doc["changes"]] == [66, 66, 66, 66, 76]
    rhs = notes(root / "Held.mid", 1)
    assert [p for _, p, _ in rhs] == [64, 67, 69, 72, 74, 72, 71, 69, 67, 64, 67, 72]
    assert rhs == notes(root / "Answer.mid", 1) == notes(root / "Melody.mid", 1)
    assert notes(root / "Held.mid", 2) != notes(root / "Answer.mid", 2)
    assert len(notes(root / "Held.mid", 2)) == 13
    for file in root.glob("*.mid"):
        assert abs(mido.MidiFile(file).length - 16 * 60 / 90) < 0.001
        assert all(m.channel != 9 for m in mido.MidiFile(file) if m.type == "note_on")


def test_musical_choices(scratch):
    lead = scratch / "tune.mid"
    example(lead)
    song = mido.MidiFile(lead)
    song.tracks = song.tracks[:2]
    song.save(lead)
    a, b = scratch / "a", scratch / "b"
    for output, chart in [(a, []), (b, ["--chords", "Fmaj7", "E7", "Am7", "Dm7"])]:
        cli.main(["arrange", str(lead), *chart, "-o", str(output)])
    assert notes(a / "Held.mid", 1) == notes(b / "Held.mid", 1)
    assert notes(a / "Held.mid", 2) != notes(b / "Held.mid", 2)
    assert all(
        c["source"] == "suggested"
        for c in json.loads((a / "Arrangement.json").read_text())["changes"]
    )
    with pytest.raises(SystemExit, match="already exists"):
        cli.main(["arrange", str(lead), "-o", str(a)])
    with pytest.raises(SystemExit, match="Expected 4"):
        cli.main(["arrange", str(lead), "--chords", "C", "-o", str(scratch / "bad")])
    assert not (scratch / "bad").exists()


def test_phrase_join_and_range():
    line = [
        (i * 480, p, i * 480 + 480, 75)
        for i, p in enumerate([55, 60, 65, 70, 75, 80, 85])
    ]
    with pytest.raises(ValueError, match="cannot fit"):
        arrange.fit(line, 55, 84)
    moved, report = arrange.fit(line, 55, 84, [3 * 480])
    assert [p["semitones"] for p in report] == [0, -12]
    assert (report[1]["entry_interval"], report[1]["source_interval"]) == (-7, 5)
    assert all(55 <= p <= 84 for _, p, _, _ in moved)
    assert [x[0] for x in moved] == [x[0] for x in line]


def test_ambiguous_midi(scratch):
    example(scratch / "Band.mid")
    with pytest.raises(ValueError, match="Select one"):
        arrange.midi_line(scratch / "Band.mid", None)
    with pytest.raises(ValueError, match="monophonic"):
        arrange.midi_line(scratch / "Band.mid", 3)
    with pytest.raises(ValueError, match="pitched tracks"):
        arrange.midi_line(scratch / "Band.mid", 4, True)


def test_partial_chart_keeps_offbeat_changes():
    line = [(0, 72, 3840, 80)]
    evidence = {0: (720, "C"), 720: (1920, "G/B"), 1920: (3840, "Am")}
    assert arrange.changes(line, 2, evidence, ["?", "F,G"]) == [
        (0, "C", "analysis"),
        (720, "G/B", "analysis"),
        (1920, "F", "written"),
        (2880, "G", "written"),
    ]


def test_small_step_after_a_breath():
    # High D forces the first phrase down. Several later breaths should
    # never tempt the solver into replacing a step with a large upward leap.
    pitches = [86, 84, 82, 81, 79, 77, 76, 74, 72]
    line = [(i * 480, p, i * 480 + 180, 80) for i, p in enumerate(pitches)]
    moved, report = arrange.fit(line, 57, 84)
    assert [p for _, p, _, _ in moved] == [p - 12 for p in pitches]
    assert all(p["entry_interval"] == p["source_interval"] for p in report)
