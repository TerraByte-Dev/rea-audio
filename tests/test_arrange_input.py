"""Public regression checks using existing score data and isolated chord probes."""

import json
from pathlib import Path

import mido
import pytest

from rea_audio import arrange, cli
from rea_audio.arrange_input import Q, Timeline, read_midi
from rea_audio.remake import keys

LEAD = Path(__file__).resolve().parents[1] / "docs" / "Lead.mid"


@pytest.mark.parametrize(
    "name,pcs",
    [
        ("C/E", {0, 4, 7}),
        ("G/B", {7, 11, 2}),
        ("Cmaj7", {0, 4, 11}),
        ("B♭M7", {10, 2, 9}),
        ("Dm7b5", {2, 5, 0}),
        ("F♯min7", {6, 9, 4}),
    ],
)
def test_identity(name, pcs):
    grip = arrange.voicing(name, 36, 65, 45)
    assert {p % 12 for p in grip} == pcs
    assert max(grip) - min(grip) <= 11


def test_input_symbols_and_tight_grip():
    assert arrange.voicing("G/B", 45, 51, 45) == [47, 50]
    assert arrange.chord("Bm7b5") == arrange.chord("Bø7")
    assert arrange.chord("Csus2") == (0, 2, 7)
    assert arrange.chord("Cadd9") == (0, 4, 7, 2)
    with pytest.raises(ValueError):
        arrange.chord("C/E/A")


@pytest.mark.parametrize("energy", [0.8, 1])
def test_slash_bass_and_meter(energy):
    g = object.__new__(keys.Grid)
    g.n = 24
    g.bar_steps = 12
    g.step = int
    assert g.halfbars() == [0, 6, 12, 18]
    chord = dict(root_pc=0, bass_pc=4, quality="maj", t0=0, t1=24)
    track = dict(
        harmony=dict(chords=[chord]), sections=[dict(start=0, end=24, energy=energy)]
    )
    pitches = {p % 12 for _, p, _ in keys.left_hand(track, g, [])}
    assert 4 in pitches and pitches <= {0, 4, 7}
    g.bar_steps = 16
    assert g.halfbars() == [0, 8, 16]


def test_map_and_partial_measure(tmp_path):
    clock = Timeline({0: 500000, Q: 750000}, {0: (3, 4), 3 * Q: (6, 8), 5 * Q: (2, 4)})
    clock.measure(6 * Q)
    assert clock.boundaries == [0, 3 * Q, 5 * Q, 7 * Q]
    assert clock.seconds() == 5
    dst = tmp_path / "clock.mid"
    arrange.save(dst, clock, 7 * Q, [[]])
    assert mido.MidiFile(dst).length == pytest.approx(5)
    assert [
        (m.numerator, m.denominator)
        for m in mido.MidiFile(dst).tracks[0]
        if m.type == "time_signature"
    ] == [(3, 4), (6, 8), (2, 4)]
    with pytest.raises(ValueError, match="meter"):
        Timeline(meters={0: (0, 4)}).measure(Q)


def test_source_copy(tmp_path):
    out = tmp_path / "source"
    cli.main(["arrange", str(LEAD), "--style", "source", "-o", str(out)])
    assert (out / "Source.mid").read_bytes() == LEAD.read_bytes()
    assert not (out / "Held.mid").exists()
    assert json.loads((out / "Arrangement.json").read_text())["changes"] == []


def test_missing_renderer(monkeypatch, tmp_path):
    monkeypatch.setattr(arrange.config, "FLUIDSYNTH", tmp_path)
    monkeypatch.setattr(arrange.config, "SOUNDFONT", tmp_path)
    with pytest.raises(ValueError, match="REA_AUDIO_FLUIDSYNTH.*REA_AUDIO_SF2"):
        arrange.check_listen()


def test_retrigger_and_overlap(monkeypatch):
    m = mido.MidiFile(ticks_per_beat=Q)
    t = m.add_track()
    for name, pitch in [
        ("note_on", 60),
        ("note_on", 60),
        ("note_off", 60),
        ("note_on", 64),
        ("note_off", 60),
        ("note_off", 64),
    ]:
        t.append(mido.Message(name, note=pitch, time=10))
    monkeypatch.setattr(mido, "MidiFile", lambda src: m)
    with pytest.raises(ValueError, match="overlaps"):
        read_midi(LEAD, None, False)
    line, clock, _ = read_midi(LEAD, None, False, True)
    assert clock.diagnostics["retriggers"] == 1
    assert [n[2] for n in line] == [20, 40, 60]


def test_ambiguous_default_keeps_every_track(tmp_path):
    from scripts.keyboard_example import example

    src = tmp_path / "ensemble.mid"
    example(src)
    out = tmp_path / "out"
    cli.main(["arrange", str(src), "-o", str(out)])
    report = json.loads((out / "Arrangement.json").read_text())
    assert report["style"] == "source"
    assert "Select one" in report["selection_reason"]
    assert (out / "Source.mid").read_bytes() == src.read_bytes()
    with pytest.raises(SystemExit, match="Select one"):
        cli.main(
            ["arrange", str(src), "--style", "held", "-o", str(tmp_path / "strict")]
        )


def test_top_line_diagnostics_and_no_implicit_backing(tmp_path):
    from scripts.keyboard_example import example

    src = tmp_path / "ensemble.mid"
    example(src)
    notes, clock, other = read_midi(src, 3, False, True)
    assert clock.diagnostics["dropped_attacks"] > 0
    assert all(a[2] <= b[0] for a, b in zip(notes, notes[1:]))
    assert not other


def test_map_round_trip_on_existing_performance(tmp_path):
    mid = mido.MidiFile(LEAD)
    events = mido.MidiTrack()
    events.append(mido.MetaMessage("time_signature", numerator=3, denominator=4))
    events.append(mido.MetaMessage("set_tempo", tempo=800000, time=mid.ticks_per_beat))
    events.append(
        mido.MetaMessage(
            "time_signature", numerator=6, denominator=8, time=2 * mid.ticks_per_beat
        )
    )
    mid.type = 1
    mid.tracks.append(events)
    src = tmp_path / "timing.mid"
    mid.save(src)
    notes, clock, _ = read_midi(src, None, False, True)
    out = tmp_path / "measured.mid"
    arrange.save(out, clock, clock.boundaries[-1], [notes])
    assert clock.tempos[Q] == 800000
    assert clock.meters[3 * Q] == (6, 8)
    assert clock.boundaries[:3] == [0, 3 * Q, 6 * Q]
    assert mido.MidiFile(out).length == pytest.approx(clock.seconds())
    assert read_midi(out, None, False)[0] == notes


def test_source_rejects_ignored_options(tmp_path):
    with pytest.raises(SystemExit, match="unmodified"):
        cli.main(
            [
                "arrange",
                str(LEAD),
                "--style",
                "source",
                "--top-line",
                "-o",
                str(tmp_path / "unused"),
            ]
        )


def test_short_measure_keeps_supplied_chord():
    changes = arrange.changes(
        [(0, 60, Q, 72)], 1, {0: (Q, "C")}, ["Dm7,G7,Cmaj7"], [0, 3 * Q]
    )
    assert changes == [
        (0, "Dm7", "written"),
        (Q, "G7", "written"),
        (2 * Q, "Cmaj7", "written"),
    ]


def test_analysis_tracks_tempo_meter_and_seventh(tmp_path):
    bars = [
        {"n": 1, "t0": 0, "t1": 1.5, "beats": 3},
        {"n": 2, "t0": 1.5, "t1": 3.6, "beats": 3},
        {"n": 3, "t0": 3.6, "t1": 6, "beats": 4},
    ]
    doc = dict(
        source=dict(duration=6),
        rhythm=dict(bpm=100, beats_per_bar=3),
        bars=bars,
        sections=[],
        harmony=dict(chords=[dict(root_pc=0, bass_pc=4, quality="maj7", t0=0, t1=1.5)]),
        _notes=dict(melody=[dict(start=0, end=6, pitch=64)]),
    )
    (tmp_path / "track.json").write_text(json.dumps(doc))
    _, clock, evidence = arrange.analysis_line(tmp_path)
    assert clock.boundaries == [0, 3 * Q, 6 * Q, 10 * Q]
    assert clock.seconds() == pytest.approx(6)
    assert evidence[0] == (3 * Q, "Cmaj7/E")


def test_forced_breaks_are_explicit():
    line = [(i * Q, pitch, (i + 1) * Q, 80) for i, pitch in enumerate(range(40, 74, 5))]
    splits = []
    fitted, _ = arrange.fit(line, 57, 80, forced=splits)
    assert splits
    assert [n[1] % 12 for n in fitted] == [n[1] % 12 for n in line]
    assert all(57 <= p <= 80 for _, p, _, _ in fitted)


def test_invalid_player(monkeypatch, tmp_path):
    monkeypatch.setattr(arrange.config, "SOUNDFONT", LEAD)
    monkeypatch.setattr(arrange.config, "FLUIDSYNTH", LEAD)

    def fail(*args, **kwargs):
        raise OSError("not executable")

    monkeypatch.setattr(arrange.subprocess, "run", fail)
    with pytest.raises(ValueError, match="Cannot launch REA_AUDIO_FLUIDSYNTH"):
        arrange.check_listen()
