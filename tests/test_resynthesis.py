"""Fidelity regressions using generated notes and no private recordings."""

import copy
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from rea_audio.dsynth import chords, transcribe as tr, native
from rea_audio.remake import remix, resynthesis
from rea_audio.util import SR


def _tone(keys, duration=2):
    t = np.arange(round(SR * duration)) / SR
    mono = sum(np.sin(2 * np.pi * 440 * 2 ** ((k - 69) / 12) * t) * g for k, g in keys)
    return np.column_stack([mono, mono]).astype("f")


def test_chord_notes_survive_a_dominant_melody():
    clips = _tone([(60, 0.19), (64, 0.18), (67, 0.16), (76, 0.36)])
    spec = tr._frames(clips, 120, 3584, tr.SIZE, 2000)
    rows, _ = chords.accompaniment(spec, np.full(len(spec), 76.0), [(0, 192, 76, 110, [])], 120, tr.SIZE, 2)
    assert {k for t, n, k, _, _ in rows if t <= 80 < t + n} == {60, 64, 67}
    assert all(not bend for *_, bend in rows)


def test_overtones_alone_do_not_make_a_chord():
    clips = _tone([(57, 0.4), (69, 0.16), (76, 0.11), (81, 0.07)])
    spec = tr._frames(clips, 120, 3584, tr.SIZE, 2000)
    rows, _ = chords.accompaniment(spec, np.full(len(spec), 57.0), [(0, 192, 57, 105, [])], 120, tr.SIZE, 2)
    assert not rows


def test_distinct_vowel_shapes_share_a_melody_not_notes():
    t = np.arange(SR * 4) / SR
    sine = 2 * np.pi * 220 * t
    alternate = (t * 2).astype(int) % 2
    on = t % 0.5 < 0.39
    y = (0.3 * np.sin(sine) + 0.28 * np.sin(sine * (2 + 3 * alternate))) * on
    voices = [
        v
        for v in tr.pitched(np.column_stack([y, y]).astype("f"), "vocals", "Voice", 120, voice_limit=4)
        if v.track.find(".//watsyn") is not None
    ]
    assert len(voices) == 2
    events = sorted(n for v in voices for n in v.rows)
    assert len(events) == 8
    assert all(b[0] >= a[0] + a[1] for a, b in zip(events, events[1:]))
    windows, focus = remix._windows(voices, 384, [])
    assert windows[0][0] == 0 and focus.name == "Voice"
    song = remix._project(voices, 120)
    alt, edits = remix._variation(song, "Voice", 0)
    assert len(edits) == 8 and len({t for t, _, _ in edits}) == 8
    remix._guard(song, alt, "Voice", 0, edits)
    partial = copy.deepcopy(alt)
    partial.find(".//track[@name='Voice 2']//note").set("len", "1")
    with pytest.raises(ValueError):
        remix._guard(song, partial, "Voice", 0, edits)


def test_partial_error_tracks_harmonic_number_and_is_level_invariant():
    printed = np.zeros((12, 1200))
    first = np.array([20, 40] * 6)
    printed[np.arange(12), first] = 1
    printed[np.arange(12), 2 * first] = 1
    target = printed.copy()
    target[np.arange(12), 2 * first] = 0.1
    notes = (np.arange(12), native._key(first * SR / 4096))
    correction = resynthesis._harmonic_error(notes, target, printed, printed * 0)
    assert correction[0] > correction[1]
    assert correction[1] < 1.0
    assert np.allclose(resynthesis._harmonic_error(notes, printed * 2, printed, printed * 0), 1, atol=0.001)


def test_held_chord_note_is_not_cut_at_clip_boundary():
    patch = native.oscillator("Keys II", np.array([1.0, 0.28]), False)
    notes = [
        (0, 48, 64, 90, []),
        (737, 150, 60, 80, []),
        (744, 12, 67, 80, []),
        (780, 35, 72, 70, []),
        (900, 22, 74, 70, []),
    ]
    root = remix._project([tr.Line("piano", patch, notes, np.ones(465))], 120)
    patterns = root.findall(".//pattern")
    assert len(patterns) == 2
    assert int(patterns[1].get("pos")) >= 887
    saved = [(int(p.get("pos")) + int(n.get("pos")), int(n.get("len"))) for p in patterns for n in p.findall("note")]
    assert saved == [n[:2] for n in notes]


def test_calibration_rejects_a_worse_print(tmp_path, monkeypatch):
    ref = _tone([(60, 0.27)])
    incorrect = _tone([(70, 0.27)])
    line = tr.Line(
        "piano", native.oscillator("Keys", np.array([1.0, 0.1]), False), [(0, 192, 60, 110, [])], np.ones(96)
    )
    baseline = ET.tostring(line.track)

    def probe(lines, bpm, win, n, path):
        return [line.track], [incorrect if path.name == "revised" else ref], set()

    def retune(lines, *args):
        lines[0].track.set("name", "bad")

    monkeypatch.setattr(remix, "_print_solos", probe)
    monkeypatch.setattr(resynthesis, "retune", retune)
    remix._calibrate([line], 120, [(0, 192)], ref, {"piano": ref}, tmp_path)
    assert ET.tostring(line.track) == baseline


def test_exposed_percussion_ignores_overlapping_snare_and_silence():
    noise = _tone([(96, 0.1)])
    shell = _tone([(55, 0.4)])
    # An isolated hit in the second half is the evidence for the noise level.
    assert resynthesis.exposed_noise(noise, noise, shell) == 0
    shell[SR:] = 0
    level = resynthesis.exposed_noise(noise, noise, shell)
    assert 0.4 < level / np.std(noise) < 1
    assert resynthesis.exposed_noise(0.5 * noise, noise, shell) == pytest.approx(0.5 * level)
    assert resynthesis.exposed_noise(noise, 0 * noise, None) == 0
    assert resynthesis.exposed_noise(0 * noise, noise, None) == 0


def test_cymbal_tail_is_measured_between_strikes():
    hits = [(0, 1, 100), (4, 5, 100), (20, 21, 100)]
    closed = np.zeros(40)
    closed[[1, 5, 21]] = 1
    open_hat = np.maximum(closed, 0.65)
    assert tr._cymbal_tail(hits, closed, 120) < 0.05
    assert tr._cymbal_tail(hits, open_hat, 120) > 0.35
    # Adjacent ticks offer no evidence of a long decay.
    assert tr._cymbal_tail(hits[:2], open_hat[:8], 120) < 0.05
