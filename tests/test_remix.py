"""Synthetic fixtures only. Keep test recordings out of version control."""

from xml.etree import ElementTree as ET
from zipfile import ZipFile

import mido
import numpy as np
import pytest
import soundfile as sf

from rea_audio.cli import main
from rea_audio.dsynth import native, transcribe
from rea_audio.remake import remix
from rea_audio.util import SR, read_json


def synth_line(role, name, pitches):
    tr = native.oscillator(name, np.array([1, 0.51, 0.2]), role == "bass")
    rows = [(48 * i, 46, k, 105, [(0, -0.12), (8, 0)]) for i, k in enumerate(pitches)]
    return transcribe.Line(role, tr, rows, np.ones(len(pitches) * 24))


def test_pitch_tracking_and_fresh_attacks():
    t = np.arange(SR * 2) / SR
    amp = 1 - 0.93 * np.exp(-(((t - 1) / 0.046) ** 2))
    wave = np.sin(2 * np.pi * t * 440) * amp + 0.28 * np.sin(2 * np.pi * t * 880) * amp
    stereo = np.stack([wave, -wave], axis=1).astype("f")
    notes = next(transcribe.pitched(stereo, "other", "Lead", 120)).rows
    assert [n[2] for n in notes] == [69, 69]
    assert abs(notes[1][0] - 96) <= 4
    bass = next(transcribe.pitched(np.column_stack([np.sin(2 * np.pi * t * 51.91)] * 2), "bass", "Bass", 120))
    assert {n[2] for n in bass.rows} == {32}


def test_vocal_formant_cannot_lift_the_melody_an_octave():
    t = np.arange(2 * SR) / SR
    x = 2 * np.pi * 392 * t
    # The second harmonic dominates the middle of a single steady vowel.
    lead = 0.27 * np.sin(x) + 0.19 * np.sin(3 * x)
    lead += (0.1 + 0.74 * np.sin(t * np.pi / 2) ** 2) * np.sin(2 * x)
    track = next(transcribe.pitched(np.column_stack([lead, lead]), "vocals", "Voice", 120))
    assert {event[2] for event in track.rows} == {67}
    assert sum(event[1] for event in track.rows) >= 182


def test_hats_keep_a_share_of_measured_treble():
    rng = np.random.default_rng(15)
    y = rng.normal(size=(SR, 2)).astype("f") * 0.05
    # Let a noise burst on the snare explain almost the entire target.
    hats = np.roll(y, 800, axis=0)
    result = remix._fit(y, [y, hats], ["drums", "drums"], {"drums": 0.05}, {1: 0.012})
    assert result[1] * np.std(hats) >= 0.011


def test_pickup_and_midi(tmp_path):
    lines = [synth_line("vocals", "Voice", [62, 66, 67, 69, 70] * 6), synth_line("bass", "Bass", [38] * 30)]
    song = remix._project(lines, 133, [0.64, 0.31])
    alt, changes = remix._variation(song, "Voice", 47)
    remix._guard(song, alt, "Voice", 47, changes)
    assert len(changes) == 16
    assert changes[0][0] == 48 and changes[-1][0] == 768
    assert song.find(".//automationtrack") is None
    assert song.find(".//fxchannel//effect") is None
    for root, name in ((song, "a"), (alt, "b")):
        remix.native_lmms.write_midi(root, tmp_path / f"{name}.mid")
    a, b = (mido.MidiFile(tmp_path / f"{name}.mid") for name in ("a", "b"))
    assert a.tracks[2] == b.tracks[2]
    diff = []
    tick = 0
    for original, other in zip(a.tracks[1], b.tracks[1], strict=True):
        tick += original.time
        if original == other:
            continue
        assert original.type in ("note_on", "note_off")
        assert original.copy(note=other.note) == other
        if original.type == "note_on":
            diff.append([tick // 10, original.note, other.note])
    assert diff == changes


@pytest.mark.parametrize("kind", ["sampletrack", "automationtrack", "master", "file", "extra_edit"])
def test_refuse_hidden_backing_and_mix_changes(kind):
    root = remix._project([synth_line("other", "Lead", [60, 65, 62])], 120)
    alt, changes = remix._variation(root, "Lead", 0)
    if kind == "extra_edit":
        alt.find(".//note").set("vol", "30")
    else:
        for tree in (root, alt):
            if kind == "file":
                tree.find(".//watsyn").set("src", "foo.wav")
            elif kind == "master":
                ET.SubElement(tree.find(".//fxchannel"), "effect", name="waveshaper")
            else:
                ET.SubElement(tree.find("song"), kind)
    with pytest.raises(ValueError):
        remix._guard(root, alt, "Lead", 0, changes)


def test_windows_hear_a_quiet_return():
    lead = synth_line("other", "Lead", [63, 67, 70] * 30)
    bass = synth_line("bass", "Bass", [37] * 90)
    bass.levels[:-384] = 0
    windows, focus = remix._windows([lead, bass], 4320, [])
    assert focus.name == "Lead"
    assert any(t + length > 3552 for t, length in windows)
    assert len(windows) == 3


def test_probe_hears_ringing_note_and_rebases_bend():
    line = synth_line("guitar", "Guitar", [48])
    line.rows = [(0, 32, 48, 90, [(0, 0), (16, 0.4), (24, 0.1)]), (2, 5, 52, 110, [])]
    score = remix._project([line], 120, windows=[(8, 48)])
    (note,) = list(score.iter("note"))
    assert (note.get("pos"), note.get("len")) == ("0", "24")
    assert [(n.get("pos"), float(n.get("value"))) for n in note.iter("time")] == [("0", 0.2), ("8", 0.4), ("16", 0.1)]


def test_mix_keeps_exposed_vowels_and_ducks_only_dense_backing():
    t = np.arange(SR * 2) / SR
    v = np.repeat(np.sin(2 * np.pi * 330 * t)[:, None], 2, axis=1).astype("f")
    lead = synth_line("vocals", "Voice", [64])
    guitar = synth_line("guitar", "Guitar", [57])

    def fit(level):
        backing = np.roll(v, 102, axis=0) * level
        return remix.balance([lead, guitar], [v, backing], {"vocals": v, "guitar": backing}, np.ones(2))

    assert fit(0.01)[0] > 0.98
    assert 0.4 < fit(1)[0] < 0.75
    assert fit(1)[1] == pytest.approx(1.0)


def test_no_overwrites(tmp_path):
    file = tmp_path / "Melody.mmp"
    file.write_text("edited by hand")
    with pytest.raises(ValueError, match="empty destination"):
        remix.write(tmp_path / "missing.mp3", tmp_path)
    assert file.read_text() == "edited by hand"


def test_failed_build_leaves_no_separation(tmp_path, monkeypatch):
    path = tmp_path / "original.wav"
    path.touch()

    def failure(src, folder, temp, fast, video):
        (temp / "analysis.wav").touch()
        raise ValueError("bad signal")

    monkeypatch.setattr(remix, "_make", failure)
    monkeypatch.setattr(remix.li, "lmms_exe", lambda: "lmms")
    with pytest.raises(ValueError, match="bad signal"):
        remix.write(path, tmp_path / "out")
    assert list(tmp_path.iterdir()) == [path]


def test_comparison_has_three_aligned_equal_level_sections():
    t = np.arange(SR * 2) / SR
    y = np.repeat(np.sin(440 * 2 * np.pi * t)[:, None], 2, axis=1).astype("f")
    wave, lufs = remix._compare([y, y * 0.1, y * 0.05], SR // 4, SR + 100)
    assert len(wave) % (3 * (SR // 30)) == 0
    assert max(lufs) - min(lufs) < 0.05
    assert np.max(abs(wave)) < 0.9
    assert np.allclose(wave.reshape(3, -1, 2)[:, -200:], 0)


@pytest.mark.skipif(remix.li.lmms_exe() is None, reason="requires headless LMMS")
def test_run_on_file_only(tmp_path):
    # A fresh little arrangement with no beat grid or MIDI input.
    t = np.arange(SR * 10) / SR
    beats = (t * 2).astype(int)
    phase = t % 0.5
    notes = np.array([261.6, 329.6, 392, 349.2, 293.7])[beats % 5]
    y = 0.3 * np.sin(2 * np.pi * phase * notes) * np.exp(-4 * phase)
    y += 0.45 * np.sin(2 * np.pi * phase * 68) * np.exp(-32 * phase)
    src = tmp_path / "example.wav"
    sf.write(src, y, SR)
    dst = tmp_path / "new session"
    assert main(["remix", str(src), "-o", str(dst), "--no-video", "--quick"]) == 0
    assert not (dst / "Compare.mp4").exists()
    assert sf.info(dst / "Rebuilt.wav").frames >= len(t)
    assert sf.info(dst / "Melody.wav").frames >= len(t)
    doc = read_json(dst / "measurements.json")
    assert len(doc["edit"]["changes"]) > 0
    assert max(doc["peak_4x"]) < 0.92
    with ZipFile(dst / "Session.zip") as z:
        assert not any(f.endswith((".wav", ".mp3", ".mp4")) for f in z.namelist())
        assert {"Melody.mmp", "Rebuilt.mmp", "Rebuilt.mid", "Melody.mid"} <= set(z.namelist())
        for name in z.namelist():
            if name.endswith(".xpf"):
                patch = ET.fromstring(z.read(name))
                assert patch.find(".//instrumenttrack").get("fxch") == "0"
                assert patch.find(".//pattern") is None
