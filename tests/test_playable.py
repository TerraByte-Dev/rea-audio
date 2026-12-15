"""Exercise the actual LMMS and MIDI export on generated notes."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mido
import numpy as np
import pytest
import soundfile as sf

from rea_audio import rebuild
from rea_audio.dsynth import balance, voices
from rea_audio.remake import playable, lmms_instruments as li
from rea_audio.util import read_json


@pytest.fixture
def song(tmp_path):
    sr = voices.RATE
    time = np.arange(sr * 2) / sr
    t = time % 0.5
    pitch = np.repeat([69, 72, 69, 72], sr // 2)
    # A linked stereo voice with real pauses and harmonics.
    wave = 0.23 * np.sin(2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * t)
    wave *= np.clip(np.minimum(t, 0.32 - t) * 90, 0, 1)
    drum = np.random.default_rng(0).normal(size=len(t)) * 0.09 * np.exp(-50 * t)
    out = tmp_path / "song"
    (out / "work").mkdir(parents=True)
    sf.write(out / "other.wav", wave, sr)
    sf.write(out / "drums.wav", drum, sr)
    sf.write(out / "work/master.wav", wave + drum, sr)
    track = dict(
        kind="song",
        source=dict(duration=2, title="Notes"),
        stems=dict(files={"other": "other.wav", "drums": "drums.wav"}),
        rhythm=dict(bpm=120),
        bars=[dict(t0=0, t1=2, beats=4)],
        sections=[dict(start=0, end=2, label="chorus")],
    )
    rebuild.capture(track, out, out / "rebuild")
    playable.write(track, out)
    return track, out


def test_piano_roll_and_midi_agree_without_reference(song):
    _, out = song
    folder = out / "playable"
    xml = ET.parse(folder / "playable.mmp")
    assert not xml.findall(".//sampletco")
    tracks = xml.findall(".//track")
    assert [row.get("name") for row in tracks] == ["Lead", "Drums"]
    midi = mido.MidiFile(folder / "playable.mid")
    for row, mt in zip(tracks, midi.tracks[1:], strict=True):
        assert row.get("type") == "0" and row.get("muted") == "0"
        font = Path(row.find(".//sf2player").get("src"))
        assert font.is_file() and font.parent == folder / "presets"
        notes = [
            (int(p.get("pos")) + int(n.get("pos")), int(n.get("key")) + 12, int(n.get("len")))
            for p in row.findall("pattern")
            for n in p.findall("note")
        ]
        tick = 0
        on = {}
        melody = []
        for m in mt:
            tick += m.time
            if m.type == "note_on":
                on[m.note] = tick
            if m.type == "note_off":
                a = on.pop(m.note)
                melody.append((a // 10, m.note, (tick - a) // 10))
        assert notes == melody
        if row.get("name") == "Lead":
            assert [k for _, k, _ in notes] == [69, 72, 69, 72]
    for key, engine in [("Lead", "sf2player"), ("Lead Keys", "sf2player"), ("Lead Synth", "tripleoscillator")]:
        preset = ET.parse(folder / "presets" / (key + ".xpf"))
        assert preset.getroot().get("type") == "instrumenttracksettings"
        assert preset.find(".//instrument").get("name") == engine
        assert not preset.findall(".//note")
    assert sf.info(folder / "presets/Lead cycle.wav").frames == 2048


def test_preset_song_is_editable_and_includes_every_patch(song):
    _, out = song
    folder = out / "playable"
    xml = ET.parse(folder / "try-presets.mmp")
    presets = {p.stem for p in (folder / "presets").glob("*.xpf")}
    assert {t.get("name") for t in xml.findall(".//track")} == presets
    assert not xml.findall(".//sampletco")
    patterns = xml.findall(".//pattern")
    assert [int(p.get("pos")) for p in patterns] == list(range(0, 384 * len(presets), 384))
    assert all(len(p.findall("note")) == 8 for p in patterns)
    assert len({tuple(n.get("key") for n in p.findall("note")) for p in patterns[:3]}) == 1
    assert xml.find(".//tripleoscillator") is not None


@pytest.mark.parametrize(
    "path", ["playable.mmp", "try-presets.mmp", "presets/Lead.sf2", "presets/Lead Synth.xpf", "playable.mid"]
)
def test_refuses_to_replace_user_edits(song, path):
    track, out = song
    folder = out / "playable"
    assert playable.write(track, out)["project"] == str(folder / "playable.mmp")
    (folder / path).write_bytes(b"Edited")
    with pytest.raises(ValueError, match="edited"):
        playable.write(track, out)
    assert (folder / path).read_bytes() == b"Edited"


def test_eq_does_not_inject_the_reference():
    x = np.zeros((44100, 2), "f")
    target = np.random.default_rng(7).normal(size=x.shape).astype("f")
    parts = {"silent": x, "other": target * 0.5}
    balance.refine(parts, target)
    assert not np.any(parts["silent"])
    assert np.isfinite(parts["other"]).all()


def test_attack_detection_and_octave():
    sr = voices.RATE
    t = np.arange(sr) / sr
    x = np.where(t % 0.25 < 0.095, 0.2 * np.sin(2 * np.pi * 440 * t), 0)
    y = np.column_stack((x, x)).astype("f")
    from rea_audio.dsynth import performance

    bank = performance.analyze(y)
    events = voices.events(y, bank, [0, 0.5, 1], [0, 48, 96], "other")
    assert [e.tick for e in events] == [0, 24, 48, 72]
    assert all(e.key == 69 for e in events)


@pytest.mark.skipif(li.lmms_exe() is None, reason="LMMS is optional")
def test_new_pitch_from_the_same_preset_after_source_is_removed(song, tmp_path):
    _, out = song
    folder = out / "playable"
    doc = read_json(folder / "song.json")
    # Keep only the portable instrument folder, project and numeric score available.
    for rel in ["work", "rebuild", "other.wav", "drums.wav"]:
        (out / rel).rename(tmp_path / rel)
    parts = doc["parts"]
    parts.pop("drums")
    notes = parts["other"]["notes"]
    for key in (69, 74):
        notes[0] = [0, 38, key, 63]
        playable.project(folder, doc, "test")
        p = li.render_mix(folder / "test.mmp", tmp_path / f"{key}.wav")
        assert p and li.clip_stats(p)["clipped"] == 0
        x, s = sf.read(p)
        y = x[round(0.08 * s) : round(0.34 * s)].mean(1)
        assert np.std(y) > 0.01
        peak = np.argmax(abs(np.fft.rfft(y * np.hanning(len(y)), s)))
        assert peak == pytest.approx(440 * 2 ** ((key - 69) / 12), rel=0.025)
