"""One-source sampler tests, with known waveforms and the licensed release fixture."""

import base64
import io
import json
import zipfile
from pathlib import Path

import mido
import numpy as np
import pytest
import soundfile as sf

from conftest import needs_ffmpeg
from rea_audio import cli, flip

RATE = flip.RATE
EXAMPLE = Path(__file__).parents[1] / "examples/one-meow/meow.mp3"


def tone(hz=440):
    return 0.5 * np.sin(np.arange(RATE) * 2 * np.pi * hz / RATE)


@pytest.mark.parametrize("freq", [110, 440, 930])
def test_pitch_and_evidence(freq):
    a = tone(freq)
    doc = flip.analyze(a)
    assert doc["pitch_hz_estimate"] == pytest.approx(freq, rel=0.008)
    assert doc["periodicity"] > 0.97
    for start, end in doc["regions"].values():
        assert 0 <= start < end <= len(a)
    start, end = doc["regions"]["cycle"]
    assert end - start == pytest.approx(RATE / freq, abs=1)
    np.testing.assert_allclose(
        flip.Sampler(a, doc).table, flip.Sampler(a * 0.2, doc).table, atol=1.0e-6
    )


@pytest.mark.parametrize("idx", [0, 8615, -1])
def test_unvoiced_sparse_sound_has_no_pitch_claim_or_empty_instruments(idx):
    x = np.zeros(16507)
    x[idx] = 1
    doc = flip.analyze(x)
    assert doc["pitch_hz_estimate"] is None
    sampler = flip.Sampler(x, doc)
    for role, key in flip.ROOTS.items():
        y = sampler.note(role, key, 0.2)
        assert y.std() > 0.0001, role
        assert np.allclose(y[[0, -1]], 0.0)


@pytest.mark.parametrize(
    "x", [np.ones(RATE), np.zeros(1200), np.full(RATE, np.nan), np.zeros(13 * RATE)]
)
def test_invalid_audio(x):
    with pytest.raises(ValueError):
        flip.analyze(x)


def test_midi_tempo_and_unmatched_notes():
    m = mido.MidiFile(ticks_per_beat=100)
    tr = m.add_track("keys")
    tr.append(mido.Message("note_on", time=100, note=72, velocity=115))
    tr.append(mido.MetaMessage("set_tempo", time=100, tempo=250000))
    with pytest.raises(ValueError, match="complete"):
        flip.read_score(m)
    tr.append(mido.Message("note_on", time=100, note=72, velocity=0))
    events, length = flip.read_score(m)
    assert events == [
        dict(role="keys", start=RATE // 2, end=60000, key=72, velocity=115)
    ]
    assert length == 60000
    tr.name = "grand piano"
    with pytest.raises(ValueError, match="Name each"):
        flip.read_score(m)


def test_demo_midi_duration_and_source():
    events, n = flip.read_score(flip.score())
    assert n == int(22.5 * RATE)
    assert len(events) == 388
    assert {e["role"] for e in events} == set(flip.LAYERS)
    for tempo in (70, 180):
        assert flip.read_score(flip.score(tempo))[1] == pytest.approx(
            48 * 60 / tempo * RATE, abs=2
        )


@needs_ffmpeg
def test_release_example_and_sum(scratch):
    dest = scratch / "show"
    result = flip.write(EXAMPLE, dest, player=False)
    assert result["notes"] == 388
    assert not (dest / "Play.html").exists()
    doc = json.loads((dest / "flip.json").read_text())
    assert doc["samples"] == 84000
    a, b = doc["regions"]["cycle"]
    assert b - a == 80
    stems = {
        r: sf.read(dest / "Stems" / f"{r}.wav", dtype="float32")[0] for r in flip.LAYERS
    }
    mix, sr = sf.read(dest / "Mix.wav", dtype="float32")
    assert sr == RATE and abs(mix).max() < 0.87
    assert np.array_equal(mix, sum(stems.values()))
    start, end = 90000, 180000
    assert np.array_equal(mix[start:end], stems["source"][start:end])
    assert all(s.std() > 0.001 for s in stems.values())
    midi = mido.MidiFile(dest / "Score.mid")
    assert flip.read_score(midi)[0] == doc["events"]
    for role in flip.ROLES:
        assert f"sample={role}.wav" in (dest / "Kit" / f"{role}.sfz").read_text()
        assert sf.info(dest / "Kit" / f"{role}.wav").samplerate == RATE
    with pytest.raises(ValueError, match="new folder"):
        flip.write(EXAMPLE, dest)


@needs_ffmpeg
def test_custom_score_cli_and_fresh_sound(scratch, capsys):
    src = scratch / "source.wav"
    sf.write(src, tone(), RATE)
    score = scratch / "part.mid"
    midi = mido.MidiFile()
    tr = midi.add_track("bass")
    tr.append(mido.Message("note_on", note=42, velocity=121))
    tr.append(mido.Message("note_off", note=42, time=480))
    midi.save(score)
    dest = scratch / "band"
    cli.main(["flip", str(src), "--score", str(score), "-o", str(dest)])
    assert json.loads(capsys.readouterr().out)["notes"] == 1
    page = (dest / "Play.html").read_text(encoding="utf8")
    assert "__DATA__" not in page and str(src) not in page and "AudioContext" in page
    payload = json.loads(page.split("const data=", 1)[1].split(";\n", 1)[0])
    assert base64.b64decode(payload["dry"]) == (dest / "Source.wav").read_bytes()
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload["download"]))) as kit:
        assert len(kit.namelist()) == 14
        for item in kit.namelist():
            assert kit.read(item) == (dest / item).read_bytes()
    assert sf.info(dest / "Mix.wav").frames == 24000
    assert sf.read(dest / "Stems/bass.wav")[0].std() > 0.01
    assert not np.any(sf.read(dest / "Stems/kick.wav")[0])
    cli.main(["tools", "flip"])
    assert {"one_of": ["score", "bpm"], "required": False} in json.loads(
        capsys.readouterr().out
    )["groups"]
