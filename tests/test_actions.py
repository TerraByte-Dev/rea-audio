"""CPU tests for open sound maps, exports, model interchange and agent discovery."""

import json
import sys

import numpy as np
import pytest
import soundfile as sf

from conftest import needs_ffmpeg
from rea_audio import cli, config, setup, soundmap, voice


def tone(key=440, length=1, rate=22050):
    return (
        0.3 * np.sin(2 * np.pi * key * np.arange(round(length * rate)) / rate)
    ).astype("f")


def test_tools_catalog_uses_live_flags(capsys):
    assert cli.main(["tools"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert {
        "voice",
        "voice-bank",
        "cut",
        "map",
        "neighbors",
        "trace",
        "restore",
        "chain",
    } <= doc["commands"].keys()
    assert "finalize" not in doc["commands"]
    cli.main(["tools", "voice"])
    detail = json.loads(capsys.readouterr().out)
    assert {"one_of": ["reference", "bank"], "required": True} in detail["groups"]
    cli.main(["tools", "chain"])
    assert "apply" in capsys.readouterr().out


def test_acoustic_search_survives_gain_change_and_silence(scratch, monkeypatch):
    a, b = scratch / "one.wav", scratch / "two.wav"
    waves = {
        a: np.r_[tone(), np.zeros(22050), tone(880)],
        b: np.r_[tone(150), tone() * 0.19],
    }
    for f in waves:
        f.touch()
    monkeypatch.setattr(soundmap, "decode", lambda path, **kwargs: waves[path])
    folder = scratch / "index"
    doc = soundmap.write([a, b], folder, 1, False)
    assert doc["regions"] == 4 and not (folder / "Map.html").exists()
    hits = soundmap.neighbors(folder, at=0.4, source=0, other=True)["matches"]
    assert hits[0]["id"] == 3 and hits[0]["cosine"] > 0.9999
    assert hits[1]["source"] == 1 and hits[1]["cosine"] < 0.9
    assert len((folder / "regions.csv").read_text().splitlines()) == 5
    with pytest.raises(ValueError, match="No region"):
        soundmap.neighbors(folder, at=1.3)
    with pytest.raises(ValueError, match="new folder"):
        soundmap.write([a], folder)


def test_sound_map_short_constant_file(scratch, monkeypatch):
    a = scratch / "shot.wav"
    a.touch()
    monkeypatch.setattr(soundmap, "decode", lambda *args, **kwargs: tone(length=0.1))
    doc = soundmap.write([a], scratch / "shot", 0.1)
    assert doc["regions"] == 1 and "UklG" in (scratch / "shot/Map.html").read_text(
        encoding="utf8"
    )
    assert soundmap.neighbors(scratch / "shot", like=0)["matches"] == []
    with pytest.raises(ValueError):
        soundmap.write([a], scratch / "invalid", 0)


@needs_ffmpeg
def test_cut_keeps_channels_and_native_sample_rate(scratch):
    src, dest = scratch / "a.wav", scratch / "b.flac"
    x = tone(rate=48000)
    sf.write(src, np.stack((x, -x), axis=1), 48000)
    soundmap.cut(src, dest, 0.2, 0.7)
    y, sr = sf.read(dest)
    assert sr == 48000 and y.shape == (24000, 2)
    assert np.allclose(y[:, 0], x[9600:33600], atol=4e-5)
    with pytest.raises(ValueError, match="new destination"):
        soundmap.cut(src, dest)
    with pytest.raises(ValueError, match="increasing"):
        soundmap.cut(src, scratch / "bad.wav", 1, 0.8)


def _runner(py, args, work, label):
    job = json.loads((work / "job.json").read_text())
    if job["references"]:
        n = sum(
            (len(np.load(work / f"ref-{i}.npy")) + 319) // 320
            for i in range(job["references"])
        )
        features = np.ones((n, 1024), dtype="f")
        np.save(work / "features.npy", features)
    else:
        assert np.load(job["bank"], allow_pickle=False).shape == (300, 1024)
    if job["convert"]:
        speech = np.load(work / "performance.npy")
        for i, amount in enumerate(job["strengths"]):
            np.save(work / f"converted-{i}.npy", speech * (1 - amount * 0.5))
        ids = np.tile(np.arange(4), ((len(speech) + 319) // 320, 1))
        np.savez(work / "neighbors.npz", indices=ids, cosine=np.ones_like(ids))
        (work / "device.txt").write_text("test")


def test_bank_then_new_take_and_checksum(scratch, monkeypatch):
    monkeypatch.setattr(voice, "run_model", _runner)
    monkeypatch.setattr(config, "TORCH_PY", type(scratch)(sys.executable))
    monkeypatch.setattr(setup, "VOICE_FILES", ())
    monkeypatch.setattr(voice, "decode", lambda path, **kw: tone(440, 3, 16000))
    path = scratch / "input.wav"
    path.touch()
    bank = scratch / "bank"
    meta = voice.write(bank, references=[path, path])
    assert meta["references"][1]["first_frame"] == 150
    assert np.asarray(voice._projection(bank)).shape == (300, 2)
    assert set(p.name for p in bank.iterdir()) == {"bank.json", "features.npy"}
    dest = scratch / "take"
    doc = voice.write(dest, bank=bank, performance=path, strengths=(1.0, 0.5))
    assert doc["samples"] == 48000 and len(doc["takes"]) == 2
    assert "UklG" in (dest / "Voice.html").read_text(encoding="utf8")
    assert (dest / "Take 2.wav").is_file()
    assert not (dest / "Bank").exists()
    one = scratch / "direct"
    voice.write(one, performance=path, references=[path, path])
    assert voice.read_bank(one / "Bank") == meta
    (bank / "features.npy").write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        voice.write(scratch / "bad", bank=bank, performance=path)
    assert not (scratch / "bad").exists()


def test_invalid_strength_and_reference(scratch, monkeypatch):
    a = scratch / "recording.wav"
    a.touch()
    for values in [(1.2,), (0.5, 0.5), (float("nan"),)]:
        with pytest.raises(ValueError, match="strength"):
            voice.write(
                scratch / "out", references=[a], performance=a, strengths=values
            )
    monkeypatch.setattr(voice, "decode", lambda *args, **kw: np.zeros(32000))
    with pytest.raises(ValueError, match="usable"):
        voice.write(scratch / "out", references=[a])
    monkeypatch.setattr(voice, "decode", lambda *args, **kw: tone(220, 2, 16000))
    with pytest.raises(ValueError, match="five"):
        voice.write(scratch / "out", references=[a])
    assert not (scratch / "out").exists()


def test_curve_tracks_midpoints_and_rejects_bad_input(scratch):
    p = scratch / "curve.json"
    p.write_text("[[0,0],[0.1,1]]")
    _, weights = voice._curve(p, 16000)
    assert len(weights) == 50
    assert np.allclose(weights[:6], [0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
    for value in ("null", "[]", "[[0, 2]]", "[[1, 1], [0, 0]]", "[[0, 0], [2, 1]]"):
        p.write_text(value)
        with pytest.raises(ValueError):
            voice._curve(p, 16000)


def test_optional_voice_setup_and_failure(scratch, monkeypatch):
    assert "voice" not in [s.key for s in setup.select([], [], [])]
    assert setup.select(["voice"], [], [])[0].needs == ("torch",)
    assert all(len(digest) == 64 for _, _, _, digest in setup.VOICE_FILES)
    monkeypatch.setattr(config, "MODELS", scratch)
    a = scratch / "test.wav"
    a.touch()
    monkeypatch.setattr(voice, "decode", lambda *args, **kw: tone(220, 6, 16000))
    with pytest.raises(ValueError, match="setup --only torch,voice"):
        voice.write(scratch / "unavailable", references=[a])
    assert not (scratch / "unavailable").exists()
