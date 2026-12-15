"""The restoration pass must preserve uncorrupted audio and expose the residual."""

import json

import numpy as np
import pytest
import soundfile as sf

from rea_audio import restore
from rea_audio.cli import main


@pytest.mark.parametrize("freq", [50, 60])
def test_restore_stereo_with_known_faults_and_preserve_original(tmp_path, freq):
    rate = 32000
    t = np.arange(rate * 10 + 493) / rate
    music = np.column_stack([0.19 * np.sin(2 * np.pi * f * t) for f in [331, 512]]).astype("f")
    broken = music.copy()
    for n in [1, 2, 3]:
        broken[:, 0] += (0.019 / n) * np.cos(2 * np.pi * freq * n * t + n)
    broken[:, 0] += 0.012
    for i in range(1, 4):
        broken[16000 * i : 16000 * i + i, 0] += 0.65
    path = tmp_path / "input.wav"
    sf.write(path, broken, rate, subtype="FLOAT")
    destination = tmp_path / "new"
    assert main(["restore", str(path), "-o", str(destination)]) == 0
    details = json.loads((destination / "repairs.json").read_text())
    output, sr = sf.read(destination / "Restored.wav")
    removed, _ = sf.read(destination / "Removed.wav")
    assert sr == rate
    assert details["channels"][0]["hum_hz"] == [freq, 2 * freq, 3 * freq]
    assert details["channels"][0]["clicks"] == 3
    np.testing.assert_array_equal(output[:, 1], music[:, 1])
    np.testing.assert_array_equal(sf.read(path)[0], broken)
    np.testing.assert_allclose(output + removed, broken, atol=1e-7)
    assert np.std(output - music) < 0.0001
    with pytest.raises(ValueError, match="new folder"):
        restore.write(path, destination)


def test_single_sustained_bass_note_and_attacks_are_not_hum_or_clicks():
    t = np.arange(9 * 44100) / 44100
    tone = np.sin(2 * np.pi * 60 * t) * 0.2
    pluck = 0.5 * np.sin(2 * np.pi * 880 * t) * np.exp(-50 * (t % 0.5))
    y = np.column_stack([tone, pluck]).astype("f")
    clean, report = restore.repair(y, 44100)
    assert all(not c["hum_hz"] and not c["clicks"] for c in report)
    np.testing.assert_array_equal(clean, y)


def test_steady_hum_under_moving_music():
    rate = 16000
    t = np.arange(15 * rate) / rate
    rng = np.random.default_rng(4)
    # Phase varies from second to second even though the same nearby pitches recur.
    phases = np.repeat(rng.uniform(0, 2 * np.pi, 15), rate)
    clean = 0.004 * np.sin(2 * np.pi * 177 * t + phases)
    for freq in (60, 120, 180):
        clean += 0.015 * np.cos(2 * np.pi * freq * t)
    _, report = restore.repair(clean[:, None].astype("f"), rate)
    assert report[0]["hum_hz"] == [60, 120, 180]


def test_silence_short_clip_and_nonfinite_input():
    y = np.zeros((17, 1), dtype="f")
    assert np.array_equal(restore.repair(y, 48000)[0], y)
    with pytest.raises(ValueError):
        restore.repair(y + np.nan, 48000)
