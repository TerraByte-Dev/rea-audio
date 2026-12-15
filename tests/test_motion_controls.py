"""Sound clock tests. No graphics hardware required."""

import hashlib
import json

import numpy as np
import pytest
import soundfile as sf

from conftest import needs_ffmpeg
from rea_audio import cli, motion


def test_stereo_and_frequency():
    t = np.arange(48000) / 48000
    x = 0.2 * np.sin(2 * np.pi * 831 * t)
    rows = np.array(motion.controls(np.stack((x, -x), axis=1), 30, []))
    assert rows.shape == (30, 6)
    assert abs(rows[12, 4] - 831) < 6 and rows[12, 0] > 0.95
    assert np.all((rows[:, [0, 1, 2, 3, 5]] >= 0) & (rows[:, [0, 1, 2, 3, 5]] <= 1))


@needs_ffmpeg
def test_cues_follow_frame_clock(scratch):
    x = np.zeros(48001)
    x[12000:12480] = np.sin(2 * np.pi * np.arange(480) * 800 / 48000) * 0.4
    src = scratch / "hit.wav"
    sf.write(src, x, 48000)
    dest = scratch / "out"
    cli.main(["motion", str(src), "--fps", "60", "-o", str(dest)])
    data = json.loads((dest / "Motion.json").read_text())
    assert data["frames"] == len(data["values"]) == 61
    assert data["events"][0]["frame"] == 15
    assert data["sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
    assert (dest / "Cues.vtt").exists() and (dest / "Triggers.mid").exists()
    with pytest.raises(FileExistsError):
        motion.write(src, dest, 60)
