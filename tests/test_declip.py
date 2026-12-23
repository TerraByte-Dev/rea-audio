"""declip puts back what was cut off, and leaves every other sample alone."""

import json

import numpy as np
import pytest
import soundfile as sf

from rea_audio import cli, declip, qc
from rea_audio.util import decode_native

SR = 44100


def _tone(seconds=3.0, sr=SR, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    y = sum(rng.uniform(0.3, 1) * np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) for f in (196, 247, 294, 392, 587, 880))
    y = y * (0.55 + 0.45 * np.sin(2 * np.pi * 0.8 * t)) + 0.01 * rng.standard_normal(len(t))
    return y / np.abs(y).max()


def _sdr(ref, est):
    return 10 * np.log10(np.sum(ref ** 2) / np.sum((ref - est) ** 2))


@pytest.mark.parametrize("ceiling", [1.0, 0.6], ids=["full-scale", "turned-down"])
def test_peaks_come_back(ceiling):
    x = 1.5 * _tone()
    y = np.clip(x, -1, 1) * ceiling
    lost = np.abs(x) > 1
    z, info = declip.restore(y, SR)
    assert info["clipped_samples"] == pytest.approx(lost.sum(), rel=0.02)
    assert _sdr(x[lost], z[lost] / ceiling) > _sdr(x[lost], y[lost] / ceiling) + 15
    changed = z != y
    assert np.all(np.abs(y[changed]) >= ceiling * (1 - 6e-4))          # nothing below the ceiling moved
    assert np.all(np.abs(z[lost]) >= np.abs(y[lost]) - 1e-9)


def test_nothing_to_do_and_a_named_threshold():
    y = 0.8 * _tone()
    z, info = declip.restore(y, SR)
    assert info["clipped_samples"] == 0 and np.array_equal(z, y)
    soft = np.where(np.abs(y) > 0.5, np.sign(y) * (0.5 + 0.02 * np.tanh(10 * (np.abs(y) - 0.5))), y)
    z, info = declip.restore(soft, SR, 20 * np.log10(0.5))
    lost = np.abs(y) > 0.5
    assert info["clipped_samples"] > 0 and _sdr(y[lost], z[lost]) > _sdr(y[lost], soft[lost]) + 8


@pytest.mark.parametrize("sr,ch", [(44100, 1), (48000, 2), (96000, 1)])
def test_the_command(tmp_path, sr, ch):
    y = np.stack([np.clip((1.4 + 0.3 * c) * _tone(2.0, sr, c), -1, 1) for c in range(ch)], 1)
    src = tmp_path / "hot.wav"
    sf.write(src, y, sr, subtype="PCM_24")
    out = tmp_path / "out"
    assert cli.main(["declip", str(src), "-o", str(out)]) in (0, None)
    a, _ = decode_native(src)
    b, rate = sf.read(out / "Declipped.wav", dtype="float32", always_2d=True)
    assert rate == sr and b.shape == a.shape and np.abs(b).max() > 1
    assert np.array_equal(a[np.abs(a) < 0.99], b[np.abs(a) < 0.99])
    info = json.loads((out / "declip.json").read_text())
    assert info["peak_dbfs"] > 0 and any("turn it down" in w for w in info["warnings"])
    assert not len(qc.clipping(b[:, 0]))
    assert (out / "Listen.html").exists() and "# Declip" in (out / "DECLIP.md").read_text()
    assert cli.main(["declip", str(src), "--fit", "-o", str(tmp_path / "fit")]) in (0, None)
    assert np.abs(sf.read(tmp_path / "fit/Declipped.wav")[0]).max() == pytest.approx(10 ** (-1 / 20), abs=1e-3)
