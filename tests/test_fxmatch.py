"""rea-audio fxmatch: a known chain (compressor, EQ, reverb, saturation) on a dynamic source, then read back."""

import json
import math

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

from rea_audio import fxmatch
from rea_audio.util import SR


def source(seed=0, d=20.0):
    """A sung-like harmonic line in phrases from -30 to -3 dB, with noise hits every half second."""
    rng = np.random.default_rng(seed)
    n = int(d * SR)
    f0 = 180 * 2 ** np.cumsum(rng.normal(0, 0.0004, n))
    ph = 2 * np.pi * np.cumsum(f0) / SR
    tone = sum(np.sin(k * ph) / k for k in range(1, 12))
    env = np.zeros(n)
    i = 0
    while i < n:
        length = int(rng.uniform(0.12, 0.6) * SR)
        e = (np.hanning(length) ** 0.5 * 10 ** (rng.uniform(-30, -3) / 20))[: n - i]
        env[i:i + len(e)] += e
        i += length + int(rng.uniform(0.02, 0.3) * SR)
    y = 0.4 * tone * env
    for h in np.arange(0.25, d, 0.5):
        j = int(h * SR)
        m = min(int(0.05 * SR), n - j)
        y[j:j + m] += 10 ** (rng.uniform(-20, -4) / 20) * rng.standard_normal(m) * np.exp(-np.arange(m) / SR * 80)
    return y


def compress(x, t=-20.0, ratio=4.0, att=5.0, rel=100.0, makeup=4.0):
    """A sample-rate compressor (1 ms RMS detector, dB-domain ballistics): not the estimator's own frame model."""
    a = math.exp(-1 / (SR * 0.001))
    lvl = 10 * np.log10(signal.lfilter([1 - a], [1, -a], x ** 2) + 1e-12)
    gs = np.where(lvl > t, (1 / ratio - 1) * (lvl - t), 0.0)
    g = fxmatch._ballistics(gs, math.exp(-1 / (SR * att / 1000)), math.exp(-1 / (SR * rel / 1000))) + makeup
    return x * 10 ** (g / 20)


def peak_eq(x, f=3000.0, gain=6.0, q=1.0):
    big_a = 10 ** (gain / 40)
    w = 2 * np.pi * f / SR
    al = np.sin(w) / (2 * q)
    return signal.lfilter([1 + al * big_a, -2 * np.cos(w), 1 - al * big_a], [1 + al / big_a, -2 * np.cos(w), 1 - al / big_a], x)


def room(rt=1.2, pre_ms=25.0, wet_db=-10.0, dur=2.5):
    rng = np.random.default_rng(1)
    n = int(dur * SR)
    h = np.zeros(n)
    h[0] = 1.0
    p = int(pre_ms / 1000 * SR)
    tail = rng.standard_normal(n - p) * np.exp(-6.91 * np.arange(n - p) / SR / rt)
    h[p:] += tail * math.sqrt(10 ** (wet_db / 10) / np.sum(tail ** 2))
    return h


def chain(x, sat=0.0):
    y = compress(x)
    if sat:
        y = np.tanh(sat * y) / sat
    y = peak_eq(y)
    return signal.fftconvolve(y, room())[: len(y)]


@pytest.fixture(scope="module")
def fitted():
    x = source(0)
    return x, fxmatch.estimate(x, chain(x))


def test_compressor_settings_come_back(fitted):
    c = fitted[1]["compressor"]
    assert c["present"]
    assert c["threshold_db"] == pytest.approx(-20, abs=2)
    assert 3 <= c["ratio"] <= 6
    assert 1 <= c["attack_ms"] <= 30 and 60 <= c["release_ms"] <= 200


def test_eq_and_reverb_come_back(fitted):
    ch = fitted[1]
    hz, db = np.array(ch["eq"]["hz"]), np.array(ch["eq"]["db"], float)
    ref = np.median(db[(hz >= 200) & (hz <= 1000)])
    assert hz[np.argmax(db)] == pytest.approx(3000, rel=0.15)
    assert db.max() - ref == pytest.approx(6, abs=1.5)
    r = ch["reverb"]
    assert r["present"]
    assert r["rt60_s"] == pytest.approx(1.2, rel=0.15)
    assert r["predelay_ms"] == pytest.approx(25, abs=3)
    assert r["wet_db"] == pytest.approx(-10, abs=1.5)
    assert not ch["saturation"]["present"]


def test_the_model_explains_the_take_and_carries_to_new_audio(fitted):
    ch = fitted[1]
    assert ch["fit_db"] <= -20
    assert ch["fit_db"] < ch["fit_linear_only_db"] - 5             # the compressor is doing real work
    z = source(7)
    assert fxmatch._resid_db(chain(z), fxmatch.render(z, ch)) <= -18


def test_saturation_is_found_when_it_is_there():
    x = source(0)
    ch = fxmatch.estimate(x, chain(x, sat=3.0))
    assert ch["saturation"]["present"] and ch["saturation"]["thd_percent_at_peak"] > 5
    assert ch["fit_db"] <= -18


def test_a_plain_gain_is_only_a_gain():
    x = source(2, d=10)
    ch = fxmatch.estimate(x, 0.5 * x)
    assert not ch["compressor"]["present"] and not ch["reverb"]["present"] and not ch["saturation"]["present"]
    assert ch["compressor"]["makeup_db"] == pytest.approx(-6.02, abs=0.1)
    assert ch["fit_db"] < -40
    assert any("No compression" in w for w in fxmatch.words(ch))


def test_cli_writes_the_package_and_applies_it(tmp_path):
    from rea_audio.cli import main
    x = source(0, d=12)
    y = np.concatenate([np.zeros(300), chain(x)])[: len(x)]         # the processed file lags by 300 samples
    sf.write(tmp_path / "dry.wav", x.astype(np.float32), SR)
    sf.write(tmp_path / "wet.wav", y.astype(np.float32), SR)
    sf.write(tmp_path / "new.wav", source(5, d=6).astype(np.float32), SR)
    assert main(["fxmatch", str(tmp_path / "dry.wav"), str(tmp_path / "wet.wav"), "--apply", str(tmp_path / "new.wav"),
                 "-o", str(tmp_path / "fx")]) == 0
    out = tmp_path / "fx"
    info = json.loads((out / "fx.json").read_text())
    assert info["format"] == "audio-fxmatch/1" and info["alignment_samples"] == 300
    assert info["fit_db"] <= -18 and info["applied"]["file"] == "new.wav"
    for f in ("Model.wav", "Residual.wav", "IR.wav", "Applied.wav", "FX.md"):
        assert (out / f).is_file()
    assert sf.info(out / "Applied.wav").frames == 6 * SR
    md = (out / "FX.md").read_text()
    assert "Compressor:" in md and "Reverb:" in md and "Fit:" in md


def test_stereo_dry_and_a_mono_dry_into_a_stereo_reverb():
    x = source(0, d=15)
    xs = np.stack([x, 0.8 * x + 0.01 * source(3, d=15)], 1)
    ys = np.stack([peak_eq(compress(xs[:, 0])), peak_eq(compress(xs[:, 1]))], 1)
    ch = fxmatch.estimate(xs, ys)
    assert ch["compressor"]["present"] and ch["fit_db"] <= -18
    y = peak_eq(compress(x))
    h_r = room()
    h_r[1:] = np.roll(h_r[1:], 37)
    wet = np.stack([signal.fftconvolve(y, room())[: len(y)], signal.fftconvolve(y, h_r)[: len(y)]], 1)
    ch = fxmatch.estimate(x, wet)
    assert ch["reverb"]["rt60_s"] == pytest.approx(1.2, rel=0.15) and ch["fit_db"] <= -18
    assert ch["width"]["dry_side_db"] is None and ch["width"]["wet_side_db"] > -30
