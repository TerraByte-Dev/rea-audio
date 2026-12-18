"""rea-audio model: a synthetic solo whose timbre depends on loudness and register, learned and proven."""

import json

import numpy as np
import pretty_midi
import pytest
import soundfile as sf

from rea_audio import instrument_model as im
from rea_audio.cli import main
from rea_audio.util import SR


def solo(seconds=12.0, seed=0, vib_hz=5.5, room=True):
    """Legato notes C4-C6; louder = brighter, higher = darker; 5.5 Hz vibrato; band-limited breath; a short room."""
    from scipy import signal

    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    f0, loud = np.zeros(n), np.zeros(n)
    pos = 0
    while pos < n - int(0.15 * SR):
        d = min(int(rng.uniform(0.3, 0.8) * SR), n - pos)
        env = np.ones(d)
        a, r = int(0.04 * SR), min(int(0.05 * SR), d // 3)
        env[:a] = np.linspace(0, 1, a)
        env[-r:] = np.linspace(1, 0, r)
        f0[pos:pos + d] = 440 * 2 ** ((rng.integers(60, 85) - 69) / 12)
        loud[pos:pos + d] = env * rng.uniform(0.3, 1.0)
        pos += d + int(rng.uniform(0, 0.08) * SR)
    fi = f0 * (1 + 0.006 * np.sin(2 * np.pi * vib_hz * t))
    ph = 2 * np.pi * np.cumsum(fi) / SR
    reg = np.clip(np.log2(np.maximum(fi, 1) / 261.6), 0, 2)
    y = np.zeros(n)
    for k in range(1, 25):
        y += 10 ** (-6 * (k - 1) * (1.4 - 0.6 * loud) * (1 + 0.3 * reg) / 20) * (fi * k < 18000) * np.sin(k * ph)
    y *= loud
    sos = signal.butter(2, [2000, 9000], "band", fs=SR, output="sos")
    y += signal.sosfilt(sos, rng.standard_normal(n) * 0.03 * loud)
    if room:
        ir = rng.standard_normal(int(0.5 * SR)) * np.exp(-6.9 * np.arange(int(0.5 * SR)) / SR / 0.4) * 0.15
        ir[0] = 1
        y = signal.fftconvolve(y, ir)[:n]
    y += rng.standard_normal(n) * 1e-3
    return 0.5 * y / np.abs(y).max(), f0


def test_analyse_reads_pitch_and_harmonics():
    t = np.arange(2 * SR) / SR
    x = 0.5 * np.sin(2 * np.pi * 330 * t) + 0.25 * np.sin(2 * np.pi * 660 * t) + 0.05 * np.sin(2 * np.pi * 990 * t)
    lanes = im.analyse(x)
    v = lanes["voiced"] > 0.5
    assert v.mean() > 0.8
    cents = 1200 * np.log2(lanes["f0"][v] / 330)
    assert np.median(np.abs(cents)) < 2
    a = np.median(lanes["amps"][v, :3], 0)
    assert np.allclose(20 * np.log10(a / a[0]), [0, -6.02, -20.0], atol=1.0)


def test_model_learns_the_instrument_and_proves_it():
    x, _ = solo()
    r = im.model(x)
    pr = r["proof"]
    assert pr["pitch_error_cents"] < 10 and pr["pitch_slips_pct"] < 5
    assert pr["loudness_error_db"] < 3
    m = pr["mrstft"]
    assert m["copy"] < m["sawtooth"] and m["model"] < m["sawtooth"]
    h = pr["held_out"]
    assert h["model_70"] < h["sawtooth"] * 0.7          # unseen notes: well past a sawtooth
    assert h["model_70"] < h["model_all"] * 1.25        # and close to what it gets when it has seen them
    v = r["patch"]["vibrato"]
    assert v["present"] and abs(v["rate_hz"] - 5.5) < 0.5
    assert pr["residual_db"] < -6


def test_tables_follow_loudness():
    x, _ = solo(seed=3, room=False)
    p = im.fit(im.analyse(x))
    H = np.array(p["harmonics_db"])                     # [register, loudness, harmonic], dB re loudness
    mid = H.shape[0] // 2
    # louder is brighter: the 5th harmonic sits closer to the 1st in the loudest bin than in the quietest
    tilt = H[mid, :, 4] - H[mid, :, 0]
    assert tilt[-1] > tilt[0] + 3


def test_cli_writes_the_package(tmp_path):
    x, _ = solo(seconds=8.0, seed=1)
    src = tmp_path / "solo.wav"
    sf.write(src, np.stack([x, x], 1).astype(np.float32), SR)
    out = tmp_path / "m"
    assert main(["model", str(src), "--range", "200-2500", "-o", str(out)]) == 0
    for f in ("MODEL.md", "proof.json", "instrument/patch.json", "performance/Notes.mid", "performance/lanes.csv",
              "render/Dry.wav", "render/Copy.wav", "residual/Residual.wav", "residual/Noise.wav"):
        assert (out / f).is_file(), f
    proof = json.loads((out / "proof.json").read_text())
    assert proof["format"] == "audio-model/1"
    midi = pretty_midi.PrettyMIDI(str(out / "performance" / "Notes.mid"))
    notes = midi.instruments[0].notes
    assert 8 <= len(notes) <= 30
    assert all(55 <= nt.pitch <= 90 for nt in notes)
    with pytest.raises(SystemExit):
        main(["model", str(src), "--range", "high", "-o", str(tmp_path / "bad")])


def test_noise_is_refused(tmp_path):
    x = np.random.default_rng(0).standard_normal(4 * SR) * 0.1
    with pytest.raises(ValueError):
        im.model(x)
