"""rea-audio room: synthetic rooms with a known decay, read blind, from a dry take and from a sweep."""

import json

import numpy as np
import pytest
import soundfile as sf
from scipy import signal
from test_align import render

from rea_audio import room
from rea_audio.util import SR


def rir(rt60=0.8, hf_rt60=None, drr_gain=0.25, predelay_ms=8.0, seed=0):
    """A direct impulse, then exponentially decaying noise; above 2 kHz the tail can decay faster."""
    rng = np.random.default_rng(seed)
    n = int(max(rt60, hf_rt60 or 0) * 1.6 * SR)
    t = np.arange(n) / SR
    tail = rng.standard_normal(n) * np.exp(-6.91 * t / rt60)
    if hf_rt60:
        sos = signal.butter(4, 2000, "high", fs=SR, output="sos")
        hp = signal.sosfiltfilt(sos, tail)
        tail = tail - hp + signal.sosfiltfilt(sos, rng.standard_normal(n) * np.exp(-6.91 * t / hf_rt60))
    tail *= np.minimum(1, t / 0.001)
    d = int(predelay_ms / 1000 * SR)
    h = np.zeros(n + d)
    h[0] = 1.0
    h[d:] += drr_gain * tail / np.sqrt(np.sum(tail ** 2))
    return h


def speech(seed=0, d=40.0):
    """Phrases of 1-3 s of sung-like syllables with 0.4-1.5 s pauses."""
    rng = np.random.default_rng(seed)
    y = np.zeros(int(d * SR))
    t = 0.3
    while t < d - 3:
        length = rng.uniform(1.0, 3.0)
        syl = np.cumsum(rng.uniform(0.12, 0.3, 30))
        syl = syl[syl < length]
        seg = render(syl, rng.integers(50, 62, len(syl)), lambda u: u, length + 0.3, int(t * 10), 0.6)
        i = int(t * SR)
        y[i:i + len(seg)] += seg[: len(y) - i]
        t += length + rng.uniform(0.4, 1.5)
    return y


def wet(x, h, noise=1e-4, seed=0):
    return signal.fftconvolve(x, h)[: len(x)] + noise * np.random.default_rng(seed).standard_normal(len(x))


def test_ir_metrics_read_a_known_room():
    h = rir(0.8, hf_rt60=0.4)
    m = room.ir_metrics(h)
    assert m["rt60_s"] == pytest.approx(0.8, rel=0.06)                      # T_mid: 500 Hz and 1 kHz
    assert m["by_octave"]["500"]["rt60_s"] == pytest.approx(0.8, rel=0.1)
    assert m["rt60_broadband_s"] < 0.7                                      # the fast highs pull the sum down
    assert m["by_octave"]["4000"]["rt60_s"] == pytest.approx(0.4, rel=0.15)
    assert m["drr_db"] == pytest.approx(10 * np.log10(1 / 0.25 ** 2), abs=0.5)
    assert m["predelay_ms"] == pytest.approx(8.0, abs=2.5)
    assert m["c80_db"] > m["c50_db"]
    assert "darker at the top" in room.words(m["rt60_s"], m["by_octave"], m["drr_db"])


def test_a_sweep_recovers_the_room():
    h = rir(1.4, drr_gain=1.0)
    truth = room.ir_metrics(h)
    s = room.make_sweep()
    est = room.ir_metrics(room.estimate_ir(s, wet(s, h))[0])
    assert est["rt60_s"] == pytest.approx(truth["rt60_s"], rel=0.05)
    assert est["drr_db"] == pytest.approx(truth["drr_db"], abs=1.0)
    assert est["edt_s"] == pytest.approx(truth["edt_s"], rel=0.1)


def test_blind_reads_the_decay_from_the_recording_alone():
    h = rir(0.9, drr_gain=0.5, seed=3)
    truth = room.ir_metrics(h)["rt60_s"]
    b = room.blind(wet(speech(1), h))
    assert b["confidence"] in ("medium", "high")
    assert b["rt60_s"] == pytest.approx(truth, rel=0.25)
    drone = 0.2 * np.sin(2 * np.pi * 110 * np.arange(20 * SR) / SR)       # no pause, no free decay
    assert room.blind(drone)["rt60_s"] is None
    assert room.words(None, {}).startswith("Not enough free decays")


def test_room_tone_is_the_pauses_level_and_loops_seamlessly():
    rng = np.random.default_rng(0)
    x = speech(2, d=20) + 0.003 * rng.standard_normal(20 * SR)             # -50.5 dBFS of room noise
    tone, info = room.room_tone(x, 12.0)
    assert len(tone) == 12 * SR and info["how"] == "stitched" and info["pause_s"] > 2
    assert info["level_dbfs"] == pytest.approx(20 * np.log10(0.003), abs=1.5)
    env = 20 * np.log10(np.sqrt(np.convolve(tone ** 2, np.ones(441) / 441, "valid")) + 1e-12)
    assert env.max() - np.median(env) < 6                                    # no bumps or holes at the joins
    assert env.min() > np.median(env) - 6
    _, syn = room.room_tone(0.3 * np.sin(2 * np.pi * 220 * np.arange(5 * SR) / SR), 3.0)
    assert syn["how"] == "synthesized"


def test_room_command_with_a_dry_take_and_a_sweep(tmp_path):
    from rea_audio.cli import main
    h = rir(0.7, drr_gain=0.6, seed=5)
    x = speech(3, d=30)
    sf.write(tmp_path / "dry.wav", x.astype(np.float32), SR)
    sf.write(tmp_path / "room.wav", (np.r_[np.zeros(300), wet(x, h)][: len(x)]).astype(np.float32), SR)
    assert main(["room", str(tmp_path / "room.wav"), "--dry", str(tmp_path / "dry.wav"), "--tone-s", "5",
                 "-o", str(tmp_path / "r")]) == 0
    info = json.loads((tmp_path / "r" / "room.json").read_text())
    assert info["format"] == "audio-room/1"
    assert info["ir"]["rt60_s"] == pytest.approx(room.ir_metrics(h)["rt60_s"], rel=0.1)
    assert info["ir"]["fit_db"] < -15 and abs(info["ir"]["alignment_samples"]) in range(290, 311)
    ir, sr = sf.read(tmp_path / "r" / "IR.wav")
    assert sr == SR and np.abs(ir).max() == pytest.approx(10 ** (-1 / 20), abs=1e-3)
    assert sf.info(tmp_path / "r" / "RoomTone.wav").duration == pytest.approx(5, abs=0.01)
    md = (tmp_path / "r" / "ROOM.md").read_text()
    assert "RT60" in md and "IR.wav" in md
    assert main(["room", "--make-sweep", "-o", str(tmp_path / "sw")]) == 0
    assert sf.info(tmp_path / "sw" / "Sweep.wav").duration == pytest.approx(10, abs=0.01)
    with pytest.raises(SystemExit, match="--make-sweep"):
        main(["room", "-o", str(tmp_path / "none")])


def test_a_noisy_recording_is_timed_from_what_stands_clear_of_the_noise():
    h = rir(0.6, drr_gain=1.0, seed=2)
    x = speech(4, d=16)
    quiet = room.ir_metrics(room.estimate_ir(x, wet(x, h, noise=3e-4))[0])
    assert quiet["rt60_s"] == pytest.approx(room.ir_metrics(h)["rt60_s"], rel=0.15)
    assert 25 < quiet["clear_of_noise_db"] < 90
    loud = room.ir_metrics(room.estimate_ir(x, wet(x, h, noise=0.3))[0])
    assert loud["rt60_s"] is None and loud["c50_db"] is None and loud["clear_of_noise_db"] < 25


def test_room_says_when_the_impulse_response_is_mostly_noise(tmp_path):
    x = speech(4, d=12)
    sf.write(tmp_path / "dry.wav", x.astype(np.float32), SR)
    sf.write(tmp_path / "far.wav", wet(x, rir(0.6, drr_gain=1.0, seed=2), noise=0.3).astype(np.float32), SR)
    info = room.write(tmp_path / "far.wav", tmp_path / "r", dry=tmp_path / "dry.wav", tone_s=2)
    assert info["ir"]["rt60_s"] is None
    md = (tmp_path / "r" / "ROOM.md").read_text()
    assert "too noisy to time" in md and "None" not in md


def test_a_long_room_is_not_read_short_from_a_dry_take():
    h = rir(2.4, drr_gain=1.0, seed=6)
    x = speech(6, d=60)
    est = room.ir_metrics(room.estimate_ir(x, wet(x, h))[0])
    assert est["rt60_s"] == pytest.approx(room.ir_metrics(h)["rt60_s"], rel=0.05)
