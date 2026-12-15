"""Sound-design proxies on numpy-synthesised sounds with known answers (plan: kick sweep and tail
within 10%, sidechain depth within 2 dB, saw / square / supersaw told apart)."""

import numpy as np
import pytest

from rea_audio import sound

SR = 22050


def kick(f0=150.0, f1=50.0, sweep=0.05, length=0.5, drive=0.0):
    t = np.arange(int(length * SR)) / SR
    f = f1 + (f0 - f1) * np.exp(-t / (sweep / 3))
    ph = 2 * np.pi * np.cumsum(f) / SR
    y = np.sin(ph) * np.exp(-t / (length / 4))
    if drive:
        y = np.tanh(drive * y) / np.tanh(drive)
    return y.astype(np.float32)


def pattern(k, bpm=150.0, bars=16):
    beat = 60 / bpm
    n = int(bars * 4 * beat * SR) + len(k)
    y = np.zeros(n, np.float32)
    on = []
    for i in range(bars * 4):
        a = int(i * beat * SR)
        y[a:a + len(k)] += k
        on.append(i * beat)
    return y, on


def test_kick_tail_pitch_and_length():
    k = kick(f0=160, f1=49, sweep=0.04, length=0.5)
    a = sound.kick_anatomy(k, SR)
    assert a["tail_hz"] == pytest.approx(49, rel=0.10)
    assert a["start_hz"] > 90
    assert a["tail_note"] in ("G1", "G#1", "F#1")
    assert a["character"] is None and a["distortion"] < 0.05


def test_distorted_kick_is_flagged():
    a = sound.kick_anatomy(kick(drive=12.0), SR)
    assert a["distortion"] > 0.05  # module threshold for "driven"
    assert a["distortion"] > 3 * sound.kick_anatomy(kick(), SR)["distortion"] + 0.03, a


def test_typical_kick_from_pattern():
    y, on = pattern(kick(f1=55), bpm=150)
    k = sound.typical_kick(y, SR, on)
    assert k is not None
    assert sound.kick_anatomy(k, SR)["tail_hz"] == pytest.approx(55, rel=0.10)


def test_sidechain_depth():
    bpm, depth_db = 128.0, 8.0
    beat = 60 / bpm
    t = np.arange(int(32 * beat * SR)) / SR
    pad = np.sin(2 * np.pi * 220 * t)
    ph = (t % beat) / beat
    g_db = -depth_db * np.clip(1 - ph / 0.35, 0, 1)       # duck after each beat, recover by 35%
    y = (pad * 10 ** (g_db / 20)).astype(np.float32)
    beats = list(np.arange(0, 32) * beat)
    s = sound.sidechain(y, SR, beats)
    assert s["depth_db"] == pytest.approx(depth_db, abs=2.0)
    assert s["pumping"]


def test_no_pump_on_steady_pad():
    t = np.arange(int(10 * SR)) / SR
    s = sound.sidechain(np.sin(2 * np.pi * 220 * t).astype(np.float32), SR, list(np.arange(0, 10, 0.5)))
    assert s["depth_db"] < 1.0 and not s["pumping"]


def _osc(kind, f0=110.0, secs=2.0):
    t = np.arange(int(secs * SR)) / SR
    y = np.zeros_like(t)
    for h in range(1, 40):
        if h * f0 > SR / 2 * 0.9:
            break
        if kind == "square" and h % 2 == 0:
            continue
        y += np.sin(2 * np.pi * f0 * h * t) / h
    if kind == "supersaw":
        y = sum(_osc("saw", f0 * (1 + d), secs) for d in (-0.012, -0.006, 0, 0.006, 0.012))
    return y.astype(np.float32)


@pytest.mark.parametrize("kind,word", [("saw", "saw-like"), ("square", "square-like"), ("supersaw", "supersaw-like")])
def test_synth_class(kind, word):
    c = sound.synth_class(_osc(kind), SR, f0_hint=110.0)
    assert c["class"].startswith(word), c


def test_reverse_bass_detection():
    bpm = 150.0
    beat = 60 / bpm
    n = int(32 * beat * SR)
    t = np.arange(n) / SR
    ph = (t % beat) / beat
    rev = (np.sin(2 * np.pi * 55 * t) * ph ** 2).astype(np.float32)        # swells into each beat
    dec = (np.sin(2 * np.pi * 55 * t) * np.exp(-ph * 6)).astype(np.float32)  # decays after each beat
    kicks = list(np.arange(0, 32) * beat)
    assert sound.reverse_bass(rev, SR, kicks)["detected"]
    assert not sound.reverse_bass(dec, SR, kicks)["detected"]
