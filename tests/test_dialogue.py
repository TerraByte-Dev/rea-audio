"""rea-audio dialogue: a synthetic voice with every problem added on purpose, so each stage has an answer key."""

import json

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

from rea_audio import dialogue, proof

SR = dialogue.SR
DUR = 10.0
N = int(DUR * SR)
T = np.arange(N) / SR


def _db(a, b):
    return 10 * np.log10(np.sum(a ** 2) / np.sum(b ** 2))


@pytest.fixture(scope="module")
def parts():
    rng = np.random.default_rng(3)
    # voice-like syllables: a gliding glottal buzz through vowel formants, 1.2 s phrases, 0.6 s pauses
    f0 = 135 + 25 * np.sin(2 * np.pi * 0.7 * T) + 10 * np.sin(2 * np.pi * 3.1 * T)
    buzz = ((np.cumsum(f0) / SR) % 1.0 < 0.35) - 0.35
    voice = np.zeros(N)
    syl = int(0.21 * SR)
    vowels = [(730, 1090, 2440), (270, 2290, 3010), (570, 840, 2410), (530, 1840, 2480), (300, 870, 2240)]
    for k, s in enumerate(range(0, N - syl, int(0.27 * SR))):
        seg = buzz[s:s + syl] + 0.03 * rng.normal(size=syl)
        y = sum(signal.lfilter(*signal.iirpeak(f, 6, SR), seg) for f in vowels[k % 5])
        voice[s:s + syl] += y * np.hanning(syl)
    speaking = (T % 1.8) < 1.2
    ramp = np.hanning(int(0.06 * SR))
    gate = np.convolve(speaking, ramp / ramp.sum(), "same")       # phrases fade, as a voice does
    voice = 0.4 * voice / np.abs(voice).max() * gate
    b, a = signal.butter(4, (5000, 9000), "band", fs=SR)
    sib = np.zeros(N)
    for s in (1.0, 3.7, 5.5, 7.4):
        i, m = int(s * SR), int(0.12 * SR)
        sib[i:i + m] = signal.lfilter(b, a, rng.normal(size=m)) * np.hanning(m) * 0.35
    hum = sum(amp * np.sin(2 * np.pi * k * 59.97 * T + k) for k, amp in ((1, 0.01), (2, 0.005), (3, 0.004), (4, 0.002)))
    clicks = np.zeros(N)
    click_at = np.sort(rng.uniform(0.3, DUR - 0.3, 8))
    for c in click_at:
        i = int(c * SR)
        clicks[i:i + 30] += np.hanning(30) * np.sin(np.arange(30) * 2.5) * 0.3
    plos = np.zeros(N)
    for p in (2.0, 6.0):
        i, m = int(p * SR), int(0.06 * SR)
        plos[i:i + m] = np.sin(2 * np.pi * 40 * np.arange(m) / SR) * np.exp(-np.arange(m) / (0.015 * SR)) * 0.5
    hiss = rng.normal(size=N) * 0.004
    return {"voice": voice, "sib": sib, "hum": hum, "clicks": clicks, "click_at": click_at, "plos": plos, "hiss": hiss,
                "speaking": speaking}


def test_hum_finds_the_real_mains_frequency_and_leaves_a_voice_alone(parts):
    v = parts["voice"]
    y, info = dialogue.dehum(v + parts["hum"])
    assert info["mains_hz"] == pytest.approx(59.97, abs=0.005)
    assert len(info["harmonics_removed"]) >= 3
    b, a = signal.butter(2, 10, "high", fs=SR)
    assert _db(y - signal.filtfilt(b, a, v), parts["hum"]) < -12
    assert dialogue.dehum(v)[1]["mains_hz"] is None


def test_clicks_are_found_where_they_are_and_nowhere_else(parts):
    v = parts["voice"]
    found = dialogue.find_clicks(v + parts["clicks"])
    starts = np.array([lo for lo, _ in found]) / SR
    assert all(np.min(np.abs(starts - c)) < 0.002 for c in parts["click_at"])
    assert len(found) <= len(parts["click_at"])
    y, _ = dialogue.declick(v + parts["clicks"])
    assert _db(y - v, parts["clicks"]) < -12
    assert dialogue.declick(v)[1]["clicks"] == 0


def test_plosives_only_at_the_pops(parts):
    v = parts["voice"] + parts["sib"]
    y, info = dialogue.deplosive(v + parts["plos"])
    assert info["plosives"] == 2
    edited = np.flatnonzero(np.abs(y - (v + parts["plos"])) > 1e-3) / SR
    assert set(np.round(edited, 0)) <= {2.0, 6.0}
    assert dialogue.deplosive(v)[1]["plosives"] == 0


def test_noise_learns_the_room_tone_and_clears_the_pauses(parts):
    v, hiss = parts["voice"], parts["hiss"]
    y, info = dialogue.denoise(v + hiss, max_db=12)
    assert info["room_tone_dbfs"] == pytest.approx(20 * np.log10(0.004), abs=3)
    pause = ~parts["speaking"]
    assert _db((y - v)[pause], hiss[pause]) < -6


def test_reverb_cuts_the_late_tail_and_skips_a_dry_take(parts):
    rng = np.random.default_rng(5)
    v = parts["voice"]
    tt = np.arange(int(0.6 * SR)) / SR
    ir = rng.normal(size=len(tt)) * np.exp(-tt * 6.9 / 0.5) * 0.025
    ir[:240] = 0
    ir[0] = 1
    wet = signal.fftconvolve(v, ir)[:N]
    y, info = dialogue.dereverb(wet)
    assert 0.3 < info["decay_time_s"] < 0.7
    late = (T % 1.8) > 1.27
    assert _db(y[late], wet[late]) < -3
    assert dialogue.dereverb(v + rng.normal(size=N) * 1e-4)[0] is None


def test_sibilance_tames_harsh_s_and_leaves_natural_s_and_vowels(parts):
    v, sib = parts["voice"], parts["sib"]
    y, info = dialogue.deess(v + sib)
    left = _db(sib - (v + sib - y), sib)                 # the harsh s is 12 dB over the natural one
    assert info["frames_reduced"] > 0 and -12 < left < -4
    assert dialogue.deess(v)[1]["frames_reduced"] == 0
    y, info = dialogue.deess(v + 0.25 * sib)                    # a natural s is barely touched
    assert info["deepest_db"] < 4 and _db(0.25 * sib - (v + 0.25 * sib - y), 0.25 * sib) > -2


def test_the_whole_chain_gets_closer_to_the_clean_take(parts):
    p = parts
    clean = p["voice"] + 0.25 * p["sib"]
    dirty = p["voice"] + p["sib"] + p["hum"] + p["clicks"] + p["plos"] + p["hiss"]
    y, stages, removed = dialogue.chain(dirty[:, None].astype(np.float32), SR)
    assert [s["stage"] for s in stages] == list(dialogue.STAGES)
    assert proof.si_sdr(clean, y[:, 0]) - proof.si_sdr(clean, dirty) > 10
    assert set(removed) >= {"hum", "clicks", "plosives", "noise", "sibilance"}
    _, stages, removed = dialogue.chain(dirty[:, None].astype(np.float32), SR, skip=("noise", "sibilance"))
    assert "noise" not in removed and stages[3]["skipped"] == "by request"


def test_cli_writes_the_package_and_a_mono_take_stays_mono(parts, tmp_path):
    from rea_audio.cli import main
    p = parts
    dirty = p["voice"] + p["sib"] + p["hum"] + p["clicks"] + p["hiss"]
    sf.write(tmp_path / "take.wav", dirty, SR, subtype="FLOAT")
    assert main(["dialogue", str(tmp_path / "take.wav"), "--skip", "reverb", "-o", str(tmp_path / "c")]) == 0
    out = tmp_path / "c"
    for f in ("Cleaned.wav", "Removed-all.wav", "Removed-hum.wav", "Removed-clicks.wav", "dialogue.json", "PROOF.md",
              "Listen.html"):
        assert (out / f).exists(), f
    assert sf.info(out / "Cleaned.wav").channels == 1
    d = json.loads((out / "dialogue.json").read_text())
    assert d["format"] == "audio-dialogue/1" and d["stages"][4]["skipped"] == "by request"
    assert "Removed.wav" not in (out / "PROOF.md").read_text()
    with pytest.raises(ValueError, match="Unknown stage"):
        dialogue.write(tmp_path / "take.wav", tmp_path / "d", skip=("echo",))
