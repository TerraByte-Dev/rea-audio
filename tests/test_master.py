"""rea-audio master: synthetic mixes whose right answer is known (a tilt to undo, a width to restore, a target)."""

import json

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

from rea_audio import master, proof

SR = master.SR


@pytest.fixture(scope="module")
def song():
    """8 s of drums, bass, chords and a wide pad: transients, a low end and a side signal."""
    rng = np.random.default_rng(7)
    n = 8 * SR
    t = np.arange(n) / SR
    x = np.zeros((n, 2))
    for beat in np.arange(0, 8, 0.5):
        i = int(beat * SR)
        k = np.arange(int(0.25 * SR)) / SR
        kick = np.sin(2 * np.pi * (50 * k + 60 * (1 - np.exp(-k * 30)) / 30)) * np.exp(-k * 12) * 0.8
        x[i:i + len(k)] += kick[:, None]
        if beat % 1 == 0.5:
            m = int(0.15 * SR)
            x[i:i + m] += (rng.normal(size=m) * np.exp(-np.arange(m) / (0.03 * SR)) * 0.4)[:, None]
    bass = 0.3 * np.sin(2 * np.pi * 55 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 2 * t))
    chords = sum(0.08 * np.sin(2 * np.pi * f * t) for f in (220, 277, 330, 440, 660, 880))
    pad_l = signal.lfilter(*signal.butter(2, (800, 6000), "band", fs=SR), rng.normal(size=n)) * 0.15
    pad_r = signal.lfilter(*signal.butter(2, (800, 6000), "band", fs=SR), rng.normal(size=n)) * 0.15
    air = signal.lfilter(*signal.butter(2, 8000, "high", fs=SR), rng.normal(size=n)) * 0.03
    x[:, 0] += bass + chords + pad_l + air
    x[:, 1] += bass + chords + pad_r + air
    return x * 0.25


def _tilt(x, db):
    """A shelf-like tilt: +db below 200 Hz, -db above 4 kHz."""
    hz = np.array([20, 100, 200, 1000, 4000, 10000, 20000.0])
    g = np.array([db, db, db * 0.6, 0, -db * 0.6, -db, -db])
    return master.apply_eq(x, hz, g, SR)


def test_limiter_holds_the_true_peak_and_leaves_quiet_audio_alone(song):
    hot = song * 6
    y, info = master.limit(hot, SR, ceiling_db=-1.0)
    assert proof.true_peak_db(y, SR) <= -1.0
    assert info["max_gain_reduction_db"] > 3
    quiet, info = master.limit(song * 0.1, SR, ceiling_db=-1.0)
    assert np.allclose(quiet, song * 0.1) and info["max_gain_reduction_db"] == 0


def test_loudness_target_and_ceiling_survive_codecs(song):
    y, steps = master.master(song, SR, lufs=-14.0)
    m = proof.loudness(y, SR)
    assert m["integrated_lufs"] == pytest.approx(-14.0, abs=0.5)
    assert m["true_peak_dbtp"] <= -1.0
    for v in steps["codecs"]["true_peak_dbtp_after_decode"].values():
        assert v is None or v <= -0.95


def test_tone_moves_a_tilted_mix_back_to_the_reference(song):
    mix = _tilt(song, 5.0)
    before = master._curve_err(mix, song)
    y, steps = master.master(mix, SR, ref=song, codecs=False)
    assert before > 2.5
    assert master._curve_err(y, song) <= 1.5
    eq = {float(k): v for k, v in steps["tone"]["eq_db_by_hz"].items()}
    low = [v for k, v in eq.items() if 50 <= k <= 100]
    high = [v for k, v in eq.items() if 6000 <= k <= 10000]
    assert max(low) < -2 and min(high) > 2            # bass came down, the top came up


def test_width_moves_the_sides_but_not_the_bass(song):
    mid = song.mean(1, keepdims=True)
    narrow = mid + (song - mid) * 0.5
    y, info = master.match_width(narrow, song, SR)
    assert info["change_db"] == pytest.approx(3.0, abs=0.01)          # capped at 3 dB (6 dB were asked for)
    b, a = signal.butter(4, 100, "low", fs=SR)
    lo_side = signal.filtfilt(b, a, (y[:, 0] - y[:, 1]) / 2)
    assert np.sqrt(np.mean(lo_side ** 2)) < 1e-3


def test_it_will_not_squash_to_hit_a_number(song):
    _, steps = master.master(song, SR, lufs=-5.0, codecs=False, max_limit_db=4.0)
    lim = steps["limiter"]
    assert lim["max_gain_reduction_db"] <= 4.3
    assert not lim["target_reached"] and "short of the target" in lim["note"]


def test_delivery_says_what_each_service_does():
    rows = {r["platform"]: r for r in master.delivery({"integrated_lufs": -9.0, "true_peak_dbtp": -0.5})}
    assert rows["Spotify"]["turned_db"] == -5.0 and not rows["Spotify"]["peak_ok"]
    assert rows["Apple Music"]["plays_at_lufs"] == -16.0
    quiet = {r["platform"]: r for r in master.delivery({"integrated_lufs": -18.0, "true_peak_dbtp": -6.0})}
    assert quiet["Apple Music"]["turned_db"] == 0 and quiet["Spotify"]["turned_db"] == 4.0


def test_cli_writes_the_package(song, tmp_path):
    from rea_audio.cli import main
    sf.write(tmp_path / "mix.wav", _tilt(song, 4.0) * 0.5, SR, subtype="FLOAT")
    sf.write(tmp_path / "ref.wav", song, SR, subtype="FLOAT")
    assert main(["master", str(tmp_path / "mix.wav"), "--reference", str(tmp_path / "ref.wav"), "--lufs", "-12",
                 "-o", str(tmp_path / "m")]) == 0
    for f in ("Master.wav", "master.json", "MASTER.md", "Listen.html"):
        assert (tmp_path / "m" / f).exists(), f
    d = json.loads((tmp_path / "m" / "master.json").read_text())
    assert d["format"] == "audio-master/1"
    assert d["master"]["integrated_lufs"] == pytest.approx(-12, abs=0.5)
    assert d["tone_error_db_rms"]["after"] < d["tone_error_db_rms"]["before"]
    assert "| Spotify |" in (tmp_path / "m" / "MASTER.md").read_text()
