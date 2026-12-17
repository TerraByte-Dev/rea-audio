"""rea-audio proof: synthetic pairs with answers known in advance."""

import json

import numpy as np
import pytest
import soundfile as sf

from rea_audio import proof
from rea_audio.util import SR


@pytest.fixture(scope="module")
def music():
    rng = np.random.default_rng(0)
    t = np.arange(8 * SR) / SR
    x = 0.2 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 1760 * t) * (np.sin(2 * np.pi * 0.5 * t) > 0)
    x = x + 0.02 * rng.normal(size=len(t))
    return np.stack([x, 0.9 * x], 1).astype(np.float32)


def test_known_gain_gives_known_loudness_change(music):
    p = proof.measure(music, music * 10 ** (-3 / 20))
    assert p["change"]["loudness_lu"] == pytest.approx(-3.0, abs=0.1)
    assert p["change"]["true_peak_db"] == pytest.approx(-3.0, abs=0.1)
    assert all(v == pytest.approx(-3.0, abs=0.1) for v in p["change"]["bands_db"].values() if v is not None)


def test_known_noise_gives_analytic_si_sdr(music):
    rng = np.random.default_rng(1)
    ref = music
    noise = rng.normal(size=music.shape).astype(np.float32)
    m = ref.mean(1)
    noise *= np.sqrt(np.mean(m ** 2) / np.mean(noise.mean(1) ** 2)) * 10 ** (-10 / 20)
    p = proof.measure(ref + noise, ref, ref=ref)
    assert p["reference"]["si_sdr_before_db"] == pytest.approx(10.0, abs=0.5)
    assert p["reference"]["improvement_db"] > 100            # After is the reference itself


def test_latency_is_found_and_the_change_nulls(music):
    late = np.concatenate([np.zeros((1234, 2), np.float32), music])[: len(music)]
    p = proof.measure(music, late)
    assert p["latency_samples"] == 1234
    rd = p["removed"]["relative_db"]
    assert rd is None or rd < -60                            # an exact null once aligned (None: silence)
    assert p["unmatched_samples"] == 1234
    assert any("1234 samples late" in f for f in p["flags"])


def test_clipping_and_loud_removal_are_flagged(music):
    hot = np.clip(music * 8, -1, 1)
    p = proof.measure(music, hot)
    text = " ".join(p["flags"])
    assert "full scale" in text and "Loudness moved" in text and "dBTP" in text


def test_deterministic(music):
    a = proof.measure(music, music * 0.5)
    b = proof.measure(music, music * 0.5)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_cli_writes_the_package(music, tmp_path):
    from rea_audio.cli import main
    sf.write(tmp_path / "before.wav", music, SR, subtype="FLOAT")
    sf.write(tmp_path / "after.wav", music * 0.5, SR, subtype="FLOAT")
    assert main(["proof", str(tmp_path / "before.wav"), str(tmp_path / "after.wav"), "-o", str(tmp_path / "p")]) == 0
    for f in ("proof.json", "PROOF.md", "Removed.wav", "Listen.html"):
        assert (tmp_path / "p" / f).exists(), f
    d = json.loads((tmp_path / "p" / "proof.json").read_text())
    assert d["format"] == "audio-proof/1" and d["change"]["loudness_lu"] == pytest.approx(-6.02, abs=0.1)
    assert "__AUDIO__" not in (tmp_path / "p" / "Listen.html").read_text()
