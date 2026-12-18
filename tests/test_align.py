"""rea-audio align and comp: re-played takes with known tempo wander and planted defects."""

import json

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

from rea_audio import align, comp
from rea_audio.util import SR, decode


def song(seed, d=16.0):
    """Sung-like phrases of 5-9 syllables with rests between them (score time)."""
    rng = np.random.default_rng(seed)
    syl, starts, t = [], [], 0.5
    while t < d - 3:
        starts.append(t)
        for _ in range(rng.integers(5, 10)):
            syl.append(t)
            t += rng.uniform(0.18, 0.45)
        t += rng.uniform(0.6, 1.0)
    return np.array(syl), rng.integers(57, 72, len(syl)), np.array(starts)


def wander(rng, w):
    """A take's clock: score time -> seconds, with a start offset and a pace that wanders by +-w."""
    per, off = rng.uniform(6, 10), rng.uniform(0.1, 0.6)
    return lambda u: off + u + w * per / (2 * np.pi) * (1 - np.cos(2 * np.pi * u / per))


def render(syl, pit, clock, length, seed, eq=0.7, wrong=()):
    rng = np.random.default_rng(seed)
    t = np.arange(int(length * SR)) / SR
    uu = np.linspace(-1, 60, 60000)
    u = np.interp(t, clock(uu), uu)
    k = np.clip(np.searchsorted(syl, u) - 1, 0, len(syl) - 1)
    p = pit.astype(float).copy()
    p[list(wrong)] += 2
    f0 = signal.lfilter([0.005], [1, -0.995], 440 * 2 ** ((p[k] - 69) / 12))
    ph = 2 * np.pi * np.cumsum(f0 * (1 + 0.01 * np.sin(2 * np.pi * 5.5 * t))) / SR
    since = u - syl[k]
    env = np.minimum(1, since / 0.04) * np.exp(-np.maximum(since, 0) * 1.5) * (since < 0.42) * (since >= 0)
    env = signal.lfilter([0.02], [1, -0.98], env)
    y = sum(np.sin(h * ph) * eq ** h / h for h in range(1, 15)) * env * 0.25
    return y + 0.001 * rng.standard_normal(len(t))


def onset_error_ms(ref_clock, take_clock, syl, sample_map, n):
    est = np.interp(ref_clock(syl) * SR, np.arange(n), sample_map) / SR
    return np.abs(est - take_clock(syl)) * 1000


@pytest.mark.parametrize("w", [0.08, 0.3])
def test_align_follows_a_wandering_tempo(w):
    syl, pit, _ = song(0)
    rng = np.random.default_rng(1)
    ca, cb = wander(rng, 0.0), wander(rng, w)
    a, b = render(syl, pit, ca, 18, 1, 0.8), render(syl, pit, cb, 22, 2, 0.6) * 0.7
    r = align.align(a, b)
    e = onset_error_ms(ca, cb, syl, r["map"], len(a))
    assert np.median(e) < 5 and np.percentile(e, 95) < 20          # the landscape target was 20 / 50 ms
    assert r["tempo_ratio"]["p5"] < 1 - w / 2 < 1 + w / 2 < r["tempo_ratio"]["p95"]


def test_a_flubbed_phrase_does_not_pull_the_alignment_off():
    syl, pit, _ = song(1)
    rng = np.random.default_rng(2)
    ca, cb = wander(rng, 0.05), wander(rng, 0.05)
    a = render(syl, pit, ca, 18, 1)
    b = render(syl, pit, cb, 18, 2, wrong=range(10, 16))           # six wrong notes in a row
    e = onset_error_ms(ca, cb, syl, align.align(a, b)["map"], len(a))
    assert np.percentile(e, 95) < 20 and e.max() < 60


def test_warp_keeps_pitch_and_is_exact_for_a_pure_shift():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(3 * SR) * 0.1
    y = align.warp(x, np.arange(2 * SR) + 1234.0)
    assert np.abs(y[4096:-4096] - x[1234 + 4096:1234 + 2 * SR - 4096]).max() < 1e-9
    s = 0.3 * np.sin(2 * np.pi * 440 * np.arange(6 * SR) / SR)
    u = np.arange(5 * SR)
    y = align.warp(s, u + 0.1 * SR * np.sin(2 * np.pi * u / SR / 2.0))   # pace 0.7x to 1.3x
    seg = y[SR:2 * SR] * np.hanning(SR)
    assert abs(np.argmax(np.abs(np.fft.rfft(seg))) - 440) <= 1
    assert abs(np.std(y[SR:4 * SR]) / np.std(s) - 1) < 0.02


@pytest.fixture(scope="module")
def takes(tmp_path_factory):
    """Three takes; each phrase has one take damaged (dropout, cough, click, clipping), never the same one."""
    syl, pit, starts = song(3, d=18)
    rng = np.random.default_rng(4)
    clocks = [wander(rng, rng.uniform(0.03, 0.08)) for _ in range(3)]
    audio = [render(syl, pit, c, 21, 10 + k, rng.uniform(0.6, 0.8)) for k, c in enumerate(clocks)]
    phrase = np.searchsorted(starts, syl, side="right") - 1
    kinds = ["dropout", "cough", "click", "clip"]
    bad = {}
    for p in range(len(starts)):
        k = p % 3
        i = int(np.flatnonzero(phrase == p)[2])
        at = int(clocks[k](syl[i] + 0.1) * SR)
        kind = kinds[p % len(kinds)]
        y = audio[k]
        if kind == "dropout":
            y[at:at + int(0.15 * SR)] = 0
        elif kind == "cough":
            m = int(0.25 * SR)
            c = rng.standard_normal(m) * np.hanning(m)
            y[at:at + m] += 0.3 * signal.sosfilt(signal.butter(4, [400, 3000], "bandpass", fs=SR, output="sos"), c)
        elif kind == "click":
            y[at:at + 20] += 0.5 * rng.standard_normal(20)
        else:
            y[at:at + int(0.2 * SR)] = np.clip(y[at:at + int(0.2 * SR)] * 12, -1, 1)
        bad.setdefault(k, []).append(float(clocks[0](syl[i] + 0.1)))
    d = tmp_path_factory.mktemp("takes")
    paths = []
    for k, y in enumerate(audio):
        paths.append(d / f"take{k + 1}.wav")
        sf.write(paths[-1], y.astype(np.float32), SR)
    return paths, bad, d


def test_comp_picks_a_clean_take_in_every_phrase(takes):
    paths, bad, d = takes
    info = comp.write(paths, d / "comp")
    assert info["judged"][-1] == "disagreement" and len(info["phrases"]) >= 4
    checked = 0
    for ph in info["phrases"]:
        hit = {k for k, ts in bad.items() for t in ts if ph["from_s"] <= t < ph["to_s"]}
        if hit:
            checked += 1
            assert ph["take"] - 1 not in hit, ph
            assert any(s["why"] for s in ph["scores"] if s["take"] - 1 in hit)
    assert checked >= 4
    y, sr = sf.read(d / "comp" / "Comp.wav")
    x, _ = sf.read(paths[0])
    assert sr == SR and len(y) == len(x) and np.abs(y).max() <= 1.0
    assert (d / "comp" / "Aligned-take3.wav").exists()
    md = (d / "comp" / "COMP.md").read_text()
    assert "--pick" in md and "not the best performance" in md
    # --pick overrides a phrase, '-' keeps the score's choice
    forced = comp.write(paths, d / "forced", pick="3,-")
    assert forced["phrases"][0]["take"] == 3 and forced["phrases"][0]["picked"]
    assert forced["phrases"][1]["take"] == info["phrases"][1]["take"] and not forced["phrases"][1]["picked"]


def test_comp_and_align_from_the_command_line(takes, tmp_path):
    from rea_audio.cli import main
    paths, _, _ = takes
    assert main(["align", str(paths[0]), str(paths[1]), "-o", str(tmp_path / "al")]) == 0
    info = json.loads((tmp_path / "al" / "align.json").read_text())
    t = info["takes"][0]
    assert t["map_rate_hz"] == 100 and abs(len(t["map_s"]) / 100 - sf.info(paths[0]).duration) < 0.05
    assert np.all(np.diff(t["map_s"]) >= 0)
    assert "pace" in (tmp_path / "al" / "ALIGN.md").read_text()
    assert main(["comp", str(paths[0]), str(paths[2]), "--ref", str(paths[2]), "-o", str(tmp_path / "two")]) == 0
    two = json.loads((tmp_path / "two" / "comp.json").read_text())
    assert two["takes"][0]["take"] == paths[2].name and "disagreement" not in two["judged"]
    with pytest.raises(ValueError, match="at least two"):
        comp.write(paths[:1], tmp_path / "one")
    with pytest.raises(ValueError, match="past the last"):
        comp.write(paths[:2], tmp_path / "bad", pick="5")


def test_a_mono_file_decodes_at_its_own_level(tmp_path):
    sf.write(tmp_path / "m.wav", np.full(4410, 0.5, np.float32), SR)
    assert np.allclose(decode(tmp_path / "m.wav")[100], [0.5, 0.5])
    assert np.isclose(decode(tmp_path / "m.wav", mono=True)[100], 0.5)
