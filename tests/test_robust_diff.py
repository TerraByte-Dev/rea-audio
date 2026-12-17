"""diff --robust: a hidden line survives when the background was played or rendered again.

Synthetic only (scripts/background_change.py builds the band and the voice-like line). The numbers here are
floors for regressions, not claims about real recordings."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import background_change as bc  # noqa: E402

from rea_audio import difference, robust_diff  # noqa: E402
from rea_audio.util import SR  # noqa: E402


@pytest.fixture(scope="module")
def scene():
    base, bs = bc.cases()
    v = bc._voice()
    line = np.zeros_like(base)
    at = int(6.0 * SR)
    v = v * np.sqrt(np.mean(base ** 2) / np.mean(v ** 2)) * 10 ** (-21 / 20)
    line[at:at + len(v)] = v
    st = lambda x: np.stack([x, x], 1).astype(np.float32)  # noqa: E731
    return st(base + line), st(base), {k: st(b) for k, b in bs.items()}, line, slice(at, at + len(v))


def _out_db(a, a0, b, line, w):
    (_, _, oa, _), info = robust_diff.compare(a, b)
    (_, _, ob, _), _ = robust_diff.compare(a0, b)
    o, ref = oa.mean(1)[w], line[w]
    kept = np.dot(o, ref) / np.dot(ref, ref) * ref
    return 10 * np.log10(np.sum(kept ** 2) / (np.sum(ob.mean(1)[w] ** 2) + 1e-20)), info


def test_drifting_clock_exact_refuses_robust_recovers(scene):
    a, a0, bs, line, w = scene
    with pytest.raises(ValueError, match="--robust"):
        difference.compare(a, bs["drift"], match=True)
    db, info = _out_db(a, a0, bs["drift"], line, w)
    assert db > 12                                   # the line ends up well above what is left of the loop
    assert info["time_map"]["drift_ppm"] == pytest.approx(-1500, rel=0.05)


def test_replayed_loop_lifts_the_line(scene):
    a, a0, bs, line, w = scene
    db, _ = _out_db(a, a0, bs["replayed"], line, w)
    assert db > -21.4 + 9                            # at least 9 dB better than in the mix


def test_identical_render_leaves_nothing_of_the_loop(scene):
    _, a0, bs, _, _ = scene
    (_, _, oa, _), info = robust_diff.compare(a0, bs["identical"])
    assert np.sqrt(np.mean(oa ** 2)) < 1e-4 * np.sqrt(np.mean(a0 ** 2))
    assert info["time_map"]["global_offset_samples"] == 0


def test_cli_writes_the_package(scene, tmp_path):
    from rea_audio.cli import main
    a, _, bs, _, _ = scene
    sf.write(tmp_path / "a.wav", a, SR, subtype="FLOAT")
    sf.write(tmp_path / "b.wav", bs["drift"], SR, subtype="FLOAT")
    assert main(["diff", str(tmp_path / "a.wav"), str(tmp_path / "b.wav"), "--robust", "-o", str(tmp_path / "r")]) == 0
    r = tmp_path / "r"
    for f in ("Difference.wav", "OnlyInB.wav", "B-on-A-clock.wav", "Listen.html", "diff.json"):
        assert (r / f).exists(), f
    d = json.loads((r / "diff.json").read_text())
    assert d["format"] == "audio-diff/robust-1" and 5.5 < d["changes"][0]["seconds_a"] < 9
    assert "__AUDIO__" not in (r / "Listen.html").read_text()
