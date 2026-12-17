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
import background_change as bc

from rea_audio import difference, robust_diff
from rea_audio.util import SR


@pytest.fixture(scope="module")
def scene():
    base, bs = bc.cases()
    v = bc._voice()
    line = np.zeros_like(base)
    at = int(6.0 * SR)
    v = v * np.sqrt(np.mean(base ** 2) / np.mean(v ** 2)) * 10 ** (-21 / 20)
    line[at:at + len(v)] = v
    st = lambda x: np.stack([x, x], 1).astype(np.float32)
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


def test_room_on_b_keeps_a_sample_exact_clock_and_lifts_the_line(scene):
    """Reverb on B: the onset envelope leans late by the room's energy; the whitened correlation finds the
    direct path, and the fitted room filter covers what the reverb smears."""
    a, a0, bs, line, w = scene
    rng = np.random.default_rng(5)
    ir = rng.normal(size=int(0.25 * SR)) * np.exp(-np.arange(int(0.25 * SR)) / SR * 22)
    ir[0] = 8.0
    ir /= np.abs(ir).sum() / 5
    room = np.stack([np.convolve(bs["identical"][:, c], ir)[: len(a)] for c in range(2)], 1).astype(np.float32)
    db, info = _out_db(a, a0, room, line, w)
    assert info["time_map"]["global_offset_samples"] == 0
    assert info["time_map"]["sample_exact_windows"] == info["time_map"]["windows"]
    assert db > 6                                    # the line ends up above what is left of the loop


def _stems(seed, *, voice=True):
    """Small stand-in multitracks: a kick/snare/hat bed, a saw bass and (optionally) the voice-like line."""
    full = bc.band(seed=seed, pattern="four" if seed % 2 == 0 else "broken",
                   chords=((45, 48, 52), (41, 45, 48), (43, 47, 50), (40, 43, 47)) if seed % 2 == 0 else
                   ((50, 53, 57), (48, 52, 55), (46, 50, 53), (45, 48, 52)))
    from scipy import signal
    b, a_ = signal.butter(4, 300, fs=SR)
    low = signal.filtfilt(b, a_, full)
    st = lambda x: np.stack([x, x], 1).astype(np.float32)
    out = {"bass": st(low), "drums": st(full - low)}
    if voice:
        v = np.zeros_like(full)
        x = bc._voice()
        v[int(6 * SR): int(6 * SR) + len(x)] = 0.2 * x
        out["vocals"] = st(v)
    return out


def test_stems_find_the_added_part_over_another_song():
    from scipy import signal

    from rea_audio import stem_diff
    sa = _stems(0)
    n = len(sa["bass"])
    # another song: other chords and drum pattern, 12% slower and lower
    sb = {k: signal.resample(x, int(n * 1.12), axis=0)[:n].astype(np.float32) for k, x in _stems(7, voice=False).items()}
    res, summary = stem_diff.compare(sa, sb)
    assert summary["only_in_a"] == ["vocals"]
    assert set(summary["replaced"]) == {"bass", "drums"}
    v = sa["vocals"].mean(1)
    assert bc.si_sdr(res["difference"].mean(1), v) > 30


def test_stems_cli_with_given_folders(tmp_path):
    from rea_audio.cli import main
    for name, st in (("sa", _stems(0)), ("sb", {**_stems(0, voice=False)})):
        (tmp_path / name).mkdir()
        for k, x in st.items():
            sf.write(tmp_path / name / f"{k}.wav", x, SR, subtype="FLOAT")
        sf.write(tmp_path / f"{name}.wav", sum(st.values()), SR, subtype="FLOAT")
    assert main(["diff", str(tmp_path / "sa.wav"), str(tmp_path / "sb.wav"), "--stems-a", str(tmp_path / "sa"),
                 "--stems-b", str(tmp_path / "sb"), "-o", str(tmp_path / "r")]) == 0
    d = json.loads((tmp_path / "r" / "diff.json").read_text())
    assert d["format"] == "audio-diff/stems-1" and d["only_in_a"] == ["vocals"]
    assert set(d["shared"]) == {"bass", "drums"}
    assert (tmp_path / "r" / "OnlyInA-vocals.wav").exists()
