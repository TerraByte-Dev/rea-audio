"""Numerical checks for recording diagnostics. No models or network required."""

import json

import numpy as np
import pytest

from rea_audio import room, signals


def data():
    return np.random.default_rng(71).normal(0, .05, 12000 * 12).astype(np.float32)


def test_return_after_a_gap_survives_export_and_timing():
    sr = room.SR
    h = data()[:sr] * .0002
    h[0] = 1
    delays = [round(t * sr) for t in (.165, .33, .495)]
    h[delays] = [.59, -.36, .21]
    for subtract in (True, False):
        ir, peak = room.trim(h, subtract)
        assert len(ir) < sr * .6
        assert ir[delays] == pytest.approx(h[delays], abs=1e-6)
        assert room._isolated_returns(ir, peak) == pytest.approx([165, 330, 495], abs=.02)


def test_noise_and_weak_leakage_do_not_extend_the_response():
    h = data()[:room.SR] * .002
    h[0] = 1
    h[room.SR // 2] = .003
    ir, peak = room.trim(h)
    assert len(ir) < room.SR * .1
    assert room._isolated_returns(ir, peak) == []


@pytest.mark.parametrize("delay,gain", [(401, .24), (1980, -.45), (6711, .55)])
def test_estimate_is_in_samples_and_tracks_polarity(delay, gain):
    ref = data()
    x = ref.copy()
    x[delay:] += gain * ref[:-delay]
    result = signals.echo(x, 12000)
    assert result["status"] == "candidate"
    assert result["delay_samples"] == delay
    assert result["gain"] == pytest.approx(gain, abs=.05)
    y = signals.invert(x, delay, result["gain"])
    assert np.linalg.norm(y - ref) < .12 * np.linalg.norm(x - ref)


def test_short_silent_unrelated_or_competing_delays():
    x = data()
    mixed = x.copy()
    for lag in (2318, 5333):
        mixed[lag:] += .36 * x[:-lag]
    for z in [x[:70000], np.zeros_like(x), x, mixed]:
        assert signals.echo(z, 12000)["status"] == "abstain"


def test_channel_disagreement_preserves_both():
    x = data()
    y = np.stack((x, x), axis=1)
    y[1700:, 0] += .45 * x[:-1700]
    y[2100:, 1] += .45 * x[:-2100]
    reports = [{"echo": signals.echo(channel, 12000)} for channel in y.T]
    assert signals._reduce(y, reports, 12000) == (None, "channel delays disagree")


def test_frequency_drift_does_not_double_count_a_burst(monkeypatch):
    # Three tracks, but the first two are adjacent pieces of one event.
    points = [(start + n * .01, freq, .5) for start, freq in ((1., 3002), (1.15, 2993), (2., 3000))
              for n in range(15)]
    monkeypatch.setattr(signals, "_peaks", lambda x, sr: iter(points))
    result = signals.tones(np.zeros(36000), 12000)
    assert len(result) == 1 and result[0]["kind"] == "bursts"
    assert len(result[0]["events"]) == 2
    assert result[0]["events"][0]["end_s"] == 1.295


def test_quiet_dip_inside_one_window_preserves_the_full_burst(monkeypatch):
    points = [(start + n * .01, 1750., strength)
              for start, strength in ((.25, .5), (.41, .16), (1.5, .6)) for n in range(11)]
    points.extend((1.61 + n * .01, 1750., .5) for n in range(6))
    monkeypatch.setattr(signals, "_peaks", lambda x, sr: iter(points))
    events = signals.tones(np.zeros(24000), 12000)[0]["events"]
    assert len(events) == 2
    assert events[0]["start_s"] == .245 and events[0]["end_s"] == .515


def test_persistent_peak_bin_and_single_burst():
    # DFT basis vector tests peak interpolation at a non-bin frequency.
    sr = 11025
    basis = np.cos(np.arange(4 * sr) * (2 * np.pi * 807 / sr))
    result = signals.tones(basis, sr)
    assert len(result) == 1 and result[0]["kind"] == "persistent"
    assert result[0]["hz"] == pytest.approx(807, abs=.3)
    assert signals.tones(basis[:sr // 4], sr) == []


@pytest.mark.parametrize("requested,expected", [(True, "written"), (False, "off")])
def test_report_and_opt_in_round_trip(tmp_path, monkeypatch, requested, expected):
    src = tmp_path / "test.bin"
    src.write_bytes(b"input")
    x = data()[:, None]
    z = x.copy()
    z[2345:] += .4 * x[:-2345]
    monkeypatch.setattr(signals, "decode_native", lambda path: (z, 12000))
    saved = {}
    monkeypatch.setattr(signals, "save_wav", lambda path, y, sr, **kw: saved.update({path.name: y}))
    out = tmp_path / "scan"
    info = signals.write(src, out, reduce_echo=requested)
    assert info == json.loads((out / "signals.json").read_bytes())
    assert info["reduction"]["status"] == expected
    assert src.read_bytes() == b"input"
    if requested:
        assert np.max(abs(saved["Reduced.wav"] + saved["Removed.wav"] - z)) < 1e-6
    else:
        assert list(saved) == ["Source.wav"]
    with pytest.raises(FileExistsError):
        signals.write(src, out)


def test_full_scale_and_failed_residual_are_held():
    x = data()[:, None]
    estimates = [{"echo": {"status": "candidate", "delay_samples": 1400, "gain": .5}}]
    _, reason = signals._reduce(x, estimates, 12000)
    assert "residual" in reason
    x[:500] = 1
    _, reason = signals._reduce(x, estimates, 12000)
    assert "full scale" in reason


def test_abstention_has_no_edit_files(tmp_path, monkeypatch):
    src = tmp_path / "short.bin"
    src.write_bytes(b"test")
    x = np.zeros((1200, 1), dtype=np.float32)
    monkeypatch.setattr(signals, "decode_native", lambda path: (x, 12000))
    saved = []
    monkeypatch.setattr(signals, "save_wav", lambda path, y, sr: saved.append(path.name))
    report = signals.write(src, tmp_path / "scan", reduce_echo=True)
    assert report["reduction"]["status"] == "abstain"
    assert saved == ["Source.wav"]
    assert "Edit skipped" in (tmp_path / "scan/Listen.html").read_text(encoding="utf-8")
