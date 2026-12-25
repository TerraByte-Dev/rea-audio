"""Two-recorder diagnostics. Fixtures are numeric arrays and timing observations."""

import json

import numpy as np
import pytest

from rea_audio import cli, mics


def observation(drift=0., offset=.013, paths=False):
    i = np.arange(72)
    t = i * 2 + 1
    level = np.where(i % 2, -20., 24.) if paths else np.zeros(len(i))
    lag = offset + drift * t + np.sign(level) * .006
    return np.column_stack((t, lag, np.full(len(i), 18), level, i % 3 == 1))


@pytest.mark.parametrize("ppm", [48., -82.])
def test_constant_rate_and_start_offset(ppm):
    rows = observation(ppm * 1e-6)
    rows[::9, 1] += .084
    fit = mics._fit(rows, 144, 0)
    assert fit["status"] == "rate" and fit["rate_ppm"] == pytest.approx(ppm)
    assert fit["offset_ms"] == pytest.approx(13) and fit["check_windows"] == 24
    assert fit["fitted_error_ms"] < .01


def test_speaker_changes_are_not_clock_motion():
    rows = observation(offset=0., paths=True)
    fit = mics._fit(rows, 144, 0)
    assert fit["status"] == "steady" and fit["two_close_mics"]
    assert fit["path_difference_ms"] == 12
    assert fit["rate_ppm"] == 0 and fit["offset_ms"] == 0


def test_speaker_paths_and_real_clock_slope():
    fit = mics._fit(observation(-40e-6, .2, paths=True), 144, 0)
    assert fit["status"] == "rate" and fit["two_close_mics"]
    assert fit["rate_ppm"] == -40 and fit["offset_ms"] == 200


def test_no_fit_from_one_end_or_an_edit():
    rows = observation()
    for x in [rows[:0], rows[:19], rows[rows[:, 4] == 0]]:
        assert mics._fit(x, 144, 0)["status"] == "abstain"
    rows[36:, 1] += .1
    assert mics._fit(rows, 144, 0)["status"] == "abstain"


def test_held_out_timing_must_improve():
    rows = observation(.00006)
    rows[rows[:, 4] == 1, 1] = .013
    assert mics._fit(rows, 144, 0)["status"] != "rate"


def test_lag_sign_and_common_span():
    x = np.random.default_rng(2).normal(size=16000).astype(np.float32)
    y = np.pad(x, (320, 16))
    assert mics._lag(x, y[:len(x)], 8000)[0] == 320
    for a, b, ms in [(x, y, 40), (y, x, -40)]:
        left, right, ai, bi = mics._common(a, b, 8000, {"rate_ppm": 0, "offset_ms": ms})
        assert ai + bi == 320
        np.testing.assert_array_equal(left, right)
        np.testing.assert_array_equal(left, x)


def test_fractional_clock_mapping_uses_inverse_ratio():
    x = np.arange(32000, dtype=np.float32) / 32000
    b = np.arange(33000, dtype=np.float32) / (32000 * 1.00042)
    a, aligned, _, _ = mics._common(x, b, 8000, {"rate_ppm": 420, "offset_ms": 0})
    np.testing.assert_allclose(a[500:-500], aligned[500:-500], atol=1e-6)


def test_symmetric_material_and_block_edges_survive():
    x = np.random.default_rng(13).normal(0, .02, 131581).astype(np.float32)
    result = mics._attenuate(x, x, 16000, [-25, -25])
    np.testing.assert_allclose(result[0], x, atol=1e-6)
    np.testing.assert_allclose(result[1], x, atol=1e-6)


def test_peak_protection_is_local():
    x = np.full((2, 4800), .1, np.float32)
    y = x * .5
    x[0, 0] = -1.
    y[1, 2500] = 1.05
    assert mics._protect_peaks(x, y, 8000) == 2
    assert y[0, 0] == -1. and y[1, 2500] == x[1, 2500]
    assert y[1, -1] == pytest.approx(.05)


def test_silence_produces_a_report_and_no_audio(tmp_path, monkeypatch):
    src = tmp_path / "file"
    src.write_bytes(b"test")
    monkeypatch.setattr(mics, "_read", lambda p: (np.zeros(240000, np.float32), 8000))
    out = tmp_path / "report"
    r = mics.write(src, src, out, repair=True)
    assert r["edit"]["status"] == "abstain" and not list(out.glob("*.wav"))
    assert r == json.loads((out / "mics.json").read_bytes())
    with pytest.raises(FileExistsError):
        mics.write(src, src, out)


@pytest.mark.parametrize("shape", [(200000, 2), (10000, 1)])
def test_reject_stereo_and_short_inputs(shape, tmp_path, monkeypatch):
    monkeypatch.setattr(mics, "decode_native", lambda path: (np.zeros(shape), 8000))
    with pytest.raises(ValueError):
        mics._read(tmp_path / "file")


def test_command_is_discoverable(capsys):
    assert cli.main(["tools", "mics"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert "--repair" in result["usage"]


def test_overlapping_direct_frames_are_not_muted():
    x = np.random.default_rng(61).normal(0, .05, 48000).astype(np.float32)
    y = x.copy()
    y[:20000] *= .03
    a, b = mics._attenuate(x, y, 16000, [-25, -25])
    assert np.linalg.norm(b[:18000]) < .2 * np.linalg.norm(y[:18000])
    np.testing.assert_allclose(a, x, atol=1e-6)
    np.testing.assert_allclose(b[24000:], y[24000:], atol=1e-6)


def test_measure_only_is_default(tmp_path, monkeypatch):
    src = tmp_path / "input"
    src.write_bytes(b"test")
    x = np.random.default_rng(7).normal(0, .05, 240000).astype(np.float32)
    monkeypatch.setattr(mics, "_read", lambda p: (x, 8000))
    result = mics.write(src, src, tmp_path / "scan")
    assert result["edit"]["status"] == "off"
    assert result["timing"]["status"] == "steady"
    assert not list((tmp_path / "scan").glob("*.wav"))


def test_no_export_if_output_fails_verification(tmp_path, monkeypatch):
    x = np.ones(240000, dtype=np.float32) * .01
    fit = {"rate_ppm": 0, "offset_ms": 1, "status": "offset", "two_close_mics": False}
    monkeypatch.setattr(mics, "_verify_timing", lambda *args: None)
    info = mics._save_edit(tmp_path, x, x, 8000, fit, [0, 0], [])
    assert info["status"] == "abstain"
    assert not list(tmp_path.iterdir())
