"""mix.py on synthetic audio: every number from one float32 decode of the original file, LUFS-S from the
same BS.1770 meter as LUFS-I, PLR / PSR, codec overshoot apart from clipping, and the self-check.
Plumbing tests with answers known by construction; the corpus before/after lives in the fix notes."""

from __future__ import annotations

import subprocess

import numpy as np
import pytest
import synth
from conftest import needs_ffmpeg

from rea_audio import config, mix
from rea_audio.util import decode, write_json, write_wav

SR = synth.SR


def _sine(dur: float, amp: float, hz: float = 1000.0, sr: int = SR) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    x = (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)
    return np.stack([x, x], axis=1)


def _float_wav(path, y, sr=SR):
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y, sr, subtype="FLOAT")
    return path


@needs_ffmpeg
def test_lufs_s_is_the_same_meter_as_lufs_i(scratch):
    # a 1 kHz sine at -20 dBFS peak in both channels is -20.0 LUFS by BS.1770 (0 dBFS stereo sine = 0 LUFS)
    y = _sine(12, 0.1)
    m = mix.measure(_float_wav(scratch / "tone.wav", y), y, SR)
    assert m["lufs"] == pytest.approx(-20.0, abs=0.3)
    for k in ("p10", "p50", "p90", "max"):
        assert m["lufs_s"][k] == pytest.approx(m["lufs"], abs=0.3)
    assert m["meter"]["i_from_m"] == pytest.approx(m["lufs"], abs=0.1)
    assert "short_term_db" not in m          # the old unweighted mono-RMS scale labelled 'dB' is gone
    assert m["checks"] == []


@needs_ffmpeg
def test_plr_and_psr(scratch):
    y = _sine(12, 0.5)
    m = mix.measure(_float_wav(scratch / "tone.wav", y), y, SR)
    assert m["plr_db"] == pytest.approx(m["true_peak_dbtp"] - m["lufs"], abs=0.11)
    # a steady tone: every 3 s window has the same peak-to-short-term gap as the whole file
    assert m["psr_db"]["median"] == pytest.approx(m["plr_db"], abs=0.3)
    assert m["psr_db"]["min"] <= m["psr_db"]["median"]


def test_check_catches_two_meters():
    # the gurenge bug: LUFS-I -6.0 from ffmpeg next to a 'short-term' p90 of -9.1 from another scale
    good = {"lufs": -6.0, "lufs_s": {"p10": -9.4, "p50": -6.0, "p90": -4.3, "max": -4.0},
            "meter": {"m_max": -3.3, "i_from_m": -5.96, "gate_pass": 0.98},
            "true_peak_dbtp": 2.5, "sample_peak_dbfs": 2.26}
    assert mix.check(good) == []
    two = {**good, "lufs_s": {"p10": -13.5, "p90": -9.1}}
    assert any("p90 of LUFS-S" in e for e in mix.check(two))
    assert any("frame log" in e for e in mix.check({**good, "meter": {**good["meter"], "i_from_m": -9.0}}))
    assert any("momentary" in e for e in mix.check({**good, "meter": {**good["meter"], "m_max": -8.0}}))
    assert any("below the sample peak" in e for e in mix.check({**good, "true_peak_dbtp": 1.0}))


@needs_ffmpeg
def test_sparse_hits_read_i_above_p90_without_failing(scratch):
    # isolated 80 ms noise bursts every 2 s in silence (footsteps): the relative gate drops the gaps, so
    # LUFS-I measures the hits while each 3 s window averages hit + silence. Legitimate, not two meters.
    rng = np.random.default_rng(3)
    x = np.zeros(SR * 20, np.float32)
    for k in range(10):
        a = int((0.5 + 2 * k) * SR)
        x[a:a + int(0.08 * SR)] = 0.3 * rng.standard_normal(int(0.08 * SR))
    y = np.stack([x, x], axis=1)
    m = mix.measure(_float_wav(scratch / "steps.wav", y), y, SR)
    assert m["lufs"] > m["lufs_s"]["p90"]
    assert m["meter"]["gate_pass"] < 0.75
    assert m["checks"] == []


def _encode_opus(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.run([config.ffmpeg(), "-v", "error", "-y", "-i", str(src), "-c:a", "libopus", "-ar", "48000", "-b:a", "128k",
                        str(dst)],
                       capture_output=True)
    if p.returncode:
        pytest.skip("ffmpeg has no libopus")
    return dst


@needs_ffmpeg
def test_codec_overshoot_is_not_clipping(scratch):
    """A loud master at full scale, through opus: the float decode rebuilds peaks above 1.0. The pipeline's
    int16 work/master.wav pins them into flat tops; mix measures the original as float and must report
    overshoot, no clipped samples, and a true peak above 0 dBTP."""
    rng = np.random.default_rng(7)
    loud = np.clip(3.0 * rng.standard_normal((SR * 8, 2)), -1, 1).astype(np.float32) * 0.999
    src = _encode_opus(_float_wav(scratch / "loud.wav", loud), scratch / "work" / "download.opus")
    y = decode(src)                              # float32: what decompose decodes from the source
    assert np.abs(y).max() > 1.0                 # the codec overshoot exists in the float decode
    master = write_wav(scratch / "work" / "master.wav", y)     # PCM_16, as decompose writes it
    write_json(scratch / "work" / "state.json", {"source": {"path": str(src)}})
    assert mix.flat_tops(decode(master))["flat_runs"] > 20     # the int16 copy has flat tops ...
    m = mix.measure(master, decode(master), SR)
    assert m["measured_on"]["file"] == "download.opus" and m["measured_on"]["codec"] == "opus"
    assert m["clipped_samples"] == 0                            # ... the stream does not
    assert m["overshoot"]["samples"] > 0 and "lossy decode" in m["overshoot"]["where"]
    assert m["sample_peak_dbfs"] > 0 and m["true_peak_dbtp"] > 0
    assert "not measurable" in m["clipping"]["reading"]


@needs_ffmpeg
def test_flat_tops_in_a_lossless_file_are_clipping(scratch):
    y = np.clip(_sine(6, 1.0, 220.0), -0.8, 0.8)      # hard-clipped at -1.9 dBFS
    m = mix.measure(_float_wav(scratch / "clip.wav", y), y, SR)
    assert m["clipping"]["reading"] == "clipped (flat tops)"
    assert m["clipped_samples"] > 1000
    assert m["overshoot"]["samples"] == 0 and m["overshoot"]["where"] is None


@needs_ffmpeg
def test_span_finds_trailing_digital_silence(scratch):
    y = np.concatenate([np.zeros((SR // 2, 2), np.float32), _sine(4, 0.3), np.zeros((SR * 3, 2), np.float32)])
    m = mix.measure(_float_wav(scratch / "tail.wav", y), y, SR)
    assert m["span"]["lead_silence_s"] == pytest.approx(0.5, abs=0.06)
    assert m["span"]["trail_silence_s"] == pytest.approx(3.0, abs=0.06)
    assert m["lufs_s"]["p10"] > -30                   # silence is gated out, never -240 'dB'


@needs_ffmpeg
def test_source_of(scratch):
    work = scratch / "work"
    master = write_wav(work / "master.wav", _sine(1, 0.1))
    assert mix.source_of(master) is None
    dl = write_wav(work / "download.wav", _sine(1, 0.1))
    assert mix.source_of(master) == dl
    other = write_wav(scratch / "orig.wav", _sine(1, 0.1))
    write_json(work / "state.json", {"source": {"path": str(other)}})
    assert mix.source_of(master) == other
    assert mix.source_of(other) == other


@needs_ffmpeg
def test_falls_back_to_the_callers_float_array(scratch):
    master = write_wav(scratch / "work" / "master.wav", _sine(5, 0.1))
    y = _sine(5, 0.1)
    m = mix.measure(master, y, SR)
    assert m["measured_on"]["decode"].startswith("float32 (caller")
    assert m["lufs"] == pytest.approx(-20.0, abs=0.3)
