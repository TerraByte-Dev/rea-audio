"""medium.py on synthetic audio: a known low-pass, hum, crackle, wow, floor or stereo trick goes in, and
the descriptor must come back inside the tolerance stated here (the same tolerances docs/MEDIUM.md
quotes). Plumbing and recovery, never a claim about real recordings."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.signal import butter, sosfilt

from rea_audio import medium as M
from rea_audio.util import write_wav

SR = 44100


# ------------------------------------------------------------------------------ signal makers

def pink(n: int, rng) -> np.ndarray:
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    X[1:] /= np.sqrt(f[1:])
    X[f < 20] = 0                                            # so its level is its 20 Hz - 20 kHz level
    y = np.fft.irfft(X, n)
    return y / np.sqrt(np.mean(y ** 2))


def gate(n: int, on_s: float = 2.0, off_s: float = 0.6) -> np.ndarray:
    """A programme that pauses: on for on_s, off for off_s, with 20 ms ramps."""
    t = np.arange(n) / SR
    g = ((t % (on_s + off_s)) < on_s).astype(np.float64)
    k = int(0.02 * SR)
    return np.convolve(g, np.ones(k) / k, mode="same")


def programme(dur: float = 24.0, seed: int = 0, level_db: float = -18.0, pauses: bool = True) -> np.ndarray:
    """Wide-band pink noise that stops every 2 s: something with a spectrum, a level and pauses."""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    y = pink(n, rng) * 10 ** (level_db / 20)
    return (y * gate(n)) if pauses else y


def tones(dur: float = 30.0, note_s: float = 4.0, seed: int = 0, level_db: float = -14.0) -> np.ndarray:
    """Held harmonic notes (no vibrato): steady partials for the wow reader."""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    y = np.zeros(n)
    t = np.arange(int(note_s * SR)) / SR
    env = np.minimum(1, np.minimum(t, t[::-1]) / 0.03)
    for i in range(int(dur / note_s)):
        f0 = float(rng.choice([220.0, 261.6, 293.7, 329.6, 392.0]))
        note = sum(np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6.28)) / k for k in range(1, 6))
        y[i * len(t): (i + 1) * len(t)] = note * env
    return y / np.max(np.abs(y)) * 10 ** (level_db / 20)


def white(n: int, db: float, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(n) * 10 ** (db / 20)


def clicks(n: int, rate: float, peak_db: float, seed: int = 2) -> tuple[np.ndarray, int]:
    rng = np.random.default_rng(seed)
    count = int(rate * n / SR)
    y = np.zeros(n)
    pos = rng.integers(1000, n - 1000, count)
    y[pos] = 10 ** (peak_db / 20) * rng.choice([-1.0, 1.0], count)
    return sosfilt(butter(4, 8000, "lp", fs=SR, output="sos"), y), count


def run(scratch, y: np.ndarray, **kw) -> dict:
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1:
        y = np.repeat(y[:, None], 2, axis=1)
    p = write_wav(scratch / "m.wav", y, SR)
    return M.analyse(p, **kw)


# --------------------------------------------------------------------------------------- floor

def test_floor_white_noise(scratch):
    """White noise at -40 dBFS under a pausing programme: level within 1.5 dB, tilt 0 +- 0.5 dB/oct."""
    y = programme(24) + white(24 * SR, -40.0)
    fl = run(scratch, y, reading=False)["floor"]
    assert fl["measurable"] and fl["exposed"]
    assert abs(fl["level_dbfs"] - (-40.0)) <= 1.5
    assert abs(fl["tilt_db_per_oct"]) <= 0.5
    assert abs(fl["snr_db"] - 22.0) <= 3.0


def test_floor_pink_tilt_and_bias_constant(scratch):
    rng = np.random.default_rng(5)
    y = programme(24) + pink(24 * SR, rng) * 10 ** (-45 / 20)
    fl = run(scratch, y, reading=False)["floor"]
    assert fl["exposed"]
    assert abs(fl["level_dbfs"] - (-45.0)) <= 2.0
    assert abs(fl["tilt_db_per_oct"] - (-3.0)) <= 0.7


def test_floor_not_exposed_when_programme_never_pauses(scratch):
    """Held notes with no noise under them: the quietest moments are notes, so no floor is claimed."""
    md = run(scratch, tones(24, note_s=4.0) + 0.3 * tones(24, note_s=3.0, seed=4), reading=False)
    assert md["floor"]["exposed"] is False
    assert md["floor"].get("upper_bound") or not md["floor"]["measurable"]


# ----------------------------------------------------------------------------------- bandwidth

def test_bandwidth_known_filters(scratch):
    """Pink programme through Butterworth-4 band-pass 300 Hz..3 kHz: the -20 dB points are at
    300/1.776 = 169 Hz and 3000*1.776 = 5328 Hz; each edge must be within a third of an octave."""
    y = programme(24, level_db=-14)
    y = sosfilt(butter(4, 3000, "lp", fs=SR, output="sos"), y)
    y = sosfilt(butter(4, 300, "hp", fs=SR, output="sos"), y)
    bw = run(scratch, y + white(len(y), -70.0), reading=False)["bandwidth"]
    third = 1 / 3 + 0.02
    assert abs(math.log2(bw["high_20db_hz"] / 5328)) <= third
    assert abs(math.log2(bw["low_20db_hz"] / 169)) <= third
    assert abs(math.log2(bw["high_3db_hz"] / 3000)) <= third
    assert abs(math.log2(bw["low_3db_hz"] / 300)) <= third
    assert 14 <= bw["high_slope_db_per_oct"] <= 30          # a 24 dB/oct filter, read off a third-octave grid
    assert abs(bw["passband_tilt_db_per_oct"]) <= 1.0       # pink noise = 0 dB/oct in third-octave levels


def test_bandwidth_full_range(scratch):
    bw = run(scratch, programme(20), reading=False)["bandwidth"]
    assert bw["reaches_top"] and bw["high_20db_hz"] is None


# ----------------------------------------------------------------------------------------- hum

def _hum(n, f0, dbs):
    t = np.arange(n) / SR
    return sum(math.sqrt(2) * 10 ** (d / 20) * np.sin(2 * np.pi * f0 * (k + 1) * t + k) for k, d in enumerate(dbs))


@pytest.mark.parametrize("mains", [50.0, 60.0])
def test_hum_recovered(scratch, mains):
    """Three harmonics at -50 / -56 / -60 dBFS: mains family right, summed level within 2 dB."""
    y = sosfilt(butter(4, 250, "hp", fs=SR, output="sos"), programme(24))   # bass that never pauses hides hum
    y = y + _hum(len(y), mains, (-50, -56, -60))
    h = run(scratch, y, reading=False)["hum"]
    assert h["present"] and h["mains_hz"] == int(mains)
    assert h["harmonics"] >= 2                               # the third sits against the programme's low edge
    want = 10 * math.log10(sum(10 ** (d / 10) for d in (-50, -56, -60)))
    assert abs(h["level_dbfs"] - want) <= 2.0
    assert abs(h["offset_pct"]) <= 0.2 and "speed_error_pct~" not in h


def test_hum_off_speed(scratch):
    """Hum recorded with the programme then played 1.5% fast: the offset is read to 0.2%."""
    y = sosfilt(butter(4, 250, "hp", fs=SR, output="sos"), programme(24))
    h = run(scratch, y + _hum(len(y), 60.9, (-45, -52)), reading=False)["hum"]
    assert h["present"] and h["mains_hz"] == 60
    assert abs(h["speed_error_pct~"] - 1.5) <= 0.2


def test_no_hum_no_clicks_no_wow_on_clean(scratch):
    """A clean wide-band stereo programme reads as modern digital with nothing invented."""
    L = programme(30, seed=0, level_db=-16) + 0.4 * tones(30)
    R = programme(30, seed=9, level_db=-16) + 0.4 * tones(30)
    md = run(scratch, np.stack([L, R], axis=1))
    assert md["hum"]["present"] is False
    assert md["clicks"]["rate_per_s"] <= 0.05
    assert md["rotation"]["detected"] is False
    wf = md["wow_flutter"]
    assert not (wf.get("measurable") and (wf["wow"]["detected"] or wf["flutter"]["detected"]))
    assert md["floor"]["measurable"] is False or md["floor"]["exposed"] is False or md["floor"]["snr_db"] > 60
    assert md["stereo"]["reading"] == "stereo"
    assert md["reading"]["candidates"][0]["key"] == "modern_digital"
    assert md["tones"] == []


# -------------------------------------------------------------------------------------- clicks

def test_click_rate_and_size(scratch):
    """4 clicks/s of -14 dBFS impulses over quiet hiss and a pausing programme at -42 dBFS: the counted
    rate is within -40% / +15% of the injected one (clicks under the programme can hide), and the
    estimated rate within 35%."""
    y = programme(24, level_db=-42) + white(24 * SR, -66.0)
    ck_y, count = clicks(len(y), 4.0, -14.0)
    ck = run(scratch, y + ck_y, reading=False)["clicks"]
    assert 0.6 * 4.0 <= ck["rate_per_s"] <= 1.15 * 4.0
    assert abs(ck["rate_est_per_s~"] / 4.0 - 1) <= 0.35
    from scipy.signal import sosfiltfilt
    seen = 20 * math.log10(np.max(np.abs(sosfiltfilt(butter(4, 1500, "hp", fs=SR, output="sos"), ck_y))))
    assert abs(ck["peak_dbfs"]["p50"] - seen) <= 2.0        # sized as the analyser sees it: after its 1.5 kHz high-pass
    assert ck["width_ms_p50"] <= 0.5


def test_drums_are_not_clicks(scratch):
    """Decaying noise bursts (a snare-like hit, 4 per second) are transients, not clicks."""
    rng = np.random.default_rng(3)
    n = 20 * SR
    y = np.zeros(n)
    burst = rng.standard_normal(int(0.08 * SR)) * np.exp(-np.arange(int(0.08 * SR)) / (0.02 * SR))
    for i in range(0, n - len(burst), SR // 4):
        y[i: i + len(burst)] += 0.3 * burst
    assert run(scratch, y + white(n, -70.0), reading=False)["clicks"]["rate_per_s"] <= 0.1


# --------------------------------------------------------------------------------- wow / flutter

def _warp(y, depth_pct, rate_hz):
    from rea_audio.remake.chain import _wow
    return _wow(np.repeat(y[:, None].astype(np.float32), 2, axis=1), SR, {"wow": {"depth_pct": depth_pct, "rate_hz": rate_hz}},
                np.random.default_rng(0))[:, 0]


def test_wow_recovered(scratch):
    """0.4% wow at 1.3 Hz (a 78's rotation rate) on held notes: rate within 0.1 Hz, depth within 30%."""
    wf = run(scratch, _warp(tones(40), 0.4, 1.3), reading=False)["wow_flutter"]
    assert wf["measurable"] and wf["wow"]["detected"]
    assert abs(wf["wow"]["line_hz"] - 1.3) <= 0.1
    assert abs(wf["wow"]["line_depth_pct"] / 0.4 - 1) <= 0.30
    assert wf["flutter"]["detected"] is False


def test_flutter_recovered(scratch):
    """0.25% flutter at 9 Hz: rate within 0.3 Hz, depth within 35%."""
    wf = run(scratch, _warp(tones(40), 0.25, 9.0), reading=False)["wow_flutter"]
    assert wf["measurable"] and wf["flutter"]["detected"]
    assert abs(wf["flutter"]["line_hz"] - 9.0) <= 0.3
    assert abs(wf["flutter"]["line_depth_pct"] / 0.25 - 1) <= 0.35
    assert wf["wow"]["detected"] is False


def test_wow_absent_and_unmeasurable(scratch):
    wf = run(scratch, tones(40), reading=False)["wow_flutter"]
    assert wf["measurable"] and not wf["wow"]["detected"] and not wf["flutter"]["detected"]
    assert wf["wow"]["rms_pct"] <= 0.05
    wf = run(scratch, programme(20), reading=False)["wow_flutter"]      # noise: no steady partial at all
    assert wf["measurable"] is False and wf["why"]


def test_wow_locked_to_the_playing_is_not_the_carrier(scratch):
    """Pitch that bends at 3 Hz while the loudness pulses at 3 Hz (bow strokes): a line, but the player's."""
    y = tones(40)
    t = np.arange(len(y)) / SR
    wf = run(scratch, _warp(y * (1 + 0.6 * np.sin(2 * np.pi * 3.0 * t)) * 0.6, 0.3, 3.0), reading=False)["wow_flutter"]
    assert wf["wow"]["detected"] is False and "rejected" in wf["wow"]
    assert abs(wf["wow"]["line_hz"] - 3.0) <= 0.1


def test_wow_from_hum_line(scratch):
    """No held notes, but a strong hum line recorded before the wobble: the hum carries the wow."""
    y = programme(40, level_db=-24) + _hum(40 * SR, 60.0, (-30, -36, -40))
    wf = run(scratch, _warp(y, 0.5, 0.8), reading=False)["wow_flutter"]
    refs = wf.get("reference_tones") or []
    assert refs and refs[0]["detected"]
    assert abs(refs[0]["line_hz"] - 0.8) <= 0.1
    assert abs(refs[0]["line_depth_pct"] / 0.5 - 1) <= 0.35


# ------------------------------------------------------------------------------------ rotation

def _disc(dur=48.0, rate_hz=1.3, depth_db=3.0, click_rate=0.0):
    """Programme low-passed at 3 kHz; hiss to 9 kHz whose level swings once per revolution."""
    n = int(dur * SR)
    y = sosfilt(butter(6, 3000, "lp", fs=SR, output="sos"), programme(dur, level_db=-16))
    hiss = sosfilt(butter(6, 9000, "lp", fs=SR, output="sos"), white(n, -40.0))
    t = np.arange(n) / SR
    y = y + hiss * 10 ** (depth_db * np.sin(2 * np.pi * rate_hz * t) / 20)
    if click_rate:
        y = y + clicks(n, click_rate, -16.0)[0]
    return y


def test_rotation_78(scratch):
    """Surface noise swinging +-3 dB at 1.30 Hz above the programme band: read as 78 rpm within 2 rpm."""
    md = run(scratch, _disc(rate_hz=1.3), reading=False)
    rot = md["rotation"]
    assert rot["detected"] and rot["matches~"] == "78 rpm"
    assert abs(rot["rpm"] - 78.0) <= 2.0
    assert abs(rot["envelope"]["depth_db"] - 3.0) <= 1.0


def test_rotation_33(scratch):
    rot = run(scratch, _disc(rate_hz=0.5556), reading=False)["rotation"]
    assert rot["detected"] and rot["matches~"] == "33 1/3 rpm"


def test_rotation_not_invented(scratch):
    rot = run(scratch, _disc(depth_db=0.0), reading=False)["rotation"]
    assert rot["detected"] is False
    rot = run(scratch, programme(20), reading=False)["rotation"]         # no noise-only band: not even tried
    assert rot["detected"] is False and rot["measurable"] is False


# -------------------------------------------------------------------------- stereo, digital, misc

def test_stereo_readings(scratch):
    a = programme(16, seed=0, pauses=False)
    b = programme(16, seed=7, pauses=False)
    assert run(scratch, a, reading=False)["stereo"]["reading"] == "mono"
    assert run(scratch, np.stack([a, b], axis=1), reading=False)["stereo"]["reading"] == "stereo"
    # R = L delayed 0.6 ms and band-limited: a widened mono, not two sources
    d = int(0.0006 * SR)
    right = sosfilt(butter(2, 5000, "lp", fs=SR, output="sos"), np.r_[np.zeros(d), a[:-d]])
    st = run(scratch, np.stack([a, right], axis=1), reading=False)["stereo"]
    assert st["reading"] == "one source on two channels~"
    assert st["coherence"] >= 0.9 and abs(abs(st["lag_ms"]) - 0.6) <= 0.15


def test_bit_depth_and_prior_rate(scratch):
    y = np.clip(programme(12, pauses=False, level_db=-12), -1, 1)
    import soundfile as sf
    y8 = (np.round(y * 127).astype(np.int16) * 256)
    sf.write(str(scratch / "m8.wav"), np.stack([y8, y8], axis=1), SR, subtype="PCM_16")
    dg = M.analyse(scratch / "m8.wav", reading=False)["digital"]
    assert dg["bits_used"] == 8
    dg = run(scratch, np.round(y * 127) / 127 * 0.9, reading=False)["digital"]     # 8-bit, then a gain change
    assert dg["bits_used"] == 16 and dg["bits_effective~"] == 8
    from scipy.signal import resample
    low = resample(resample(y, len(y) // 4), len(y))                     # through 11025 Hz and back (brick wall)
    dg = run(scratch, low, reading=False)["digital"]
    assert dg["cliff"] and dg["prior_rate_hz~"] == 11025


def test_clipping(scratch):
    y = np.clip(programme(12, pauses=False, level_db=-8) * 3, -1, 1) * 0.99
    c = run(scratch, y, reading=False)["clipping"]
    assert c["reading"] == "clipped" and c["flat_runs"] >= 20
    assert run(scratch, programme(12), reading=False)["clipping"]["reading"] == "not clipped"


def test_steady_tone_labelled(scratch):
    n = 20 * SR
    t = np.arange(n) / SR
    y = sosfilt(butter(4, 6000, "lp", fs=SR, output="sos"), programme(20))       # a band-limited broadcast
    y = y + white(n, -60) + 10 ** (-45 / 20) * np.sin(2 * np.pi * 15625 * t)
    tn = run(scratch, y, reading=False)["tones"]
    assert tn and abs(tn[0]["hz"] - 15625) <= 6 and "625-line" in tn[0]["label~"]
    assert abs(tn[0]["dbfs"] - (-48.0)) <= 2.0               # a sine of amplitude -45 dBFS is -48 dBFS RMS


def test_loudness(scratch):
    """A -20 dBFS RMS 1 kHz stereo sine is -20 LUFS (BS.1770: 0 dB K-weight at 1 kHz, both channels summed -> +3)."""
    t = np.arange(10 * SR) / SR
    y = math.sqrt(2) * 10 ** (-23 / 20) * np.sin(2 * np.pi * 1000 * t)
    d = run(scratch, y, reading=False)["dynamics"]
    assert abs(d["lufs_i"] - (-20.0)) <= 0.5
    assert abs(d["crest_db"] - 3.0) <= 0.3


def test_room_decay(scratch):
    """Noise bursts through an exponential-decay room of RT60 = 0.6 s: the estimate is within 35%."""
    from scipy.signal import fftconvolve
    rng = np.random.default_rng(4)
    n = 30 * SR
    dry = np.zeros(n)
    for i in range(0, n - SR, int(1.5 * SR)):
        dry[i: i + int(0.15 * SR)] = rng.standard_normal(int(0.15 * SR)) * 0.3
    t = np.arange(int(1.2 * SR)) / SR
    ir = rng.standard_normal(len(t)) * 10 ** (-3 * t / 0.6)
    wet = fftconvolve(dry, ir)[:n]
    rm = run(scratch, wet / np.max(np.abs(wet)) * 0.5, reading=False)["room"]
    assert rm["measurable"]
    assert abs(rm["rt60_s~"] / 0.6 - 1) <= 0.35


# -------------------------------------------------------------------------------------- reading

def test_reading_old_disc(scratch):
    """A horn-like band (250 Hz - 3.5 kHz), hiss 22 dB down, crackle, mono, a 78's swing: the reading
    puts a disc first and never names a wide-band carrier; and it stays labelled as inferred."""
    n = 48 * SR
    y = sosfilt(butter(6, 3200, "lp", fs=SR, output="sos"), programme(48, level_db=-18))
    y = sosfilt(butter(6, 280, "hp", fs=SR, output="sos"), y)
    hiss = sosfilt(butter(6, 9000, "lp", fs=SR, output="sos"), white(n, -40.0))
    t = np.arange(n) / SR
    y = y + hiss * 10 ** (3 * np.sin(2 * np.pi * 1.3 * t) / 20) + clicks(n, 5.0, -16.0)[0]
    rd = run(scratch, y)["reading"]
    keys = [c["key"] for c in rd["candidates"]]
    assert keys[0] in ("acoustic_78", "electrical_78", "transcription_disc")
    assert "modern_digital" not in keys and "tape" not in keys
    assert rd["inferred"] and rd["summary~"] and all(c["for"] for c in rd["candidates"])
    assert rd["era~"][0] < 1930 and rd["era~"][1] <= 1960


def test_short_and_silent(scratch):
    assert run(scratch, np.zeros(SR // 2))["measurable"] is False
    assert run(scratch, np.zeros(5 * SR))["measurable"] is False


def test_methods_cover_every_block(scratch):
    md = run(scratch, programme(12))
    blocks = {k for k, v in md.items() if isinstance(v, (dict, list)) and k != "reading"}
    assert blocks <= set(M.METHODS), blocks - set(M.METHODS)
    assert md["format"] == "medium/1"
    import json
    json.dumps(md)                                           # every value is plain JSON


# ------------------------------------------------------------ round-1 expert fixes (2026-12-12)

def _speechlike(dur: float, seed: int = 0, level_db: float = -20.0) -> np.ndarray:
    """Pink noise with pauses, band-passed 300 Hz - 4 kHz: a narrow programme that leaves the low lines bare."""
    y = programme(dur, seed=seed, level_db=level_db)
    y = sosfilt(butter(4, 300, "hp", fs=SR, output="sos"), y)
    return sosfilt(butter(6, 4000, "lp", fs=SR, output="sos"), y)


def _lines(n: int, f0: float, dbs) -> np.ndarray:
    t = np.arange(n) / SR
    return sum(math.sqrt(2) * 10 ** (d / 20) * np.sin(2 * np.pi * f0 * (k + 1) * t + 0.7 * k) for k, d in enumerate(dbs))


def test_sprocket_35mm_ntsc_transfer(scratch):
    """speech-fdr's newsreel case: a 23.976 x 1..4 series (96 Hz strongest) is film perforations, read to 0.02 fps,
    never mains hum; and a mono narrow programme with it reads film first."""
    y = _speechlike(40)
    y = y + _lines(len(y), 23.976, (-66, -60, -58, -44)) + white(len(y), -62.0)
    md = run(scratch, y)
    sp = md["sprocket"]
    assert sp["detected"] and abs(sp["frame_rate_hz"] - 23.976) <= 0.02, sp
    assert sp["gauge~"].startswith("35 mm") and sp["matches~"].startswith("23.976")
    assert not md["hum"]["present"]                          # 47.95 / 95.9 Hz are not 50 Hz hum at -4%
    assert md["reading"]["candidates"][0]["key"] == "film_tv"
    assert "film perforations" in md["reading"]["carrier_specific"]
    assert any(q["source"] == "sprocket" for q in md["speed~"]["references"])


def test_mains_hum_is_not_a_sprocket(scratch):
    y = _speechlike(30) + _hum(30 * SR, 50.0, (-48, -52, -56))
    md = run(scratch, y, reading=False)
    assert md["hum"]["present"] and md["hum"]["mains_hz"] == 50
    assert md["sprocket"]["detected"] is False


def test_hum_far_off_speed_is_found_and_read_two_ways(scratch):
    """radio-hindenburg's case: 60 Hz hum 3.6% low (57.84 Hz) sits outside the old +-1.8% window."""
    y = _speechlike(40) + _lines(40 * SR, 57.84, (-50, -56)) + white(40 * SR, -60.0)
    h = run(scratch, y, reading=False)["hum"]
    assert h["present"] and h["mains_hz"] == 60, h
    assert abs(h["offset_pct"] - (-3.6)) <= 0.15
    assert h["track"]["std_pct"] < M.HUM_STD_MAX_PCT and h["track"]["persistence"] >= M.HUM_PERSIST_MIN
    assert len(h["readings~"]) == 2 and "slow" in h["readings~"][0] and "true speed" in h["readings~"][1]


def test_a_bass_line_off_mains_is_not_hum(scratch):
    """Held bass notes at A1 / A#1 (55 / 58.27 Hz, inside the widened window) that stop in the pauses: no hum."""
    n = 32 * SR
    t = np.arange(n) / SR
    f = np.where((t % 5.2) < 2.6, 55.0, 58.27)
    ph = 2 * np.pi * np.cumsum(f) / SR
    bass = 10 ** (-24 / 20) * (np.sin(ph) + 0.5 * np.sin(2 * ph)) * gate(n)
    h = run(scratch, _speechlike(32) + bass, reading=False)["hum"]
    assert not h["present"] or abs(h["offset_pct"]) <= 1.8, h


def test_tone_named_only_when_exact(scratch):
    """speech-jfk's 15612.9 Hz whistle is 0.08% off the PAL line rate: near one, not named as one."""
    n = 20 * SR
    t = np.arange(n) / SR
    base = sosfilt(butter(4, 6000, "lp", fs=SR, output="sos"), programme(20)) + white(n, -60)
    tn = run(scratch, base + 10 ** (-45 / 20) * np.sin(2 * np.pi * 15612.9 * t), reading=False)["tones"]
    assert tn and abs(tn[0]["hz"] - 15612.9) <= 2.0
    assert tn[0]["label~"] is None and "625-line" in tn[0]["near~"]


def test_gentle_top_and_wideband_ticks_are_not_a_78(scratch):
    """folk-tuva's case: a programme that falls ~8 dB/oct to -20 dB near 6 kHz plus a few full-band transients
    is a source's own spectrum, not a disc: no disc first, no era, and the ticks are not counted as crackle."""
    n = 36 * SR
    y = sosfilt(butter(2, 1500, "lp", fs=SR, output="sos"), programme(36, level_db=-18)) + white(n, -75.0)
    y = y + sosfilt(butter(4, 14000, "lp", fs=SR, output="sos"), _wide_clicks(n, 1.0, -24.0))
    md = run(scratch, np.stack([y, y], axis=1))
    rd = md["reading"]
    assert md["bandwidth"]["high_slope_db_per_oct"] < M.STEEP_DB_PER_OCT
    top = rd["candidates"][0]["key"] if rd["candidates"] else None
    assert top not in ("acoustic_78", "electrical_78", "transcription_disc") or "no carrier-specific" in rd["summary~"]
    assert rd["era~"] is None
    assert rd["clicks_carrier~"] is False


def _wide_clicks(n: int, rate: float, peak_db: float, seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = np.zeros(n)
    pos = rng.integers(2000, n - 2000, max(1, int(rate * n / SR)))
    y[pos] = 10 ** (peak_db / 20) * rng.choice([-1.0, 1.0], len(pos))
    return y


def test_steep_disc_keeps_its_reading_and_crackle(scratch):
    """The guard rail for the above: a steep 3.2 kHz edge with broadband crackle stays a disc with crackle."""
    n = 40 * SR
    y = sosfilt(butter(6, 3200, "lp", fs=SR, output="sos"), programme(40, level_db=-18))
    y = sosfilt(butter(6, 280, "hp", fs=SR, output="sos"), y)
    y = y + sosfilt(butter(6, 9000, "lp", fs=SR, output="sos"), white(n, -40.0)) + _wide_clicks(n, 4.0, -16.0)
    rd = run(scratch, y)["reading"]
    assert rd["candidates"][0]["key"] in ("acoustic_78", "electrical_78", "transcription_disc")
    assert rd["clicks_carrier~"] is True and rd["era~"] is not None


def test_speed_block_reads_a_quarter_tone_both_ways():
    """old-bessie's case: -48 cents from A440 is either 2.7% slow (key as read) or 3.0% fast (a semitone lower)."""
    sp = M.speed_block({"hum": {"present": False}}, -48.0, "song")
    t = sp["references"][0]
    assert t["source"] == "tuning" and t["key_ambiguous"]
    assert abs(t["speed_pct~"] - (-2.73)) <= 0.05 and abs(t["alt_speed_pct~"] - 3.05) <= 0.05
    assert M.speed_block({"hum": {"present": False}}, -48.0, "speech")["references"] == []     # a voice has no A440
    # tuning at A440 against hum 1.4% fast: they disagree, and both are printed (fiddle-stepp)
    sp = M.speed_block({"hum": {"present": True, "speed_error_pct~": 1.4, "mains_hz": 60, "fundamental_hz": 60.84}}, -10.0, "song")
    assert sp["agree"] is False and "disagree" in sp["summary~"] and "+1.4%" in sp["summary~"]
    # on-frequency hum is not a speed reference
    sp = M.speed_block({"hum": {"present": True, "mains_hz": 60}}, None, "song")
    assert sp["references"] == [] and sp["notes"]


def test_source_context_years_and_weight():
    c = M.source_context({"title": "Bessie Smith - St. Louis Blues, 1925"}, {"upload_date": "20120324",
                         "description": "Parlophone ca 1935 (British re-edition of the US Columbia from 1925)"})
    assert c["stated_year~"] == 1925 and c["from"] == "title" and c["weight"] == 0 and c["uploaded"] == 2012
    c = M.source_context({"title": "Konguroi (Live on KEXP)"}, {"description": "live in the studio. Recorded August 15, 2017."})
    assert c["stated_year~"] == 2017 and c["from"] == "description"
    c = M.source_context({"title": "Declares War on Japan"}, {"description": "the day after Pearl Harbor"},
                         transcript="yesterday December 7th, 1941, a date which will live", kind="speech")
    assert c["stated_year~"] == 1941 and c["from"] == "transcript"
    assert M.source_context({"title": "Declares War"}, {}, transcript="in 1941", kind="song").get("stated_year~") is None


def test_context_conflict_is_flagged_not_weighed(scratch):
    """A disc-sounding file whose source says 2017: no weight moves (every score and share is the plain reading's),
    but every carrier that had ended by 2017 is ruled out, listed with the conflict, and never named as the reading."""
    from rea_audio import medium_words as W
    y = sosfilt(butter(6, 3200, "lp", fs=SR, output="sos"), programme(30, level_db=-18))
    y = sosfilt(butter(6, 280, "hp", fs=SR, output="sos"), y) + white(30 * SR, -40.0) + clicks(30 * SR, 5.0, -14.0)[0]
    p = write_wav(scratch / "c.wav", np.repeat(y[:, None], 2, axis=1).astype(np.float32), SR)
    plain = M.analyse(p)["reading"]
    ctx = M.source_context({"title": "a session, recorded 2017"}, {})
    got = M.analyse(p, context=ctx)
    rd = got["reading"]
    assert [(c["key"], c["score"], c["share"]) for c in rd["ruled_out"]] == \
        [(c["key"], c["score"], c["share"]) for c in plain["candidates"] if c["era"][1] < 2017]
    assert not any(c["era"][1] < 2017 for c in rd["candidates"])
    assert got["context~"]["stated_year~"] == 2017 and "the source says 2017" in rd["conflict~"]
    assert "2017" in rd["summary~"] and W.card(got)["reading"] == "modern or unknown"


def test_colour_is_the_common_mode_of_the_stems(scratch):
    """Two different programmes through the same horn-like EQ (dip at 1.2 kHz, peak at 2.4 kHz): the colour
    curve finds both, because every stem shares them."""
    from rea_audio.remake import chain as C
    g = C._curve_gain([[600.0, 0.0], [1200.0, -10.0], [1700.0, 0.0], [2400.0, 9.0], [3400.0, 0.0]], 12.0)
    stems = {}
    for i, name in enumerate(("vocals", "other", "piano")):
        y = sosfilt(butter(6, 200, "hp", fs=SR, output="sos"), programme(20, seed=20 + i, level_db=-20))
        y = C._fft_gain(np.repeat(y[:, None], 2, axis=1).astype(np.float32), SR, g)
        stems[name] = write_wav(scratch / f"{name}.wav", y, SR)
    col = M._colour(stems, {"low_20db_hz": 150.0, "high_20db_hz": 6000.0}, "song", SR)
    assert col["measurable"] and len(col["sources"]) == 3
    lo = min(col["curve"], key=lambda q: q[1])
    hi = max(col["curve"], key=lambda q: q[1])
    assert 1000 <= lo[0] <= 1450 and 2000 <= hi[0] <= 2900 and col["range_db"] >= 12


def test_colour_of_speech_is_against_the_standard_spectrum(scratch):
    """A talker with exactly the ANSI LTASS shape reads flat; with a +8 dB 1.6 kHz presence bump it reads that."""
    from rea_audio.remake import chain as C
    table = [[float(c), M.LTASS_SPECTRUM_DB[c] + 10 * math.log10(c * (2 ** (1 / 6) - 2 ** (-1 / 6))) - 80]
             for c in sorted(M.LTASS_SPECTRUM_DB)]
    rng = np.random.default_rng(3)
    y = C._shaped_noise(20 * SR, SR, table, rng)
    flat = write_wav(scratch / "flat.wav", np.repeat(y[:, None], 2, axis=1), SR)
    col = M._colour({"speech": flat}, {"low_20db_hz": 100.0, "high_20db_hz": 9000.0}, "speech", SR)
    assert col["measurable"] and col["range_db"] <= 3.0
    bump = C._fft_gain(np.repeat(y[:, None], 2, axis=1), SR, C._curve_gain([[800.0, 0.0], [1600.0, 8.0], [3200.0, 0.0]], 12.0))
    col = M._colour({"speech": write_wav(scratch / "bump.wav", bump, SR)}, {"low_20db_hz": 100.0, "high_20db_hz": 9000.0}, "speech", SR)
    assert 1250 <= max(col["curve"], key=lambda q: q[1])[0] <= 2000


def test_digital_silence_at_the_ends_is_a_restoration_trace(scratch):
    """old-bessie / old-caruso: an analogue lead-in is never silent, so seconds of digital zero mean an edit."""
    n = 40 * SR
    y = sosfilt(butter(6, 3200, "lp", fs=SR, output="sos"), programme(40, level_db=-18))
    y = sosfilt(butter(6, 280, "hp", fs=SR, output="sos"), y) + white(n, -66.0)
    y[: 4 * SR] = 0.0
    y[-6 * SR:] = 0.0
    md = run(scratch, y)
    assert abs(md["level"]["lead_silence_s"] - 4.0) <= 0.3 and abs(md["level"]["tail_silence_s"] - 6.0) <= 0.3
    ev = [e for p in md["reading"]["processing"] for e in p["evidence"]]
    assert any("digital silence" in e for e in ev)


def test_true_peak_and_decode_clamp(scratch):
    t = np.arange(10 * SR) / SR
    y = 0.999 * np.sin(2 * np.pi * (SR / 4) * t + math.pi / 4)        # samples at 0.707 of a full-scale wave
    d = run(scratch, y, reading=False)["dynamics"]
    assert d["true_peak_dbtp"] >= -0.2 and d["plr_db"] is not None
    y = np.clip(programme(12, pauses=False, level_db=-6) * 3, -1, 1)
    c = run(scratch, y, reading=False, probe={"codec": "opus", "lossy": True})["clipping"]
    assert c.get("clamped_by_decode~") and "clamps" in c["note"]


def test_stated_date_promotes_the_first_compatible_carrier(scratch):
    """speech-jfk (1962) read 'electrical 78' because the date only printed a conflict. A disc-like clip that reads
    acoustic-era 78 first: with 'recorded 1940' in the title the 78 (ended 1927) is ruled out, and the card, the
    short name, the headline, origin~ and the chain's carrier all name the first carrier that can be from 1940."""
    from rea_audio import medium_words as W
    from rea_audio.remake import chain as C
    y = sosfilt(butter(6, 3200, "lp", fs=SR, output="sos"), programme(30, level_db=-18))
    y = sosfilt(butter(6, 280, "hp", fs=SR, output="sos"), y) + white(30 * SR, -40.0) + clicks(30 * SR, 5.0, -14.0)[0]
    p = write_wav(scratch / "d.wav", np.repeat(y[:, None], 2, axis=1).astype(np.float32), SR)
    plain = M.analyse(p)["reading"]
    assert plain["candidates"][0]["key"] == "acoustic_78"
    got = M.analyse(p, context=M.source_context({"title": "a talk, recorded 1940"}, {}))
    rd = got["reading"]
    first = next(c for c in plain["candidates"] if c["era"][1] >= 1940)
    assert [c["key"] for c in rd["ruled_out"]] == ["acoustic_78"] and rd["candidates"][0]["key"] == first["key"]
    assert rd["candidates"][0]["share"] == first["share"]                       # no weight moved
    assert W.card(got)["reading"] == first["medium~"].split(" (")[0] and W.short(got).startswith(first["medium~"][:10])
    assert "acoustic" not in rd["summary~"] and (rd["origin~"] or {}).get("key") != "acoustic_78"
    assert "ruled out by that date: acoustic-era 78~" in rd["conflict~"]
    ch = C.build(got, name="d")
    assert ch["target"]["carrier~"] == first["key"] and ch["as_carrier~"].get("carrier~") == first["key"]
    # a year read from a transcript is too weak to rule anything out: it only prints the conflict
    t = M.analyse(p, context=M.source_context({"title": "a talk"}, {}, transcript="in 1940 we", kind="speech"))
    assert t["reading"]["candidates"][0]["key"] == "acoustic_78" and not t["reading"]["ruled_out"]


def test_speed_names_both_keys_from_key_between():
    """old-bessie: a D-major cadence 52 cents sharp (the sound sits ~48 c under Eb). The tuning reader reads it
    off the grid; the speed~ words then name both keys: 2.7% slow if it was played in Eb, 3.0% fast if in D. They
    never say 'key as read' (old-bessie's reader picked D and the old words put 'slow' on it)."""
    from rea_audio import tuning
    n = 12 * SR
    t = np.arange(n) / SR
    y = np.zeros(n)
    for i, chord in enumerate(((62, 66, 69), (67, 71, 74), (69, 73, 76), (62, 66, 69))):   # D G A D
        a, b = i * 3 * SR, (i + 1) * 3 * SR
        for m in chord:
            f = 440.0 * 2 ** ((m - 69 + 0.52) / 12)
            y[a:b] += sum(np.sin(2 * np.pi * f * k * t[a:b]) / k for k in (1, 2, 3)) * np.hanning(b - a)
    cents = tuning.reference((y * 0.1).astype(np.float32), SR)["cents"]
    assert abs(abs(cents) - 50) <= 6 and (cents < 0 and abs(cents + 48) <= 6 or cents > 0 and abs(cents - 52) <= 6)
    sp = M.speed_block({}, cents, "song", ["D major", "Eb major"])
    ref = sp["references"][0]
    import re
    assert re.search(r"played in Eb major, this copy runs 2\.[6-9]% slow; if in D major, (2\.9|3\.0|3\.1)% fast", ref["reading"])
    assert "key as read" not in ref["reading"] and ref["key_ambiguous"]
    assert {q["key"]: q["speed_pct~"] > 0 for q in ref["if_played_in"]} == {"D major": True, "Eb major": False}
    neutral = M.speed_block({}, cents, "song")["references"][0]["reading"]          # no key names: neutral words
    assert "upper of the two neighbouring keys" in neutral and "key as read" not in neutral


def test_clipping_and_true_peak_read_on_the_float_decode(scratch):
    """anime-gurenge: the 16-bit master clamps the codec's overshoot into 3314 'flat tops' and a true peak of
    +1.1 dBTP; the float decode holds 36951 samples over full scale and +2.5 dBTP. With the source file given, the
    clipping row and true peak come from the float decode and the flat tops are not called clipping."""
    import soundfile as sf
    rng = np.random.default_rng(5)
    n = 10 * SR
    y = programme(10, seed=7, level_db=-8, pauses=False)
    y = np.tanh(3 * y) * 0.97 + 0.08 * rng.standard_normal(n) * np.abs(np.tanh(3 * y))   # loud, limited, overshoots
    st = np.repeat(y[:, None], 2, axis=1).astype(np.float32)
    src = scratch / "src.wav"
    sf.write(str(src), st, SR, subtype="FLOAT")
    master = write_wav(scratch / "m.wav", np.clip(st, -1.0, 1.0), SR)
    assert int(np.sum(np.abs(st) > 1.0)) > 100
    old = M.analyse(master, probe={"codec": "opus", "lossy": True})
    new = M.analyse(master, probe={"codec": "opus", "lossy": True}, float_source=src)
    assert old["clipping"]["reading"] == "clipped" and old["clipping"].get("clamped_by_decode~")
    cl = new["clipping"]
    assert cl["decode"].startswith("float32") and cl["over_full_scale_samples"] > 100 and cl["reading"] != "clipped"
    assert cl["peak_dbfs"] > 0 and new["dynamics"]["true_peak_of"].startswith("float")
    assert new["dynamics"]["true_peak_dbtp"] >= cl["peak_dbfs"] - 0.01
    assert M.analyse(master, float_source=scratch / "missing.wav")["clipping"]["decode"].startswith("16-bit")
