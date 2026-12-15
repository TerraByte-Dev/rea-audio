"""Synthetic overdriven chords and native patch regression tests."""

import base64

import numpy as np
import pytest
from scipy import signal

from rea_audio.dsynth import guitar, native, transcribe as tr
from rea_audio.remake import remix
from rea_audio.util import SR


@pytest.mark.parametrize("keys", [(45,), (59,), (55, 62), (60, 67), (45, 52, 57), (53, 60, 65)])
def test_distorted_fifth_does_not_become_a_low_phantom_note(keys):
    t = np.arange(SR * 2) / SR
    strings = sum(np.sin(2 * np.pi * native._hz(k) * t) for k in keys)
    mono = (np.tanh(3 * strings) * (t > 0.35)).astype("f")
    s = tr._frames(mono[:, None], 120, 4608, tr.SIZE, 1400)
    rows, _ = guitar._strokes(s, mono, 120)
    assert [k for _, _, k, _, _ in rows] == list(keys)
    assert abs(rows[0][0] - 0.35 * 96) <= 2
    assert all(a[0] + 1 == b[0] for a, b in zip(rows, rows[1:]))
    if len(keys) > 1:
        assert all(not bends for *_, bends in rows)


def test_distortion_detector_ignores_volume_and_rejects_clean_strings():
    t = np.arange(SR) / SR
    clean = np.sin(2 * np.pi * 220 * t) + 0.71 * np.sin(2 * np.pi * 330 * t)
    assert guitar._drive(clean) is None
    assert guitar._drive(clean * 0) is None
    # A broad distorted body, with the high end rolled off by a cabinet.
    noise = np.random.default_rng(57).standard_normal(len(t))
    filt = signal.butter(4, (300, 3600), fs=SR, btype="band", output="sos")
    overdrive = signal.sosfilt(filt, np.tanh(2 * (clean + noise)))
    profile = guitar._drive(overdrive)
    assert profile is not None
    assert guitar._drive(0.07 * overdrive) == pytest.approx(profile)


def test_separate_performances_and_portable_amp(monkeypatch):
    monkeypatch.setattr(guitar, "_drive", lambda _: (0.32, 2350, 4200))
    t = np.arange(SR * 2) / SR
    y = np.column_stack([np.tanh(3 * np.sin(2 * np.pi * native._hz(k) * t)) for k in (45, 59)]).astype("f")
    lines = list(tr.pitched(y, "guitar", "Guitar", 120))
    assert [line.name for line in lines] == ["Guitar", "Guitar II"]
    assert [{event[2] for event in line.rows} for line in lines] == [{45}, {59}]
    root = remix._project(lines, 120)
    for track in root.iter("instrumenttrack"):
        assert track.find("instrument/watsyn") is not None
        assert [e.get("name") for e in track.findall("fxchain/effect")] == [
            "waveshaper",
            "dualfilter",
            "dualfilter",
            "reverbsc",
        ]
    alternate, changes = remix._variation(root, "Guitar", 0)
    remix._guard(root, alternate, "Guitar", 0, changes)
    assert not root.findall(".//fxchannel//effect")


@pytest.mark.parametrize("grit", [0.24, 0.36, 0.46])
def test_pick_texture_fades_to_a_more_harmonic_string(grit):
    track = guitar._instrument("Guitar", (grit, 2329, 4328), 0)
    w = track.find(".//watsyn")

    def between_harmonics(name):
        assert w.get(name + "_mult") == "1"
        grid = np.frombuffer(base64.b64decode(w.get(name + "_wave")), dtype="<f4")
        energy = abs(np.fft.rfft(grid)) ** 2
        return energy[np.arange(len(energy)) % 8 != 0].sum() / energy.sum()

    assert between_harmonics("a2") < 0.35
    assert between_harmonics("b2") > 0.6
    assert track.find(".//eldata").get("fwet") == "1"
    assert float(track.find(".//elcut").get("amt")) > 0


def test_pick_strength_and_vibrato_survive_transcription():
    t = np.arange(2 * SR) / SR
    mono = np.zeros_like(t)
    for start, length, strength in [(0.16, 0.31, 0.26), (0.57, 0.32, 0.72), (1.04, 0.87, 0.58)]:
        a = t - start
        phase = 2 * np.pi * native._hz(55) * a + 0.5 * np.sin(2 * np.pi * 5 * a)
        mono += strength * np.tanh(3 * np.sin(phase)) * (a >= 0) * (a < length)
    mono = mono.astype("f")
    s = tr._frames(mono[:, None], 120, 4608, tr.SIZE, 1400)
    rows, _ = guitar._strokes(s, mono, 120)
    assert [r[2] for r in rows] == [55] * 3
    assert 0 < rows[0][3] < rows[2][3] < rows[1][3] <= 200
    t, length, _, _, bends = rows[-1]
    assert abs(t - 1.04 * 96) <= 2
    assert abs(length - 0.87 * 96) <= 3
    assert all(0 <= pos < length for pos, _ in bends)
    offsets = [v for _, v in bends]
    assert min(offsets) < -0.06 and max(offsets) > 0.06


def test_sustain_ignores_a_brief_octave_but_keeps_a_real_pick_and_a_rest():
    gestures = [
        [0, 36, 54, [0], False, True],
        [36, 12, 66, [0], False, False],
        [48, 36, 54, [0], False, False],
        [84, 14, 54, [0], False, True],
        [108, 22, 54, [0], False, False],
    ]
    assert [g[:3] for g in guitar._connect(gestures, 2 / 96)] == [[0, 84, 54], [84, 14, 54], [108, 22, 54]]


def test_changing_overtones_only_shorten_a_stroke_if_it_also_decays(monkeypatch):
    # A rapidly moving resonance, under a single stable fret estimate.
    spec = np.zeros((7, 1400), dtype="f")
    spec[np.arange(7), np.arange(7) * 50 + 40] = 1
    monkeypatch.setattr(
        guitar, "_frets", lambda _: (np.full(7, 55), np.zeros(7), np.zeros(7), np.zeros(7), np.ones(7))
    )
    monkeypatch.setattr(guitar, "_movement", lambda *_: np.zeros(7))
    t = np.arange(round(14 * SR / 96)) / SR
    ringing = np.sin(2 * np.pi * 220 * t)
    sustained, _ = guitar._strokes(spec, ringing, 120)
    muted, _ = guitar._strokes(spec, ringing * np.exp(-12 * t), 120)
    assert sustained[0][1] == 14
    assert 0 < muted[0][1] < 10


def test_slide_requires_a_connected_single_string_without_a_pick():
    def end_pitch(start=24, chord=(0,), muted=False, picked=False):
        following = (start, 24, 59, chord, muted, picked)
        return guitar._bends(0, 24, 57, np.full(12, 57.0), 2 / 96, following)[-1][1]

    assert 0.9 < end_pitch() < 2
    assert end_pitch(start=26) == end_pitch(chord=(0, 7)) == end_pitch(muted=True) == end_pitch(picked=True) == 0


def test_octave_accent_requires_a_swell_and_ends_within_the_held_note():
    s = np.zeros((48, 1400), dtype="f")
    partials = np.rint(native._hz(55) * tr.SIZE / SR * np.array([1, 2, 4, 6, 8])).astype(int)
    s[:, partials[0]] = 1
    assert guitar._upper_string(s, 0, 96, 55, 90, 2 / 96) is None
    s[:, partials[1:]] = 1
    assert guitar._upper_string(s, 0, 96, 55, 90, 2 / 96) is None
    s[:16, partials[1:]] = s[31:, partials[1:]] = 0
    t, n, key, velocity, bends = guitar._upper_string(s, 0, 96, 55, 90, 2 / 96)
    assert 28 <= t < t + n <= 68
    assert key == 67 and 0 < velocity < 90 and not bends
