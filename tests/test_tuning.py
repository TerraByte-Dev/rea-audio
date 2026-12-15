"""Pitch as data (rea_audio.tuning) and the harmony fixes that ride on it: reference pitch at 1 cent
with the wrap unwrapped, the speed flag, per-degree cents and inflection, the pitch set, the drone
gate, voice ranges, tuned drums, chord fit and slash spelling. Synthetic audio only: plumbing, not
accuracy claims. The real-clip numbers that motivated each test are in the comments."""

from __future__ import annotations

import json

import numpy as np
import pytest

import synth
from rea_audio import harmony, mix, theory, tuning
from rea_audio.util import write_wav

SR22 = 22050


def _hz(midi: float, cents: float = 0.0) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12 + cents / 1200.0)


def _melody(midis, cents=0.0, note_s=0.5, sr=SR22, per_note_cents=None, harmonics=(1.0, 0.5, 0.25, 0.12)):
    parts = []
    for i, m in enumerate(midis):
        c = cents + (per_note_cents or {}).get(m % 12, 0.0)
        parts.append(synth.tone(_hz(m, c), note_s, sr, harmonics=harmonics, attack=0.02, release=0.04))
    return np.concatenate(parts).astype(np.float32) * 0.3


# ---------------------------------------------------------------- reference pitch


@pytest.mark.parametrize("cents", [0.0, 16.0, -12.0, -48.0, 47.0])
def test_reference_reads_the_offset_to_a_cent_or_two(cents):
    """anthem-mongolia +16, fiddle-stepp -12, old-bessie -48 (librosa.estimate_tuning stopped at its
    -50 limit there)."""
    y = _melody([57, 60, 62, 64, 65, 67, 69, 72] * 3, cents=cents)
    got = tuning.reference(y, SR22)["cents"]
    assert abs(((got - cents) + 50) % 100 - 50) <= 2.5


def test_reference_does_not_split_a_quarter_tone_record():
    """Half the notes at -49, half at +49 (the same place on a circle): the answer sits at the wrap,
    never at 0 (a linear mean of the two would say 'in tune')."""
    y = np.concatenate([_melody([60, 64, 67] * 4, cents=-49.0), _melody([62, 65, 69] * 4, cents=49.0)])
    got = tuning.reference(y, SR22)["cents"]
    assert abs(got) >= 45


def test_mix_tuning_cents_uses_the_circular_reading():
    y = _melody([57, 60, 64, 67, 69] * 4, cents=-48.0)
    assert abs(mix.tuning_cents(y, SR22) + 48) <= 2.5


def test_speed_flag_only_past_30_cents_and_gives_both_rates():
    assert tuning.speed_flag(16.0) is None and tuning.speed_flag(-30.0) is None
    f = tuning.speed_flag(-48.0, {"between": ["D major", "Eb major"]})
    assert f["rate_to_upper"] == pytest.approx(2 ** (48 / 1200), abs=1e-3)
    assert f["rate_to_lower"] == pytest.approx(2 ** (-52 / 1200), abs=1e-3)
    assert "between D major and Eb major" in f["text"] and "~" in f["text"]


def test_between_keys_names_the_two_neighbours():
    key = {"tonic_pc": 2, "mode": "major"}
    assert harmony.between_keys(key, {"key": "D#"}, -48.0) == ["D major", "Eb major"]
    assert harmony.between_keys(key, None, 40.0) == ["D major", "Eb major"]
    assert harmony.between_keys(key, None, -40.0) == ["Db major", "D major"]


# ---------------------------------------------------------------- degrees, inflection, pitch set


def test_degrees_mark_an_inflected_degree_and_keep_the_rest_on_the_grid():
    """folk-tuva: the F-region degree sits -20.8 c while the others are within ~1 c."""
    mel = [56, 61, 63, 65, 66, 68, 63, 61, 65, 63, 56, 66] * 3       # G# C# D# F F# over G#
    y = _melody(mel, per_note_cents={5: -20.0})
    f0 = tuning.f0_track(y, SR22)
    degs = {d["pc"]: d for d in tuning.degrees(f0, 0.0, 8)}
    assert degs[5]["inflected"] and -26 <= degs[5]["cents"] <= -14
    assert degs[5]["degree"] == "6"
    for pc in (8, 1, 3, 6):
        assert not degs[pc]["inflected"] and abs(degs[pc]["cents"]) <= 5


def test_degrees_read_against_the_measured_reference_not_a440():
    mel = [60, 62, 64, 65, 67, 69, 71, 72] * 3
    f0 = tuning.f0_track(_melody(mel, cents=-48.0), SR22)
    assert all(not d["inflected"] for d in tuning.degrees(f0, -48.0, 0))
    assert all(d["inflected"] for d in tuning.degrees(f0, 0.0, 0))


def test_pitch_set_is_cents_above_its_first_member():
    degs = [{"pc": pc, "name": n, "share": 0.1, "cents": 0.0, "inflected": False}
            for pc, n in zip([0, 2, 4, 5, 7, 9, 11], "CDEFGAB")]
    assert [p["cents"] for p in tuning.pitch_set(degs, 0)] == [0, 200, 400, 500, 700, 900, 1100]
    degs[2]["cents"] = -14.0
    assert tuning.pitch_set(degs, 0)[2]["cents"] == 386


# ---------------------------------------------------------------- drone


def _drone_track(dur=24.0, sr=SR22):
    """A held G#2 (+ its fifth an octave up, quieter) under a pentatonic melody: throat singing over a
    drone, folk-tuva's shape (82% of the bass stem's voiced time on G#2)."""
    n = int(dur * sr)
    y = synth.tone(_hz(44), dur, sr, attack=0.3, release=0.3)[:n] * 0.6
    y[: len(synth.tone(_hz(63), dur, sr))] += synth.tone(_hz(63), dur, sr)[:n] * 0.15
    mel = _melody([68, 70, 73, 75, 78, 75, 73, 70] * 6, note_s=0.5, sr=sr)
    y[: len(mel)] += mel[:n]
    return y.astype(np.float32)


def test_drone_test_fires_on_a_held_note_under_a_melody():
    low, dt = tuning.low_register(_drone_track(), SR22, 0.0)
    d = tuning.drone(low, dt, [{"id": "sec_01", "start": 0.0, "end": 12.0}, {"id": "sec_02", "start": 12.0, "end": 24.0}])
    assert d["is_drone"] and d["pc"] == 8 and d["sections"] == ["sec_01", "sec_02"]


def test_drone_test_stays_off_for_a_moving_bass():
    bar = 2.0
    y = (synth.bass_track(synth.PROGRESSION_AM, bar, 12, SR22) * 0.6
         + synth.chord_track(synth.PROGRESSION_AM, bar, 12, SR22)).astype(np.float32)
    low, dt = tuning.low_register(y, SR22, 0.0)
    assert not tuning.drone(low, dt)["is_drone"]


def test_mains_hum_is_never_the_low_note():
    """fiddle-stepp: a 61 Hz hum under a disc that carries nothing below 168 Hz read as B1 in 27-44%
    of frames."""
    dur = 16.0
    t = np.arange(int(dur * SR22)) / SR22
    hum = 0.5 * np.sin(2 * np.pi * 60.0 * t)
    y = (hum + _drone_track(dur)[: len(t)]).astype(np.float32)
    low, _ = tuning.low_register(y, SR22, 0.0)
    v = low[low >= 0]
    assert np.mean(v % 12 == 11) < 0.05 and np.mean(v % 12 == 8) > 0.6


def _secs(n, bar):
    return [{"id": "sec_01", "start": 0.0, "end": n * bar / 2}, {"id": "sec_02", "start": n * bar / 2, "end": n * bar}]


def test_harmony_moves_chords_off_the_chart_over_a_drone():
    n, bar = 12, 2.0
    y = _drone_track(n * bar)
    secs = _secs(n, bar)
    bars = [{"n": i + 1, "t0": i * bar, "t1": (i + 1) * bar, "beats": 4} for i in range(n)]
    hm = harmony.analyse(y, y, SR22, 0.0, bars, secs, None)
    assert hm["drone"]["is_drone"]
    assert hm["chords"] == [] and all(c["roman"] is None for c in hm["chords_over_drone"])
    assert hm["key"]["functional"] is False and hm["drone"]["pc"] == 8
    name = hm["drone"]["name"]                                      # G# or Ab, from whatever key was read
    assert name in ("G#", "Ab") and hm["key"]["drone"].startswith(f"drone on {name}~")
    assert all(s.get("drone", {}).get("name") == name for s in secs)


def test_harmony_keeps_chords_when_there_is_no_drone():
    n, bar = 8, 2.0
    y = (synth.chord_track(synth.PROGRESSION_AM, bar, n, SR22)
         + 0.6 * synth.bass_track(synth.PROGRESSION_AM, bar, n, SR22)).astype(np.float32)
    secs = [{"id": "sec_01", "start": 0.0, "end": n * bar}]
    bars = [{"n": i + 1, "t0": i * bar, "t1": (i + 1) * bar, "beats": 4} for i in range(n)]
    hm = harmony.analyse(y, None, SR22, 0.0, bars, secs, None)
    assert not hm["drone"]["is_drone"] and len(hm["chords"]) == 8
    assert hm["key"].get("functional", True) and "between" not in hm["key"]


def test_harmony_far_off_a440_reads_between_two_keys():
    """old-bessie: -48 c, three readers splitting D / D# / Eb, 34 of 34 chords disagreeing."""
    n, bar = 8, 2.0
    y = synth.chord_track([(2, "maj"), (7, "maj"), (9, "maj"), (2, "maj")], bar, n, SR22).astype(np.float32)
    secs = [{"id": "sec_01", "start": 0.0, "end": n * bar}]
    bars = [{"n": i + 1, "t0": i * bar, "t1": (i + 1) * bar, "beats": 4} for i in range(n)]
    hm = harmony.analyse(y, None, SR22, -45.0, bars, secs, None)
    assert hm["key"]["confidence"] <= 0.5 and len(hm["key"]["between"]) == 2


# ---------------------------------------------------------------- chord fit and spelling


def test_chord_fit_counts_raised_minor_degrees_and_borrowed_chords():
    """anime-gurenge: B7/D# in E minor was counted inside '100% of E minor's scale'."""
    kind, why = harmony.chord_fit({"root_pc": 11, "quality": "7", "bass_pc": 3}, 4, "minor")
    assert kind == "raised" and why.startswith("V7 in a minor key")
    assert harmony.chord_fit({"root_pc": 9, "quality": "min", "bass_pc": 9}, 4, "minor")[0] == "in"
    assert harmony.chord_fit({"root_pc": 5, "quality": "min", "bass_pc": 5}, 0, "major") == \
        ("borrowed", "borrowed from the parallel minor")
    assert harmony.chord_fit({"root_pc": 10, "quality": "maj", "bass_pc": 10}, 4, "minor")[0] == "outside"
    # folk-tuva: "IV (C#)" next to "100% in scale": its 3rd E# is G# minor's raised 6th, not natural minor
    assert harmony.chord_fit({"root_pc": 1, "quality": "maj", "bass_pc": 1}, 8, "minor")[0] == "raised"


def test_in_key_share_counts_chord_tones_not_roots():
    n, bar = 8, 2.0
    prog = [(4, "min"), (9, "min"), (11, "maj"), (4, "min")]       # Em Am B Em: B's D# is the raised 7th
    y = (synth.chord_track(prog, bar, n, SR22) + 0.6 * synth.bass_track(prog, bar, n, SR22)).astype(np.float32)
    secs = [{"id": "sec_01", "start": 0.0, "end": n * bar}]
    bars = [{"n": i + 1, "t0": i * bar, "t1": (i + 1) * bar, "beats": 4} for i in range(n)]
    hm = harmony.analyse(y, None, SR22, 0.0, bars, secs, None)
    k = hm["key"]
    assert not hm["drone"]["is_drone"]          # a bass walking I-iv-V-i (E half the time) is not a drone
    assert k["name"] == "E minor"
    assert k["chords_in_key_share"] == pytest.approx(0.75, abs=0.05) and k["chord_fit"]["raised"] == pytest.approx(0.25, abs=0.05)
    assert [c.get("colour", "")[:2] for c in hm["chords"][:4]] == ["", "", "V ", ""]


@pytest.mark.parametrize("args,want", [
    ((11, "7", 3, "G", 4, "minor"), "B7/D#"),     # anime-gurenge printed B7/Eb
    ((11, "7", 3, "G"), "B7/D#"),                 # review.py's call (no tonic): bass spelled from the root
    ((5, "min7", 3, "Ab", 8, "major"), "Fm7/Eb"),
    ((10, "min7", 1, "Ab", 8, "major"), "Bbm7/Db"),
    ((9, "7", 1, "G", 4, "minor"), "A7/C#"),
    ((3, "dim", None, "G", 4, "minor"), "D#dim"),  # the raised 7th as a root: never Ebdim in E minor
])
def test_symbol_spells_slash_basses_from_the_chord(args, want):
    assert harmony.symbol(*args) == want


@pytest.mark.parametrize("pc,tonic,mode,want", [
    (3, 4, "minor", "D#"), (1, 4, "minor", "C#"), (10, 4, "minor", "A#"), (0, 4, "minor", "C"),
    (5, 8, "minor", "E#"), (3, 8, "major", "Eb"), (4, 8, "major", "E"), (10, 2, "major", "Bb"),
])
def test_spell_pc_follows_the_key(pc, tonic, mode, want):
    assert theory.spell_pc(pc, tonic, mode) == want


# ---------------------------------------------------------------- voice range


def test_voice_range_is_a_range_and_a_centre():
    """old-bessie's vocal was named 'A2' and old-caruso's 'E5' (one sampler root note); the sung lines
    sit around D#4 (303.8 Hz) and F4 (353.8 Hz). A synthetic voice centred on D#4 (with vibrato) must come back within one
    semitone, low and high in order."""
    sr = SR22
    parts = []
    for m in [51, 55, 58, 63, 63, 65, 67, 68, 63, 60, 58, 63] * 3:
        dur = 0.8
        t = np.arange(int(dur * sr)) / sr
        f = _hz(m) * 2 ** (25 * np.sin(2 * np.pi * 5.5 * t) / 1200)          # 5.5 Hz vibrato, +-25 c
        ph = 2 * np.pi * np.cumsum(f) / sr
        parts.append(0.3 * (np.sin(ph) + 0.4 * np.sin(2 * ph) + 0.2 * np.sin(3 * ph)) * np.hanning(len(t)) ** 0.3)
    f0 = tuning.voice_f0(np.concatenate(parts).astype(np.float32), sr)
    v = tuning.voice_range(f0)
    assert v is not None
    assert abs(tuning.midi_of(v["centre_hz"]) - 63) <= 1.0
    assert v["low_hz"] < v["centre_hz"] < v["high_hz"]
    assert v["text"].count("-") == 1 and "centre" in v["text"]


def test_voice_range_names_the_top_it_holds():
    """anime-gurenge read 'B3-B4' from the 10th-90th percentile while the sabis hold notes above C5 for half a minute.
    A voice that sits on A3-B4 but holds E5 for 3 s (and touches G5 for 0.2 s, a scoop) reports E5 as its top, not G5."""
    f0 = np.r_[np.full(400, _hz(57)), np.full(400, _hz(64)), np.full(300, _hz(71)),
               np.full(75, _hz(76)), np.full(5, _hz(79))]
    v = tuning.voice_range(f0)
    assert v["top"]["note"] == "E5" and v["top"]["held_s"] == 3.0 and "reaches E5" in v["text"]
    assert v["high"] == "B4"
    flat = tuning.voice_range(np.full(400, _hz(64)))
    assert flat["top"] is None and "reaches" not in flat["text"]


def test_voice_range_needs_enough_held_pitch():
    assert tuning.voice_range(np.full(100, 300.0)) is None      # 2 s: a residue stem, not a voice


# ---------------------------------------------------------------- tuned drums


def _hits(maker, n=24, gap=1.0, sr=SR22):
    y = np.zeros(int(n * gap * sr) + sr)
    for i in range(n):
        h = maker()
        a = int(i * gap * sr)
        y[a:a + len(h)] += h
    return y.astype(np.float32)


def _timpani(sr=SR22, hz=79.5):
    """A struck membrane: a noisy 15 ms attack, then a slowly decaying partial at hz (+ inharmonic modes)."""
    t = np.arange(int(0.9 * sr)) / sr
    body = (np.sin(2 * np.pi * hz * t) + 0.3 * np.sin(2 * np.pi * hz * 1.5 * t)) * np.exp(-t / 0.45)
    att = np.random.default_rng(0).normal(0, 0.3, len(t)) * np.exp(-t / 0.015)
    return 0.6 * (body + att)


def test_tuned_drum_is_found_and_named():
    """anthem-mongolia: 59 of 67 low hits ring at 79.5 Hz (Eb2); the breakdown called it a heavily
    distorted kick with a B0 tail."""
    td = tuning.tuned_drums(_hits(_timpani), SR22)
    assert td["label"] == "tuned drum (timpani-like)~"
    assert td["notes"][0]["note"] == "D#2" and td["tuned_hits"] >= 0.7 * td["low_hits"]


def test_one_drum_between_two_piano_notes_is_one_note():
    """folk-tuva: one frame drum ringing near 64 Hz was split by rounding into 'C2 64.6 Hz' and 'B1 63.3 Hz'. Hits at
    63.3 and 64.6 Hz (35 c apart, either side of the B1/C2 boundary) are one ring, not two notes."""
    rng = iter([63.3, 64.6] * 12)
    td = tuning.tuned_drums(_hits(lambda: _timpani(hz=next(rng))), SR22)
    big = [n for n in td["notes"] if n["hits"] >= 4]
    assert len(big) == 1 and big[0]["hits"] >= 20, td["notes"]


def test_a_short_kick_is_not_a_tuned_drum():
    td = tuning.tuned_drums(_hits(lambda: synth.kick(SR22) * 0.8, gap=0.5), SR22)
    assert td["label"] is None


# ---------------------------------------------------------------- track.json


def test_attach_writes_the_contract_fields(tmp_path):
    work = tmp_path / "work"
    (work / "stems").mkdir(parents=True)
    voice = _melody([63, 65, 66, 68, 70, 68, 66, 65] * 8, cents=-48.0, note_s=0.6)
    drums = _hits(lambda: _timpani(hz=_hz(39, -48.0)), n=16)    # the timpani tuned with the band
    n = max(len(voice), len(drums))
    pad = lambda x: np.pad(x, (0, n - len(x)))
    write_wav(work / "stems" / "vocals.wav", pad(voice), SR22)
    write_wav(work / "stems" / "drums.wav", pad(drums), SR22)
    write_wav(work / "master.wav", pad(voice) + pad(drums), SR22)
    track = {"kind": "song", "stems": {"presence": {"vocals": {"share_db": -3.0}, "drums": {"share_db": -6.0}}},
             "harmony": {"key": {"name": "Eb major", "tonic_pc": 3, "mode": "major", "confidence": 0.5,
                                 "between": ["D major", "Eb major"]}, "drone": {"is_drone": False}}}
    tuning.attach(track, tmp_path)
    t = track["tuning"]
    assert {"ref_hz", "cents", "speed_flag", "degrees", "pitch_set", "sounding_key", "played_key"} <= set(t)
    assert abs(t["cents"] + 48) <= 3 and t["speed_flag"]["key_between"] == ["D major", "Eb major"]
    assert track["voice_ranges"]["vocals"]["stem"] == "vocals" and track["voice_ranges"]["vocals"]["text"].endswith("~")
    assert track["tuned_drums"]["notes"][0]["note"] == "Eb2"          # spelled from the key
    assert json.loads((work / "pitch.json").read_text(encoding="utf-8"))["format"] == "pitch/1"


def test_attach_skips_speech():
    track = {"kind": "speech"}
    tuning.attach(track, "nowhere")
    assert "skipped" in track["tuning"] and "voice_ranges" not in track


# ---------------------------------------------------------------- round 2: the third, the drone melody, fit, speed


def test_speed_flag_names_both_keys_with_their_speeds():
    """old-bessie: -48 c, readers chose D. medium.md said '2.7% slow (key as read)': backwards for D."""
    f = tuning.speed_flag(-48.0, {"between": ["D major", "Eb major"]})
    got = {x["key"]: x["speed_pct~"] for x in f["if_played_in"]}
    assert got["D major"] == pytest.approx(3.05, abs=0.02) and got["Eb major"] == pytest.approx(-2.73, abs=0.02)
    assert "3.0% fast if they played in D major" in f["text"] and "2.7% slow if they played in Eb major" in f["text"]
    assert f["sounding"] == "between D major and Eb major (D +52 c)"
    assert "key as read" not in f["text"]


def test_a_d_major_harmonium_52_cents_sharp_reads_fast_for_d_and_slow_for_eb():
    """The whole chain on audio: D major chords sounding at D+52 c -> reference -48, the key between D and Eb,
    and the speed flag fast if they played in D, slow if in Eb."""
    n, bar = 8, 2.0
    prog = [(2, [0, 4, 7]), (7, [0, 4, 7]), (9, [0, 4, 7]), (2, [0, 4, 7])]
    parts = []
    for i in range(n):
        root, ivs = prog[i % 4]
        parts.append(sum(synth.tone(_hz(57 + (root - 57) % 12 + iv, 52.0), bar, SR22) for iv in ivs)
                     + synth.tone(_hz(38 + (root - 38) % 12, 52.0), bar, SR22))
    y = (np.concatenate(parts) * 0.2).astype(np.float32)
    ref = tuning.reference(y, SR22)["cents"]
    assert abs(ref + 48) <= 3
    secs = [{"id": "sec_01", "start": 0.0, "end": n * bar}]
    bars = [{"n": i + 1, "t0": i * bar, "t1": (i + 1) * bar, "beats": 4} for i in range(n)]
    key = harmony.analyse(y, None, SR22, ref, bars, secs, None)["key"]
    assert key["between"] == ["D major", "Eb major"]
    f = tuning.speed_flag(ref, key)
    got = {x["key"]: x["speed_pct~"] for x in f["if_played_in"]}
    assert got["D major"] > 2.5 and got["Eb major"] < -2.4


def test_pitch_set_and_degree_table_share_one_reference():
    """anime-unravel: G sung +10 c made the set read Bb 282 beside a table saying Bb -8."""
    degs = [{"pc": 7, "name": "G", "share": 0.1, "cents": 10.0, "inflected": False},
            {"pc": 10, "name": "Bb", "share": 0.3, "cents": -8.0, "inflected": False}]
    ps = {p["name"]: p["cents"] for p in tuning.pitch_set(degs, 7)}
    assert ps == {"G": 10, "Bb": 292}


def test_a_12_tet_melody_with_wide_vibrato_fits_12():
    """A 12-TET melody with 6 Hz vibrato of +-40 c: the frames sit far off the grid, the degree centres do
    not. The old frame-level test said 'does not fit 12 equal steps' (unravel 17.7 c)."""
    sr, parts = SR22, []
    for m in [60, 62, 64, 65, 67, 69, 71, 72, 69, 67, 64, 62] * 3:
        t = np.arange(int(0.8 * sr)) / sr
        ph = 2 * np.pi * np.cumsum(_hz(m) * 2 ** (40 * np.sin(2 * np.pi * 6 * t) / 1200)) / sr
        parts.append(0.3 * (np.sin(ph) + 0.4 * np.sin(2 * ph)) * np.hanning(len(t)) ** 0.3)
    f0 = tuning.f0_track(np.concatenate(parts).astype(np.float32), sr)
    g = tuning.grid_fit(f0, 0.0)
    assert g["fits_12"] and g["median_abs_cents"] <= 6 and g["spread_cents"] >= 10
    assert g["frame_median_abs_cents"] > g["median_abs_cents"]
    # a scale off the grid (every note 30 c sharp of a reference read elsewhere) does not fit
    assert not tuning.grid_fit(tuning.f0_track(_melody([60, 62, 64, 67] * 6, cents=30.0), SR22), 0.0)["fits_12"]


@pytest.mark.parametrize("cents,want", [(None, "none"), (-29.0, "between"), (2.0, "major"), (-98.0, "minor")])
def test_third_over_a_centre(cents, want):
    """fiddle-stepp: the third sits ~371 c over Db and was printed 'Db major'."""
    degs = [{"pc": 3, "share": 0.3, "cents": 10.0}, {"pc": 10, "share": 0.1, "cents": -5.0}]
    if cents is not None:
        degs.append({"pc": 5, "share": 0.5, "cents": cents})      # F over Db: 400 + cents above the centre
    th = tuning.third(degs, 1)
    assert th["verdict"] == want
    if want == "between":
        assert th["cents"] == 371 and "between minor and major (~371 c)" in th["text"]


def test_third_never_averages_two_thirds_on_their_steps():
    """folk-tuva: B (302 c) plus a little B# (401 c) read as one 'third at 324 c'."""
    degs = [{"pc": 11, "share": 0.12, "cents": 2.0}, {"pc": 0, "share": 0.02, "cents": 1.0},
            {"pc": 1, "share": 0.4, "cents": -6.0}]
    assert tuning.third(degs, 8)["verdict"] == "minor"
    degs[1]["share"] = 0.12
    assert tuning.third(degs, 8)["verdict"] == "both"


def _fiddle_drone(dur=20.0, sr=SR22, third_cents=-25.0):
    """A Db4 + Ab4 drone held throughout (a cross-tuned fiddle's open strings) under a melody that is not
    on the drone's harmonics: Eb5, F5 (the third, third_cents off) and Bb4, each 0.5 s."""
    n = int(dur * sr)
    y = (synth.tone(_hz(61), dur, sr, attack=0.2)[:n] * 0.5 + synth.tone(_hz(68), dur, sr, attack=0.2)[:n] * 0.3)
    mel = []
    for m in [77, 75, 77, 70, 77, 75, 70, 77] * 5:
        mel.append(synth.tone(_hz(m, third_cents if m % 12 == 5 else 0.0), 0.5, sr, attack=0.03, release=0.05))
    mel = np.concatenate(mel)[:n] * 0.5
    y[: len(mel)] += mel
    return y.astype(np.float32)


def test_over_drone_hears_the_melody_and_its_low_third():
    """fiddle-stepp: every stem's YIN read the drone (C# 58-81%) and the set had no third at all."""
    y = _fiddle_drone()
    got = tuning.over_drone(y, SR22, [_hz(61), _hz(68)], _hz(61, 60.0))
    degs = {d["pc"]: d for d in tuning.degrees(got["f0"], 0.0, 1)}
    assert {5, 3, 10} <= set(degs) and not ({1, 8} & set(degs))       # no drone note read as melody
    assert -32 <= degs[5]["cents"] <= -18 and degs[5]["inflected"]
    assert abs(degs[3]["cents"]) <= 6
    th = tuning.third(list(degs.values()), 1)
    assert th["verdict"] == "between" and 366 <= th["cents"] <= 382


def _attach_drone(tmp_path, y, key, dr, stems_db=-3.0):
    work = tmp_path / "work"
    (work / "stems").mkdir(parents=True, exist_ok=True)
    write_wav(work / "master.wav", y, SR22)
    write_wav(work / "stems" / "other.wav", y, SR22)
    track = {"kind": "song", "stems": {"presence": {"other": {"share_db": stems_db}}},
             "harmony": {"key": key, "drone": dr}}
    tuning.attach(track, tmp_path)
    return track


def test_attach_over_a_drone_drops_major_without_a_major_third(tmp_path):
    y = _fiddle_drone()
    key = {"name": "Db major", "tonic": "Db", "tonic_pc": 1, "mode": "major", "confidence": 0.5, "functional": False,
           "decided_by": "agree", "drone": "drone on Db~ with its fifth Ab"}
    dr = {"is_drone": True, "pc": 1, "name": "Db", "fifth": "Ab", "fifth_share": 0.2, "register": "C#4"}
    track = _attach_drone(tmp_path, y, key, dr)
    k, tu = track["harmony"]["key"], track["tuning"]
    assert k["name"].startswith("Db + Ab drone, third between minor and major") and k["readers_name"] == "Db major"
    assert tu["sounding_key"] == k["name"] and tu["third"]["verdict"] == "between"
    names = [p["name"] for p in tu["pitch_set"]]
    assert {"Db", "Eb", "F", "Bb"} <= set(names)
    assert next(d for d in tu["degrees"] if d.get("drone"))["pc"] == 1
    assert "drone" in tu["source"]
    # attach again (outputs re-runs it): the readers' label is kept, nothing doubles
    tuning.attach(track, tmp_path)
    assert track["harmony"]["key"]["readers_name"] == "Db major"
    assert track["harmony"]["key"]["name"].count("drone") == 1


def test_attach_over_a_drone_with_no_third_says_so_and_never_renames_a_human_key(tmp_path):
    n = int(20.0 * SR22)
    y = synth.tone(_hz(61), 20.0, SR22, attack=0.2)[:n] * 0.5 + synth.tone(_hz(68), 20.0, SR22, attack=0.2)[:n] * 0.3
    mel = np.concatenate([synth.tone(_hz(m), 0.5, SR22, attack=0.03) for m in [75, 70, 75, 70] * 10])[:n] * 0.5
    y[: len(mel)] += mel
    dr = {"is_drone": True, "pc": 1, "name": "Db", "fifth": "Ab", "fifth_share": 0.2, "register": "C#4"}
    key = {"name": "Db major", "tonic_pc": 1, "mode": "major", "confidence": 0.5, "decided_by": "agree", "functional": False}
    track = _attach_drone(tmp_path, y.astype(np.float32), dict(key), dr)
    assert track["harmony"]["key"]["name"] == "Db + Ab drone, no third"
    user = dict(key, decided_by="user", confidence=1.0)
    track = _attach_drone(tmp_path / "u", y.astype(np.float32), user, dr)
    assert track["harmony"]["key"]["name"] == "Db major"


def test_histogram_tie_lowers_the_key_and_says_so():
    """anthem-mongolia: Ab major 0.829 vs Eb major 0.828 was printed as two readers agreeing at 0.85."""
    keys = [{"key": "G#", "mode": "major", "score": 0.829}, {"key": "D#", "mode": "major", "score": 0.828}]
    tie = harmony.histogram_tie(keys, {"tonic_pc": 8, "mode": "major", "confidence": 0.85})
    assert [t["name"] for t in tie] == ["Ab major", "Eb major"]
    assert harmony.histogram_tie([keys[0], {**keys[1], "score": 0.79}], {"tonic_pc": 8, "mode": "major", "confidence": 0.85}) is None
    assert harmony.histogram_tie(keys, {"tonic_pc": 1, "mode": "major", "confidence": 0.85}) is None


def test_melody_check_names_a_reader_note_missing_from_the_set():
    track = {"_notes": {"melody": [{"pitch": 65, "start": 0.0, "end": 1.0}, {"pitch": 61, "start": 1.0, "end": 4.0}]}}
    got = tuning._melody_check(track, [{"name": "Db"}], 0.0)
    assert got["missing"] == [{"pc": 5, "share": 0.25}]
    assert tuning._melody_check(track, [{"name": "Db"}], -48.0) is None
