"""Unit and plumbing tests for the cheap analysis code: the time grid, the MIDI clock, theory,
the chord matcher and tonality gate, bass/drum note readers, the lossy-cliff probe and stereo width.
Synthetic inputs only (tests/synth.py): known by construction, no GPU, no network."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import synth
from conftest import needs_ffmpeg
from rea_audio import harmony, mix, notes, probe, rhythm, theory
from rea_audio.remake import midi

SR22 = 22050


# ---------------------------------------------------------------- rhythm


def test_regularize_fills_a_double_gap_and_drops_a_too_close_point():
    truth = np.arange(0, 10, 0.5)
    raw = np.sort(np.r_[np.delete(truth, 7), truth[12] + 0.08])  # one beat missing, one stray tick
    out, changed = rhythm.regularize(raw, 0.5)
    assert changed == 2
    assert len(out) == len(truth)
    assert np.allclose(out, truth, atol=1e-9)


def test_regularize_fills_a_triple_gap_evenly():
    truth = np.arange(0, 10, 0.5)
    out, changed = rhythm.regularize(np.delete(truth, [8, 9]), 0.5)
    assert changed == 2
    assert np.allclose(out, truth)


def test_bars_from_counts_bars_beats_and_closes_the_last_bar():
    beats = np.arange(32) * 0.5
    downs = beats[::4]
    bars, pickup = rhythm.bars_from(beats, downs, duration=16.0)
    assert pickup == 0
    assert len(bars) == 8
    assert all(b["beats"] == 4 for b in bars)
    assert bars[-1]["t1"] == pytest.approx(16.0)
    assert [b["n"] for b in bars] == list(range(1, 9))


def _analyse(beats, downs, duration, bpm=120.0, bpb=4):
    """rhythm.analyse on a beats.json-like dict, with a click track as the audio (for swing/groove)."""
    y, _, _ = synth.click_track(bpm, int(np.ceil(duration * bpm / 60 / bpb)) + 1, SR22, bpb)
    y = y[: int(duration * SR22)].astype(np.float32)
    return rhythm.analyse({"beats": list(beats), "downbeats": list(downs), "model": "synthetic"}, None, y, SR22, duration)


@pytest.mark.parametrize("bpm,bpb,meter", [(123.4, 4, "4/4"), (96.0, 3, "3/4"), (174.0, 4, "4/4")])
def test_analyse_meter_bar_count_and_bpm(bpm, bpb, meter):
    n_bars = 32
    _, beats, downs = synth.click_track(bpm, n_bars, SR22, bpb)
    dur = n_bars * bpb * 60 / bpm
    rh = _analyse(beats, downs, dur, bpm, bpb)
    assert rh["meter"] == meter
    assert rh["beats_per_bar"] == bpb
    assert len(rh["bars"]) == n_bars
    assert rh["pickup_beats"] == 0
    assert abs(rh["bpm"] - bpm) / bpm < 0.002
    assert rh["tempo_stability"] == "steady"
    assert rh["level_fixes"] == {"beats": 0, "downbeats": 0}


def test_analyse_bpm_survives_tracker_jitter():
    bpm, n_bars = 118.0, 40
    _, beats, downs = synth.click_track(bpm, n_bars)
    jit = np.random.default_rng(7).normal(0, 0.006, len(beats))  # +-6 ms, a realistic tracker wobble
    beats = beats + jit
    downs = beats[::4]
    rh = _analyse(beats, downs, n_bars * 4 * 60 / bpm, bpm)
    assert abs(rh["bpm"] - bpm) / bpm < 0.002
    assert rh["meter"] == "4/4"


def test_analyse_counts_a_pickup():
    bpm, n_bars = 120.0, 16
    beat = 60 / bpm
    _, beats, downs = synth.click_track(bpm, n_bars, start=2 * beat)
    beats = np.r_[[0.0, beat], beats]  # two pickup beats before bar 1
    rh = _analyse(beats, downs, 2 * beat + n_bars * 4 * beat)
    assert rh["pickup_beats"] == 2
    assert len(rh["bars"]) == n_bars
    assert rh["bars"][0]["t0"] == pytest.approx(2 * beat)


def test_analyse_holds_one_metrical_level():
    """Tracker hears half density (2 beats a bar) for the first 8 bars, then the real 4: the grid is
    regularized to 4 beats in every bar, at one tempo."""
    beat, n_bars = 0.5, 32
    half = np.arange(0, 8 * 4 * beat, 2 * beat)
    full = np.arange(8 * 4 * beat, n_bars * 4 * beat - 1e-9, beat)
    beats = np.r_[half, full]
    downs = np.arange(n_bars) * 4 * beat
    rh = _analyse(beats, downs, n_bars * 4 * beat)
    assert rh["level_fixes"]["beats"] == 16
    assert len(rh["beats"]) == n_bars * 4
    assert all(b["beats"] == 4 for b in rh["bars"])
    assert rh["irregular_bars"] == []
    assert abs(rh["bpm"] - 120) / 120 < 0.002
    assert rh["meter"] == "4/4"


# ---------------------------------------------------------------- MIDI clock


def _clock_track(pickup: float = 0.75):
    lens = [2.0, 1.96, 2.04, 2.0, 1.92, 2.08, 2.0, 2.0, 1.98, 2.02]
    edges = pickup + np.r_[0, np.cumsum(lens)]
    bars = [{"n": i + 1, "t0": float(a), "t1": float(b), "beats": 4} for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]))]
    rng = np.random.default_rng(3)
    starts = np.sort(np.r_[0.1, 0.4, rng.uniform(pickup, edges[-1] - 0.3, 40)])  # two notes inside the pickup
    bass = [{"pitch": 40 + i % 12, "start": float(s), "end": float(s) + 0.2, "vel": 90} for i, s in enumerate(starts)]
    track = {
        "rhythm": {"beats_per_bar": 4},
        "bars": bars,
        "sections": [{"id": "sec_01", "start": 0.0, "end": float(edges[-1]), "label": "intro", "pattern": "A"}],
        "harmony": {"key": {"tonic": "A", "mode": "minor"},
                    "chords": [{"t0": bars[0]["t0"], "t1": bars[0]["t1"], "label": "Am", "root_pc": 9, "quality": "min"}]},
        "_notes": {"bass": bass, "melody": [], "drums": []},
    }
    return track, starts, edges


def test_clock_ticks_round_trip_through_pretty_midi(scratch):
    """New contract: the audio sits at `audio_offset_s` on the DAW timeline; audio before song bar 1
    becomes whole lead-in bars at the song's tempo (never an odd pickup tempo)."""
    import pretty_midi
    track, starts, edges = _clock_track()
    files = midi.write_all(track, scratch)
    off = files["audio_offset_s"]
    assert files["song_bar1_is_daw_bar"] == 2           # one lead-in bar covers the 0.75 s pickup
    assert 0 < off < 2.1
    pm = pretty_midi.PrettyMIDI(str(scratch / files["bass"]))
    got = np.sort([n.start for n in pm.instruments[0].notes])
    assert len(got) == len(starts)
    assert np.max(np.abs(got - (starts + off))) < 0.001  # every note lands where the audio puts it
    # DAW bar 2 is the song's first downbeat, and every DAW bar line sits on a song bar line
    db = pm.get_downbeats()
    assert abs(db[1] - (edges[0] + off)) < 0.001
    for e in edges[:-1]:
        assert np.min(np.abs(db - (e + off))) < 0.04      # within the constant-grid tolerance
    tp = midi.Clock(track).tempo_points()
    assert all(40 < p["bpm"] < 300 for p in tp)           # no 750 BPM pickup bars


REAL = Path(__file__).resolve().parent.parent / "out" / "crazy-rainbow" / "track.json"


@pytest.mark.skipif(not REAL.exists(), reason="no finished analysis at out/crazy-rainbow")
def test_clock_round_trip_on_a_real_tempo_map(scratch):
    """The real Crazy Rainbow grid (drifting per-bar tempo, a pickup): every bass note comes back
    from the MIDI file within 1 ms of where the analysis put it. Writes to scratch, not out/."""
    import json

    import pretty_midi
    track = json.loads(REAL.read_text(encoding="utf-8"))
    files = midi.write_all(track, scratch)
    want = np.sort([n["start"] for n in track["_notes"]["bass"]])
    pm = pretty_midi.PrettyMIDI(str(scratch / files["bass"]))
    got = np.sort([n.start for n in pm.instruments[0].notes])
    assert len(got) == len(want) > 0
    assert np.max(np.abs(got - (want + files["audio_offset_s"]))) < 0.001


def test_clock_tick_seconds_inverse_is_piecewise_linear():
    track, _, edges = _clock_track()
    c = midi.Clock(track)
    pts = c.tempo_points()
    assert pts[0]["tick"] == 0 and pts[0]["num"] == 4  # a whole lead-in bar, same meter
    assert c.tick(edges[0]) == 4 * midi.PPQ
    assert c.tick(edges[3]) == 4 * midi.PPQ + 3 * 4 * midi.PPQ


# ---------------------------------------------------------------- theory


@pytest.mark.parametrize("tonic,mode,spell", [(9, "minor", "C"), (2, "minor", "F"), (0, "minor", "Eb"),
                                              (4, "major", "E"), (3, "major", "Eb"), (6, "minor", "A"),
                                              (10, "major", "Bb"), (7, "major", "G")])
def test_spelling_key(tonic, mode, spell):
    assert theory.spelling_key(tonic, mode) == spell


@pytest.mark.parametrize("root,q,tonic,mode,want", [
    (7, "maj", 0, "major", "V"), (9, "min", 0, "major", "vi"), (11, "dim", 0, "major", "vii°"),
    (2, "min7", 0, "major", "ii7"), (5, "maj", 0, "major", "IV"), (10, "maj", 0, "major", "bVII"),
    (9, "min", 9, "minor", "i"), (4, "maj", 9, "minor", "V"), (2, "min", 9, "minor", "iv"),
    (2, "maj", 7, "major", "V"),
])
def test_roman(root, q, tonic, mode, want):
    assert theory.roman(root, q, tonic, mode) == want


def test_pc_name_spells_by_key():
    assert theory.pc_name(10, "F") == "Bb"
    assert theory.pc_name(6, "D") == "F#"


# ---------------------------------------------------------------- harmony


@pytest.mark.parametrize("root,q", [(9, "min"), (5, "maj"), (0, "maj"), (7, "maj"), (2, "min"), (11, "dim")])
def test_match_picks_triad_root_and_family(root, q):
    pcs = [(root + i) % 12 for i in synth.QUALITY[q]]
    v = synth.chroma_vec(pcs, [1.0, 0.7, 0.85]) + 0.08  # uneven tones + a noise floor
    top = harmony.match(v)[0]
    assert (top["root_pc"], top["quality"]) == (root, q)


def test_match_augmented_family_root_is_ambiguous():
    """An augmented triad splits the octave in three equal parts: chroma alone cannot name its root
    (Ab+ = C+ = E+), so only the family and 'one of the three tones' can be asserted."""
    v = synth.chroma_vec([8, 0, 4], [1.0, 0.7, 0.85]) + 0.08
    top = harmony.match(v)[0]
    assert top["quality"] == "aug" and top["root_pc"] in (8, 0, 4)


def test_match_with_a_seventh_on_top_keeps_the_triad():
    v = synth.chroma_vec([9, 0, 4, 7], [1.0, 0.8, 0.9, 0.35])  # Am7, quiet 7th
    top = harmony.match(v)[0]
    assert (top["root_pc"], top["quality"]) == (9, "min")


def test_match_reads_chords_from_synthetic_audio():
    bar = 2.0
    y = synth.chord_track(synth.PROGRESSION_AM, bar, 4, SR22).astype(np.float32)
    C, dt = harmony.chroma(y, SR22, 0.0)
    for i, (root, q) in enumerate(synth.PROGRESSION_AM):
        top = harmony.match(harmony.segment_chroma(C, dt, i * bar, (i + 1) * bar))[0]
        assert (top["root_pc"], top["quality"]) == (root, q)


def test_flat_chroma_is_not_a_chord():
    assert harmony.match(np.ones(12))[0]["cos"] < harmony.CHORDNESS_MIN


def _bars(n, bar=2.0):
    return [{"n": i + 1, "t0": i * bar, "t1": (i + 1) * bar, "beats": 4} for i in range(n)]


@pytest.mark.parametrize("kind", ["pink", "white"])
def test_tonality_gate_rejects_noise(kind):
    n, bar = 8, 2.0
    y = getattr(synth, kind)(n * bar, SR22).astype(np.float32)
    secs = [{"id": "sec_01", "start": 0.0, "end": n * bar}]
    hm = harmony.analyse(y, None, SR22, 0.0, _bars(n, bar), secs, None)
    assert secs[0]["tonality"]["chordness"] < harmony.CHORDNESS_MIN
    assert secs[0]["tonality"]["tonal"] is False
    assert hm["chords"] == []


def test_tonality_gate_passes_a_triad_progression():
    n, bar = 8, 2.0
    y = synth.chord_track(synth.PROGRESSION_AM, bar, n, SR22).astype(np.float32)
    secs = [{"id": "sec_01", "start": 0.0, "end": n * bar}]
    hm = harmony.analyse(y, None, SR22, 0.0, _bars(n, bar), secs, None)
    assert secs[0]["tonality"]["chordness"] > harmony.CHORDNESS_MIN
    assert secs[0]["tonality"]["tonal"] is True
    roots = [c["root_pc"] for c in hm["chords"]]
    assert roots == [r_ for r_, _ in synth.PROGRESSION_AM] * 2
    assert hm["key"]["name"] in ("A minor", "C major")


# ---------------------------------------------------------------- notes


def test_monophonic_low_keeps_the_lowest_strong_note():
    raw = [
        {"pitch": 45, "start": 0.00, "end": 0.50, "amp": 0.8},
        {"pitch": 57, "start": 0.01, "end": 0.50, "amp": 0.9},   # octave above, same moment
        {"pitch": 38, "start": 0.02, "end": 0.50, "amp": 0.05},  # lowest but too weak: a ghost
        {"pitch": 47, "start": 0.50, "end": 1.00, "amp": 0.7},
        {"pitch": 52, "start": 0.52, "end": 1.00, "amp": 0.7},
    ]
    line = notes.monophonic_low(raw)
    assert [n["pitch"] for n in line] == [45, 47]
    assert line[0]["end"] <= line[1]["start"]


def test_drums_find_kick_snare_and_hat():
    import librosa
    y, hits = synth.drum_pattern(120, 8)
    y22 = librosa.resample(y, orig_sr=synth.SR, target_sr=SR22).astype(np.float32)
    d = notes.drums(y22, SR22)
    recall, count = {}, {}
    for voice, times in hits.items():
        got = np.array([n["start"] for n in d["notes"] if n["voice"] == voice])
        count[voice] = len(got)
        recall[voice] = float(np.mean([len(got) and np.min(np.abs(got - t)) < 0.03 for t in times]))
    assert min(recall.values()) >= 0.8, (recall, count)
    # truth is kick:snare:hat = 16:16:64
    assert 0.75 <= count["kick"] / max(count["snare"], 1) <= 1.33, count
    assert 2.5 <= count["hat"] / max(count["kick"], 1) <= 5.0, count


def test_drums_on_silence_is_empty():
    d = notes.drums(np.zeros(SR22 * 2, dtype=np.float32), SR22)
    assert d["n"] == 0 and d["notes"] == []


# ---------------------------------------------------------------- probe / mix


def test_lowpass_cutoff_finds_an_mp3_style_cliff():
    lp = probe.lowpass_cutoff(synth.lowpassed_noise(10, 16000), synth.SR)
    assert lp["cliff"] is True
    assert 15500 <= lp["hz"] <= 16500
    assert lp["drop_db"] > 15


@pytest.mark.parametrize("kind", ["white", "pink"])
def test_lowpass_cutoff_no_cliff_on_full_band_noise(kind):
    lp = probe.lowpass_cutoff(getattr(synth, kind)(10), synth.SR)
    assert lp["cliff"] is False
    assert lp["hz"] > 21000


@needs_ffmpeg
def test_mix_measure_width_mono_and_wide(scratch):
    from rea_audio.util import write_wav
    s = synth.song(n_bars=4)
    mono = np.stack([s["mix"], s["mix"]], axis=1).astype(np.float32)
    p = write_wav(scratch / "mono.wav", mono)
    m = mix.measure(p, mono, synth.SR)
    assert m["stereo"]["width"] < 0.02
    assert m["stereo"]["mono"] is True
    assert m["stereo"]["corr"] > 0.99
    assert m["lufs"] is not None and -40 < m["lufs"] < 0
    rng = np.random.default_rng(9)
    wide = (0.1 * rng.standard_normal((synth.SR * 4, 2))).astype(np.float32)
    p2 = write_wav(scratch / "wide.wav", wide)
    w = mix.measure(p2, wide, synth.SR)
    assert w["stereo"]["width"] > 0.8
    assert w["stereo"]["mono"] is False
