"""Loop-aware patterns on synthetic hit lists and synthetic audio: plumbing, never accuracy claims.

Every case builds a known pattern, damages it the way a detector does (jitter, misses, a constant
latency, a wrong pitch, one hit per duck) and asks for the pattern back.
"""

from __future__ import annotations

import json

import mido
import numpy as np

from rea_audio import patterns as P
from rea_audio.remake import midi

BPM = 170.0
BAR = 4 * 60.0 / BPM
STEP = BAR / 16


def make_track(n_bars: int = 16, sections: list[tuple[int, int]] | None = None, t0: float = 0.5) -> dict:
    bars = [{"n": i + 1, "t0": t0 + i * BAR, "t1": t0 + (i + 1) * BAR, "beats": 4} for i in range(n_bars)]
    secs = []
    for k, (a, b) in enumerate(sections or [(1, n_bars)]):
        secs.append({"id": f"sec_{k + 1:02d}", "label": "drop", "pattern": "A", "bar0": a, "bar1": b,
                     "start": bars[a - 1]["t0"], "end": bars[b - 1]["t1"]})
    beats = [t0 + i * BAR / 4 for i in range(n_bars * 4)]
    return {"kind": "song", "bars": bars, "sections": secs,
            "rhythm": {"bpm": BPM, "beats_per_bar": 4, "meter": "4/4", "beats": beats},
            "harmony": {"key": {"name": "C minor", "tonic": "C", "tonic_pc": 0, "mode": "minor", "confidence": 0.9},
                        "chords": []},
            "_notes": {"melody": [], "bass": [], "drums": []}}


def hits_from(track: dict, pattern: list[list[int]], rng, jitter: float = 0.0, miss: float = 0.0, latency: float = 0.0,
              bars: range | None = None, f0=None, dur: float = 0.1) -> list[dict]:
    """pattern[bar % len(pattern)] = steps on. One hit per step, damaged like a detector's output."""
    out = []
    for i, b in enumerate(track["bars"]):
        if bars is not None and i not in bars:
            continue
        for s in pattern[i % len(pattern)]:
            if rng.random() < miss:
                continue
            t = b["t0"] + s * STEP + latency + rng.uniform(-jitter, jitter)
            h = {"t": round(t, 4), "end": round(t + dur, 4), "db": -3.0 if s % 4 else 0.0}
            if f0 is not None:
                h["f0"] = f0(i, s)
            out.append(h)
    return out


def inst(iid: str, role: str, stem: str, hits: list[dict], pitch=None, label: str | None = None) -> dict:
    return {"id": iid, "role": role, "label": label or role + "~", "stem": stem, "hit_list": hits, "pitch": pitch}


def hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def test_two_bar_loop_with_jitter_and_misses_gives_the_exact_pattern():
    rng = np.random.default_rng(1)
    track = make_track(16)
    loop = [[0, 4, 8, 12], [0, 4, 8, 10, 12, 14]]
    lab = {"instruments": [inst("01-kick", "kick", "drums", hits_from(track, loop, rng, jitter=0.012, miss=0.12, latency=-0.025))]}
    p = P.build(track, lab)["01-kick"]
    sec = p["sections"]["sec_01"]
    assert sec["loop_bars"] == 2 and sec["mode"] == "loop"
    assert sec["grid"] == ["x---x---x---x---", "x---x---x-x-x-x-"]
    assert [(s["bar"], s["step"]) for s in sec["steps"]] == [(1, s) for s in loop[0]] + [(2, s) for s in loop[1]]
    assert 0.6 < sec["strength"] < 1.0                      # misses cost agreement, and it says so
    assert abs(p["offset_ms"] + 25) < 4 and p["grid_error_ms"] < 10 and p["steps_per_beat"] == 4
    assert p["gm_key"] == 36 and p["loop_bars"] == 2
    # the accent survives as velocity: beat steps were 3 dB louder than the off-beat ones
    vel = {(s["bar"], s["step"]): s["vel"] for s in sec["steps"]}
    assert vel[(2, 0)] > vel[(2, 10)]


def test_realised_notes_fill_misses_and_sit_on_the_grid():
    rng = np.random.default_rng(2)
    track = make_track(16)
    loop = [[0, 4, 8, 12]]
    hits = hits_from(track, loop, rng, jitter=0.008, miss=0.1)
    lab = {"instruments": [inst("01-kick", "kick", "drums", hits)]}
    p = P.build(track, lab)["01-kick"]
    got = {(n["bar"], n["step"]) for n in p["realised_notes"]}
    assert got == {(b, s) for b in range(1, 17) for s in loop[0]}          # every missed hit is back
    assert len(hits) < 64 and sum(n["src"] == "loop" for n in p["realised_notes"]) == 64 - len(hits)
    for n in p["realised_notes"]:                                          # exact grid times, in audio seconds
        want = track["bars"][n["bar"] - 1]["t0"] + n["step"] * STEP
        assert abs(n["start"] - want) < 1e-3 and n["pitch"] == 36 and 1 <= n["vel"] <= 127


def test_a_fill_bar_is_kept_as_measured_and_listed():
    rng = np.random.default_rng(3)
    track = make_track(16)
    hits = hits_from(track, [[0, 4, 8, 12]], rng, bars=range(0, 15))
    roll = list(range(0, 16))                                              # bar 16: a 16th-note roll
    hits += [{"t": track["bars"][15]["t0"] + s * STEP, "end": track["bars"][15]["t0"] + s * STEP + 0.05, "db": 0.0} for s in roll]
    p = P.build(track, {"instruments": [inst("02-snare-clap", "snare-clap", "drums", hits)]})["02-snare-clap"]
    sec = p["sections"]["sec_01"]
    assert sec["grid"] == ["x---x---x---x---"] and sec["loop_bars"] == 1
    assert [v["bar"] for v in sec["variations"]] == [16] and sec["variations"][0]["kind"] == "fill"
    assert sorted(n["step"] for n in p["realised_notes"] if n["bar"] == 16) == roll
    assert {n["src"] for n in p["realised_notes"] if n["bar"] == 16} == {"fill"}
    assert p["gm_key"] == 38


def test_strict_realisation_drops_a_stray_hit_gentle_keeps_it():
    rng = np.random.default_rng(4)
    track = make_track(16)
    hits = hits_from(track, [[0, 4, 8, 12]], rng)
    hits.append({"t": track["bars"][5]["t0"] + 6 * STEP, "end": track["bars"][5]["t0"] + 6 * STEP + 0.05, "db": -9.0})
    lab = {"instruments": [inst("01-kick", "kick", "drums", sorted(hits, key=lambda h: h["t"]))]}
    gentle = P.build(track, lab)["01-kick"]
    assert (6, 6) in {(n["bar"], n["step"]) for n in gentle["realised_notes"]}
    old = P.REALISE
    try:
        P.REALISE = "strict"
        strict = P.build(track, lab)["01-kick"]
    finally:
        P.REALISE = old
    assert (6, 6) not in {(n["bar"], n["step"]) for n in strict["realised_notes"]} and len(strict["realised_notes"]) == 64
    assert gentle["sections"]["sec_01"]["grid"] == strict["sections"]["sec_01"]["grid"] == ["x---x---x---x---"]


def test_a_part_that_enters_halfway_stays_silent_before_it():
    rng = np.random.default_rng(5)
    track = make_track(16)
    hits = hits_from(track, [[0, 4, 8, 12]], rng, bars=range(8, 16), jitter=0.005)
    p = P.build(track, {"instruments": [inst("01-kick", "kick", "drums", hits)]})["01-kick"]
    assert p["sections"]["sec_01"]["grid"] == ["x---x---x---x---"]
    assert min(n["bar"] for n in p["realised_notes"]) == 9 and len(p["realised_notes"]) == 32


def test_pitch_votes_fix_a_wrong_reading_and_follow_a_four_bar_chord_loop():
    rng = np.random.default_rng(6)
    track = make_track(16)
    roots = [32, 39, 36, 34]                                               # G#1 D#2 C2 A#1: one root per bar
    wrong = {(5, 6), (10, 14)}                                             # an octave error, a neighbour note

    def f0(bar, step):
        m = roots[bar % 4] + (12 if (bar, step) == (5, 6) else 1 if (bar, step) in wrong else 0)
        return hz(m + rng.uniform(-0.08, 0.08))

    hits = hits_from(track, [[2, 6, 10, 14]], rng, jitter=0.006, f0=f0, dur=2 * STEP)
    lab = {"instruments": [inst("06-bass", "bass", "bass", hits, pitch={"midi": 32})]}
    p = P.build(track, lab)["06-bass"]
    sec = p["sections"]["sec_01"]
    assert p["kind"] == "pitched" and sec["rhythm_bars"] == 1 and sec["loop_bars"] == 4
    assert sec["grid"][0] == "--x---x---x---x-"
    assert [s["pitch"] for s in sec["steps"]] == [x for x in roots for _ in range(4)]
    got = {(n["bar"] - 1, n["step"]): n for n in p["realised_notes"]}
    assert all(got[(b, s)]["pitch"] == roots[b % 4] for b in range(16) for s in (2, 6, 10, 14))
    assert got[(5, 6)]["src"] == "vote" and got[(10, 14)]["src"] == "vote"
    assert all(n["len"] == 2 for n in p["realised_notes"])


def test_key_aware_snap_and_tuning():
    cm = P.scale_pcs({"tonic_pc": 0, "mode": "minor", "confidence": 0.9})
    assert P.snap_pitch(38.45, cm) == 38                                   # D2 is in C minor, clear reading
    assert P.snap_pitch(37.58, cm) == 38                                   # nearest; C#2 is not in key anyway
    assert P.snap_pitch(36.6, cm) == 36                                    # between C2 and C#2: the note in the key
    assert P.snap_pitch(36.6, None) == 37                                  # no key: plain rounding
    assert P.snap_pitch(None, cm) is None
    flat = [36.3, 39.31, 43.29, 34.3, 31.32]                               # a part tuned 30 cents sharp
    t = P.tuning(flat)
    assert abs(t - 0.3) < 0.03 and [P.snap_pitch(m, cm, t) for m in flat] == [36, 39, 43, 34, 31]


def test_triplet_hats_get_a_triplet_grid_and_sixteenths_keep_theirs():
    rng = np.random.default_rng(7)
    track = make_track(8)
    g = P.Grid(track["bars"])
    trip = [b["t0"] + k * BAR / 24 + rng.uniform(-0.004, 0.004) for b in track["bars"] for k in range(0, 24, 2)]
    six = [b["t0"] + k * BAR / 16 + rng.uniform(-0.004, 0.004) for b in track["bars"] for k in range(16)]
    assert P.choose_sub(trip, g)[0] == 6 and P.choose_sub(six, g)[0] == 4
    hits = [{"t": t, "end": t + 0.04, "db": 0.0} for t in trip]
    p = P.build(track, {"instruments": [inst("03-hat", "hat", "drums", hits)]})["03-hat"]
    assert p["steps_per_beat"] == 6 and p["sections"]["sec_01"]["steps_per_bar"] == 24
    assert p["sections"]["sec_01"]["grid"] == ["x-" * 12]
    assert all(n["sub"] == 6 and n["step"] % 2 == 0 for n in p["realised_notes"])


def test_pumped_bass_becomes_held_notes_plus_a_duck():
    track = make_track(8)
    beat = BAR / 4
    roots = [32, 32, 39, 34, 36, 36, 36, 34]                               # the note changes on bar lines
    hits = []
    for i, b in enumerate(track["bars"]):
        for k in range(4):                                                 # one swell per beat, heard 50 ms late
            t = b["t0"] + k * beat + 0.05
            hits.append({"t": t, "end": b["t0"] + (k + 1) * beat + 0.045, "db": 0.0, "f0": hz(roots[i])})
    prof = [-20.0, -13.0, -8.0, -7.0, -5.0, -3.0, -2.0, -3.0, -4.0, -3.0, -2.0, -1.0, 0.0, 0.0, 0.0, -6.0]
    lab = {"instruments": [inst("07-reverse-bass", "reverse bass", "bass", hits, pitch={"midi": 36},
                                label="reverse / pumping bass~"),
                           inst("06-bass", "bass", "bass", [dict(h) for h in hits], pitch={"midi": 36})],
           "low_end": [{"id": "sec_01", "pump_db": 20.0, "dip_at": 0.0, "peak_at": 0.8, "profile_db": prof}]}
    pats = P.build(track, lab)
    p = pats["07-reverse-bass"]
    assert p["name"] == "Pumping bass" and p["steps_per_beat"] == 2 and p["merged_swells"] == 32 - 5
    held = [(n["bar"], n["step"], n["pitch"], n["len"]) for n in p["realised_notes"]]
    assert held == [(1, 0, 32, 16), (3, 0, 39, 8), (4, 0, 34, 8), (5, 0, 36, 24), (8, 0, 34, 8)]
    duck = p["sections"]["sec_01"]["duck"]
    assert duck["depth_db"] == 20.0 and duck["every"] == "beat" and "20 dB" in duck["how"]
    assert p["ducks"][0]["profile_db"] == prof and p["ducks"][0]["sec"] == "sec_01"
    # the same hits under a plain bass role are real repeated notes: never merged
    q = pats["06-bass"]
    assert len(q["realised_notes"]) == 32 and "ducks" not in q and q["name"] == "Bass"


def test_template_reading_finds_simultaneous_hits_the_lab_gave_to_one_drum():
    sr = 22050
    rng = np.random.default_rng(8)
    track = make_track(8, t0=0.25)
    t = np.arange(int(0.12 * sr)) / sr
    kick = (np.sin(2 * np.pi * 55 * t) * np.exp(-t * 28)).astype(np.float32)
    hat = (rng.standard_normal(int(0.05 * sr)) * np.exp(-np.arange(int(0.05 * sr)) / sr * 90)).astype(np.float32)
    from scipy.signal import butter, sosfilt
    hat = sosfilt(butter(4, 6000, btype="high", fs=sr, output="sos"), hat).astype(np.float32) * 0.5
    y = np.zeros(int((track["bars"][-1]["t1"] + 0.5) * sr), np.float32)
    kick_steps, hat_steps = [0, 4, 8, 12], [0, 2, 4, 6, 8, 10, 12, 14]    # every kick has a hat on top

    def lay(sample, steps):
        ts = []
        for b in track["bars"]:
            for s in steps:
                a = int((b["t0"] + s * STEP) * sr)
                y[a:a + len(sample)] += sample
                ts.append(b["t0"] + s * STEP)
        return ts

    kt, ht = lay(kick, kick_steps), lay(hat, hat_steps)
    # the lab's exclusive spans: where both land, the kick got the hit and the hat lost it
    lab_hat = [x for x in ht if min(abs(x - k) for k in kt) > 0.01]
    insts = [inst("01-kick", "kick", "drums", [{"t": x, "end": x + 0.1, "db": 0.0} for x in kt]),
             inst("03-hat", "hat", "drums", [{"t": x, "end": x + 0.05, "db": 0.0} for x in lab_hat])]
    samples = {"01-kick": kick, "03-hat": hat}
    pats = P.build(track, {"instruments": insts}, stem_audio=lambda name: (y, sr),
                   sample_audio=lambda i: (samples[i["id"]], sr))
    h = pats["03-hat"]
    assert h["hits_by"] == "templates" and h["hits"] == len(ht)
    assert h["replay_r"] > h["readings"]["lab"]["replay_r"]               # replayed, it follows the stem better
    assert h["sections"]["sec_01"]["grid"] == ["x-x-x-x-x-x-x-x-"]
    assert pats["01-kick"]["sections"]["sec_01"]["grid"] == ["x---x---x---x---"]
    assert len(pats["01-kick"]["realised_notes"]) == len(kt)
    # without audio the hat keeps the lab's holes on the beats (4 of 8 repeats is not "at least 75%")
    assert P.build(track, {"instruments": insts})["03-hat"]["hits_by"] == "lab"


def test_sfx_and_empty_inputs_give_no_patterns():
    track = make_track(4)
    assert P.build({**track, "kind": "sfx"}, {"instruments": [inst("01-kick", "kick", "drums", [{"t": 1.0}])]}) == {}
    assert P.build(track, {"instruments": []}) == {} and P.build(track, None) == {}
    p = P.build(track, {"instruments": [inst("01-kick", "kick", "drums", [])]})["01-kick"]
    assert p["realised_notes"] == [] and p["sections"] == {}
    assert P.drum_notes({}) == [] and P.bass_notes(None) == []


def _pattern_track(rng):
    track = make_track(8)
    prof = [-20.0, -12.0, -8.0, -6.0, -4.0, -3.0, -2.0, -2.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0, -6.0]
    beat = BAR / 4
    pump = [{"t": b["t0"] + k * beat + 0.05, "end": b["t0"] + (k + 1) * beat + 0.045, "db": 0.0, "f0": hz(36 if i < 4 else 34)}
            for i, b in enumerate(track["bars"]) for k in range(4)]
    lab = {"instruments": [
        inst("01-kick", "kick", "drums", hits_from(track, [[0, 4, 8, 12]], rng, jitter=0.01, latency=-0.02)),
        inst("02-snare-clap", "snare-clap", "drums", hits_from(track, [[4, 12]], rng, jitter=0.01)),
        inst("03-hat", "hat", "drums", hits_from(track, [[2, 6, 10, 14]], rng, jitter=0.01)),
        inst("07-reverse-bass", "reverse bass", "bass", pump, pitch={"midi": 36}, label="reverse / pumping bass~"),
        inst("08-lead", "lead", "other", hits_from(track, [[0, 3, 6, 8, 11, 14]], rng, f0=lambda b, s: hz(72 + s % 5)), pitch={"midi": 72})],
        "low_end": [{"id": "sec_01", "pump_db": 20.0, "dip_at": 0.0, "peak_at": 0.8, "profile_db": prof}]}
    track["patterns"] = P.build(track, lab)
    track["_notes"] = {"melody": [], "bass": [{"pitch": 40, "start": 1.0, "end": 1.2, "vel": 90}],
                       "drums": [{"pitch": 36, "start": 1.013, "end": 1.1, "vel": 90, "voice": "kick"}]}
    return track, lab


def _note_ons(path) -> list[tuple[int, int, int]]:
    out, tick = [], 0
    for m in mido.MidiFile(str(path)).tracks[0]:
        tick += m.time
        if m.type == "note_on" and m.velocity > 0:
            out.append((tick, m.note, m.channel))
    return out


def test_midi_drums_and_bass_come_from_patterns_on_gm_keys_and_exact_grid_lines(scratch):
    track, _ = _pattern_track(np.random.default_rng(9))
    files = midi.write_all(track, scratch)
    assert files["pattern_built"] == {"drums": True, "bass": True}
    drums = _note_ons(scratch / files["drums"])
    assert {n for _, n, _ in drums} == {36, 38, 42} and {c for _, _, c in drums} == {9}
    assert len(drums) == 8 * (4 + 2 + 4)                                   # the patterns, not the 1-note sketch
    assert all(t % (midi.PPQ // 4) == 0 for t, _, _ in drums)              # every hit exactly on a 16th line
    clock = midi.Clock(track)
    kick_ticks = sorted(t for t, n, _ in drums if n == 36)
    assert kick_ticks[0] == clock.bar_ticks[1][0] and kick_ticks[1] - kick_ticks[0] == midi.PPQ
    bass = mido.MidiFile(str(scratch / files["bass"])).tracks[0]
    ons = [m for m in bass if m.type == "note_on" and m.velocity > 0]
    assert [m.note for m in ons] == [36, 34]                               # two held notes, not 32 swells
    cc = [m for m in bass if m.type == "control_change" and m.control == 11]
    assert cc and min(m.value for m in cc) <= 45 and cc[-1].value == 127   # -20 dB duck, released at the end
    full = mido.MidiFile(str(scratch / files["full"]))
    assert [t.name for t in full.tracks] == ["Tempo map + sections", "Bass (patterns)", "Drums (patterns)"]


def test_midi_one_track_per_lab_instrument_named_by_role(scratch):
    track, _ = _pattern_track(np.random.default_rng(10))
    files = midi.write_all(track, scratch)
    allm = mido.MidiFile(str(scratch / files["instruments_full"]))
    assert [t.name for t in allm.tracks] == ["Tempo map + sections", "Kick", "Snare", "Hat", "Pumping bass", "Lead"]
    assert set(files["instruments"]) == {"01-kick", "02-snare-clap", "03-hat", "07-reverse-bass", "08-lead"}
    for rel in files["instruments"].values():
        assert (scratch / rel).exists()
    hat = _note_ons(scratch / files["instruments"]["03-hat"])
    assert {n for _, n, _ in hat} == {42} and len(hat) == 32
    meta = json.loads((scratch / "remake" / "midi" / "meta.json").read_text(encoding="utf-8"))
    rows = {i["id"]: i for i in meta["instrument_tracks"]}
    assert rows["01-kick"]["channel"] == 10 and rows["07-reverse-bass"]["duck_cc11"] is True
    assert rows["08-lead"]["channel"] != rows["07-reverse-bass"]["channel"] != 10
    assert meta["pattern_built"] == {"drums": True, "bass": True}


def test_midi_falls_back_to_the_sketch_without_patterns(scratch):
    track, _ = _pattern_track(np.random.default_rng(11))
    track.pop("patterns")
    files = midi.write_all(track, scratch)
    assert files["pattern_built"] == {"drums": False, "bass": False} and "instruments" not in files
    assert len(_note_ons(scratch / files["drums"])) == 1 and len(_note_ons(scratch / files["bass"])) == 1
    assert midi.part_notes(track)["drums"] == track["_notes"]["drums"]


def test_attach_caches_and_never_raises(scratch):
    track, lab = _pattern_track(np.random.default_rng(12))
    track.pop("patterns")
    (scratch / "work").mkdir()
    (scratch / "work" / "instruments.json").write_text(json.dumps({"version": 3, **lab}), encoding="utf-8")
    P.attach(track, scratch)
    assert set(track["patterns"]) == {"01-kick", "02-snare-clap", "03-hat", "07-reverse-bass", "08-lead"}
    cache = json.loads((scratch / "work" / "patterns.json").read_text(encoding="utf-8"))
    assert cache["version"] == P.VERSION and len(cache["summary"]) == 5
    cache["patterns"]["01-kick"]["name"] = "from the cache"
    (scratch / "work" / "patterns.json").write_text(json.dumps(cache), encoding="utf-8")
    t2 = {k: v for k, v in track.items() if k != "patterns"}
    P.attach(t2, scratch)
    assert t2["patterns"]["01-kick"]["name"] == "from the cache"          # same inputs: reused
    t2["bars"][0]["t0"] += 0.001                                           # the grid moved: rebuilt
    P.attach(t2, scratch)
    assert t2["patterns"]["01-kick"]["name"] == "Kick"
    broken = {"bars": "nonsense"}
    P.attach(broken, scratch)
    assert broken["patterns"] == {} and "patterns_error" in broken["analysis"]
    empty = {}
    P.attach(empty, scratch / "nowhere")
    assert empty["patterns"] == {}
    assert json.dumps(track["patterns"])                                   # plain JSON types all the way down
