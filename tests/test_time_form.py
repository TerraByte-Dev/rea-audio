"""Time and form readers on synthetic audio: trimmed silence, honest tempo (drift from the tracked beats,
speeds-up words, level episodes), feel against a refined grid, accent grouping, strains / parts / rounds,
measured section names (silence, audience, instrumental), dance-music words gated by the electronic
character, and vocal-melody letters for one-loop songs. Plumbing tests on audio built to a known answer;
the corpus numbers that motivated each rule are in the docstrings of the code."""

from __future__ import annotations

import numpy as np
import pytest

import synth
from rea_audio import events, form, rhythm, strains

SR22 = 22050


def frame(t, fps=50):
    """Beat This! reports beats on a 20 ms frame grid."""
    return np.round(np.asarray(t) * fps) / fps


# ------------------------------------------------------------------------------------- silence


def test_audible_span_trims_trailing_digital_silence():
    y = np.r_[synth.tone(440, 3.0, SR22), np.zeros(5 * SR22)]
    sp = rhythm.audible_span(y, SR22)
    assert sp["trimmed"] and sp["start"] == 0.0
    assert abs(sp["end"] - 3.0) < 0.06 and abs(sp["tail_silence_s"] - 5.0) < 0.06
    assert sp["tail_kind"] == "digital silence"
    assert sp["line"] == "audio 0:00-0:03, then 5 s of silence"


def test_audible_span_lead_silence_and_short_gaps():
    y = np.r_[np.zeros(4 * SR22), synth.tone(440, 6.0, SR22), np.zeros(int(0.5 * SR22))]
    sp = rhythm.audible_span(y, SR22)
    assert abs(sp["start"] - 4.0) < 0.06 and sp["lead_kind"] == "digital silence"
    assert sp["tail_silence_s"] == 0.0 and sp["end"] == pytest.approx(len(y) / SR22, abs=1e-3)   # 0.5 s: a normal end
    assert sp["line"].startswith("4 s of silence, then audio 0:04-")
    st = np.stack([np.r_[synth.tone(440, 2.0, SR22), np.zeros(3 * SR22)]] * 2, axis=1)   # stereo works too
    assert rhythm.audible_span(st, SR22)["tail_silence_s"] == pytest.approx(3.0, abs=0.06)


def test_near_silence_is_not_digital():
    rng = np.random.default_rng(0)
    y = np.r_[synth.tone(440, 3.0, SR22), 10 ** (-80 / 20) * rng.standard_normal(4 * SR22)]   # peaks ~-68 dBFS
    sp = rhythm.audible_span(y, SR22)
    assert sp["trimmed"] and sp["tail_kind"].startswith("near silence")
    assert sp["line"].endswith("of near silence")


# ------------------------------------------------------------------------------------- tempo


def accelerating_beats(b0=112.0, b1=132.0, dur=108.0):
    """Beat times for a tempo rising linearly in time from b0 to b1 BPM (a lone fiddler speeding up)."""
    t, out = 0.5, []
    while t < dur:
        out.append(t)
        t += 60.0 / (b0 + (b1 - b0) * t / dur)
    return np.array(out)


def test_tempo_curve_reads_a_speed_up_from_the_raw_beats():
    c = rhythm.tempo_curve(frame(accelerating_beats()))
    assert c["trend"] == "speeds up"
    assert abs(c["start_bpm"] - 114) < 3 and abs(c["end_bpm"] - 130) < 3
    assert c["words"].startswith("speeds up from ~11") and "to ~13" in c["words"]
    assert c["range_pct"] > 8


def test_tempo_curve_constant_tracker_frames_are_steady():
    c = rhythm.tempo_curve(frame(np.arange(0.3, 200, 60 / 135)))
    assert c["trend"] is None and c["range_pct"] < 1.0 and not c["level_episodes"]


def test_tempo_curve_leaves_out_a_tracker_level_episode():
    """120 BPM, with 20 s the tracker follows at 4/3 (160): a click-track song, not a variable tempo."""
    a = np.arange(0.0, 60.0, 0.5)
    b = np.arange(60.0, 80.0, 0.375)
    c_ = np.arange(80.0, 150.0, 0.5)
    c = rhythm.tempo_curve(frame(np.r_[a, b, c_]))
    assert c["level_episodes"] and any(abs(e["ratio"] - 4 / 3) < 0.1 for e in c["level_episodes"])
    assert c["range_pct"] < 2.0 and c["trend"] is None


def test_analyse_speeding_up_is_not_steady_and_bars_follow_it():
    beats = frame(accelerating_beats())
    y, _, _ = synth.click_track(120, 60, SR22)
    rh = rhythm.analyse({"beats": list(beats), "downbeats": list(beats[::4])}, None, y[: int(109 * SR22)].astype(np.float32), SR22, 109.0)
    assert rh["tempo_stability"] == "speeds up"
    assert rh["tempo_drift"] > 0.05                      # never "drift 0.0%" off a fitted grid
    assert rh["grid"].startswith("follows the playing")
    tm = [x["bpm"] for x in rh["tempo_map"]]
    assert tm[0] < 117 and tm[-2] > 127                  # the MIDI tempo map speeds up with the player
    assert rh["tempo_trend"]["words"].startswith("speeds up")


def test_last_cut_bar_keeps_the_tempo():
    bars = [{"n": 1, "t0": 0.0, "t1": 2.0, "beats": 4}, {"n": 2, "t0": 2.0, "t1": 4.0, "beats": 4},
            {"n": 3, "t0": 4.0, "t1": 4.6, "beats": 4}]
    assert [x["bpm"] for x in rhythm.tempo_map(bars, 4)] == [120.0, 120.0, 120.0]


# ------------------------------------------------------------------------------------- feel


def hits_track(times, gains, sr=SR22, dur=None):
    y = np.zeros(int((dur or times[-1] + 1) * sr))
    click = synth.tone(2500, 0.02, sr, harmonics=(1.0, 0.6), attack=0.0005, release=0.015)
    for t, g in zip(times, gains):
        synth.place(y, click, t, sr, g)
    return y.astype(np.float32)


@pytest.mark.parametrize("pos,word", [(0.5, "straight"), (0.667, "long-short (swung)")])
def test_feel_against_a_refined_grid(pos, word):
    """Hits exactly on beats and at `pos`; the tracker's beats sit on 20 ms frames AND 20 ms early (the
    offset that read as 'light swing 57%, 22.7 ms off' on two click-track songs)."""
    beat = 60 / 135
    b = np.arange(0.5, 60, beat)
    times = np.sort(np.r_[b, b[:-1] + pos * beat])
    gains = np.where(np.isin(times, b), 1.0, 0.6)
    f = rhythm.swing_and_groove(hits_track(times, gains), SR22, frame(b - 0.02))
    assert f["feel"] == word
    assert abs(f["offbeat_position"] - pos) < 0.02
    assert f["groove_ms"] < 4.0
    assert abs(f["bias_ms"]) > 10                         # the offset was measured and removed


def test_feel_word_has_a_borderline_band():
    assert rhythm.feel_word(0.557) == rhythm.feel_word(0.562) == "nearly straight"
    assert rhythm.feel_word(0.52) == "straight" and rhythm.feel_word(None) is None


# ------------------------------------------------------------------------------------- character


def test_grid_tightness_quantised_vs_played():
    beat = 60 / 128
    b = np.arange(0.5, 90, beat)
    sixteenths = np.r_[b, b + beat / 2]
    tight = rhythm.grid_tightness(hits_track(np.sort(sixteenths), np.ones(len(sixteenths))), SR22, frame(b))
    jit = np.sort(sixteenths + np.random.default_rng(3).normal(0, 0.012, len(sixteenths)))
    loose = rhythm.grid_tightness(hits_track(jit, np.ones(len(jit))), SR22, frame(b))
    assert tight["mad_ms"] < 1.5 and loose["mad_ms"] > 5
    steady = {"tempo_trend": {"range_pct": 0.5}}
    assert events.character(steady, tight, None)["electronic~"] is True
    c = events.character(steady, loose, {"sidechain": {"pumping": False, "depth_db": 1.0}})
    assert c["electronic~"] is False and "not used" in c["words"]
    assert events.character(steady, loose, {"sidechain": {"pumping": True, "depth_db": 6.0}})["electronic~"] is True


def test_plain_words_only_without_electronic_evidence():
    def secs():
        return [{"label": "intro", "transition_in": {"type": "start"}},
                {"label": "drop", "label_by": "rule: loud, bass-led, no vocals, entered by a drop", "model_label": "chorus",
                 "transition_in": {"type": "drop"}},
                {"label": "breakdown", "label_by": "rule: energy split", "transition_in": {"type": "breakdown"}},
                {"label": "verse", "transition_in": {"type": "dip"}}]
    s = secs()
    assert form.plain_words(s, electronic=True) == 0 and s[1]["label"] == "drop"
    s = secs()
    form.plain_words(s, electronic=False)
    assert [x["transition_in"]["type"] for x in s] == ["start", "rise", "fall", "fall"]
    assert [x["label"] for x in s] == ["intro", "chorus", "section", "verse"]


# ------------------------------------------------------------------------------------- names


def test_model_silence_is_not_a_name_and_measured_silence_is():
    bars = [{"n": i + 1, "t0": 2.0 * i, "t1": 2.0 * (i + 1), "beats": 4} for i in range(12)]
    secs = form.sections_from(bars, 24.0, [(0.0, 12.0, "verse"), (12.0, 24.0, "silence")], np.ones((12, 12)))
    assert secs[1]["label"] is None and secs[1]["model_label"] == "silence"
    secs[0]["energy_db"], secs[1]["energy_db"] = -20.0, -24.7     # applause at full level: not silence
    assert form.measured_silence(secs) == 0 and secs[1]["label"] is None
    secs[1]["energy_db"] = -75.0
    assert form.measured_silence(secs) == 1 and secs[1]["label"] == "silence"


def test_sections_ignore_a_boundary_inside_trimmed_silence():
    bars = [{"n": i + 1, "t0": 2.0 * i, "t1": 2.0 * (i + 1), "beats": 4} for i in range(10)]
    secs = form.sections_from(bars, 20.0, [(0.0, 10.0, "verse"), (10.0, 20.0, "chorus"), (20.5, 30.0, "silence")], np.ones((10, 12)))
    assert [s["label"] for s in secs] == ["verse", "chorus"] and secs[-1]["end"] == 20.0


def test_unsung_chorus_is_instrumental():
    secs = [{"label": "chorus", "stems": {"vocals": {"on": False, "on_share": 0.1}}},
            {"label": "verse", "stems": {"vocals": {"on": False, "on_share": 0.38}}},      # old-bessie: sung, under "on"
            {"label": "chorus", "stems": {"vocals": {"on": True, "on_share": 0.9}}},
            {"label": "outro", "stems": {"vocals": {"on": False, "on_share": 0.0}}}]
    assert form.instrumental_labels(secs) == 1
    assert [s["label"] for s in secs] == ["instrumental", "verse", "chorus", "outro"]
    assert form.form_string([{"label": "instrumental"}, {"label": "audience and talk"}]) == "Inst-Aud+Talk"


def test_audience_after_the_music_stops():
    """8 s of a held chord over a beat, then 4 s of applause (dense unpitched bursts) on the drums stem."""
    sr = events.AUD_SR
    music = synth.tone(220, 8.0, sr) + synth.tone(330, 8.0, sr)
    rng = np.random.default_rng(1)
    clap = np.zeros(4 * sr)
    for t in np.sort(rng.uniform(0, 3.9, 50)):
        burst = rng.standard_normal(int(0.012 * sr)) * np.exp(-np.arange(int(0.012 * sr)) / (0.003 * sr))
        synth.place(clap, burst, t, sr, 0.5)
    tonal = np.r_[music, np.zeros(4 * sr)]
    drums = np.r_[np.zeros(8 * sr), clap]
    mix = (tonal + drums).astype(np.float32)
    beats = np.arange(0.25, 8.0, 0.5)
    a = events.audience(mix, {"other": tonal.astype(np.float32), "drums": drums.astype(np.float32),
                              "vocals": np.zeros(len(mix), np.float32)}, beats, sr)
    assert a["n"] >= 1 and all(e["start"] >= 7.9 for e in a["events"])
    assert any(e["kind"] == "applause~" for e in a["events"])
    secs = [{"start": 0.0, "end": 8.0, "label": "verse"}, {"start": 8.0, "end": 12.0, "label": None}]
    assert form.audience_labels(secs, a["events"]) == 1 and secs[1]["label"] == "audience"
    # the same burst in the middle of a beat-led song is never audience
    a2 = events.audience(mix, {"other": tonal.astype(np.float32), "drums": drums.astype(np.float32)},
                         np.arange(0.25, 12.0, 0.5), sr)
    assert a2["n"] == 0


# ------------------------------------------------------------------------------------- strains


def tune(order, part_beats, bpm=120.0, sr=SR22):
    """A monophonic tune: each part a fixed 8th-note figure in its own register; parts in `order`."""
    figs = {"A": [76, 79, 81, 79, 76, 74, 72, 74], "B": [57, 59, 60, 59, 57, 55, 57, 59], "C": [88, 86, 84, 86, 88, 91, 88, 86]}
    beat = 60 / bpm
    y, t, beats = [], 0.0, []
    for p in order:
        n = part_beats[p]
        for i in range(2 * n):
            y.append(synth.tone(synth.midi_hz(figs[p][i % 8]), beat / 2, sr, attack=0.005, release=0.02))
            if i % 2 == 0:
                beats.append(t)
            t += beat / 2
    return np.concatenate(y).astype(np.float32), np.array(beats)


def test_strains_square_tune_aabb_rounds():
    y, b = tune(list("AABB") * 3, {"A": 16, "B": 16})
    st = strains.analyse(b, y, SR22)
    assert st["applies"], st["why"]
    assert st["round"]["unit"] == ["A", "A", "B", "B"] and abs(st["round"]["rounds"] - 3) < 0.3
    assert st["parts"]["A"]["beats_median"] == 16 and st["parts"]["B"]["beats_median"] == 16
    assert "one round = A A B B" in st["words"]


def test_strains_crooked_three_part_tune():
    """fiddle-stepp's shape: A B A B A C twice and A to end, with a 24-beat C strain."""
    y, b = tune(list("ABABACABABACA"), {"A": 16, "B": 16, "C": 24})
    st = strains.analyse(b, y, SR22)
    assert st["applies"]
    assert "".join(st["order"]) == "ABABACABABACA"
    assert st["round"]["unit"] == list("ABABAC")
    assert abs(st["parts"]["C"]["beats_median"] - 24) <= 1 and st["crooked~"] == []
    bars = [{"n": i + 1, "t0": float(b[4 * i]), "t1": float(b[4 * i + 4]) if 4 * i + 4 < len(b) else float(b[-1] + 0.5), "beats": 4}
            for i in range(len(b) // 4)]
    secs = strains.to_sections(st, bars, float(b[-1] + 0.5))
    assert form.form_string(secs) == "A-B-A-B-A-C-A-B-A-B-A-C-A"
    assert all(s["label"].startswith("part ") for s in secs)


def test_strains_do_not_apply_to_a_sung_song_without_rounds():
    y, b = tune(list("ABCABC"), {"A": 16, "B": 16, "C": 16})
    st = strains.analyse(b, y, SR22, vocals22=y.copy())     # a voice on every beat, no repeating round
    assert not st["applies"] or st["round"]["rounds"] >= strains.MIN_ROUNDS


# ------------------------------------------------------------------------------------- one loop


def test_loop_share_and_vocal_letters():
    loop = [{"label": lab, "t0": 2.0 * i, "t1": 2.0 * (i + 1)} for i, lab in enumerate(["C", "D", "Em", "Bm"] * 10)]
    ls = form.loop_share(loop)
    assert ls["share"] > 0.9 and ls["n"] == 4
    assert form.loop_share([{"label": x, "t0": i, "t1": i + 1} for i, x in enumerate("C G Am F Dm E".split())])["share"] < 0.5
    # two sung melodies over the same chords: letters follow the melody, not the harmony
    bpm, sr = 120.0, SR22
    mel = {"x": [64, 67, 69, 67], "y": [72, 71, 69, 74]}
    parts = ["x", "y", "x", "y"]
    voc, beats, t = [], [], 0.0
    for p in parts:
        for i in range(16):
            voc.append(synth.tone(synth.midi_hz(mel[p][i % 4]), 0.5, sr))
            beats.append(t)
            t += 0.5
    voc = np.concatenate(voc).astype(np.float32)
    beats = np.array(beats)
    secs = [{"start": 8.0 * k, "end": 8.0 * (k + 1), "bar0": 4 * k + 1, "bar1": 4 * k + 4,
             "stems": {"vocals": {"on": True}}} for k in range(4)]
    secs.append({"start": 32.0, "end": 40.0, "bar0": 17, "bar1": 20, "stems": {"vocals": {"on": False}}})
    bar_feat = np.tile(synth.chroma_vec([0, 4, 7]), (20, 1))          # identical harmony everywhere
    form.vocal_patterns(secs, form.melody_beats(voc, sr, beats), beats, bar_feat)
    assert [s["pattern"] for s in secs] == ["A", "B", "A", "B", "C"]
    assert secs[0]["pattern_by"] == "vocal melody" and secs[4]["pattern_by"] == "harmony"


# ------------------------------------------------------------------------------------- accents


def drum_bars(bpm, n_bars, snare16, kick16=(), sr=SR22, start=0.5):
    """A 4/4 drum loop on the 16th grid: a bright click (the 1-5 kHz snare band) on the `snare16` positions and a low
    thump on the `kick16` positions of every bar. Returns (audio, beats, bars)."""
    s16 = 60 / bpm / 4
    y = np.zeros(int((start + n_bars * 16 * s16 + 1) * sr))
    sn = synth.tone(2500, 0.02, sr, harmonics=(1.0, 0.6), attack=0.0005, release=0.015)
    kk = synth.tone(60, 0.08, sr, harmonics=(1.0,), attack=0.001, release=0.05)
    for b in range(n_bars):
        for q in snare16:
            synth.place(y, sn, start + (16 * b + q) * s16, sr, 1.0)
        for q in kick16:
            synth.place(y, kk, start + (16 * b + q) * s16, sr, 0.8)
    beats = start + np.arange(4 * n_bars + 1) * 4 * s16
    bars = [{"n": i + 1, "t0": float(beats[4 * i]), "t1": float(beats[4 * i + 4]), "beats": 4} for i in range(n_bars)]
    return y.astype(np.float32), beats, bars


def test_accents_find_dotted_eighth_grouping():
    """A bar-aligned 3+3+2 (accents on 16ths 0, 3, 6 | 8, 11, 14) at 135: tempogram, autocorrelation and the bar's
    own accent profile agree, so it is named, with the 16ths it lands on."""
    bpm = 135.0
    y, beats, bars = drum_bars(bpm, 32, (0, 3, 6, 8, 11, 14))
    a = rhythm.accents(y, SR22, beats, bars, [{"id": "sec_01", "start": 0.0, "end": bars[-1]["t1"]}], bpm)
    row = a["per_section"][0]
    assert row["grouping~"] and row["grouping~"].startswith("dotted 8ths")
    assert any(L == 3 for L, _ in row["acf16"])
    assert a["words"] and "dotted 8ths" in a["words"][0] and "1, 1a, 2&, 3, 3a, 4&" in a["words"][0]


def test_backbeat_with_pushes_is_not_three_three_two():
    """anime-gurenge's sabi: snare on 2 and 4, kicks on the 'a' of 1 and 2, nothing on beats 1 and 3. Lag 4 goes
    negative, so a lag-3-vs-lag-4 test alone called it 3+3+2; the bar profile (16th 2& empty) and the held
    backbeat say otherwise."""
    bpm = 135.0
    y, beats, bars = drum_bars(bpm, 32, (4, 12), kick16=(3, 7, 15))
    a = rhythm.accents(y, SR22, beats, bars, [{"id": "sec_01", "start": 0.0, "end": bars[-1]["t1"]}], bpm)
    row = a["per_section"][0]
    assert row["grouping~"] is None
    assert row["backbeat_on_2_4"] >= 0.75
    assert not any("3+3+2~" in w for w in a["words"])


def test_half_time_snare_is_named_not_displaced():
    """anime-unravel's sabi: in a song with a 2-and-4 backbeat, one section puts the snare on beat 3 only. It is
    half-time, never 'displaced beats'."""
    bpm = 135.0
    y1, b1, bars1 = drum_bars(bpm, 16, (4, 12), kick16=(0, 8))
    y2, b2, bars2 = drum_bars(bpm, 16, (8,), kick16=(0,), start=0.0)
    off = len(y1) / SR22
    s16 = 60 / bpm / 4
    y = np.r_[y1[: int((0.5 + 16 * 16 * s16) * SR22)], y2]
    t2 = 0.5 + 16 * 16 * s16
    beats = np.r_[b1[:-1], t2 + b2]
    bars = bars1 + [{"n": 17 + i, "t0": t2 + b["t0"], "t1": t2 + b["t1"], "beats": 4} for i, b in enumerate(bars2)]
    secs = [{"id": "sec_01", "start": 0.0, "end": t2, "pattern": "A"}, {"id": "sec_02", "start": t2, "end": bars[-1]["t1"], "pattern": "B"}]
    a = rhythm.accents(y, SR22, beats, bars, secs, bpm)
    assert off > 0
    w = [x for x in a["words"] if x.startswith("sec_02")]
    assert w and "half-time" in w[0] and "displaced" not in " ".join(a["words"])
    assert a["per_section"][1]["snare_pattern~"] == "half-time"


def test_empty_vocal_stem_means_no_sung_sections():
    secs = [{"label": "verse", "stems": {"vocals": {"on": True, "on_share": 1.0}}}, {"label": "intro", "stems": {}}]
    assert form.instrumental_labels(secs, vocal_share_db=-64.7) == 1          # anthem-mongolia: residue, not a voice
    assert secs[0]["label"] == "instrumental" and "65 dB under the mix" in secs[0]["label_by"]
    assert form.instrumental_labels([{"label": "verse", "stems": {"vocals": {"on_share": 0.9}}}], vocal_share_db=-5.5) == 0


# ------------------------------------------------------------------------------------- per-bar tempo map (round 2)


def test_tempo_map_of_crooked_bars_is_flat():
    """A 120 BPM click whose bars the tracker hears as 4, 3, 4, 3 beats: a 3-beat bar is a crooked bar, not a slower
    one. The per-bar tempo is the beats' own intervals."""
    beats = np.arange(0.0, 60.0, 0.5)
    down, t, k = [], 0, 0
    while t < len(beats):
        down.append(beats[t])
        t += 4 if k % 2 == 0 else 3
        k += 1
    bars, _ = rhythm.bars_from(beats, np.array(down), 60.0)
    tm = [x["bpm"] for x in rhythm.tempo_map(bars, 4, beats)[:-1]]
    assert max(abs(v - 120) for v in tm) < 0.5


def test_tempo_map_has_no_dip_where_the_tracker_lost_beats():
    """fiddle-stepp: a tune speeding up 112 -> 132 BPM, and 7 s where the tracker counted at 3/4 of the beat (holes
    in the beat list). The tempo words leave that stretch out; the bars and the per-bar map must too (they read a
    dip to 98.7 BPM there)."""
    b = accelerating_beats()
    lost = (b > 23.0) & (b < 30.0)
    inside = b[lost]
    sparse = inside[0] + np.arange(0, inside[-1] - inside[0], 4 / 3 * float(np.median(np.diff(inside))))
    beats = frame(np.sort(np.r_[b[~lost], sparse]))
    y, _, _ = synth.click_track(120, 60, SR22)
    rh = rhythm.analyse({"beats": list(beats), "downbeats": list(beats[::4])}, None, y[: int(109 * SR22)].astype(np.float32), SR22, 109.0)
    assert rh["grid"].startswith("follows the playing")
    assert rh["beat_repairs"] and rh["beat_repairs"][0]["beats_after"] > rh["beat_repairs"][0]["beats_before"]
    mid = [x["bpm"] for x in rh["tempo_map"] if 20.0 < x["t"] < 32.0]
    truth = [60 / np.median(np.diff(b[(b >= x["t"]) & (b < x["t"] + 2.2)])) for x in rh["tempo_map"] if 20.0 < x["t"] < 32.0]
    assert mid and max(abs(m / t_ - 1) for m, t_ in zip(mid, truth)) < 0.05
    assert rh["tempo_map_check"]["ok"]


def test_extra_tracked_beat_is_not_a_speed_up():
    """fiddle-jarrell 2:58.7: the tracker put a beat halfway between two (0.22 + 0.24 s in a 0.46 s pulse), read as
    a 7% speed-up over four bars."""
    b = accelerating_beats(126.0, 134.0, 120.0)
    i = 150
    beats = frame(np.sort(np.r_[b, 0.5 * (b[i] + b[i + 1])]))
    rb, rep = rhythm.repair_beats(beats)
    assert len(rb) == len(beats) - 1 and rep and "extra" in rep[0]["why"]
    y, _, _ = synth.click_track(120, 60, SR22)
    rh = rhythm.analyse({"beats": list(beats), "downbeats": list(beats[::4])}, None, y[: int(121 * SR22)].astype(np.float32), SR22, 121.0)
    tm = [x["bpm"] for x in rh["tempo_map"]][1:-1]
    assert max(tm) < 136.0


def test_edge_beats_are_not_extrapolated():
    """The refined first beat of a tune that speeds up stays on the tracked first beat (bar 1 must not start 0.1 s
    after the first beat the files list)."""
    b = accelerating_beats(100.0, 135.0, 60.0)
    sm, _ = rhythm.refine_beats(b)
    assert abs(sm[0] - b[0]) < 0.02 and abs(sm[-1] - b[-1]) < 0.02


# ------------------------------------------------------------------------------------- form (round 2)


def test_sung_couplets_keep_a_sung_name():
    """fiddle-jarrell: the voice is on in 14% of the bars (one couplet per round), but within 10 dB of the mix for
    ~6 s each time. That section is sung, not 'instrumental'."""
    n = 40
    bars = [{"n": i + 1, "t0": 2.0 * i, "t1": 2.0 * (i + 1), "beats": 4} for i in range(n)]
    other = [-20.0] * n
    voc = [-63.0] * n
    for i in (5, 6, 7, 25, 26, 27):          # two couplets, 6 s each, 4 dB under the fiddle
        voc[i] = -24.0
    secs = [{"id": "sec_01", "bar0": 1, "bar1": n, "start": 0.0, "end": 80.0, "label": "verse"}]
    form.arrangement(secs, {"vocals": voc, "other": other}, bars)
    assert secs[0]["stems"]["vocals"]["sung_runs"] == [[10.0, 16.0], [50.0, 56.0]]
    assert form.instrumental_labels(secs, vocal_share_db=-12.0) == 0
    assert secs[0]["label"] == "verse" and len(secs[0]["sung_passes"]) == 2
    # residue that never comes near the mix: still instrumental
    secs = [{"id": "sec_01", "bar0": 1, "bar1": n, "start": 0.0, "end": 80.0, "label": "verse"}]
    form.arrangement(secs, {"vocals": [-63.0] * 36 + [-32.0] * 4, "other": other}, bars)
    assert secs[0]["stems"]["vocals"]["sung_runs"] == []
    assert form.instrumental_labels(secs, vocal_share_db=-30.0) == 1 and secs[0]["label"] == "instrumental"


def test_transition_words_follow_the_sign_and_the_presence():
    """anthem-mongolia: 'fall +0.6dB, drums drop out' (a level rise called a fall); fiddle-jarrell: 'bass comes in'
    from a bass stem 47 dB under the mix."""
    mix = [-16.0] * 8 + [-15.4] * 8
    drums = [-20.0] * 8 + [-45.0] * 8          # the drums stem dips at the boundary, the level does not fall
    bass = [-110.0] * 8 + [-63.0] * 8          # residue: 47 dB under the mix all through
    secs = [{"bar0": 1, "bar1": 8}, {"bar0": 9, "bar1": 16}]
    form.transitions(secs, mix, {"drums": drums, "bass": bass})
    tr = secs[1]["transition_in"]
    assert tr["type"] == "continue" and tr["drums_out"] and not tr["bass_in"]


def test_room_section_starts_where_the_music_stops():
    """fiddle-jarrell: the 'audience and talk' section began on the last bar, so the band's last chord made it the
    loudest section with a 'pedal'. It must start where the music stops and be measured over its own span."""
    sr = events.AUD_SR
    music = synth.tone(220, 8.0, sr) + synth.tone(330, 8.0, sr)
    rng = np.random.default_rng(1)
    clap = np.zeros(4 * sr)
    for t in np.sort(rng.uniform(0.5, 3.9, 50)):
        burst = rng.standard_normal(int(0.012 * sr)) * np.exp(-np.arange(int(0.012 * sr)) / (0.003 * sr))
        synth.place(clap, burst, t, sr, 0.2)
    tonal = np.r_[music, np.zeros(4 * sr)]
    drums = np.r_[np.zeros(8 * sr), clap]
    mix = (tonal + drums).astype(np.float32)
    a = events.audience(mix, {"other": tonal.astype(np.float32), "drums": drums.astype(np.float32),
                              "vocals": np.zeros(len(mix), np.float32)}, np.arange(0.25, 6.0, 0.5), sr)
    room = a["events"][0]["room"]
    assert room["side"] == "after" and 7.8 <= room["start"] <= 8.2
    secs = [{"id": "sec_01", "start": 0.0, "end": 6.0, "bar0": 1, "bar1": 3, "label": "verse", "energy_db": -12.0,
             "stems": {"other": {"on": True}}},
            {"id": "sec_02", "start": 6.0, "end": 12.0, "bar0": 4, "bar1": 4, "label": None, "energy_db": -11.0,
             "stems": {"other": {"on": True}}}]
    assert form.audience_labels(secs, a["events"]) == 1
    s = secs[1]
    assert s["room~"] and abs(s["start"] - room["start"]) < 1e-6 and abs(secs[0]["end"] - room["start"]) < 1e-6
    assert secs[0]["bar1"] == 4 and s["bar0"] == 5 > s["bar1"]          # the last bar was music: the room has none
    assert s["energy_db"] == room["level_db"] < -20 and s["energy"] == 0.0 and secs[0]["energy"] == 1.0
    assert s["stems"] == {}


def test_tune_played_through_twice_in_two_halves():
    """anthem-mongolia: after a short intro the letters run B C B C (32 beats each): two halves, played twice."""
    secs = [{"label": "intro", "pattern": "A", "start": 0.0, "end": 3.5}]
    for i, p in enumerate("BCBC"):
        secs.append({"label": "instrumental", "pattern": p, "start": 3.5 + 23.0 * i, "end": 3.5 + 23.0 * (i + 1) - (2.0 if i == 3 else 0.0)})
    assert form.tune_halves(secs)
    assert [s["label"] for s in secs[1:]] == ["first half", "second half"] * 2
    assert "played through 2 times" in secs[1]["label_by"] and form.form_string(secs) == "In-1st-2nd-1st-2nd"
    sung = [dict(s) for s in secs]
    sung[2]["label"] = "chorus"
    assert not form.tune_halves(sung[:1] + [dict(x, label="instrumental") for x in sung[1:2]] + sung[2:3]
                                + [dict(x, label="instrumental") for x in sung[3:]])


def test_strain_lengths_take_the_square_length_the_passes_centre_on():
    """fiddle-stepp: A read 15, 15, 16, 14, 14, 17, 16 and B 17, 18, 17, 18 (a pickup moves the A -> B boundary a
    beat early); an integrated tempo curve says 16 and 16. A real crooked strain needs passes that agree."""
    assert strains.part_length([15, 15, 16, 14, 14, 17, 16])[:1] == (16,)
    assert strains.part_length([17, 18, 17, 18])[0] == 16
    assert strains.part_length([24, 24])[:2] == (24, "2 of 2 passes")
    n, _, crooked = strains.part_length([14, 14, 14, 13])
    assert n == 14 and crooked
    assert not strains.part_length([16, 13, 18, 10])[2]


def test_strain_round_from_the_lag_and_an_honest_refusal():
    y, b = tune(list("ABABACABABAC"), {"A": 16, "B": 16, "C": 24})
    st = strains.analyse(b, y, SR22)
    assert st["period"]["round"] == 104 and abs(st["round"]["beats"] - 104) <= 1
    # one figure repeated every 8 beats with nothing longer: periods are named, no round is claimed
    y2, b2 = tune(list("A") * 20, {"A": 8})
    p = strains.lag_periods((lambda E: E @ E.T)(strains.embed(strains.beat_features(y2, SR22, b2))))
    assert p["round"] is None or p["round"] % 8 == 0


def test_talk_over_a_quiet_tune_up_before_the_music():
    """fiddle-jarrell 0:04-0:12: a voice talks over quiet tuning before the band starts; the beat tracker already
    ticks there, so the after-the-music rule never sees it. A sung line over the same quiet start is not talk."""
    sr = events.AUD_SR
    rng = np.random.default_rng(2)
    quiet = 0.03 * (synth.tone(220, 10.0, sr) + synth.tone(330, 10.0, sr))
    band = 0.6 * (synth.tone(220, 20.0, sr) + synth.tone(330, 20.0, sr))
    tonal = np.r_[quiet, band, np.zeros(8 * sr)].astype(np.float32)     # the band stops at 30 s: talk after it

    def talk(t0, t1):
        # speech-like: short unheld syllables with gliding pitch
        v = np.zeros(len(tonal))
        t = t0
        while t < t1:
            n = int(0.18 * sr)
            f = np.linspace(180, 120, n) * (1 + 0.1 * rng.standard_normal())
            syl = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.hanning(n)
            v[int(t * sr):int(t * sr) + n] += 0.4 * syl
            t += 0.3
        return v.astype(np.float32)
    voice = talk(3.0, 9.0) + talk(31.0, 37.0)
    mix = tonal + voice
    beats = np.arange(0.25, 30.0, 0.5)
    a = events.audience(mix, {"other": tonal, "vocals": voice, "drums": np.zeros(len(mix), np.float32)}, beats, sr)
    lead = [e for e in a["events"] if e.get("lead_in")]
    assert lead and lead[0]["kind"] == "talk~" and lead[0]["start"] >= 2.5 and lead[0]["end"] <= 10.5
    assert lead[0]["room"] is None
    # the same lead-in in a recording with no room after the music (a studio song's soft intro): not talk
    v1 = talk(3.0, 9.0)
    a1 = events.audience(tonal + v1, {"other": tonal, "vocals": v1, "drums": np.zeros(len(mix), np.float32)}, beats, sr)
    assert not [e for e in a1["events"] if e.get("lead_in")]
    # a held, sung line over the same quiet start is not talk
    sung = (0.4 * synth.tone(196, 6.0, sr)).astype(np.float32)
    voice2 = np.zeros(len(tonal), np.float32)
    voice2[3 * sr:3 * sr + len(sung)] = sung
    a2 = events.audience(tonal + voice2, {"other": tonal, "vocals": voice2, "drums": np.zeros(len(mix), np.float32)}, beats, sr)
    assert not [e for e in a2["events"] if e.get("lead_in")]
