"""The writers render the expert-round layers (time and form, pitch, the room, production, medium, speech) in
plain words, and never translate a track into something it is not: synthetic track dicts, no audio models."""

from __future__ import annotations

import copy
import json
import shutil
import tempfile
from pathlib import Path

import pytest
from test_audiomd import TMP_ROOT, synth_track

from rea_audio import audiomd, report
from rea_audio.remake import midi, prompts


def _pkg(t: dict) -> Path:
    root = Path(tempfile.mkdtemp(prefix="rea-audio-wire-", dir=TMP_ROOT if TMP_ROOT.is_dir() else None))
    d = root / "synth-song"
    d.mkdir()
    (d / "track.json").write_text(json.dumps(t), encoding="utf-8")
    audiomd.write(t, d)
    return d


@pytest.fixture
def made():
    dirs = []

    def make(t):
        d = _pkg(t)
        dirs.append(d.parent)
        return d
    yield make
    for x in dirs:
        shutil.rmtree(x, ignore_errors=True)


def folk_track() -> dict:
    """The synthetic song re-dressed as a lone fiddle tune: trailing silence, a speed-up, a drone, parts in rounds,
    a pitch set in cents, applause at the end, and no evidence of electronic production."""
    t = synth_track()
    t["sound"]["sidechain"]["pumping"] = False                # the character block below says: no pump
    t["source"]["duration"] = 24.0          # 8 s of digital silence after the 16 s of music
    t["audible"] = {"start": 0.0, "end": 16.0, "file_s": 24.0, "audible_s": 16.0, "lead_silence_s": 0.0, "tail_silence_s": 8.0,
                    "lead_kind": None, "tail_kind": "digital silence", "trimmed": True, "floor_db": -60.0,
                    "line": "audio 0:00-0:16, then 8 s of silence"}
    rh = t["rhythm"]
    rh.update(tempo_stability="speeds up", tempo_drift=0.115, grid="follows the playing (speeds up: bars every 4 smoothed beats)",
              tempo_trend={"start_bpm": 114.0, "end_bpm": 130.0, "change_pct": 14.0, "range_pct": 11.5, "rho": 0.95,
                           "trend": "speeds up", "words": "speeds up from ~114 to ~130 BPM over 0:16", "level_episodes": []},
              tracked_odd_bars={"n": 1, "bars": [{"t0": 6.0, "beats": 3}], "note": "x"},
              feel={"offbeat_position": 0.542, "feel": "nearly straight", "groove_ms": 9.0, "resolution_ms": 2.9,
                    "n_offbeats": 20, "offbeat_share": 0.6, "bias_ms": 21.0, "sixteenths": [1.0, 0.3, 0.6, 0.4], "onsets_per_beat": 2.1})
    for s, lab in zip(t["sections"], ("part A", "part B")):
        s.update(label=lab, label_by="strains (parts found by melodic + register repetition)", pattern_by="strains (...)",
                 strain={"part": lab[-1], "beats": 16, "sung": False, "start": s["start"], "end": s["end"]},
                 drone={"pc": 1, "name": "Db", "share": 0.8}, transition_in={"type": "rise", "jump_db": 3.0})
    t["sections"][0]["transition_in"] = {"type": "start"}
    t["form"] = "A-B"
    t["strains"] = {"applies": True, "words": "2 parts: A (16 beats), B (16 beats); one round = A B, played 1.0 times",
                    "order": ["A", "B"], "parts": {"A": {"sung": 0}, "B": {"sung": 0}}, "crooked~": []}
    t["audience"] = {"events": [{"id": "aud_01", "start": 14.0, "end": 16.0, "kind": "applause~", "why": "noisy bursts, no pitch",
                                 "level_db": -20.0, "flatness": 0.5, "pitched": 0.0}], "n": 1, "total_s": 2.0, "note": ""}
    t["character"] = {"electronic~": False, "confidence~": 0, "evidence": [],
                      "words": "no evidence of electronic production (grid not quantised, no pump): dance-music words are not used",
                      "grid_tightness": {"mad_ms": 18.7}}
    hk = t["harmony"]["key"]
    hk.update(name="Db major", tonic="Db", tonic_pc=1, functional=False, centre="Db", confidence=0.5,
              drone="drone on Db~ with its fifth Ab")
    t["harmony"].update(chords=[], chords_over_drone=[{"label": "Db"}],
                        drone={"is_drone": True, "pc": 1, "name": "Db", "share": 0.74, "with_fifth": 0.93, "fifth": "Ab",
                               "sections": ["sec_01", "sec_02"], "text": "drone on Db~ with its fifth Ab"})
    t["tuning"] = {"ref_hz": 437.0, "cents": -12.0, "speed_flag": None, "sounding_key": "Db major", "played_key": None,
                   "centre": {"pc": 1, "name": "Db"}, "source": "other", "grid": {"median_abs_cents": 9.0, "fits_12": True},
                   "degrees": [{"pc": 1, "name": "Db", "share": 0.5, "cents": 0.0, "iqr": [-5, 5], "inflected": False, "degree": "1"},
                               {"pc": 3, "name": "Eb", "share": 0.3, "cents": 20.0, "iqr": [10, 30], "inflected": True, "degree": "2"}],
                   "pitch_set": [{"name": "Db", "cents": 0.0, "share": 0.5, "inflected": False},
                                 {"name": "Eb", "cents": 221.0, "share": 0.3, "inflected": True}]}
    t["voice_ranges"] = {}
    t["tuned_drums"] = None
    t["mix"].update(lufs_s={"p10": -14.0, "p50": -12.0, "p90": -10.0, "max": -9.0, "windows": 40}, plr_db=11.0,
                    psr_db={"min": 8.0, "p10": 9.0, "median": 10.0}, overshoot={"samples": 0},
                    clipping={"flat_runs": 0, "reading": "not clipped"}, measured_on={"file": "synth.wav", "decode": "float32"})
    return t


# ------------------------------------------------------------------ AUDIO.md ---------------------------------------

def test_folk_package_is_valid_and_says_what_it_is(made):
    t = folk_track()
    d = made(t)
    assert audiomd.check(d) == []
    text = (d / "AUDIO.md").read_text(encoding="utf-8")
    card, body = audiomd.read_file(d / "AUDIO.md")
    assert card["source"]["audible"] == [0.0, 16.0]          # sections end where the sound ends, not at 24 s
    assert card["tempo"]["from_to"] == [114, 130] and card["key~"]["drone"].startswith("drone on Db")
    assert "audio 0:00-0:16, then 8 s of silence" in body
    assert "speeds up from ~114 to ~130 BPM" in body and "played as a tune in parts" in body
    assert "**Centre~**: Db" in body and "Pitch set" in body and "Eb 221 (inflected)" in body
    assert "applause~ 0:14.0-0:16.0" in body
    for word in ("drop", "sidechain", "four-on-the-floor", "Main loop"):
        assert word not in text, word
    harm = (d / "audio" / "harmony.md").read_text(encoding="utf-8")
    assert "## Drone~" in harm and "| Eb | 2 | 30% | +20 |" in harm
    rh = (d / "audio" / "rhythm.md").read_text(encoding="utf-8")
    assert "moves 11.5%" in rh and "Bar grid: follows the playing" in rh and "3 beats at 0:06.0" in rh
    assert "nearly straight" in rh and "21 ms lag removed" in rh
    form = (d / "audio" / "form.md").read_text(encoding="utf-8")
    assert "form~ part A (16 beats)" in form and "drone on Db~" in form and "the room: applause~" in form


def test_check_tiles_sections_to_the_end_of_the_sound(made):
    t = folk_track()
    d = made(t)
    p = d / "AUDIO.md"
    p.write_text(p.read_text(encoding="utf-8").replace("  - 16.0\n", "  - 24.0\n", 1), encoding="utf-8")
    assert any("the sound at 24.0" in e for e in audiomd.check(d))


def test_dance_words_follow_the_production_evidence(made):
    folk = folk_track()
    synth = synth_track()                                     # a pumped, four-on-the-floor kick: electronic evidence
    folk["sound"] = copy.deepcopy(synth["sound"])
    folk["sound"]["sidechain"]["pumping"] = False
    sd = (made(folk) / "audio" / "sound-design.md").read_text(encoding="utf-8")
    assert "Lowest drum hit" in sd and "Reverse bass" not in sd and "Lead synth" not in sd and "Sidechain" not in sd
    assert "home note" not in sd
    synth["character"] = {"electronic~": True, "words": "quantised grid"}
    sd = (made(synth) / "audio" / "sound-design.md").read_text(encoding="utf-8")
    assert "## Kick (proxy)" in sd and "Reverse bass" in sd and "Sidechain pump" in sd


def test_audience_hits_are_marked_as_the_room():
    t = folk_track()
    inst = {"hit_list": [{"t": 14.5}, {"t": 15.0}, {"t": 2.0}]}
    assert audiomd.room_share(t, inst) == pytest.approx(2 / 3)
    assert audiomd.room_share(synth_track(), inst) == 0.0


def test_mix_lines_use_one_meter():
    lines = audiomd.mix_lines(folk_track())
    assert any(x.startswith("Short-term loudness (LUFS-S") for x in lines)
    assert any(x.startswith("PLR 11.0") for x in lines) and any(x.startswith("PSR 10.0") for x in lines)
    old = synth_track()
    old["mix"]["short_term_db"] = {"p10": -13.5, "p90": -9.1}
    assert any("not on the LUFS scale" in x for x in audiomd.mix_lines(old))


# ------------------------------------------------------------------ report, prompts, MIDI ---------------------------

def test_report_renders_the_new_findings(made):
    t = folk_track()
    d = made(t)
    page = report.render_html(t, d)
    for key in ("tempo_change", "drone", "pitch_set", "tune_parts", "audience", "trailing_silence", "plr_psr",
                "short_term_loudness", "tuning_offset"):
        assert f'id="f-{key}"' in page, key
    assert "speeds up from ~114 to ~130 BPM" in page.split("</header>")[0]


def test_prompts_say_swing_only_when_measured():
    t = folk_track()
    plan = prompts.plan(t)
    assert "swing" not in plan and "straight feel" in plan
    assert "over a drone on Db" in plan and "[Part A]" in plan and "speeds up from ~114" in plan
    t["rhythm"]["feel"]["feel"] = "long-short (swung)"
    assert "swung (long-short) feel" in prompts.plan(t)
    del t["rhythm"]["feel"]
    assert "feel" not in prompts.plan(t).split("## Structure")[0].split("## Style line")[1]


def test_midi_follows_a_tempo_that_moves():
    t = synth_track()
    assert midi.Clock(t).mode == "constant"
    t["rhythm"]["tempo_trend"] = {"trend": "speeds up", "words": "speeds up from ~114 to ~130 BPM over 0:16"}
    assert midi.Clock(t).mode == "per-bar"


def test_speaker_segments_are_listed():
    t = {"kind": "speech", "speech": {"speakers": {"count": 2, "turns": [
        {"id": "t1", "start": 0.0, "end": 12.0, "phrases": ["p1", "p2"], "speech_s": 10.5, "similarity": 0.21, "bar": 0.35,
         "cue~": "ladies and gentlemen", "voice": "other", "label": "a different voice~"}],
        "turn_check": {"method": "speaker model (ECAPA-TDNN)", "segments": 9, "checked": 7}}}}
    lines = audiomd.speaker_lines(t)
    assert any("| t1 | 0:00.0-0:12.0 |" in x and "ladies and gentlemen" in x for x in lines)


def test_a_last_bar_cut_by_the_end_of_the_sound_keeps_its_tempo():
    t = synth_track()
    t["rhythm"]["tempo_trend"] = {"trend": "speeds up", "words": "speeds up"}
    t["bars"][-1]["t1"] = t["bars"][-1]["t0"] + 0.9          # the sound ends 0.9 s into a 2 s bar
    pts = midi.Clock(t).tempo_points()
    assert max(p["bpm"] for p in pts) == pytest.approx(120.0, abs=0.01)   # not 267 BPM for the cut bar


# ------------------------------------------------------------------ round 2: what the writers publish ---------------

def _stub_writers(monkeypatch):
    """write_outputs with only this package's writers: the instrument lab, kit and LMMS are stubbed (they belong to
    another layer and can start model fits), and the hear-alone renders write a placeholder instead of FluidSynth."""
    import sys
    import types

    from rea_audio import listen
    for name in ("rea_audio.instruments", "rea_audio.remake.kit", "rea_audio.remake.lmms"):
        m = types.ModuleType(name)
        m.write = lambda track, out: None
        monkeypatch.setitem(sys.modules, name, m)

    def fake(src, dst, *a, **k):
        Path(dst).write_bytes(b"ID3fake")
    monkeypatch.setattr(listen, "_synth", fake)
    monkeypatch.setattr(listen, "_mp3", fake)
    monkeypatch.setattr(listen, "_render_medium", lambda *a, **k: None)
    monkeypatch.setenv("REA_AUDIO_DAWS", "")


def test_stale_outputs_are_removed_and_check_catches_any_left(made, monkeypatch):
    """fiddle-stepp / folk-tuva: chords.mid and listen/chords.mp3 from a run with chords survived the drone gate and
    were listed and played. Now each writer clears what it did not write, and check() fails on a leftover."""
    from rea_audio import cli
    _stub_writers(monkeypatch)
    d = made(synth_track())
    cli.write_outputs(d, synth_track())                          # a run with chords
    assert (d / "remake" / "midi" / "chords.mid").is_file() and (d / "listen" / "chords.mp3").is_file()
    assert audiomd.check(d) == []
    (d / f"{d.name}.RPP").write_text("<REAPER_PROJECT\n>\n", encoding="utf-8")   # a REAPER project from an old run
    t = folk_track()                                             # the same folder, now a drone: no chords
    res = cli.write_outputs(d, t)
    assert not (d / "remake" / "midi" / "chords.mid").exists() and not (d / "listen" / "chords.mp3").exists()
    assert not (d / f"{d.name}.RPP").exists()
    card, body = audiomd.read_file(d / "AUDIO.md")
    assert "midi_chords" not in card["tracks"] and "chords.mid" not in (d / "audio" / "remake.md").read_text(encoding="utf-8")
    man = json.loads((d / "work" / "outputs.json").read_text(encoding="utf-8"))
    assert {"remake/midi/chords.mid", "listen/chords.mp3", f"{d.name}.RPP"} <= set(man["removed_stale"])
    assert res["check"] == "ok"
    (d / "listen" / "kick.mp3").write_bytes(b"old")              # anything left in a writer's folder fails the check
    assert any("listen/kick.mp3: stale" in e for e in audiomd.check(d))


def test_a_reaper_project_saved_over_in_reaper_is_kept(made, monkeypatch):
    from rea_audio import cli
    _stub_writers(monkeypatch)
    monkeypatch.setattr(cli, "clear_stale_rpp", cli.clear_stale_rpp)
    d = made(synth_track())
    p = d / f"{d.name}.RPP"
    p.write_text("<REAPER_PROJECT written by rea-audio\n>\n", encoding="utf-8")
    (d / "work").mkdir(exist_ok=True)
    (d / "work" / "outputs.json").write_text(json.dumps({"format": "outputs/1", "files": {}, "rpp_sha256": cli._sha(p)}),
                                             encoding="utf-8")
    p.write_text("<REAPER_PROJECT edited by a person\n>\n", encoding="utf-8")
    assert cli.clear_stale_rpp(d) == [] and p.is_file()
    assert not any(".RPP" in e for e in audiomd._manifest_errors(d))


def test_keys_left_hand_holds_the_drone(tmp_path):
    """folk-tuva / fiddle-stepp: the drone gate emptied the chords, so the Keys left hand had 0 notes."""
    from rea_audio.remake import keys
    t = folk_track()
    t["harmony"]["drone"]["fifth_share"] = 0.19
    res = keys.write(t, tmp_path / "fiddle")
    assert res["left_hand"] == "drone" and res["left_hand_notes"] > 0
    import mido
    lh = [m.note for m in mido.MidiFile(tmp_path / "fiddle" / res["file"]).tracks[2] if m.type == "note_on"]
    assert {n % 12 for n in lh} == {1, 8} and all(40 <= n < 60 for n in lh)       # Db and its fifth Ab, from E2 up
    t["harmony"]["drone"]["fifth_share"] = 0.02
    res = keys.write(t, tmp_path / "fiddle")
    lh = [m.note for m in mido.MidiFile(tmp_path / "fiddle" / res["file"]).tracks[2] if m.type == "note_on"]
    assert {n % 12 for n in lh} == {1}


def test_prompts_never_contradict_the_card(monkeypatch):
    """anthem-mongolia said 'with lead vocals' (vocal stem -64.7 dB), fiddle-stepp 'loud modern master' on a 1937 disc
    and 'synths/other' for a fiddle, folk-tuva 'light surface crackle' that its own medium reading rules out."""
    t = folk_track()
    t["stems"]["presence"]["vocals"] = {"share_db": -64.7, "bars_on": 1.0}       # leakage 'on' everywhere
    t["stems"]["presence"]["other"] = {"share_db": -3.5, "bars_on": 0.9}
    t["mix"]["lufs"] = -10.5
    t["medium"] = {"bandwidth": {"high_20db_hz": 5400.0, "low_20db_hz": 168.0}, "floor": {}, "stereo": {"reading": "mono"},
                   "clicks": {"rate_per_s": 0.2},
                   "reading": {"summary~": "lacquer / transcription disc~ (38%)", "candidates": [
                       {"medium~": "lacquer / transcription disc (instantaneous or broadcast disc)", "key": "transcription_disc"}]}}
    t["chain"] = {"steps": ["mono", "bandlimit", "level"]}
    from rea_audio import medium_words
    for name in ("prompt_words", "master_words"):      # first the writer's own fallback, as before the medium layer had words
        if hasattr(medium_words, name):
            monkeypatch.delattr(medium_words, name)
    style = prompts.plan(t).split("## Structure")[0]
    assert "instrumental" in style and "lead vocals" not in style
    assert "modern master" not in style and "level of this transfer (-10.5 LUFS)" in style
    assert "synths" not in style and "guitar" not in style.split("Instruments are not named")[0]
    assert "narrow band (168 Hz to 5.4 kHz)" in style and "crackle" not in style        # the chain adds no crackle
    t["medium"]["reading"]["summary~"] = "no carrier-specific evidence in the audio: modern or unknown~"
    t["chain"]["steps"].append("crackle")
    assert "recording sound" not in prompts.plan(t)                                      # a music's tilt is not a band
    t["character"]["electronic~"] = True
    assert "synths/other" in prompts.plan(t)
    # the medium layer's own words win when it has them
    monkeypatch.setattr(medium_words, "prompt_words", lambda tr: "mono, steady hiss under the sound", raising=False)
    monkeypatch.setattr(medium_words, "master_words", lambda tr: "level of this transfer (-10.5 LUFS)", raising=False)
    style = prompts.plan(t).split("## Structure")[0]
    assert "recording sound~: mono, steady hiss under the sound" in style and "level of this transfer" in style


def test_prompts_hear_sung_verses_between_rounds():
    """fiddle-jarrell: a couplet every few rounds put the vocal on in 14% of bars, so the plan said 'instrumental'."""
    t = folk_track()
    t["stems"]["presence"]["vocals"] = {"share_db": -13.2, "bars_on": 0.15}
    t["stems"]["per_bar_db"]["vocals"] = [-60.0, -60.0, -60.0, -60.0, -14.0, -13.0, -12.0, -60.0]
    plan = prompts.plan(t)
    assert "with sung verses between instrumental passages~" in plan
    assert "vocals" in plan.split("- [Part B]")[1].split("\n")[0] and "vocals" not in plan.split("- [Part A]")[1].split("\n")[0]
    t["stems"]["per_bar_db"]["vocals"] = [-60.0, -60.0, -60.0, -60.0, -14.0, -40.0, -40.0, -60.0]   # 1 bar: leakage
    assert "instrumental," in prompts.plan(t).split("## Structure")[0]


def test_transition_words_agree_with_the_arrangement(made):
    """anthem-mongolia: '03 fall +0.6dB, drums drop out' while its level rose and the drums played on."""
    t = folk_track()
    for s in t["sections"]:
        s["stems"] = {"drums": {"db": -6.0, "on": True}, "bass": {"db": -9.0, "on": True}}
    t["sections"][1]["transition_in"] = {"type": "fall", "jump_db": 0.6, "drums_out": True, "drums_in": False, "bass_in": False}
    assert audiomd.transition(t, 2) == {"type": "continue", "jump_db": 0.6, "in": [], "out": []}
    t["sections"][1]["stems"]["bass"] = {"db": -30.0, "on": False}
    t["sections"][1]["transition_in"]["jump_db"] = 4.0
    tr = audiomd.transition(t, 2)
    assert tr["type"] == "rise" and tr["out"] == ["bass"] and audiomd.transition_words(tr) == "rise +4.0dB, bass drops out"
    t["stems"]["presence"]["bass"]["share_db"] = -55.0                            # not in the recording: never 'drops out'
    assert audiomd.transition(t, 2)["out"] == []
    d = made(t)
    assert "transition rise +4.0dB" in (d / "audio" / "form.md").read_text(encoding="utf-8")


def test_instrument_hits_follow_the_sections_by_time():
    """fiddle-stepp: the strain reader rebuilt the sections; the lab's counts kept the old ids, so 284 hits from
    0:41-1:42 were credited to part B at 0:09-0:17."""
    t = folk_track()                                       # sec_01 0-8 s, sec_02 8-16 s
    inst = {"id": "01-lead", "hits": 5, "hit_list": [{"t": 1.0}, {"t": 2.0}, {"t": 9.0}, {"t": 10.0}, {"t": 15.5}],
            "where": {"sections": [{"id": "sec_02", "label": "interlude", "hits": 284}], "first": 1.0, "last": 15.5}}
    got = audiomd.inst_sections(t, inst)
    assert got == [{"id": "sec_01", "label": "part A", "hits": 2}, {"id": "sec_02", "label": "part B", "hits": 3}]
    assert sum(x["hits"] for x in got) == inst["hits"]
    assert "#02 part B (3)" in audiomd._plays(t, inst)
    inst.pop("hit_list")                                   # no hit times: stale counts (old label) are not shown
    assert audiomd.inst_sections(t, inst) == []


def test_speed_flag_speaks_of_a_voice_and_gives_both_readings():
    """radio-hindenburg: 'the tempo reads that much low' on a speech, and only one reading of off-frequency hum."""
    from rea_audio import pipeline
    md = {"hum": {"speed_error_pct~": -3.55, "mains_hz": 60}}
    why = pipeline.medium_flag(md, "speech")["why"]
    assert "speaking rate" in why and "tempo" not in why and "off frequency" in why
    md["speed~"] = {"agree": False, "references": [{"source": "hum"}, {"source": "tuning", "reading": "the music sits -12 cents"}]}
    why = pipeline.medium_flag(md, "song")["why"]
    assert "tempo" in why and "disagrees, so none is a fact: the music sits -12 cents" in why


def test_kind_line_counts_beats_over_the_sound_not_the_file():
    from rea_audio import pipeline
    why = "steady pulse: 220 beats tracked, 97% of the gaps between them fit one pulse, beats span 72% of the clip"
    assert pipeline.recover_why(why, 0.92, "the 110 s of audio (silence left out)").endswith(
        "beats span 92% of the 110 s of audio (silence left out)")
    old = ("no steady pulse (137 beats tracked, 32% of the gaps between them fit one pulse, beats span 50% of the clip; a "
           "steady pulse needs 55%)")
    got = pipeline.recover_why(old, 0.62, "the 189 s of audio (silence left out)")
    assert got.endswith("beats span 62% of the 189 s of audio (silence left out); a steady pulse needs 55% of the gaps "
                        "to fit one pulse)")


def test_setup_builds_bandit_on_the_gpu_when_there_is_one():
    from rea_audio import setup
    keys = [s.key for s in setup.select(None, None, ["bandit"], gpu=True)]
    assert ("bandit-gpu" in keys) == (setup.bandit_gpu_package() is not None)
    assert "bandit-gpu" not in [s.key for s in setup.select(None, ["bandit-gpu"], ["bandit"], gpu=True)]
    assert "bandit-gpu" not in [s.key for s in setup.select(None, None, ["bandit"], gpu=False)]


def test_speech_medium_reference_is_a_voice_not_a_band(tmp_path):
    """speech-fdr / jfk / hindenburg played their medium A/B on a piano + guitar + hi-hat phrase."""
    import numpy as np
    import soundfile as sf
    from rea_audio import listen
    p = tmp_path / "voice.wav"
    listen._medium_voice_wav(p)
    y, sr = sf.read(str(p))
    y = y[:, 0]
    spec = np.abs(np.fft.rfft(y)) ** 2
    f = np.fft.rfftfreq(len(y), 1 / sr)
    band = lambda a, b: spec[(f >= a) & (f < b)].sum()  # noqa: E731
    assert band(80, 4000) / spec.sum() > 0.9                    # a voice's band, not a hi-hat's
    assert band(6000, 20000) / spec.sum() < 0.02
    assert np.abs(y[-int(1.5 * sr):]).max() < 1e-4              # the silent tail: the hiss is heard alone
    assert "voice" in listen.medium_phrase_words({"kind": "speech"}) and "hi-hat" in listen.medium_phrase_words({"kind": "song"})
    (tmp_path / "listen").mkdir()
    (tmp_path / "listen" / "medium.json").write_text('{"source": "synthetic voice"}', encoding="utf-8")
    assert "voice-like" in listen.medium_phrase_words({"kind": "speech"}, tmp_path)


def test_a_drone_piece_gets_a_drone_part_and_no_chords(tmp_path):
    """folk-tuva / fiddle-stepp: no drone track in the MIDI, only a melody, once the drone gate emptied the chords."""
    t = folk_track()
    t["harmony"]["drone"]["fifth_share"] = 0.19
    files = midi.write_all(t, tmp_path)
    assert "drone" in files and "chords" not in files
    import mido
    tr = mido.MidiFile(tmp_path / "remake" / "midi" / "full.mid").tracks
    drone = next(x for x in tr if x.name.startswith("Drone"))
    assert sorted({m.note for m in drone if m.type == "note_on"}) == [49, 56]     # Db3 + Ab3, held per section


def test_beats_csv_and_tempo_csv_agree_on_bar_one():
    """fiddle-stepp: bars follow smoothed beats (bar 1 at 0.68 s), the tracked beat sits at 0.58 s; a 20 ms window
    made it a pickup and put bar 1 at 1.16 s in beats.csv."""
    t = synth_track()
    t["bars"] = [{**b, "t0": b["t0"] + 0.1, "t1": b["t1"] + 0.1} for b in t["bars"]]   # grid 100 ms after the beats
    rows = [r.split(",") for r in audiomd._beats_csv(t).splitlines()[1:]]
    assert rows[0][:2] == ["0.000", "1"] and rows[0][3] == "1"
    assert sum(1 for r in rows if r[1] == "1") == 4


def test_a_crooked_bar_is_a_short_bar_not_a_slowdown():
    """fiddle-stepp: 3-beat bars at 0:23-0:29 were written as 4-beat bars, a false dip to 99 BPM in full.mid."""
    t = synth_track()
    t["rhythm"]["tempo_trend"] = {"trend": "speeds up", "words": "speeds up"}       # a per-bar map
    b = t["bars"]
    b[3] = {**b[3], "t1": b[3]["t0"] + 1.5, "beats": 3}                             # a 3-beat bar at 120 BPM
    for k in range(4, len(b)):
        b[k] = {**b[k], "t0": b[k]["t0"] - 0.5, "t1": b[k]["t1"] - 0.5}
    pts = midi.Clock(t).tempo_points()
    assert all(abs(p["bpm"] - 120.0) < 0.01 for p in pts)                         # no dip to 90 BPM
    assert [p["num"] for p in pts] == [4, 3, 4]                                   # a 3/4 bar, then 4/4 again


def test_four_seconds_of_fiddle_in_the_vocal_bucket_is_not_singing():
    """fiddle-stepp: the vocal stem came within 4-5 dB of the mix for 4 s at 0:21 (the fiddle, split by the
    separator); that is not 'sung verses'. fiddle-jarrell's couplets add up to 26 s in 5 stretches."""
    t = folk_track()
    t["stems"]["presence"]["vocals"] = {"share_db": -16.0, "bars_on": 0.04}
    t["sections"][1]["stems"] = {"vocals": {"db": -5.0, "on": True, "on_share": 0.5, "sung_runs": [[9.0, 13.0]]}}
    assert prompts.vocal_words(t) == "instrumental"
    t["sections"][1]["stems"]["vocals"]["sung_runs"] = [[8.5, 14.5], [15.0, 16.0]]
    t["sections"][0]["stems"] = {"vocals": {"db": -5.0, "on": True, "on_share": 0.5, "sung_runs": [[1.0, 7.0]]}}
    assert prompts.vocal_words(t) == "with sung verses between instrumental passages~"


def test_the_room_after_the_tune_starts_where_the_music_stops():
    t = folk_track()
    t["sections"][1].update(label="audience and talk", stems={}, transition_in={"type": "fall", "jump_db": -9.0})
    t["sections"][1]["room~"] = True
    t["sections"][0]["stems"] = {"drums": {"db": -3.0, "on": True}}
    tr = audiomd.transition(t, 2)
    assert tr == {"type": "music stops", "jump_db": -9.0, "in": [], "out": []}
    assert "[Applause and talk] 8-16 s | the room after the music stops" in prompts.plan(t)


# ------------------------------------------------------------------ integration of the round-2 fix contracts


def test_melody_sketch_is_a_piano_off_electronic_music(tmp_path):
    """fiddle-stepp: full.mid played the fiddle's melody on GM 80, a square-wave synth lead. Off electronic music the
    sketch is a neutral piano stand-in; on electronic music the lead stays."""
    import mido
    t = folk_track()
    t["_notes"]["melody"] = [{"start": 1.0 + 0.5 * i, "end": 1.4 + 0.5 * i, "pitch": 61 + i % 5, "vel": 80} for i in range(8)]
    midi.write_all(t, tmp_path)
    tr = mido.MidiFile(tmp_path / "remake" / "midi" / "full.mid").tracks
    mel = next(x for x in tr if x.name.startswith("Melody"))
    assert {m.program for m in mel if m.type == "program_change"} == {0} and "lead" not in mel.name
    e = copy.deepcopy(t)
    e["character"]["electronic~"] = True
    midi.write_all(e, tmp_path / "e")
    tr = mido.MidiFile(tmp_path / "e" / "remake" / "midi" / "full.mid").tracks
    assert {m.program for m in next(x for x in tr if x.name.startswith("Melody")) if m.type == "program_change"} == {80}


def test_rhythm_says_where_the_beats_were_repaired_and_drops_those_odd_bars():
    """fiddle-stepp 0:23-0:30: the tracker counted at 0.8x / 0.74x; rhythm.repair_beats respaced the stretch. The page
    says so once (not 'left out of the tempo'), the odd 3-beat bars inside it are not sent to 'check by ear', and the
    map check is printed."""
    t = folk_track()
    rh = t["rhythm"]
    rh["tempo_trend"]["level_episodes"] = [{"start": 20.6, "end": 24.6, "ratio": 0.8, "bpm": 102.0},
                                           {"start": 24.6, "end": 28.6, "ratio": 0.74, "bpm": 94.0}]
    rh["beat_repairs"] = [{"start": 23.08, "end": 29.96, "beats_before": 10, "beats_after": 14,
                           "why": "the tracker counted at 0.8 / 0.74x the main beat here: respaced at the tempo on either side (121.1 BPM)"}]
    rh["tracked_odd_bars"] = {"n": 3, "bars": [{"t0": 23.1, "beats": 3}, {"t0": 25.3, "beats": 3}, {"t0": 97.7, "beats": 5}]}
    rh["tempo_map_check"] = {"max_dev_pct": 6.5, "bars_off": [], "ok": True, "against": "x"}
    L = audiomd.tempo_lines(t)
    text = " ".join(L)
    assert "left out of the tempo" not in text and "10 tracked beats became 14" in text and "~122 BPM" in text
    assert "follow the playing" in text and "within 6.5%" in text
    ob = audiomd.odd_bars_line(t)
    assert ob and "1:37" in ob and "0:23" not in ob and "heard 1 bar" in ob
    rh["tempo_map_check"] = {"max_dev_pct": 17.8, "bars_off": [{"bar": 64, "bpm": 65.9, "curve_bpm": 80.1}], "ok": False}
    text = " ".join(audiomd.tempo_lines(t))
    assert "bar 64 66 vs 80 BPM" in text and "follow the playing" not in text


def test_a_refused_strain_reading_says_why_and_halves_have_short_names():
    t = folk_track()
    t["strains"] = {"applies": False, "vocal_share": 0.09,
                    "period": {"words": "the pitched parts repeat every 8 beats (0.41), 16 beats (0.33), but no longer round stands out"}}
    L = audiomd.strain_lines(t)
    assert L and L[0].startswith("Tune form: the strain reader letters no parts~") and "no longer round" in L[0]
    t["strains"]["vocal_share"] = 0.89      # a pop song: the strain reader's frame does not apply, so nothing is said
    assert audiomd.strain_lines(t) == []
    assert "1st first half" in audiomd.form_legend("In-1st-2nd-1st-2nd") or "first half" in audiomd.form_legend("In-1st-2nd-1st-2nd")


def test_talk_before_the_tune_is_not_said_to_come_after_the_music():
    t = folk_track()
    t["audience"]["events"].insert(0, {"id": "aud_00", "start": 4.6, "end": 6.5, "kind": "talk~", "why": "x", "lead_in": True,
                                       "level_db": -20.0, "flatness": 0.0, "pitched": 0.6, "room": None})
    L = audiomd.audience_lines(t)
    assert L[0].startswith("Before the tune starts: 1 stretch") and "0:04.6-0:06.5" in L[0]
    assert L[1].startswith("The room: 1 stretch(es) where the music has stopped") and "0:04" not in L[1]


def test_lowest_drum_on_acoustic_music_is_not_described_as_a_kick():
    """anthem-mongolia: 'The typical kick ... tail pitch 31.6 Hz (B0) ... the pew of the kick ... heavily distorted' on a
    timpani the tuning layer reads as Eb2."""
    t = folk_track()
    t["tuned_drums"] = {"label": "tuned drum (timpani-like)~", "text": "tuned drum (timpani-like)~ on Eb2 (51 hits): 59 of 66 low hits hold a pitch"}
    md = audiomd._sound_md(t)
    assert "The typical lowest drum hit" in md and "tail pitch" not in md
    assert "the 'pew' of the kick" not in md and "heavily distorted" not in md and "booming tail" not in md


def test_midi_tempo_marker_names_the_bars_the_check_flags(tmp_path):
    """anthem-mongolia's last bars read 65.9 BPM where the beats say ~80: the map is flagged, never sold as following
    the playing there."""
    import mido
    t = folk_track()
    t["rhythm"]["tempo_map_check"] = {"max_dev_pct": 17.8, "ok": False, "bars_off": [{"bar": 3, "bpm": 65.9, "curve_bpm": 80.1}]}
    midi.write_all(t, tmp_path)
    texts = [m.text for tr in mido.MidiFile(tmp_path / "remake" / "midi" / "full.mid").tracks for m in tr if m.type == "text"]
    assert any("follows the playing" in x and "check by ear: bar(s) 3" in x for x in texts)


def test_name_sources_read_as_words():
    """fiddle-jarrell: '...a rule on the level or the vocal stem (#02); sheetsage2; sung in 5 stretch(es) (26 s, ...) (#03)'."""
    assert audiomd.name_source({"label_by": "sheetsage2; sung in 5 stretch(es) (26 s, the voice within 10 dB of the mix)"}) \
        == "SheetSage2, kept because the voice carries the mix in places"
    assert "before the tune" in audiomd.name_source(
        {"label_by": "measured: 71% of it is talk before the tune starts (events.audience)"})
