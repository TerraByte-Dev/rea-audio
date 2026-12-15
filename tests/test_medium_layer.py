"""The medium layer wired through the pipeline: finalize attaches it for every kind, AUDIO.md gets
audio/medium.md + the card field, the report gets "How it was recorded", the CLI gets `chain`, and
a free-time song claims no tempo anywhere. Plumbing on synthetic audio; accuracy is test_medium's job."""

from __future__ import annotations

import copy
import re

import numpy as np
import pytest

from rea_audio import audiomd, cli, config, medium, medium_words, pipeline, report, setup
from rea_audio.remake import chain, midi, prompts
from rea_audio.util import read_json, write_json, write_wav

from test_audiomd import synth_track

SR = 44100


def old_disc(seconds: float = 8.0) -> np.ndarray:
    """Notes with gaps, band-limited to 300 Hz - 3 kHz, over steady hiss and 60 Hz hum: an 'old recording'."""
    from scipy.signal import butter, sosfilt
    rng = np.random.default_rng(3)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    y = np.zeros(n)
    for i, f in enumerate((330.0, 440.0, 554.0, 660.0, 880.0, 440.0, 330.0)):
        a, b = int(i * 1.1 * SR), int((i * 1.1 + 0.7) * SR)
        if b > n:
            break
        env = np.hanning(b - a)
        y[a:b] += 0.3 * env * sum(np.sin(2 * np.pi * f * k * t[a:b]) / k for k in (1, 2, 3, 4, 5, 6))
    y = sosfilt(butter(4, [300, 3000], "bandpass", fs=SR, output="sos"), y)
    y += 10 ** (-42 / 20) * rng.standard_normal(n) + 10 ** (-50 / 20) * np.sin(2 * np.pi * 60 * t)
    return np.repeat(y[:, None], 2, axis=1).astype(np.float32)


@pytest.fixture(scope="module")
def md(tmp_path_factory) -> dict:
    d = tmp_path_factory.mktemp("medium")
    write_wav(d / "master.wav", old_disc(), SR)
    return medium.analyse(d / "master.wav", probe={"codec": "pcm_s16le", "lossy": False})


def _breakdown(root, kind: str = "song") -> tuple:
    out = root / "old-disc"
    write_wav(out / "work" / "master.wav", old_disc(), SR)
    write_json(out / "work" / "state.json", {"source": {"duration": 8.0}, "probe": {"codec": "pcm_s16le", "lossy": False},
                                             "mix": {}, "kind_hint": {"kind": kind}})
    return out, read_json(out / "work" / "state.json")


# ---------------------------------------------------------------- the words

def test_rows_are_measured_or_say_why(md):
    rows = {x["key"]: x for x in medium_words.rows(md)}
    assert {"band", "floor", "hum", "clicks", "rotation", "wow", "dynamics", "clipping", "stereo", "digital", "codec", "room"} <= set(rows)
    assert all(x["value"] and x["plain"] and x["state"] in ("measured", "inferred", "upper bound", "not measurable") for x in rows.values())
    assert "kHz" in rows["band"]["value"] and "mono" in rows["stereo"]["value"]
    assert rows["hum"]["value"].startswith("60 Hz")
    assert rows["room"]["name"].endswith("~")                       # the room is always inferred
    assert medium_words.rows({}) == [] and medium_words.rows({"error": "x"}) == []


def test_card_and_short_reading(md):
    c = medium_words.card(md)
    assert set(c) >= {"reading", "confidence"} and "(" not in c["reading"]
    assert medium_words.short(md) == c["reading"] + "~"
    assert medium_words.card({"error": "no master"}) is None and medium_words.short({}) is None
    assert medium_words.one_line({"error": "no master"}).startswith("not measured")


def test_chain_rows_keep_the_left_out_steps_with_their_reason(md):
    ch = chain.build(md, name="old-disc")
    rows = medium_words.chain_rows(ch)
    assert [x["op"] for x in rows if x["state"] != "left out"] == [s["op"] for s in ch["steps"]]
    left = [x for x in rows if x["state"] == "left out"]
    assert left and all(x["note"] for x in left)
    assert all(x["op"] in medium_words.OP_WORDS for x in rows)
    assert set(chain.OPS) == set(medium_words.OP_WORDS)             # a new op needs its plain words
    assert medium_words.chain_rows(None) == []


def test_sfx_clicks_carry_the_grain_caveat(md):
    m = copy.deepcopy(md)
    m["clicks"] = {"count": 20, "rate_per_s": 1.2, "rate_est_per_s~": 1.4, "peak_dbfs": {"p10": -30, "p50": -28, "p90": -20, "max": -18}}
    val = lambda kind: next(x["value"] for x in medium_words.rows(m, kind) if x["key"] == "clicks")  # noqa: E731
    assert "the sound itself" in val("sfx") and "the sound itself" not in val("song")


# ---------------------------------------------------------------- pipeline

def test_medium_block_is_cached_and_never_fatal(scratch, monkeypatch):
    out, state = _breakdown(scratch)
    a = pipeline.medium_block(out, state)
    assert medium_words.ok(a) and (out / "work" / "medium.json").is_file()
    monkeypatch.setattr(medium, "analyse_breakdown", lambda *a, **k: (_ for _ in ()).throw(AssertionError("measured twice")))
    assert pipeline.medium_block(out, state)["bandwidth"] == a["bandwidth"]       # from the cache
    (out / "work" / "medium.json").unlink()
    assert "AssertionError" in pipeline.medium_block(out, state)["error"]          # a failure is a stub, not a crash
    assert "no work/master.wav" in pipeline.medium_block(scratch / "nothing-here")["error"]


def test_attach_medium_writes_the_chain_for_any_kind(scratch):
    out, state = _breakdown(scratch)
    md_ = pipeline.medium_block(out, state)
    for kind in ("song", "speech", "sfx"):
        t = pipeline.attach_medium({"kind": kind, "analysis": {}}, out, md_)
        assert t["medium"] is md_ and t["chain"]["status"] == "ok" and t["chain"]["file"] == "remake/chain.json"
        assert "bandlimit" in t["chain"]["steps"] and "out/old-disc" in t["chain"]["apply"]
        assert read_json(out / "remake" / "chain.json")["format"] == chain.FORMAT
        assert read_json(out / "track.json")["kind"] == kind
    t = pipeline.attach_medium({"kind": "song"}, out, {"error": "no work/master.wav to measure"})
    assert t["chain"]["status"] == "not built" and "no work/master.wav" in t["chain"]["why"]


# ---------------------------------------------------------------- AUDIO.md

@pytest.fixture
def package(scratch):
    """A written song package with the medium layer."""
    out, state = _breakdown(scratch)
    t = synth_track()
    t["source"]["duration"] = 16.0
    pipeline.attach_medium(t, out, pipeline.medium_block(out, state))
    audiomd.write(t, out)
    return out, t


def _medium_problems(out) -> list[str]:
    return [e for e in audiomd.check(out) if "medium" in e or "chain" in e]


def test_audiomd_writes_the_medium_part_and_card(package):
    out, t = package
    card, body = audiomd.read_file(out / "AUDIO.md")
    fm, text = audiomd.read_file(out / "audio" / "medium.md")
    assert card["medium~"]["reading"] == fm["reading~"] == medium_words.card(t["medium"])["reading"]
    assert fm["part"] == "medium" and fm["steps"] == len(t["chain"]["steps"])
    assert "## How it was recorded" in body and "rea-audio chain apply out/old-disc" in body
    for head in ("## The reading~", "## Measured", "## The rebuild chain"):
        assert head in text
    assert "[left out]" in text and "| frequency band |" in text
    listed = [audiomd.parse_map_line(ln)["path"] for ln in audiomd.block(body, audiomd.MAP_BLOCK)]
    assert "audio/medium.md" in listed and "remake/chain.json" in listed
    assert _medium_problems(out) == []


def test_check_catches_a_broken_medium_layer(package):
    out, t = package
    (out / "audio" / "medium.md").unlink()
    assert any("must both be there" in e for e in _medium_problems(out))
    audiomd.write(t, out)
    write_json(out / "remake" / "chain.json", {"format": "chain/1", "steps": []})
    assert any("steps" in e for e in _medium_problems(out))
    (out / "remake" / "chain.json").write_text("{", encoding="utf-8")
    assert any("not a chain" in e for e in _medium_problems(out))


def test_package_without_a_medium_block_still_conforms(scratch):
    out = scratch / "plain"
    out.mkdir()
    audiomd.write(synth_track(), out)
    card, _ = audiomd.read_file(out / "AUDIO.md")
    assert "medium~" not in card and not (out / "audio" / "medium.md").exists()
    assert _medium_problems(out) == []


def free_track() -> dict:
    t = synth_track()
    t["rhythm"].update(pulse="free", bpm=None, meter=None, beats=[], downbeats=[], tempo_map=[], tempo_stability="free",
                       tempo_drift=None, feel={"offbeat_position": None, "feel": None, "groove_ms": None},
                       nominal={"bpm": 120.0, "beats_per_bar": 4, "window_s": 2.0},
                       tracked={"beats": 21, "regularity": 0.32, "cover": 0.5, "times": []},
                       phrases={"n": 3, "median_s": 4.2, "longest_s": 6.0}, onsets_per_s=3.1)
    for s in t["sections"]:
        s["label"], s["label_by"] = "section", "free time: boundary from chroma novelty + level, not named"
    for c in t["harmony"]["chords"]:
        c["bar"] = None
    t["form"] = "A-A"
    return t


def test_free_time_package_claims_no_tempo_meter_or_bars(scratch):
    out = scratch / "aria"
    out.mkdir()
    audiomd.write(free_track(), out)
    card, body = audiomd.read_file(out / "AUDIO.md")
    assert card["tempo"] == {"pulse": "free", "bpm": None} and card["bars"] == 0
    assert audiomd.check(out) == []
    assert "free time" in body and "BPM (" not in body and "over 8 bars" not in body
    form = audiomd.block(audiomd.read_file(out / "audio" / "form.md")[1], audiomd.FORM_BLOCK)
    assert form and all("| bars " not in ln for ln in form)
    sec_fm, sec = audiomd.read_file(out / "audio" / "sections" / "01.md")
    assert "bars" not in sec_fm and "(free time)" in sec
    rhythm = (out / "audio" / "rhythm.md").read_text(encoding="utf-8")
    assert "**Free time**" in rhythm and "must never be reported as one" in rhythm


def test_check_rejects_a_free_time_card_that_claims_a_tempo(scratch):
    out = scratch / "aria"
    out.mkdir()
    audiomd.write(free_track(), out)
    p = out / "AUDIO.md"
    p.write_text(p.read_text(encoding="utf-8").replace("  bpm: null", "  bpm: 120.0"), encoding="utf-8")
    assert any("free-time song" in e for e in audiomd.check(out))


# ---------------------------------------------------------------- report

def test_report_has_how_it_was_recorded_on_every_kind(package):
    out, t = package
    page = report.render_html(t, out)
    assert '<section id="medium"><h2>How it was recorded</h2>' in page and 'href="#medium"' in page
    for key in ("medium_carrier", "rebuild_chain", "band_limit", "noise_floor", "mains_hum"):
        assert f'id="g-{key}"' in page, key                           # every term it links is in the glossary
    assert "recorded on" in page and "rea-audio chain apply out/old-disc" in page
    for key in ("event_family", "bandit_split", "recipe_match"):     # sound-effect words stay off a song page
        assert f'id="g-{key}"' not in page, key
    assert "medium-rebuilt.mp3" not in page                           # no players without the files
    (out / "listen").mkdir()
    for n in ("medium-clean.mp3", "medium-rebuilt.mp3"):
        (out / "listen" / n).write_bytes(b"x")
    page = report.render_html(t, out)
    assert 'src="listen/medium-clean.mp3"' in page and 'src="listen/medium-rebuilt.mp3"' in page
    assert report.medium_part(report.Ctx(report.load_explain()), {"medium": {"error": "x"}}, out) == ""


def test_report_free_time_song_prints_no_bpm(scratch):
    out = scratch / "aria"
    out.mkdir()
    page = report.render_html(free_track(), out)
    text = report.visible_text(page.split('<section id="machine"')[0])
    assert 'id="g-free_time"' in page and "0.0 BPM" not in text and "? BPM" not in text
    assert "no steady beat" in text


def test_listen_renders_the_ab_pair(package):
    from rea_audio import listen
    if not (config.FLUIDSYNTH.exists() and config.SOUNDFONT.exists()):
        pytest.skip("FluidSynth or the soundfont is not installed")
    out, t = package
    files, errors = {}, {}
    (out / "listen").mkdir(exist_ok=True)
    listen._render_medium(t, out, out / "listen", files, errors)
    assert not errors, errors
    assert files == {"medium-clean": "listen/medium-clean.mp3", "medium-rebuilt": "listen/medium-rebuilt.mp3"}
    assert all((out / p).stat().st_size > 2000 for p in files.values())
    assert not list((out / "listen").glob("*.tmp.*"))


# ---------------------------------------------------------------- remake + CLI + setup

def test_prompts_free_time_and_speech(scratch):
    plan = prompts.plan(free_track())
    assert "free time" in plan and "BPM" not in plan.split("## Structure")[0].split("## Style line")[1]
    assert re.search(r"- \[Section A\] 0-8 s \|", plan) and "bars 1-4" not in plan
    assert "120 BPM, 4/4" in prompts.plan(synth_track())
    assert prompts.write({"kind": "speech"}, scratch) is None and not (scratch / "remake" / "prompts.md").exists()


def test_prompt_names_the_recording_sound_only_when_measured(md):
    """The words come from the chain's enabled steps (medium_words.prompt_words): this disc-like clip has no
    carrier-specific mark, so its gentle top edge is the music's own fall and is not called a narrow band."""
    t = synth_track()
    assert "recording sound~" not in prompts.plan(t)
    t["medium"] = md
    words = medium_words.prompt_words(t)
    assert words and words.startswith("mono") and "narrow band" not in words and "crackle" not in words
    assert f"recording sound~: {words}" in prompts.plan(t)


def test_midi_says_when_its_grid_is_a_ruler(scratch):
    t = free_track()
    files = midi.write_all(t, scratch)
    meta = read_json(scratch / "remake" / "midi" / "meta.json")
    assert files["free_time"] is True and meta["free_time"] is True and "ruler" in meta["tempo_is"]
    import mido
    marks = [m.text for m in mido.MidiFile(str(scratch / "remake" / "midi" / "full.mid")).tracks[0] if m.type == "marker"]
    assert any(m.startswith("FREE TIME") for m in marks)
    assert midi.write_all(synth_track(), scratch)["free_time"] is False


def test_cli_registers_chain_and_shows_it(scratch, capsys):
    out, state = _breakdown(scratch)
    pipeline.attach_medium({"kind": "song"}, out, pipeline.medium_block(out, state))
    assert cli.main(["chain", "show", str(out)]) == 0
    assert "bandlimit" in capsys.readouterr().out
    src = scratch / "clean.wav"
    t = np.arange(2 * SR) / SR
    write_wav(src, np.repeat((0.3 * np.sin(2 * np.pi * 220 * t))[:, None], 2, axis=1).astype(np.float32), SR)
    assert cli.main(["chain", "apply", str(out), str(src), "-o", str(scratch / "aged.wav")]) == 0
    assert (scratch / "aged.wav").stat().st_size > 1000 and (scratch / "aged.chain.json").is_file()


def test_setup_knows_the_optional_speech_and_split_steps():
    assert {"bandit", "bandit-gpu", "whisper"} <= set(setup.STEP_KEYS)
    keys = lambda **k: [s.key for s in setup.select(**k)]  # noqa: E731
    assert "whisper" not in keys(only=None, skip=None, with_optional=None)
    assert "whisper" in keys(only=None, skip=None, with_optional=["whisper"])
    assert keys(only=["whisper"], skip=None, with_optional=None) == ["whisper"]
    assert setup.WHISPER_PKG == __import__("rea_audio.speech", fromlist=["WHISPER_PKG"]).WHISPER_PKG


# ---------------------------------------------------------------- a speech through the whole wiring

def test_speech_outputs_have_the_medium_and_none_of_a_songs_files(scratch, monkeypatch):
    import test_speech
    from rea_audio import speech
    monkeypatch.setenv("REA_AUDIO_SPEAKER_MODEL", "off")   # plumbing test: no real speaker model (it took 152 s)
    voice, spans, total = test_speech.build(test_speech.PHRASES, test_speech.PAUSES)
    claps = [(spans[1][1] + 0.3, spans[2][0] - 0.7), (spans[3][1] + 0.3, spans[4][0] - 0.7)]
    clip = {"voice": voice, "spans": spans, "total": total, "claps": claps, "fx": test_speech.bursts(total, claps),
            "music": np.zeros_like(voice)}
    out, state = test_speech._breakdown(scratch, clip)
    state["kind_hint"] = {"kind": "speech", "why": "test", "pulse": "free"}
    write_json(out / "work" / "state.json", state)
    monkeypatch.setattr(speech, "whisper_ready", lambda: False)
    monkeypatch.setenv("REA_AUDIO_DAWS", "lmms,kit")
    # leftovers of an earlier route as a sound effect: they must go, and nothing may rebuild them
    for rel in ("remake/instruments/01-x/sample.wav", "remake/midi/full.mid", "listen/inst-01-x.mp3", "work/instruments.json"):
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_bytes(b"old")
    (out / f"{out.name}.mmp").write_text("<lmms-project/>", encoding="utf-8")
    track = pipeline.finalize(out)
    assert track["kind"] == "speech" and medium_words.ok(track["medium"]) and track["chain"]["status"] == "ok"
    monkeypatch.setattr(midi, "write_all", lambda *a, **k: (_ for _ in ()).throw(AssertionError("MIDI for a speech")))
    produced = cli.write_outputs(out, track)
    assert produced["check"] == "ok", produced["check"]
    assert not [k for k, v in produced.items() if isinstance(v, dict) and "error" in v]
    assert {"remake/instruments", "remake/midi", "work/instruments.json", f"{out.name}.mmp"} <= set(produced["removed_stale"])
    assert not (out / "remake" / "midi").exists() and not (out / "remake" / "prompts.md").exists()
    assert not list(out.glob("*.mmp")) and not list((out / "listen").glob("inst-*"))
    assert (out / "remake" / "delivery.md").is_file() and (out / "audio" / "medium.md").is_file()
    card = audiomd.read_file(out / "AUDIO.md")[0]
    assert card["kind"] == "speech" and card["medium~"]["reading"]
    page = (out / "report.html").read_text(encoding="utf-8")
    assert 'id="medium"' in page and 'id="g-medium_carrier"' in page


def test_free_time_transitions_lose_their_dance_names():
    assert pipeline.FREE_TRANSITION == {"drop": "rise", "lift": "rise", "breakdown": "fall", "dip": "fall"}
    ctx = report.Ctx(report.load_explain())
    txt = report._transition_text(ctx, {"type": "rise", "jump_db": 11.3}, set())
    assert "jumps" in txt and "drop" not in ctx.used and "breakdown" not in ctx.used


def test_sidecar_title_comes_from_a_yt_dlp_info_file(scratch):
    a = scratch / "clip.webm"
    a.write_bytes(b"x")
    assert pipeline.sidecar_meta(a) == {"title": "clip"}
    write_json(scratch / "clip.info.json", {"title": "Bonaparte's Retreat, 1937", "uploader": "someone", "webpage_url": "https://x"})
    m = pipeline.sidecar_meta(a)
    assert m["title"] == "Bonaparte's Retreat, 1937" and m["uploader"] == "someone" and m["webpage_url"] == "https://x"


def test_off_frequency_hum_becomes_a_speed_flag(scratch, md):
    assert pipeline.medium_flag(md) is None and pipeline.medium_flag({}) is None       # hum at 60.0 Hz says nothing
    m = copy.deepcopy(md)
    m["hum"].update({"speed_error_pct~": 1.39, "offset_pct": 1.39, "mains_hz": 60})
    fl = pipeline.medium_flag(m)
    assert fl["what"] == "speed" and "1.4% fast~" in fl["why"] and "24 cents sharp" in fl["why"]
    m["hum"]["speed_error_pct~"] = -2.0
    assert "2.0% slow~" in pipeline.medium_flag(m)["why"] and "flat" in pipeline.medium_flag(m)["why"]
    out = scratch / "x"
    t = pipeline.attach_medium({"kind": "song", "flags": [{"what": "speed", "why": "old"}, {"what": "key", "why": "k"}]}, out, m)
    assert [f["what"] for f in t["flags"]] == ["key", "speed"] and "slow" in t["flags"][1]["why"]   # replaced, not doubled


def test_a_long_title_cannot_push_the_card_over_its_budget(package):
    out, t = package
    t = copy.deepcopy(t)
    t["source"]["title"] = "紅蓮華 " * 30 + "a very long upload title that goes on and on " * 4
    audiomd.write(t, out)
    assert not [e for e in audiomd.check(out) if "card is" in e]
    card, body = audiomd.read_file(out / "AUDIO.md")
    assert card["description"].endswith("...") or len(card["description"]) < 400
    assert body.startswith("# 紅蓮華")                                  # the heading keeps the whole title


def test_rows_carry_speed_context_and_colour(md):
    """The round-1 additions reach the words: speed~, context~ (with its conflict) and colour~ are inferred rows."""
    m = copy.deepcopy(md)
    m["speed~"] = medium.speed_block({"hum": {"present": False}}, -48.0, "song")
    m["context~"] = medium.source_context({"title": "St. Louis Blues, 1925"}, {"upload_date": "20120324"})
    m["reading"] = dict(m["reading"], **{"conflict~": "the source says 1925 (title); something"})
    m["colour"] = {"measurable": True, "method": "m", "curve": [[1000.0, -6.0], [2000.0, 5.0]], "range_db": 11.0,
                   "sources": ["vocals", "guitar"], "attributed~": "the carrier"}
    rows = {x["key"]: x for x in medium_words.rows(m)}
    for k in ("speed", "context", "colour"):
        assert rows[k]["state"] == "inferred" and rows[k]["name"].endswith("~"), k
    assert "2.7% slow" in rows["speed"]["value"] and "1925" in rows["context"]["value"] and "CONFLICT" in rows["context"]["value"]
    assert "1.0 kHz" in rows["colour"]["value"] and "2.0 kHz" in rows["colour"]["value"]
    from pathlib import Path
    s = medium_words.chain_summary(chain.build(md, name="old-disc"), Path("out/old-disc"))
    assert s["variants"][0] == "as-this-copy" and ("as-carrier~" in s["variants"]) == bool(s["apply_carrier"])


def test_prompt_words_follow_the_enabled_steps(md):
    """folk-tuva got 'light surface crackle' while its chain had crackle OFF; fiddle-stepp got 'loud modern master'
    on a 1937 disc. The words now come from the chain's enabled steps and the reading."""
    t = synth_track()
    m = copy.deepcopy(md)
    m["clicks"].update({"rate_per_s": 2.0, "rate_est_per_s~": 2.5, "peak_dbfs": {"p50": -30.0, "p90": -24.0, "max": -18.0}})
    disc = {"medium~": "electrical 78 (microphone, shellac disc)", "key": "electrical_78", "share": 0.5, "score": 5.0,
            "era": [1925, 1955], "for": [], "against": [], "neutral": []}
    m["reading"] = dict(m["reading"], candidates=[disc], confidence="fair", **{"no_carrier~": False, "clicks_carrier~": False})
    m["reading"]["summary~"] = "electrical 78~ (50% of the evidence)"
    m["dynamics"] = dict(m["dynamics"], lufs_i=-10.5)
    t["medium"] = m
    words = medium_words.prompt_words(t)
    on = [s["op"] for s in chain.build(m)["steps"] if s.get("enabled", True)]
    assert "crackle" not in on and "crackle" not in words                     # the chain has crackle off: no words
    assert words.startswith("electrical 78 sound, mono")
    assert medium_words.master_words(t) == "level of this transfer (-10.5 LUFS)"
    m["reading"]["clicks_carrier~"] = True                                     # the chain adds crackle: so do the words
    assert "surface crackle" in medium_words.prompt_words(t)
    loud = copy.deepcopy(m)
    loud["reading"] = dict(loud["reading"], candidates=[dict(disc, key="modern_digital", **{"medium~": "modern digital"})])
    loud["clipping"] = dict(loud["clipping"], reading="limited~", near_peak_share=0.01)
    loud["dynamics"] = dict(loud["dynamics"], lufs_i=-6.0)
    assert medium_words.master_words(dict(t, medium=loud)) == "loud modern master (-6.0 LUFS)"
    assert medium_words.prompt_words(dict(t, medium={})) is None


def test_ab_source_is_a_voice_for_speech(scratch):
    """speech-fdr / speech-jfk / radio-hindenburg played the piano phrase through a speech chain: a speech's A/B
    source is a voice. write_clean_voice renders the system's own voice (never a clone, never the target's words)
    with a silent tail, so the chain's hiss is heard alone."""
    import shutil
    import sys
    sp, song = medium_words.ab_source("speech"), medium_words.ab_source("song")
    assert sp["source"] == "voice" and "not the speaker's voice" in sp["plain"] and song["source"] == "music"
    assert medium_words.ab_source("sfx")["source"] == "music"
    if not (sys.platform.startswith("win") and shutil.which("powershell.exe")):
        pytest.skip("no Windows system voice here")
    try:
        p = medium_words.write_clean_voice(scratch / "voice.wav")
    except RuntimeError as e:
        pytest.skip(f"no system voice: {e}")
    import soundfile as sf
    y, sr = sf.read(str(p), dtype="float32")
    assert sr == 44100 and y.ndim == 1 and len(y) > 4 * sr and float(np.abs(y[-int(1.5 * sr):]).max()) == 0.0
    col = medium._colour({"speech": p}, {"low_20db_hz": 100.0, "high_20db_hz": 9000.0}, "speech", sr)
    assert col["measurable"]                                                   # it reads as a voice
