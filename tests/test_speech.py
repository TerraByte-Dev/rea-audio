"""Speech kind: plumbing on synthetic speech-like signals (pulsed harmonic bursts = syllables, gaps =
pauses, noise bursts = applause). Everything is known by construction. These prove the arithmetic and
the wiring; they say nothing about accuracy on real recordings (that is eval/'s job)."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
import soundfile as sf

from conftest import needs_ffmpeg
from rea_audio import audiomd, report, speech

SR = speech.SR


def syllables(f0_start: float, f0_end: float, n: int, rate: float, amp: float = 0.2, sr: int = SR) -> np.ndarray:
    """n syllables at `rate` a second: a harmonic tone gliding f0_start -> f0_end whose level dips
    about 12 dB between syllables (a raised-cosine bump per syllable)."""
    dur = n / rate
    t = np.arange(int(dur * sr)) / sr
    f = np.linspace(f0_start, f0_end, len(t))
    ph = 2 * np.pi * np.cumsum(f) / sr
    y = sum(np.sin(k * ph) / k for k in range(1, 11))
    env = 0.25 + 0.75 * np.sin(np.pi * ((t * rate) % 1.0)) ** 2
    ramp = np.minimum(1.0, np.minimum(t, dur - t) / 0.01)
    return (amp * y / 1.8 * env * ramp).astype(np.float32)


def build(phrases, pauses, lead: float = 0.5, tail: float = 0.5, seed: int = 0, sr: int = SR):
    """phrases: [(f0_start, f0_end, n_syllables, rate)], pauses: seconds after each phrase but the last.
    Returns (voice, [(start, end)] of every phrase, total seconds)."""
    rng = np.random.default_rng(seed)
    parts, spans, t = [np.zeros(int(lead * sr), np.float32)], [], lead
    for i, (a, b, n, rate) in enumerate(phrases):
        y = syllables(a, b, n, rate, sr=sr)
        spans.append((t, t + len(y) / sr))
        parts.append(y)
        t += len(y) / sr
        gap = pauses[i] if i < len(pauses) else tail
        parts.append(np.zeros(int(gap * sr), np.float32))
        t += gap
    y = np.concatenate(parts)
    return (y + 1e-5 * rng.standard_normal(len(y))).astype(np.float32), spans, len(y) / sr


def bursts(total_s: float, spans, amp: float = 0.25, seed: int = 1, sr: int = SR) -> np.ndarray:
    """White-noise bursts (applause stand-ins) at [(start, end)], silence elsewhere."""
    rng = np.random.default_rng(seed)
    y = np.zeros(int(total_s * sr), np.float32)
    for a, b in spans:
        n = int((b - a) * sr)
        env = np.minimum(1.0, np.minimum(np.arange(n), n - np.arange(n)) / (0.05 * sr))
        y[int(a * sr):int(a * sr) + n] = amp * env * rng.standard_normal(n)
    return y


@pytest.fixture(autouse=True)
def _no_speaker_model(monkeypatch):
    """The real speaker model (ECAPA in rea-audio's torch env) never runs in these tests: each one that needs
    embeddings hands them in. Words run on the CPU path, so no test touches the real GPU lock unless it asks."""
    monkeypatch.setenv("REA_AUDIO_SPEAKER_MODEL", "off")
    monkeypatch.setenv("REA_AUDIO_WHISPER_DEVICE", "cpu")


PHRASES = [(120, 120, 8, 4.0), (110, 150, 10, 4.0), (160, 110, 12, 5.0), (120, 120, 6, 3.0),
           (130, 130, 8, 4.0), (120, 120, 10, 4.0)]
PAUSES = [0.6, 4.0, 0.8, 5.0, 1.0]


@pytest.fixture(scope="module")
def clip():
    voice, spans, total = build(PHRASES, PAUSES)
    # applause in the two long pauses, starting 0.3 s after the phrase and ending 0.7 s before the next
    claps = [(spans[1][1] + 0.3, spans[2][0] - 0.7), (spans[3][1] + 0.3, spans[4][0] - 0.7)]
    fx = bursts(total, claps)
    music = np.zeros_like(voice)
    return {"voice": voice, "spans": spans, "total": total, "claps": claps, "fx": fx, "music": music,
            "sp": speech.analyse(voice, music, fx, voice + fx, total)}


# ------------------------------------------------------------------ signal helpers ---------------------------------

@pytest.mark.parametrize("hz", [90.0, 120.0, 220.0, 330.0])
def test_track_f0_reads_a_harmonic_tone(hz):
    y = syllables(hz, hz, 8, 4.0)
    f0, strength = speech.track_f0(y)
    v = f0[f0 > 0]
    assert len(v) > 0.8 * len(f0)
    assert abs(float(np.median(v)) - hz) / hz < 0.02
    assert float(np.median(strength[f0 > 0])) > 0.8


def test_track_f0_leaves_noise_unpitched():
    y = (0.2 * np.random.default_rng(3).standard_normal(SR * 3)).astype(np.float32)
    f0, _ = speech.track_f0(y)
    assert (f0 > 0).mean() < 0.1


def test_flatness_tells_noise_from_tone():
    noise = (0.2 * np.random.default_rng(4).standard_normal(SR * 2)).astype(np.float32)
    flat_n, _ = speech.spectra(noise)
    flat_t, cen = speech.spectra(syllables(150, 150, 8, 4.0))
    assert float(np.median(flat_n)) > 0.4
    assert float(np.median(flat_t)) < 0.1
    assert float(np.median(cen)) < 2000


def test_runs_and_mask_helpers():
    m = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 1], bool)
    assert speech.runs(m) == [(1, 3), (5, 6), (7, 10)]
    assert speech.runs(speech.close_gaps(m, 2)) == [(1, 3), (5, 10)]
    assert speech.runs(speech.drop_short(m, 2)) == [(1, 3), (7, 10)]


# ------------------------------------------------------------------ the voice ---------------------------------------

def test_phrases_and_pauses_match_the_construction(clip):
    d = clip["sp"]["delivery"]
    assert len(d["phrases"]) == len(PHRASES)
    assert len(d["pauses"]) == len(PAUSES)
    for p, (a, b) in zip(d["phrases"], clip["spans"]):
        assert abs(p["start"] - a) < 0.06 and abs(p["end"] - b) < 0.06
    for q, want in zip(d["pauses"], PAUSES):
        assert abs(q["len_s"] - want) < 0.08
    s = d["summary"]
    assert s["phrases"] == 6 and s["pauses"] == 5 and s["pauses_long"] == 2
    assert abs(s["pause_len_max_s"] - 5.0) < 0.08
    assert abs(s["lead_in_s"] - 0.5) < 0.06


def test_syllable_count_and_rate(clip):
    d = clip["sp"]["delivery"]
    for p, (_, _, n, rate) in zip(d["phrases"], PHRASES):
        assert abs(p["syllables"] - n) <= 1, p
        assert abs(p["rate"] - rate) / rate < 0.15
    want = sum(n for _, _, n, _ in PHRASES)
    assert abs(d["summary"]["syllables"] - want) <= 3
    assert 3.5 < d["summary"]["articulation_rate"] < 4.6
    assert d["summary"]["speaking_rate"] < d["summary"]["articulation_rate"]


def test_pitch_and_contours(clip):
    d = clip["sp"]["delivery"]
    ph = d["phrases"]
    assert abs(ph[0]["f0_hz"] - 120) < 3
    assert ph[0]["contour"] == "flat"
    assert ph[1]["contour"] == "rising" and ph[1]["contour_st"] > 3      # 110 -> 150 Hz = +5.4 st
    assert ph[2]["contour"] == "falling" and ph[2]["contour_st"] < -3    # 160 -> 110 Hz = -6.5 st
    s = d["summary"]
    assert 115 < s["f0_hz"] < 135
    assert 3 < s["f0_range_st"] < 8
    assert s["contours"]["rising"] == 1 and s["contours"]["falling"] == 1


def test_contour_rise_fall():
    t = np.linspace(0, 2, 200)
    s = np.concatenate([np.linspace(0, 5, 100), np.linspace(5, 0, 100)])
    assert speech.contour_of(t, s)[0] == "rise-fall"
    assert speech.contour_of(t[:5], s[:5])[0] == "unpitched"


def test_emphasis_finds_the_loud_high_syllable():
    a = syllables(120, 120, 4, 4.0)
    hit = syllables(170, 170, 1, 4.0, amp=0.6)      # +6 st and about +9.5 dB
    b = syllables(120, 120, 4, 4.0)
    y = np.concatenate([np.zeros(SR // 2, np.float32), a, hit, b, np.zeros(SR // 2, np.float32)])
    v = speech.measure_voice(y)
    em = speech.emphasis(v)
    assert len(em) == 1
    assert abs(em[0]["t"] - (0.5 + 1.0 + 0.125)) < 0.08
    assert em[0]["db_over"] > 5 and em[0]["st_over"] > 4


def test_a_click_is_not_a_phrase():
    y = np.zeros(SR * 3, np.float32)
    y[SR:SR + 80] = 0.5                               # 5 ms click
    y += (1e-5 * np.random.default_rng(0).standard_normal(len(y))).astype(np.float32)
    assert speech.measure_voice(y)["phrases"] == []


# ------------------------------------------------------------------ layers, crowd, response --------------------------

def test_layers_and_shares(clip):
    lay = {x["stem"]: x for x in clip["sp"]["layers"]}
    assert set(lay) == {"speech", "music", "effects"}
    assert lay["music"]["status"] == "absent"
    assert lay["speech"]["status"] == "present" and lay["effects"]["status"] == "present"
    assert abs(lay["speech"]["share"] + lay["effects"]["share"] - 1.0) < 0.01
    assert abs(lay["effects"]["present_s"] - sum(b - a for a, b in clip["claps"])) < 0.5
    assert clip["sp"]["noise"]["voice_over_pauses_db"] > 20


def test_crowd_events_are_the_noise_bursts(clip):
    cr = clip["sp"]["crowd"]
    assert cr["n"] == 2 and cr["kinds"] == {"applause": 2}
    for e, (a, b) in zip(cr["events"], clip["claps"]):
        assert abs(e["start"] - a) < 0.15 and abs(e["end"] - b) < 0.15
        assert e["flatness"] > 0.3 and e["pitched"] < 0.1 and e["over_voice"] < 0.05


def test_call_and_response(clip):
    rs = clip["sp"]["response"]
    assert rs["events"] == 2 and rs["answers"] == 2 and rs["waited"] == 2 and rs["spoke_over"] == 0
    assert rs["pattern"].startswith("call and response")
    assert abs(rs["median_lag_s"] - 0.3) < 0.12
    assert rs["median_hold_s"] > 3.5 and rs["median_pause_without_s"] < 1.2
    d = clip["sp"]["delivery"]
    assert [q.get("crowd") for q in d["pauses"]] == [None, "c01", None, "c02", None]
    for row in rs["rows"]:
        assert row["how"] == "waited" and 0.4 < row["resume_s"] < 1.0


def test_speaking_over_the_crowd():
    voice, spans, total = build([(120, 120, 8, 4.0), (120, 120, 8, 4.0), (120, 120, 8, 4.0)], [3.0, 0.6])
    fx = bursts(total, [(spans[0][1] + 0.2, spans[1][0] + 1.5)])   # still clapping 1.5 s into the next phrase
    sp = speech.analyse(voice, np.zeros_like(voice), fx, voice + fx, total)
    row = sp["response"]["rows"][0]
    assert row["how"] == "spoke over it" and row["resume_s"] < -1.0


def test_crowd_kind_rules():
    assert speech.crowd_kind(5.0, 0.4, 0.0)[0] == "applause"
    assert speech.crowd_kind(5.0, 0.3, 0.3)[0] == "crowd voices"
    assert speech.crowd_kind(5.0, 0.05, 0.8)[0] == "single voice"
    assert speech.crowd_kind(0.8, 0.4, 0.0)[0] == "noise"       # too short to call applause
    assert speech.crowd_kind(5.0, 0.02, 0.0)[0] == "noise"      # unpitched but tonal: a hum, a machine


def test_a_voice_in_the_effects_track_is_moved_back():
    voice, spans, total = build([(120, 120, 8, 4.0), (120, 120, 8, 4.0)], [6.0])
    fx = np.zeros_like(voice)
    shout = syllables(240, 250, 16, 4.0)                          # 4 s of one clear voice, an octave up
    at = int((spans[0][1] + 1.0) * SR)
    fx[at:at + len(shout)] = shout
    sp = speech.analyse(voice, np.zeros_like(voice), fx, voice + fx, total)
    assert sp["leak"]["moved_back"] is True and abs(sp["leak"]["seconds"] - 4.0) < 0.3
    assert sp["crowd"]["n"] == 0 and sp["crowd"]["kinds"] == {"single voice": 1}
    assert sp["delivery"]["summary"]["phrases"] == 3              # the shout is now a phrase of the voice
    assert sp["delivery"]["phrases"][1]["f0_hz"] > 230
    assert "effects track" in sp["measured_on"]
    assert sp["response"]["events"] == 0


def test_no_split_is_measured_and_flagged():
    voice, _, total = build(PHRASES[:3], PAUSES[:2])
    sp = speech.analyse(voice, None, None, voice, total)
    assert sp["split"] is False and len(sp["layers"]) == 1 and sp["crowd"]["n"] == 0
    assert sp["delivery"]["summary"]["phrases"] == 3
    track = {"speech": sp, "probe": {}}
    sp["words"] = {"status": "skipped", "why": "test"}
    assert any(f["what"] == "split" and f["priority"] == "high" for f in speech.flags(track))


def test_voice_groups_one_and_two():
    same, _, _ = build([(120, 120, 8, 4.0)] * 10, [0.5] * 9)
    g1 = speech.voice_groups(same, speech.measure_voice(same))
    assert g1["count"] == 1
    two, _, _ = build([(110, 110, 8, 4.0)] * 6 + [(220, 220, 8, 4.0)] * 6, [0.5] * 11)
    g2 = speech.voice_groups(two, speech.measure_voice(two))
    assert g2["count"] == 2 and g2["switches"] == 1 and g2["pitch_gap_st"] > 10
    assert "no one is named" in g2["note"]
    few, _, _ = build([(120, 120, 8, 4.0)] * 3, [0.5] * 2)
    assert speech.voice_groups(few, speech.measure_voice(few))["count"] is None


def test_timeline_and_trend_see_a_rise():
    ph = [(110, 110, 12, 3.5)] * 8 + [(200, 200, 12, 5.0)] * 8      # calm, then higher and faster
    voice, _, total = build(ph, [0.5] * 15)
    sp = speech.analyse(voice, None, None, None, total)
    tr = sp["delivery"]["trend"]
    assert tr["f0_hz"]["word"] == "higher" and tr["f0_hz"]["change"] > 8
    assert tr["rate"]["word"] == "faster"
    assert tr["peak"]["start"] > total / 2
    rows = sp["delivery"]["timeline"]
    assert rows[0]["start"] == 0.0 and abs(rows[-1]["end"] - total) < 0.2
    assert all(0 <= x["speech_share"] <= 1 for x in rows)


# ------------------------------------------------------------------ words --------------------------------------------

def test_text_syllables():
    assert [speech.text_syllables(w) for w in ("moon", "decade", "people", "the", "infamy,", "1941")] == [1, 2, 2, 1, 3, 0]


def _fake_words(spans):
    """Three words per phrase, evenly spread; one stray word in the middle of the long pause."""
    words = []
    for i, (a, b) in enumerate(spans):
        step = (b - a) / 3
        for k, w in enumerate(("alpha", "bravo", "charlie")):
            words.append({"t0": round(a + k * step, 3), "t1": round(a + (k + 1) * step, 3), "w": f"{w}{i}" if k else w, "p": 0.9})
    words.append({"t0": spans[1][1] + 1.8, "t1": spans[1][1] + 2.0, "w": "ghost", "p": 0.2})
    return {"ok": True, "model": "fake", "device": "cpu", "language": "en", "language_probability": 0.99,
            "words": sorted(words, key=lambda w: w["t0"]), "seconds": 0.0}


def test_attach_words(clip):
    sp = json.loads(json.dumps(clip["sp"]))
    speech.attach_words(sp, _fake_words(clip["spans"]))
    w = sp["words"]
    assert w["status"] == "ok" and w["n"] == 18 and w["unplaced"] == 1 and w["unplaced_text"] == "ghost"
    ph = sp["delivery"]["phrases"]
    assert ph[0]["text"] == "alpha bravo0 charlie0" and ph[0]["words"] == 3
    assert abs(ph[0]["wpm"] - 3 / ph[0]["len_s"] * 60) <= 1
    s = sp["delivery"]["summary"]
    assert abs(w["wpm_speaking"] - 18 / s["speech_s"] * 60) <= 1
    assert w["wpm_overall"] < w["wpm_speaking"]


def test_attach_words_missing_or_failed(clip):
    sp = json.loads(json.dumps(clip["sp"]))
    speech.attach_words(sp, None)
    assert sp["words"]["status"] == "not run"
    speech.attach_words(sp, {"ok": False, "error": "boom", "model": "x"})
    assert sp["words"]["status"] == "failed" and "boom" in sp["words"]["why"]


# ------------------------------------------------------------------ the package --------------------------------------

def _breakdown(scratch, clip, with_split: bool = True):
    """A breakdown folder as decompose leaves it: work/master.wav and work/bandit/*.wav at 48 kHz."""
    from scipy.signal import resample_poly
    out = scratch / "talk"
    up = lambda y: resample_poly(y, 3, 1).astype(np.float32)
    (out / "work" / "bandit").mkdir(parents=True)
    sf.write(str(out / "work" / "master.wav"), up(clip["voice"] + clip["fx"]), 48000, subtype="PCM_16")
    if with_split:
        for name, y in (("speech", clip["voice"]), ("music", clip["music"]), ("effects", clip["fx"])):
            sf.write(str(out / "work" / "bandit" / f"{name}.wav"), up(y), 48000, subtype="PCM_16")
    state = {"source": {"path": str(out / "talk.wav"), "filename": "talk.wav", "title": "talk", "duration": round(clip["total"], 3),
                        "sr": 48000, "channels": 1, "sha256_head": "0" * 64},
             "probe": {"codec": "pcm_s16le", "lossy": False, "orig_sample_rate": 48000, "orig_channels": 1, "container": "wav"},
             "mix": {"lufs": -20.0, "lra": 5.0, "true_peak_dbtp": -3.0, "crest_db": 12.0, "rms_dbfs": -20.0,
                     "stereo": {"corr": 1.0, "width": 0.0, "mono": True}, "bands": []},
             "kind_hint": {"kind": "sfx", "why": "fewer than 8 beats found", "beats": 0, "regularity": 0.0}}
    return out, state


def test_finalize_writes_a_valid_package(scratch, clip, monkeypatch):
    out, state = _breakdown(scratch, clip)
    monkeypatch.setattr(speech, "whisper_ready", lambda: False)
    track = speech.finalize_speech(out, state)
    assert track["schema"] == "rea_audio.track.v1" and track["kind"] == "speech"
    assert track["kind_evidence"]["router_said"] == "sfx"
    assert track["speech"]["words"]["status"] == "not run"
    assert track["speech"]["delivery"]["summary"]["phrases"] == 6
    assert track["speech"]["crowd"]["n"] == 2
    assert 0 <= track["speech"]["confidence"] <= 1
    assert track["chain"]["status"] in ("not built", "ok", "failed")
    assert "never the voice" in track["rule"]
    assert json.loads((out / "track.json").read_text(encoding="utf-8"))["kind"] == "speech"
    assert "_voice" not in track["speech"]
    script = (out / "remake" / "delivery.md").read_text(encoding="utf-8")
    assert "never the voice" in script and "/// " in script and "[applause~" in script and "wait for it" in script
    assert "(phrase: " in script                                   # no transcript: phrases with lengths
    res = audiomd.write(track, out)
    assert set(res["files"]) == {"audio/delivery.md", "audio/layers.md", "audio/words.md", "audio/mix.md", "audio/remake.md"}
    assert audiomd.check(out) == []
    pkg = audiomd.read_file(out / "AUDIO.md")[0]
    assert pkg["kind"] == "speech" and pkg["phrases"] == 6 and pkg["pauses"] == 5 and pkg["crowd_events"] == 2 and pkg["words"] == 0
    lines = audiomd.block(audiomd.read_file(out / "audio" / "delivery.md")[1], audiomd.DELIVERY_BLOCK)
    rows = [audiomd.parse_phrase_line(x) for x in lines]
    assert len(rows) == 6 and rows[1]["crowd~"].startswith("applause") and rows[1]["contour~"] == "rising"
    html = report.render_html(track, out)
    assert "How this was delivered" in html and 'id="delivery"' in html and 'id="script"' in html
    assert 'id="g-sp-pause"' in html and 'id="g-sp-call_response"' in html
    for song_term in ("chord", "drum_kit", "tempo_bpm", "bar_and_beat", "drop", "event_family"):
        assert f'id="g-{song_term}"' not in html                    # a speech page explains speech terms only
    import re
    ids = set(re.findall(r'id="([^"]+)"', html))
    assert all(h[1:] in ids for h in re.findall(r'href="(#[^"]+)"', html))   # every in-page link lands


def test_check_catches_a_broken_spine(scratch, clip, monkeypatch):
    out, state = _breakdown(scratch, clip)
    monkeypatch.setattr(speech, "whisper_ready", lambda: False)
    track = speech.finalize_speech(out, state)
    audiomd.write(track, out)
    p = out / "audio" / "delivery.md"
    good = p.read_text(encoding="utf-8")
    first = audiomd.block(audiomd.read_file(p)[1], audiomd.DELIVERY_BLOCK)[0]
    p.write_text(good.replace(first + "\n", ""), encoding="utf-8")          # drop a phrase
    errs = audiomd.check(out)
    assert any("phrases" in e for e in errs)
    q = track["speech"]["delivery"]["phrases"][0]["pause_after"]
    p.write_text(good.replace(f"| pause {q:.2f}", "| pause 9.99", 1), encoding="utf-8")   # a pause that does not fit
    assert any("pause of 9.99" in e for e in audiomd.check(out))
    p.write_text(good, encoding="utf-8")
    (out / "audio" / "words.md").unlink()
    assert any("words.md" in e for e in audiomd.check(out))


def test_words_reach_the_script_and_the_package(scratch, clip, monkeypatch):
    out, state = _breakdown(scratch, clip)
    monkeypatch.setattr(speech, "transcribe", lambda out_, force=False, **kw: _fake_words(clip["spans"]))
    track = speech.finalize_speech(out, state)
    assert track["speech"]["words"]["n"] == 18
    script = (out / "remake" / "delivery.md").read_text(encoding="utf-8")
    assert "alpha bravo1 charlie1" in script and "(phrase: " not in script
    audiomd.write(track, out)
    assert audiomd.check(out) == []
    assert audiomd.read_file(out / "AUDIO.md")[0]["words"] == 18
    assert "alpha bravo0 charlie0" in (out / "audio" / "words.md").read_text(encoding="utf-8")


def test_no_split_falls_back_to_the_master(scratch, clip, monkeypatch):
    out, state = _breakdown(scratch, clip, with_split=False)
    monkeypatch.setattr(speech, "whisper_ready", lambda: False)
    track = speech.finalize_speech(out, state, words=False)
    assert track["speech"]["split"] is False and track["speech"]["words"]["status"] == "skipped"
    assert any(f["what"] == "split" for f in track["flags"])
    audiomd.write(track, out)
    assert audiomd.check(out) == []


def test_transcribe_is_optional_and_caches_failure(scratch, clip, monkeypatch):
    out, _ = _breakdown(scratch, clip)
    monkeypatch.setattr(speech, "whisper_ready", lambda: False)
    assert speech.transcribe(out) is None                           # runner not installed: nothing written
    assert not (out / speech.WORDS_FILE).exists()
    monkeypatch.setattr(speech, "whisper_ready", lambda: True)
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise RuntimeError("runner died")

    import rea_audio.util as util
    monkeypatch.setattr(util, "run_model", boom)
    res = speech.transcribe(out)
    assert res["ok"] is False and "runner died" in res["error"] and res["source"] == "work/bandit/speech.wav"
    assert speech.transcribe(out) == res and len(calls) == 1         # the failure is cached, not retried


def test_pauses_clip_is_only_the_pauses(scratch, clip, monkeypatch):
    out, state = _breakdown(scratch, clip)
    monkeypatch.setattr(speech, "whisper_ready", lambda: False)
    track = speech.finalize_speech(out, state)
    y, sr, info = speech.pauses_clip(track, out)
    assert sr == 48000 and info["pauses"] == 5
    want = sum(min(p - 0.06, speech.PAUSE_EACH_MAX_S) for p in PAUSES)
    assert abs(len(y) / sr - want) < 0.5
    assert speech.pauses_clip({"speech": {"delivery": {"pauses": []}}}, out) is None


def test_write_is_a_noop_for_other_kinds(scratch):
    assert speech.write({"kind": "song"}, scratch) is None
    assert not (scratch / "remake").exists()


@needs_ffmpeg
def test_listen_clips(scratch, clip, monkeypatch):
    from rea_audio import listen
    out, state = _breakdown(scratch, clip)
    monkeypatch.setattr(speech, "whisper_ready", lambda: False)
    track = speech.finalize_speech(out, state)
    files = listen.render(track, out)
    for name in ("original", "voice", "crowd", "pauses"):
        assert (out / files[name]).stat().st_size > 1000, files
    assert "bed" not in files                                       # the music track is silent: not a layer
    html = report.render_html(track, out, files)
    assert 'src="listen/pauses.mp3"' in html and 'src="listen/voice.mp3"' in html
    audiomd.write(track, out)
    assert audiomd.check(out) == []
    shutil.rmtree(out / "listen")


# ------------------------------------------------------------------ speaker turns ------------------------------------

def _phr(i, a, b, text=""):
    return {"id": f"p{i:03d}", "start": a, "end": b, "len_s": round(b - a, 2), "text": text}


def _turn_fixture(intro_vec, cue=True):
    """3 phrases (6 s) of one voice, applause, then 12 phrases of another in 3 stretches split by applause."""
    ph = [_phr(1, 1.0, 3.0, "representatives,"), _phr(2, 3.5, 5.5, "I have the honour of"),
          _phr(3, 6.0, 8.0, "presenting the next speaker" if cue else "the next words here")]
    t = 18.0
    for i in range(4, 16):
        ph.append(_phr(i, t, t + 2.0, "words"))
        t += 2.5 if (i - 4) % 4 != 3 else 9.0
    pauses = []
    for p, q in zip(ph, ph[1:]):
        pauses.append({"start": p["end"], "end": q["start"], "len_s": round(q["start"] - p["end"], 2), "after": p["id"],
                       "before": q["id"], **({"crowd": "c01"} if q["start"] - p["end"] > 5 else {})})
    rng = np.random.default_rng(0)
    main = rng.standard_normal(192)
    emb = {p["id"]: main + 0.35 * rng.standard_normal(192) for p in ph[3:]}
    emb.update({p["id"]: intro_vec + 0.35 * rng.standard_normal(192) for p in ph[:3]})
    return ph, pauses, emb, main


def test_speaker_turns_finds_a_short_different_voice():
    rng = np.random.default_rng(1)
    ph, pa, emb, main = _turn_fixture(rng.standard_normal(192))
    t = speech.speaker_turns(ph, pa, emb)
    assert t["method"].startswith("speaker model") and t["segments"] == 4 and t["other_voices"] == 1
    assert len(t["turns"]) == 1
    x = t["turns"][0]
    assert (x["start"], x["end"], x["phrases"]) == (1.0, 8.0, ["p001", "p002", "p003"])
    assert x["similarity"] < speech.SAME_VOICE and x["cue~"] == "presenting" and x["label"] == "a different voice~"
    note = speech._turns_note(t)
    assert "0:01.0-0:08.0" in note and "No one is named" in note
    # the same voice throughout: nothing flagged, every stretch scores high
    ph, pa, emb, main = _turn_fixture(main)
    t = speech.speaker_turns(ph, pa, emb)
    assert t["turns"] == [] and min(t["scores"]["similarity"]) > 0.7
    # no model, no timbre: nothing is checked, and it says so
    t = speech.speaker_turns(ph, pa, None)
    assert t["turns"] == [] and t["method"] is None and "not checked" in t["note"]


def test_a_cue_alone_never_makes_a_turn():
    ph, pa, emb, main = _turn_fixture(np.zeros(192), cue=True)
    rng = np.random.default_rng(2)
    emb.update({p["id"]: main + 0.35 * rng.standard_normal(192) for p in ph[:3]})   # same voice, introduction words
    assert speech.speaker_turns(ph, pa, emb)["turns"] == []


def timbre_syllables(f0: float, n: int, rate: float, tilt: float, amp: float = 0.2) -> np.ndarray:
    """Like syllables(), with the harmonic slope as a parameter: 1/k**tilt (a dull voice is steep, a bright one flat)."""
    dur = n / rate
    t = np.arange(int(dur * SR)) / SR
    ph = 2 * np.pi * f0 * t * (1 + 0.01 * np.sin(2 * np.pi * 5 * t))
    y = sum(np.sin(k * ph) / k ** tilt for k in range(1, 30) if k * f0 < 7000)
    env = 0.25 + 0.75 * np.sin(np.pi * ((t * rate) % 1.0)) ** 2
    ramp = np.minimum(1.0, np.minimum(t, dur - t) / 0.01)
    return (amp * y / np.abs(y).max() * env * ramp).astype(np.float32)


def test_a_turn_by_timbre_without_the_model_and_the_numbers_leave_it_out():
    """An announcer (bright, 200 Hz) for three phrases, applause, then the speaker (dull, 120 Hz) in three
    stretches split by applause: the fallback flags the announcer and the delivery numbers are the speaker's."""
    parts, spans, t = [np.zeros(SR // 2, np.float32)], [], 0.5
    plan = [("a", 0.6)] * 2 + [("a", 5.0)] + ([("m", 0.6)] * 3 + [("m", 5.0)]) * 3
    for who, gap in plan:
        y = timbre_syllables(200, 8, 4.0, 0.4) if who == "a" else timbre_syllables(120, 8, 4.0, 2.0)
        spans.append((t, t + len(y) / SR))
        parts += [y, np.zeros(int(gap * SR), np.float32)]
        t += len(y) / SR + gap
    voice = np.concatenate(parts)
    voice += (1e-5 * np.random.default_rng(0).standard_normal(len(voice))).astype(np.float32)
    claps = [(spans[i][1] + 0.3, spans[i + 1][0] - 0.7) for i, (_, g) in enumerate(plan[:-1]) if g > 2]
    fx = bursts(len(voice) / SR, claps)
    sp = speech.analyse(voice, np.zeros_like(voice), fx, voice + fx, len(voice) / SR)
    g = sp["speakers"]
    assert g["turn_check"]["method"].startswith("pitch-free timbre"), g["turn_check"]
    assert len(g["turns"]) == 1 and g["turns"][0]["phrases"] == ["p001", "p002", "p003"], g["turns"]
    assert g["turns"][0]["distance"] > speech.DSP_APART and g["count"] == 2
    assert "a change of microphone or room reads the same" in g["note"]
    ph = sp["delivery"]["phrases"]
    assert [p.get("voice") for p in ph[:4]] == ["other~", "other~", "other~", None]
    s = sp["delivery"]["summary"]
    assert s["phrases"] == 12 and s["main_voice"]["left_out"] == 3
    assert 115 < s["f0_hz"] < 125                                  # the speaker's pitch, not pulled up by the 200 Hz announcer
    assert abs(s["lead_in_s"] - 0.5) < 0.06                        # the clip's own edge: the announcer is a voice too
    assert g["groups"][1]["first_s"] < 1.0 and g["groups"][0]["phrases"] == 12


def test_register_shift_reads_one_raised_voice_or_two_people():
    base = {"count": 2, "switches": 1, "note": "two voice groups",
            "groups": [{"f0_hz": 150.0, "level_db": -15.0, "first_s": 0.0, "phrase_ids": ["p1", "p2"]},
                       {"f0_hz": 240.0, "level_db": -14.8, "first_s": 110.0, "phrase_ids": ["p3", "p4"]}]}
    v = np.ones(4)
    same = {"p1": v, "p2": v, "p3": v + 0.3, "p4": v + 0.3}
    reg = speech.register_shift(dict(base), same)
    assert reg["same_speaker~"] is True and reg["pitch_up_st"] > 8 and "raised voice~" in reg["reading"]
    assert "held the level~" in reg["reading"]                     # 8 st up with no level rise
    other = {"p1": v, "p2": v, "p3": -v, "p4": -v}
    reg = speech.register_shift(dict(base), other)
    assert reg["same_speaker~"] is False and "two different voices~" in reg["reading"]
    loud = json.loads(json.dumps(base))
    loud["groups"][1]["level_db"] = -10.0
    reg = speech.register_shift(loud, None)
    assert reg["same_speaker~"] is True and "pitch and level rise together" in reg["reading"]
    assert speech.register_shift(dict(base), None) is None        # pitch alone does not decide it
    assert speech.register_shift({**base, "switches": 9}, same) is None   # interleaved: not a shift


def test_finalize_marks_the_other_voice_and_counts_words_of_the_main_one(scratch, clip, monkeypatch):
    out, state = _breakdown(scratch, clip)
    monkeypatch.setattr(speech, "transcribe", lambda out_, force=False, **kw: _fake_words(clip["spans"]))
    rng = np.random.default_rng(3)
    main, intro = rng.standard_normal(192), rng.standard_normal(192)
    calls = []

    def fake_embed(out_, phrases, force=False):
        calls.append(len(phrases))
        return {"ok": True, "model": "fake", "emb": {p["id"]: (intro if i < 2 else main) + 0.2 * rng.standard_normal(192)
                                                   for i, p in enumerate(phrases)}, "seconds": 0.0}
    monkeypatch.setattr(speech, "embed_phrases", fake_embed)
    track = speech.finalize_speech(out, state)
    g = track["speech"]["speakers"]
    assert calls == [6] and g["model"]["status"] == "ok"
    assert [x["phrases"] for x in g["turns"]] == [["p001", "p002"]] and g["count"] == 2
    w = track["speech"]["words"]
    s = track["speech"]["delivery"]["summary"]
    assert w["n"] == 18 and w["n_main"] == 12 and abs(w["wpm_speaking"] - 12 / s["speech_s"] * 60) <= 1
    script = (out / "remake" / "delivery.md").read_text(encoding="utf-8")
    assert "(a different voice~) alpha" in script and "Not this speaker" in script
    assert any(f["what"] == "speakers" and f["priority"] == "medium" for f in track["flags"])
    audiomd.write(track, out)
    assert audiomd.check(out) == []


def test_embed_phrases_runs_once_and_caches(scratch, clip, monkeypatch):
    out, state = _breakdown(scratch, clip)
    monkeypatch.setattr(speech, "speaker_model_ready", lambda: True)
    ph = [_phr(1, 1.0, 2.0), _phr(2, 3.0, 4.0)]
    calls = []

    def fake_run(py, args, work, label, timeout=0):
        calls.append([str(a) for a in args])
        spans = json.loads(open(args[2], encoding="utf-8").read())
        open(args[3], "w", encoding="utf-8").write(json.dumps({"ok": True, "model": "fake", "emb": [[1.0, 0.0]] * len(spans)}))
        return 0.0
    import rea_audio.util as util
    monkeypatch.setattr(util, "run_model", fake_run)
    res = speech.embed_phrases(out, ph)
    assert res["ok"] and set(res["emb"]) == {"p001", "p002"} and len(calls) == 1
    assert "--device" in calls[0] and calls[0][calls[0].index("--device") + 1] == "cpu"
    assert speech.embed_phrases(out, ph)["ok"] and len(calls) == 1        # cached
    assert not (out / "work" / "speakers.spans.json").exists()
    speech.embed_phrases(out, ph + [_phr(3, 5.0, 6.0)])                    # the phrases changed: run again
    assert len(calls) == 2
    monkeypatch.setattr(speech, "speaker_model_ready", lambda: False)
    (out / speech.SPEAKER_FILE).unlink()
    assert speech.embed_phrases(out, ph) is None


# ------------------------------------------------------------------ overload -----------------------------------------

def _loud_quiet_voice(clip_at: float | None):
    """Phrases at three levels (12 dB apart), the voice band-limited to 3 kHz by construction (harmonics stop
    there); `clip_at` hard-clips the finished signal, which only the loudest phrases reach."""
    parts, t = [np.zeros(SR // 2, np.float32)], 0.5
    for amp in [0.02, 0.08, 0.32] * 6:
        tt = np.arange(int(2.0 * SR)) / SR
        ph = 2 * np.pi * 130 * tt * (1 + 0.02 * np.sin(2 * np.pi * 4 * tt))
        y = sum(np.sin(k * ph) / k for k in range(1, 23))      # 22 x 130 Hz = 2.86 kHz: nothing above 3 kHz
        env = 0.3 + 0.7 * np.sin(np.pi * ((tt * 4.0) % 1.0)) ** 2
        parts += [(amp * y / 2.0 * env).astype(np.float32), np.zeros(SR // 2, np.float32)]
    y = np.concatenate(parts)
    y = y + (3e-5 * np.random.default_rng(5).standard_normal(len(y))).astype(np.float32)
    clean = y.copy()
    if clip_at is not None:
        y = np.clip(y, -clip_at, clip_at)
    return clean, y


def test_overload_reads_clipping_on_the_loud_phrases_only():
    clean, clipped = _loud_quiet_voice(0.12)
    v = speech.measure_voice(clean)
    ok = speech.voice_overload(clean, SR, v, edge_hz=3000.0)
    assert ok["distorted~"] is False and ok["above_edge_db"]["excess"] < 3, ok
    bad = speech.voice_overload(clipped, SR, v, edge_hz=3000.0)
    assert bad["distorted~"] is True and bad["above_edge_db"]["excess"] >= speech.OVERLOAD_EDGE_DB, bad
    assert "level-dependent distortion~" in bad["reading~"]
    assert bad["loud_frames"] >= 100 and bad["edge_from"].startswith("the medium block")
    est = speech.voice_overload(clean, SR, v)                       # no medium block: the edge from the voice itself
    assert 2500 < est["edge_hz"] < 4500 and est["distorted~"] is False   # rough: harmonics leak past 2.86 kHz
    assert speech.voice_overload(clean[:SR], SR, speech.measure_voice(clean[:SR]))["status"] == "too little voice"


# ------------------------------------------------------------------ captions -----------------------------------------

def _caption_track():
    words = [[1.0, 1.4, "a", 0.9], [1.4, 1.9, "date", 0.95], [1.9, 2.3, "which", 0.3], [2.3, 2.8, "will", 0.9]]
    long = [[10.0 + i, 10.8 + i, f"w{i}", 0.9] for i in range(12)]   # 12 s of words: more than one cue
    ph = [{"id": "p001", "start": 0.95, "end": 2.9, "word_times": words, "voice": "other~"},
          {"id": "p002", "start": 4.0, "end": 5.0},                       # no words placed: no cue
          {"id": "p003", "start": 9.9, "end": 22.0, "word_times": long}]
    return {"speech": {"words": {"status": "ok", "model": "fake", "language": "en"}, "delivery": {"phrases": ph}}}


def test_subtitles_srt_and_vtt():
    tr = _caption_track()
    srt = speech.subtitles(tr, "srt")
    blocks = [b.split("\n") for b in srt.strip().split("\n\n")]
    assert blocks[0] == ["1", "00:00:00,950 --> 00:00:02,900", "[a different voice~] a date which(?) will"]
    assert len(blocks) >= 3 and all(len(b) == 3 for b in blocks)
    for b in blocks[1:]:
        t0, t1 = b[1].split(" --> ")
        sec = lambda s_: int(s_[:2]) * 3600 + int(s_[3:5]) * 60 + int(s_[6:8]) + int(s_[9:]) / 1000
        assert 0 < sec(t1) - sec(t0) <= speech.CUE_MAX_S + 0.5
    assert blocks[1][1].startswith("00:00:09,900") and blocks[-1][1].endswith("00:00:22,000")
    vtt = speech.subtitles(tr, "vtt")
    assert vtt.startswith("WEBVTT\n") and "00:00:00.950 --> 00:00:02.900" in vtt and "NOTE transcript~" in vtt
    tr["speech"]["words"]["status"] = "not run"
    assert speech.subtitles(tr, "srt") is None


def test_attach_words_keeps_word_times_for_the_captions(clip):
    sp = json.loads(json.dumps(clip["sp"]))
    speech.attach_words(sp, _fake_words(clip["spans"]))
    speech.attach_words(sp, _fake_words(clip["spans"]))                   # twice: the same answer
    p = sp["delivery"]["phrases"][0]
    assert [w[2] for w in p["word_times"]] == ["alpha", "bravo0", "charlie0"] and p["words"] == 3
    srt = speech.subtitles({"speech": sp}, "srt")
    assert "alpha bravo0 charlie0" in srt and "ghost" not in srt          # an unplaced word is in no cue


# ------------------------------------------------------------------ words on the GPU ---------------------------------

def test_transcribe_takes_the_gpu_lock_or_falls_back_to_the_cpu(scratch, clip, monkeypatch):
    out, _ = _breakdown(scratch, clip)
    lock = scratch / "gpu.lock"
    monkeypatch.setenv("REA_AUDIO_GPU_LOCK", str(lock))
    monkeypatch.delenv("REA_AUDIO_WHISPER_DEVICE", raising=False)
    monkeypatch.setattr(speech, "whisper_ready", lambda: True)
    monkeypatch.setattr(speech, "gpu_present", lambda: True)
    monkeypatch.setattr(speech, "GPU_WAIT_S", 0.1)
    seen = []

    def fake_run(py, args, work, label, timeout=0):
        dev = str(args[args.index("--device") + 1])
        seen.append((dev, lock.exists()))
        open(args[2], "w", encoding="utf-8").write(json.dumps({"ok": True, "device": dev, "words": [], "language": "en"}))
        return 0.0
    import rea_audio.util as util
    monkeypatch.setattr(util, "run_model", fake_run)
    res = speech.transcribe(out)
    assert seen == [("cuda", True)] and res["device"] == "cuda" and not lock.exists()   # held during, freed after
    lock.write_text("another run", encoding="utf-8")                                  # someone else has the GPU
    res = speech.transcribe(out, force=True)
    assert seen[-1] == ("cpu", True) and res["device"] == "cpu" and "gpu_skipped" in res
    assert lock.read_text(encoding="utf-8") == "another run"                          # their lock is left alone
    lock.unlink()

    def crash(py, args, work, label, timeout=0):                                      # the CUDA process dies outright
        if str(args[args.index("--device") + 1]) == "cuda":
            seen.append(("cuda", lock.exists()))
            raise RuntimeError("exit -1073741819")
        return fake_run(py, args, work, label)
    monkeypatch.setattr(util, "run_model", crash)
    res = speech.transcribe(out, force=True)
    assert [d for d, _ in seen[-2:]] == ["cuda", "cpu"] and res["ok"] and "1073741819" in res["cuda_error"]
