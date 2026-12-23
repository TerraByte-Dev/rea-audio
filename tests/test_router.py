"""The router (song | speech | sfx), the free-time song path and the finalize dispatch.

Synthetic signals only: a route test proves the rule fires on the numbers it is given and that the
cheap pitch readings behave on known sounds. It says nothing about BandIt's accuracy on records
(the corpus numbers behind every threshold are in rea_audio/pipeline.py, above kind_of).
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pytest

import synth
from conftest import needs_basic_pitch, needs_ffmpeg
from rea_audio import config, form, pipeline, rhythm
from rea_audio.lifted import bandit
from rea_audio.util import ASR, read_json, write_json, write_wav

SR = synth.SR


# ---------------------------------------------------------------- signals

def beats_steady(bpm: float = 120.0, seconds: float = 60.0) -> dict:
    return {"beats": list(np.arange(0.5, seconds, 60.0 / bpm)), "downbeats": []}


def beats_rubato(seconds: float = 60.0, seed: int = 7) -> dict:
    """Gaps drawn from 0.4 - 2.6 s: a tracker following a singer who stretches every phrase."""
    rng = np.random.default_rng(seed)
    t, out = 0.5, []
    while t < seconds:
        out.append(t)
        t += float(rng.uniform(0.4, 2.6))
    return {"beats": out, "downbeats": []}


def held_melody(seconds: float = 12.0, sr: int = ASR) -> np.ndarray:
    """Sung-like: notes of 0.6 - 1.4 s, each at one pitch."""
    rng = np.random.default_rng(1)
    out, t = [], 0.0
    while t < seconds:
        d = float(rng.uniform(0.6, 1.4))
        out.append(synth.tone(synth.midi_hz(int(rng.integers(55, 72))), d, sr))
        t += d
    return np.concatenate(out)[: int(seconds * sr)]


def gliding_voice(seconds: float = 12.0, sr: int = ASR) -> np.ndarray:
    """Speech-like: a harmonic source whose pitch never rests (4 semitones up and down, 3 times a
    second), chopped into syllables with gaps."""
    t = np.arange(int(seconds * sr)) / sr
    f = 140.0 * 2 ** ((4.0 * np.sin(2 * np.pi * 3.0 * t) + 3.0 * np.sin(2 * np.pi * 0.7 * t)) / 12)
    ph = 2 * np.pi * np.cumsum(f) / sr
    y = sum(a * np.sin(k * ph) for k, a in ((1, 1.0), (2, 0.6), (3, 0.4), (4, 0.25)))
    return y * (np.sin(2 * np.pi * 2.2 * t) > -0.3) * 0.3


def noise_bursts(seconds: float = 12.0, sr: int = ASR) -> np.ndarray:
    y = np.zeros(int(seconds * sr))
    for i, t0 in enumerate(np.arange(0.3, seconds - 0.3, 0.7)):
        synth.place(y, synth.white(0.12, sr, seed=10 + i) * 0.5, float(t0), sr)
    return y


def ev(speech: float, music: float, effects: float, music_tonal=None, speech_held=None) -> dict:
    return {"shares": {"speech": speech, "music": music, "effects": effects},
            "music": None if music_tonal is None else {"tonal": music_tonal, "held": 0.2},
            "speech": None if speech_held is None else {"tonal": 0.8, "held": speech_held}}


# ---------------------------------------------------------------- the pulse test

def test_steady_beats_are_a_pulse():
    p = pipeline.pulse_of(60.0, beats_steady())
    assert p["steady"] and p["regularity"] == 1.0 and p["regularity_strict"] == 1.0 and p["cover"] > 0.95


def test_dropped_beats_and_a_level_switch_still_count_as_one_pulse():
    b = np.array(beats_steady()["beats"])
    b = np.delete(b, np.arange(3, len(b), 3))            # every third beat lost: a third of the gaps double
    p = pipeline.pulse_of(60.0, {"beats": list(b)})
    assert p["regularity_strict"] < 0.6 and p["regularity"] > 0.95 and p["steady"]


def test_rubato_beats_are_not_a_pulse():
    p = pipeline.pulse_of(60.0, beats_rubato())
    assert not p["steady"] and p["regularity"] < pipeline.PULSE_MIN


def test_no_beats():
    p = pipeline.pulse_of(60.0, {"beats": []})
    assert p == {"beats": 0, "regularity": 0.0, "regularity_strict": 0.0, "cover": 0.0, "steady": False}
    assert pipeline.pulse_of(60.0, None)["beats"] == 0


# ---------------------------------------------------------------- the three routes

def test_steady_pulse_is_a_song_without_bandit():
    assert not pipeline.needs_split(60.0, beats_steady())
    h = pipeline.kind_of(60.0, beats_steady())
    assert (h["kind"], h["pulse"], h["decided_by"], h["shares"]) == ("song", "steady", "pulse", None)
    assert "steady pulse" in h["why"] and "100%" in h["why"] and h["router"] == pipeline.ROUTER


def test_a_jingle_then_talk_does_not_take_the_fast_path():
    b = {"beats": list(np.arange(0.5, 20.0, 0.5))}        # 20 s of beat in a 120 s clip
    assert pipeline.needs_split(120.0, b)
    h = pipeline.kind_of(120.0, b, ev(0.80, 0.10, 0.10, speech_held=0.08))
    assert h["kind"] == "speech" and h["pulse"] == "steady" and h["cover"] < pipeline.COVER_MIN


@pytest.mark.parametrize("shares", [(0.85, 0.03, 0.12), (0.67, 0.00, 0.33), (0.46, 0.05, 0.49)])  # jfk, hindenburg, fdr
def test_speech_routes(shares):
    h = pipeline.kind_of(180.0, {"beats": []}, ev(*shares, music_tonal=0.9, speech_held=0.09))
    assert h["kind"] == "speech" and h["pulse"] == "free" and h["decided_by"] == "split"
    assert h["shares"] == dict(zip(("speech", "music", "effects"), shares))
    assert f"{shares[0] * 100:.0f}%" in h["why"]


def test_speech_over_a_music_bed_is_speech():
    h = pipeline.kind_of(180.0, {"beats": []}, ev(0.50, 0.40, 0.10, music_tonal=0.9, speech_held=0.08))
    assert h["kind"] == "speech" and "music bed" in h["why"]


def test_rubato_music_is_a_song_in_free_time():
    h = pipeline.kind_of(236.0, beats_rubato(236.0), ev(0.00, 0.99, 0.01, music_tonal=0.96))   # old-caruso
    assert (h["kind"], h["pulse"], h["decided_by"]) == ("song", "free", "split")
    assert "free time" in h["why"] and "99%" in h["why"] and h["pitch"]["music_tonal"] == 0.96


def test_noisy_old_music_still_routes_to_song():
    h = pipeline.kind_of(200.0, {"beats": []}, ev(0.05, 0.50, 0.45, music_tonal=0.8))
    assert h["kind"] == "song" and h["pulse"] == "free"


def test_sung_voice_on_the_speech_track_is_a_song():
    h = pipeline.kind_of(120.0, {"beats": []}, ev(0.70, 0.20, 0.10, music_tonal=0.9, speech_held=0.45))
    assert h["kind"] == "song" and "sung" in h["why"]


@pytest.mark.parametrize("split", [ev(0.0, 0.0, 1.0),                       # gravel-footsteps
                                   ev(0.1, 0.2, 0.7, music_tonal=0.9),      # effects lead
                                   ev(0.0, 0.9, 0.1, music_tonal=0.1)])     # "music" that is noise
def test_sfx_routes(split):
    h = pipeline.kind_of(17.2, {"beats": [1.0, 4.0, 5.5, 9.0]}, split)
    assert h["kind"] == "sfx" and h["decided_by"] == "split"


def test_short_clips_are_never_songs_but_can_be_speech():
    assert pipeline.kind_of(8.0, beats_steady(seconds=8.0), ev(0.0, 1.0, 0.0, music_tonal=0.95))["kind"] == "sfx"
    assert pipeline.kind_of(8.0, {"beats": []}, ev(0.9, 0.0, 0.1, speech_held=0.05))["kind"] == "speech"


def test_without_a_split_the_router_says_it_could_not_tell():
    h = pipeline.kind_of(180.0, {"beats": []}, None, "bandit-v2-multi.onnx not cached")
    assert h["kind"] == "sfx" and h["decided_by"] == "fallback" and "unconfirmed" in h["why"] and "not cached" in h["why"]


def test_hint_fields():
    for h in (pipeline.kind_of(60.0, beats_steady()), pipeline.kind_of(60.0, {"beats": []}, ev(0.9, 0.0, 0.1, speech_held=0.1))):
        assert {"kind", "why", "pulse", "beats", "regularity", "shares", "decided_by"} <= set(h)
        assert h["kind"] in pipeline.KINDS and h["pulse"] in ("steady", "free")


# ---------------------------------------------------------------- the cheap pitch readings

def test_pitch_evidence_on_known_sounds():
    sung = pipeline.pitch_evidence(held_melody())
    spoken = pipeline.pitch_evidence(gliding_voice())
    noise = pipeline.pitch_evidence(noise_bursts())
    assert sung["tonal"] > 0.9 and sung["held"] > 0.5
    assert spoken["tonal"] > pipeline.TONAL_MIN and spoken["held"] < pipeline.SUNG_MIN
    assert noise["tonal"] < pipeline.TONAL_MIN and noise["held"] == 0.0
    assert pipeline.pitch_evidence(np.zeros(ASR)) == {"tonal": 0.0, "held": 0.0, "sounding": 0.0}


def test_pitch_evidence_thinning_keeps_the_answer():
    y = held_melody(40.0)
    a, b = pipeline.pitch_evidence(y), pipeline.pitch_evidence(y, max_frames=200)
    assert abs(a["tonal"] - b["tonal"]) < 0.1 and abs(a["held"] - b["held"]) < 0.2


@needs_ffmpeg
@pytest.mark.parametrize("which,kind", [("speech", "speech"), ("music", "song"), ("effects", "sfx")])
def test_split_on_disk_decides_the_route(scratch, which, kind):
    """One loud track and two near-silent ones, as wav files: split_evidence -> kind_of."""
    sig = {"speech": gliding_voice(20.0, 48000), "music": held_melody(20.0, 48000), "effects": noise_bursts(20.0, 48000)}
    for k, y in sig.items():
        write_wav(scratch / "bandit" / f"{k}.wav", (y * (1.0 if k == which else 0.003)).astype(np.float32), 48000)
    split = pipeline.split_evidence(scratch / "bandit")
    assert split["shares"][which] > 0.95
    h = pipeline.kind_of(20.0, {"beats": []}, split)
    assert h["kind"] == kind and h["pulse"] == "free"
    assert pipeline.split_evidence(scratch / "nothing-here") is None


# ---------------------------------------------------------------- BandIt plumbing (no model)

def test_bandit_istft_inverts_stft_and_shares_sum_to_one():
    x = np.random.default_rng(0).standard_normal(bandit.SR * 2).astype(np.float32)
    assert np.abs(bandit._istft(bandit._stft(x), len(x)) - x).max() < 1e-5
    sh = bandit.shares({"speech": x, "music": 0.5 * x, "effects": np.zeros_like(x)})
    assert sh == {"speech": 0.8, "music": 0.2, "effects": 0.0}


def test_bandit_cpu_is_always_a_provider_and_gpu_env_needs_its_marker(monkeypatch, scratch):
    assert bandit.pick_providers("cpu") == ["CPUExecutionProvider"]
    assert bandit.pick_providers("auto")[-1] == "CPUExecutionProvider"
    monkeypatch.delenv("REA_AUDIO_BANDIT_PY", raising=False)
    monkeypatch.setattr(config, "ENVS", scratch / "envs")
    assert bandit.gpu_python() is None
    py = config.env_python(scratch / "envs" / bandit.GPU_ENV)
    py.parent.mkdir(parents=True)
    py.write_bytes(b"")
    assert bandit.gpu_python() is None                    # an env without .setup-ok is not used
    (scratch / "envs" / bandit.GPU_ENV / config.OK_MARKER).write_text("{}", encoding="utf-8")
    assert bandit.gpu_python() == py
    monkeypatch.setenv("REA_AUDIO_BANDIT_PY", str(scratch / "missing.exe"))
    assert bandit.gpu_python() is None


def test_setup_has_the_gpu_step_and_it_is_optional():
    from rea_audio import setup
    step = next(s for s in setup.STEPS if s.key == "bandit-gpu")
    assert step.optional and setup.BANDIT_GPU_ENV == bandit.GPU_ENV
    assert setup.bandit_gpu_package("win32") == "onnxruntime-directml"
    assert setup.bandit_gpu_package("linux") == "onnxruntime-gpu" and setup.bandit_gpu_package("darwin") is None
    assert "bandit-gpu" not in [s.key for s in setup.select(None, None, ["bandit"])]


# ---------------------------------------------------------------- free time

def test_free_time_rhythm_claims_no_grid():
    y = held_melody(21.0)
    y[int(5.0 * ASR):int(6.0 * ASR)] = 0.0                # one breath
    hint = pipeline.kind_of(21.0, beats_rubato(21.0), ev(0.0, 1.0, 0.0, music_tonal=0.9))
    rh = rhythm.free_time(beats_rubato(21.0), y, ASR, 21.0, hint)
    assert rh["pulse"] == "free" and rh["bpm"] is None and rh["meter"] is None
    assert rh["beats"] == [] and rh["downbeats"] == [] and rh["tempo_map"] == [] and rh["alt_tempo"] is None
    assert rh["grid"] == "nominal" and rh["tempo_stability"] == "free"
    assert rh["nominal"] == {"bpm": 120.0, "beats_per_bar": 4, "window_s": 2.0, "why": rh["nominal"]["why"]}
    assert len(rh["bars"]) == 11 and all(abs(b["t1"] - b["t0"] - 2.0) < 1e-9 for b in rh["bars"])
    assert rh["tracked"]["beats"] == len(beats_rubato(21.0)["beats"]) and rh["tracked"]["regularity"] == hint["regularity"]
    ph = rh["phrases"]
    assert ph["n"] == 2 and abs(ph["list"][0][1] - 5.0) < 0.15 and abs(ph["list"][1][0] - 6.0) < 0.15
    assert rh["onsets_per_s"] is not None
    # every key a steady rhythm block has is there, so readers of track["rhythm"] find it
    steady_keys = {"beats", "downbeats", "bars", "beats_per_bar", "meter", "pickup_beats", "irregular_bars", "bpm",
                   "tempo_map", "tempo_stability", "tempo_drift", "alt_tempo", "level_fixes", "grid", "grid_fit",
                   "downbeat_reader", "feel", "reader"}
    assert steady_keys <= set(rh)


def test_the_midi_clock_reads_free_time_in_seconds():
    """remake/midi.py Clock is not edited: 2 s windows + 4 nominal beats make it a constant 120 BPM
    clock with no lead-in, so a note at t seconds lands on tick 960 * t."""
    from rea_audio.remake.midi import PPQ, Clock
    rh = rhythm.free_time({"beats": []}, held_melody(9.0), ASR, 9.0)
    c = Clock({"rhythm": rh, "bars": rh["bars"]})
    assert c.mode == "constant" and abs(c.shift) < 1e-9 and c.lead_bars == 0
    assert [c.tick(t) for t in (0.0, 1.0, 3.25)] == [0, 2 * PPQ, int(3.25 * 2 * PPQ)]
    pts = c.tempo_points()
    assert len(pts) == 1 and pts[0]["bpm"] == 120.0 and pts[0]["num"] == 4


def test_free_labels_name_nothing_and_form_shows_what_repeats():
    secs = [{"id": "sec_01", "pattern": "A", "label": None}, {"id": "sec_02", "pattern": "B", "label": None},
            {"id": "sec_03", "pattern": "A", "label": None}]
    form.free_labels(secs)
    assert {s["label"] for s in secs} == {"section"} and all(s["label_by"].startswith("free time") for s in secs)
    assert form.form_string(secs) == "A-B-A"
    assert form.form_string([{"label": "section", "label_by": "rule: energy split", "pattern": "A"}]) == "S"   # steady songs unchanged


# ---------------------------------------------------------------- finalize: dispatch + free-time song

@pytest.fixture(scope="module")
def song_dir():
    """The synthetic song of test_synthetic (stems, exact beats, state.json), built once."""
    import test_synthetic
    root = config.SCRATCH / "rea-audio-tests"
    root.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(dir=root))
    try:
        out, _ = test_synthetic._build_out(d)
        yield out
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _set_hint(out: Path, hint: dict) -> dict:
    state = read_json(out / "work" / "state.json")
    state["kind_hint"] = hint
    write_json(out / "work" / "state.json", state)
    return state


@needs_ffmpeg
@needs_basic_pitch
def test_finalize_free_time_song_does_not_claim_a_grid(song_dir):
    hint = pipeline.kind_of(32.0, beats_rubato(32.0), ev(0.0, 0.99, 0.01, music_tonal=0.95))
    _set_hint(song_dir, hint)
    t = pipeline.finalize(song_dir)
    rh = t["rhythm"]
    assert t["kind"] == "song" and t["kind_evidence"]["pulse"] == "free"
    assert rh["pulse"] == "free" and rh["bpm"] is None and rh["meter"] is None and rh["beats"] == []
    assert rh["grid"] == "nominal" and len(t["bars"]) == 16 and t["bars"][3] == {"n": 4, "t0": 6.0, "t1": 8.0, "beats": 4}
    assert "patterns" not in t                                           # no loops on a grid that is not there
    assert t["sections"] and all(s["label"] == "section" for s in t["sections"])
    assert t["sections"][0]["start"] == 0.0 and abs(t["sections"][-1]["end"] - t["source"]["duration"]) < 0.01
    ch = t["harmony"]["chords"]
    assert ch and all(c["bar"] is None and c["t1"] > c["t0"] for c in ch)   # chords in seconds only
    assert t["harmony"]["key"]["tonic_pc"] in (9, 0)                       # still hears A minor / C major
    assert t["_notes"]["bass"] and all("start" in n for n in t["_notes"]["bass"])
    assert any(f["what"] == "tempo" and "free time" in f["why"] for f in t["flags"])
    assert read_json(song_dir / "track.json")["rhythm"]["pulse"] == "free"


def test_finalize_sends_speech_to_the_speech_module(song_dir, monkeypatch):
    seen = {}
    fake = types.ModuleType("rea_audio.speech")
    fake.finalize_speech = lambda out, state: seen.update(out=out, kind=state["kind_hint"]["kind"]) or {"kind": "speech"}
    monkeypatch.setitem(sys.modules, "rea_audio.speech", fake)
    import rea_audio
    monkeypatch.setattr(rea_audio, "speech", fake, raising=False)
    _set_hint(song_dir, {"kind": "speech", "why": "test", "pulse": "free"})
    t = pipeline.finalize(song_dir)                     # the speech track, plus the medium layer every kind gets
    assert t["kind"] == "speech" and set(t) == {"kind", "medium", "chain", "audible"}   # + the audible span every kind gets
    assert seen == {"out": song_dir, "kind": "speech"}


@needs_ffmpeg
def test_finalize_speech_without_the_speech_module_falls_back(song_dir, monkeypatch):
    import rea_audio
    monkeypatch.setitem(sys.modules, "rea_audio.speech", None)            # `from . import speech` raises ImportError
    monkeypatch.delattr(rea_audio, "speech", raising=False)
    _set_hint(song_dir, {"kind": "speech", "why": "BandIt puts 85% of the energy on the speech track", "pulse": "free"})
    t = pipeline.finalize(song_dir)
    assert t["kind"] == "speech" and t["rhythm"]["bpm"] is None and t["rhythm"]["pulse"] == "free" and "events" in t
    assert any(f["what"] == "kind" and "speech module is missing" in f["why"] for f in t["flags"])


def test_song_without_stems_asks_for_decompose(scratch):
    work = scratch / "x" / "work"
    write_json(work / "state.json", {"source": {"duration": 30.0}, "mix": {}, "probe": {},
                                     "kind_hint": {"kind": "song", "pulse": "free"}})
    write_wav(work / "master.wav", np.zeros((ASR, 2), np.float32), ASR)
    with pytest.raises(RuntimeError, match="run decompose"):
        pipeline.finalize(scratch / "x")


@needs_ffmpeg
def test_reroute_reads_the_cache_and_says_what_is_missing(scratch):
    work = scratch / "y" / "work"
    write_json(work / "state.json", {"source": {"duration": 20.0}, "kind_hint": {"kind": "sfx", "why": "old router"}})
    write_json(work / "beats.json", {"beats": [], "downbeats": []})
    h = pipeline.reroute(scratch / "y")
    assert h["kind"] == "sfx" and h["decided_by"] == "fallback" and h["missing"] == ["split"]
    sig = {"speech": gliding_voice(20.0, 48000) * 0.003, "music": held_melody(20.0, 48000), "effects": np.zeros(48000 * 20)}
    for k, y in sig.items():
        write_wav(work / "bandit" / f"{k}.wav", y.astype(np.float32), 48000)
    h = pipeline.reroute(scratch / "y")
    assert (h["kind"], h["pulse"], h["missing"]) == ("song", "free", ["stems", "sheetsage"])
    assert read_json(work / "state.json")["kind_hint"]["kind"] == "song"
