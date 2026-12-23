"""lmms.py + lmms_instruments.py: the LMMS 1.2.2 project is well formed, lines up with the song and
plays the song's own sounds.

Three layers:
- unit checks of the format maths (envelope knobs, TripleOscillator attributes, note volumes, the
  pump curve, the octave fit, the scoring) on made-up numbers;
- a synthetic breakdown folder (a kick, a ducked saw bass and a lead: samples, patches, patterns)
  built in scratch: XML structure, and, when lmms.exe is found (REA_AUDIO_LMMS or the usual install
  folders, incl. the portable copy at D:/cache/tools/lmms-1.2.2), LMMS itself renders every track
  alone and the pump is measured in the rendered bass. LMMS never opens a window and uses its own
  config file, so ~/.lmmsrc.xml is never rewritten;
- structure checks on the real breakdowns in out/ when they are on this machine.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from conftest import needs_soundfont

from rea_audio import config
from rea_audio.remake import lmms, midi
from rea_audio.remake import lmms_instruments as li
from rea_audio.util import read_json, write_json, write_wav

ROOT = Path(__file__).resolve().parents[1]
REAL = ["the-sun-will-rise", "crazy-rainbow", "thumper-triangle"]
HOWS = tuple(f"({w})" for w in li.HOW_WORDS.values())
SR = 44100


def _tracks(root):
    return {t.get("name"): t for t in root.find("song/trackcontainer").findall("track")}


def _channel(root, t):
    """The mixer channel a track plays into."""
    k = t.find("instrumenttrack").get("fxch")
    return next(c for c in root.iter("fxchannel") if c.get("num") == k)


def _inst_tracks(root):
    return [t for t in root.find("song/trackcontainer").findall("track") if t.get("type") == "0"]


# ------------------------------------------------------------------------------------------ format maths

def test_envelope_knobs_follow_lmms_time_law():
    """A time knob k lasts 5 s * k^2; sustain goes in as its square root (LMMS squares the level)."""
    el = li.patch_envelopes({"type": "tonal", "attack_ms": 100.0, "decay_ms": 400.0, "sustain": 0.25, "release_ms": 200.0,
                             "cutoff_hz": 800.0, "resonance": 2.0, "cutoff_env_oct": 2.0, "cutoff_decay_ms": 68.0})
    vol, cut = el.find("elvol"), el.find("elcut")
    assert float(vol.get("amt")) == 1.0
    assert 5 * float(vol.get("att")) ** 2 == pytest.approx(0.07, rel=0.02)
    assert float(vol.get("sustain")) == pytest.approx(0.5)
    # decay: -40 dB in 400 ms = 90% down in 200 ms; a squared straight line needs 200 / 0.68 ms, and
    # LMMS multiplies the knob by (1 - sustain) before squaring
    assert 5 * (float(vol.get("dec")) * 0.5) ** 2 == pytest.approx(0.2 / 0.68, rel=0.02)
    assert 5 * float(vol.get("rel")) ** 2 == pytest.approx(0.2, rel=0.02)
    assert el.get("fwet") == "1" and el.get("ftype") == "0" and float(el.get("fcut")) == 800.0 and float(el.get("fres")) == 2.0
    # 800 Hz opened 2 octaves = +2400 Hz = 6000 * amt^2
    assert 6000 * float(cut.get("amt")) ** 2 == pytest.approx(2400, rel=0.02)
    assert 5 * float(cut.get("dec")) ** 2 == pytest.approx(0.1, rel=0.03)
    # an open filter is switched off, not parked at 14 kHz
    assert li.patch_envelopes({"type": "tonal", "cutoff_hz": 16000.0}).get("fwet") == "0"


def test_triple_oscillator_from_patch(scratch):
    saw = li.triple_osc({"wave": 0, "voices": 7, "detune_cents": 15.0}, None).find("tripleoscillator")
    assert [saw.get(f"wavetype{i}") for i in range(3)] == ["2", "2", "2"]
    assert all(float(saw.get(f"vol{i}")) > 0 and saw.get(f"coarse{i}") == "0" for i in range(3))
    cents = {float(saw.get(f"fine{c}{i}")) for i in range(3) for c in "lr"}
    assert len(cents) == 6 and max(cents) == 15.0 and min(cents) == -15.0          # six voices across +-detune
    one = li.triple_osc({"wave": 1, "voices": 1}, None).find("tripleoscillator")
    assert one.get("wavetype0") == "3" and float(one.get("vol0")) == 100 and float(one.get("vol1")) == 0
    wt = scratch / "cycle.wav"
    write_wav(wt, np.sin(np.linspace(0, 2 * np.pi, 2048, endpoint=False)).astype(np.float32), SR)
    user = li.triple_osc({"wave": 3, "voices": 1}, wt).find("tripleoscillator")
    assert user.get("wavetype0") == "7" and Path(user.get("userwavefile0")) == wt.absolute()
    noisy = li.triple_osc({"wave": 2, "voices": 1, "noise_db": -12.0}, None).find("tripleoscillator")
    assert noisy.get("wavetype0") == "0" and noisy.get("wavetype2") == "6" and float(noisy.get("vol2")) > 0


def test_note_volume_keeps_accents():
    """velocity = 112 * 10^(dB / 40), LMMS note vol is a linear gain: 6 dB down in the song = half here."""
    v0 = 112
    v6 = round(112 * 10 ** (-6 / 40))
    assert li.note_vol(v0) == 100
    assert li.note_vol(v6) == pytest.approx(50, abs=2)
    assert li.note_vol(127, "gm") == 200 and 3 <= li.note_vol(1) <= 200


def _track(bpm: float = 120.0, bars: int = 8) -> dict:
    L = 4 * 60.0 / bpm
    return {"rhythm": {"beats_per_bar": 4, "bpm": bpm},
            "bars": [{"n": i + 1, "t0": i * L, "t1": (i + 1) * L, "beats": 4} for i in range(bars)],
            "sections": [{"id": "sec_01", "label": "intro", "pattern": "A", "start": 0.0, "end": 4 * L},
                         {"id": "sec_02", "label": "drop", "pattern": "B", "start": 4 * L, "end": bars * L}],
            "harmony": {"chords": [{"root_pc": 0, "quality": "min", "t0": 0.0, "t1": 4 * L, "label": "Cm"},
                                   {"root_pc": 8, "quality": "maj", "t0": 4 * L, "t1": bars * L, "label": "Ab"}]},
            "_notes": {"melody": [], "bass": [], "drums": []}, "source": {"duration": bars * L}}


def test_rows_one_shots_and_pitched():
    track = _track()
    clock = midi.Clock(track)
    notes = [{"start": 2.0, "end": 2.125, "pitch": 36, "vel": 112, "bar": 2, "step": 0, "len": 1},
             {"start": 2.75, "end": 3.0, "pitch": 36, "vel": 80, "bar": 2, "step": 6, "len": 2}]
    drum = li.rows(notes, {"how": "sample", "oneshot": True, "base": None}, clock)
    assert [(a, ln, key) for a, ln, key, _, _ in drum] == [(192, -192, 57), (192 + 72, -192, 57)]   # step notes on the base key
    assert drum[0][3] == 100 and drum[1][3] < 60
    bass = li.rows(notes, {"how": "synth", "oneshot": False}, clock)
    assert [(a, ln, key) for a, ln, key, _, _ in bass] == [(192, 12, 24), (192 + 72, 24, 24)]       # key = MIDI - 12


def test_pump_curve_and_split():
    track = _track()
    clock = midi.Clock(track)
    duck = {"start": 8.0, "end": 16.0, "depth_db": 20.0, "profile_db": [-20.0] + [0.0] * 15}
    (a, b, pts), = li.duck_points([duck], clock, vol=120.0)
    assert (a, b) == (4 * 192, 8 * 192) and pts[0] == (a, 12.0) and pts[1][1] == 120.0   # -20 dB = a tenth, on the beat
    assert pts[-1] == (b, 120.0) and len(pts) == 16 * 8 + 1
    held = [{"start": 8.0, "end": 10.0, "pitch": 36, "vel": 110}]
    cut = li.pumped_split(held, clock)
    assert [n["_ticks"] for n in cut] == [(k * 480, (k + 1) * 480) for k in range(16, 20)]       # one note per beat


def test_octave_fit_moves_melody_to_measured_register():
    lead = {"notes": [{"start": i * 0.5, "end": i * 0.5 + 0.4, "pitch": 60 + (i % 5)} for i in range(40)]}
    high = [{"start": n["start"], "end": n["end"], "pitch": n["pitch"] + 24, "vel": 100} for n in lead["notes"]]
    assert li.octave_fit(high, lead) == -24
    assert li.octave_fit([{**n, "vel": 100} for n in lead["notes"]], lead) == 0
    off = [{**n, "pitch": n["pitch"] + 5} for n in lead["notes"]]                # not an octave apart: left alone
    assert li.octave_fit(off, lead) == 0


def test_onset_f_and_score():
    ref = np.arange(0, 10, 0.5)
    assert li.onset_f(ref, ref + 0.02)[0] == 1.0
    assert li.onset_f(ref, ref + 0.05)[0] == 0.0
    f, p, r = li.onset_f(ref, ref[::2])
    assert p == 1.0 and r == 0.5
    rng = np.random.default_rng(0)
    t = np.arange(int(6 * li.MSR)) / li.MSR
    y = np.zeros_like(t)
    for k in range(12):                                   # 12 decaying tone bursts
        i = int(k * 0.5 * li.MSR)
        n = int(0.3 * li.MSR)
        y[i:i + n] += np.sin(2 * np.pi * 220 * t[:n]) * np.exp(-t[:n] * 12)
    y = (y + rng.normal(0, 1e-4, len(y))).astype(np.float32)
    same = li.score(y * 0.25, y)
    assert same["mel_db"] < 0.1 and same["gain"] == pytest.approx(4.0, rel=0.02) and same["onset_f"] == 1.0
    other = li.score(rng.normal(0, 0.1, len(y)).astype(np.float32), y)
    assert other["mel_db"] > 10 and li.rank(other) > li.rank(same)


def test_joint_gains_level_tracks_together():
    rng = np.random.default_rng(1)
    a, b = rng.random((64, 300)).astype(np.float32), rng.random((64, 300)).astype(np.float32)
    b[:, :150] = 0
    got = li.joint_gains({"kick": a, "hat": b}, 2.0 * a + 0.25 * b)
    assert got["kick"] == pytest.approx(2.0, rel=1e-3) and got["hat"] == pytest.approx(0.25, rel=1e-2)


def test_pump_residual_finds_a_duck_the_notes_do_not_explain():
    track = _track(bpm=120.0, bars=8)
    n = int(16 * li.MSR)
    t = np.arange(n) / li.MSR
    held = (np.sin(2 * np.pi * 110 * t) * 0.3).astype(np.float32)                 # the render: one flat held note
    phase = (t % 0.5) / 0.5
    stem = held * (0.1 + 0.9 * np.clip(phase * 2, 0, 1))                          # the stem: -20 dB on every beat
    ducks = li.pump_residual(stem, held, track, [{"start": 0.0, "end": 16.0, "pitch": 45}])
    assert len(ducks) == 2 and all(9 <= d["depth_db"] <= 22 and d["dip_at"] == 0.0 for d in ducks)   # a 1/16-beat mean, smoothed: shallower than the true dip
    assert li.pump_residual(held, held, track, [{"start": 0.0, "end": 16.0, "pitch": 45}]) == []
    assert all(d["sidechain_shaped"] for d in ducks)
    # a different curve in each section is a part played differently, not a volume move: left alone
    mixed = stem.copy()
    half = len(mixed) // 2
    mixed[half:] = held[half:] * (0.1 + 0.9 * np.clip(2 - phase[half:] * 2, 0, 1))
    assert li.pump_residual(mixed, held, track, [{"start": 0.0, "end": 16.0, "pitch": 45}]) == []
    assert li.duck_shaped(np.array([-20, -14, -9, -6, -4, -3, -2, -1.5, -1, -0.8, -0.5, -0.3, -0.1, 0, 0, -6.0]))
    assert not li.duck_shaped(np.array([0, -1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12, -13, -14, -15.0]))


# ------------------------------------------------------------------------------------------ a synthetic breakdown

def _tone(f, secs, shape="saw"):
    t = np.arange(int(secs * SR)) / SR
    ph = (f * t) % 1.0
    y = 2 * ph - 1 if shape == "saw" else np.sin(2 * np.pi * ph)
    return (y * np.minimum(1, t / 0.005) * np.exp(-t * 3) * 0.8).astype(np.float32)


def _kick():
    t = np.arange(int(0.25 * SR)) / SR
    f = 50 + 150 * np.exp(-t / 0.02)
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 18) * 0.9).astype(np.float32)


def make_breakdown(out: Path) -> dict:
    """out/: 8 bars at 120 BPM. A kick on every beat, a C2 saw bass held per bar and ducked 20 dB on
    every beat in the drop, a lead playing quarter notes; the melody is the lead two octaves up."""
    track = _track(120.0, 8)
    insts, pats = [], {}

    def add(iid, role, stem, kind, sample, notes, pitch_hz=None, patch=None, ducks=None, name=None):
        d = out / "remake" / "instruments" / iid
        write_wav(d / "sample.wav", sample, SR)
        if patch:
            write_json(d / "patch.json", patch)
            if kind != "pitched":                      # the lab's own drum patch, rendered (no audio from the song)
                write_wav(d / "recreated.wav", sample * 0.5, SR)
        insts.append({"id": iid, "role": role, "stem": stem, "pitch": {"hz": pitch_hz} if pitch_hz else None,
                      "sample": {"sample": f"remake/instruments/{iid}/sample.wav"}, "recreation": {}})
        pats[iid] = {"role": role, "name": name or role.title(), "kind": kind, "stem": stem, "realised_notes": notes,
                     "ducks": ducks or []}

    kick = [{"start": b * 0.5, "end": b * 0.5 + 0.125, "pitch": 36, "vel": 112 if b % 4 == 0 else 96,
             "bar": b // 4 + 1, "step": (b % 4) * 4, "len": 1} for b in range(32)]
    add("01-kick", "kick", "drums", "drum", _kick(), kick, patch={"type": "kick"})
    bass = [{"start": b * 2.0, "end": b * 2.0 + 2.0, "pitch": 36 if b % 2 == 0 else 32, "vel": 110, "bar": b + 1, "step": 0,
             "len": 8, "sub": 2} for b in range(8)]
    patch = {"type": "tonal", "f0_hz": 65.41, "wave": 0, "voices": 7, "detune_cents": 14.0, "cutoff_hz": 1200.0,
             "resonance": 0.9, "attack_ms": 5.0, "decay_ms": 400.0, "sustain": 0.8, "release_ms": 60.0, "length_ms": 400}
    duck = {"sec": "sec_02", "start": 8.0, "end": 16.0, "depth_db": 20.0, "dip_at": 0.0, "peak_at": 0.88,
            "profile_db": [-20.0, -14.0, -9.0, -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.8, -0.5, -0.3, -0.1, 0.0, 0.0, -6.0]}
    add("02-reverse-bass", "reverse bass", "bass", "pitched", _tone(65.41, 0.4), bass, 65.41, patch, [duck], "Pumping bass")
    lead = [{"start": b * 0.5, "end": b * 0.5 + 0.4, "pitch": 60 + [0, 3, 7, 10][b % 4], "vel": 104, "bar": b // 4 + 1,
             "step": (b % 4) * 4, "len": 3} for b in range(32)]
    lpatch = {"type": "tonal", "f0_hz": 261.63, "wave": 1, "voices": 1, "cutoff_hz": 16000.0, "attack_ms": 3.0,
              "decay_ms": 200.0, "sustain": 0.6, "release_ms": 80.0, "length_ms": 400}
    add("03-lead", "lead", "other", "pitched", _tone(261.63, 0.4), lead, 261.63, lpatch)
    write_json(out / "work" / "instruments.json", {"version": 1, "instruments": insts})
    track["patterns"] = pats
    track["_notes"]["melody"] = [{"pitch": n["pitch"] + 24, "start": n["start"], "end": n["end"], "vel": 100} for n in lead]
    return track


@pytest.fixture
def fake(scratch):
    out = scratch / "fake-song"
    return make_breakdown(out), out


def test_plan_names_sounds_and_alternatives(fake):
    track, out = fake
    plan = {t["key"]: t for t in li.plan(track, out)}
    assert list(plan) == ["melody", "chords", "02-reverse-bass", "02-reverse-bass~ref", "01-kick", "01-kick~ref",
                          "03-lead", "03-lead~ref"]
    # what plays is made by rea-audio (here: the lab's own patches); the cut sample is the muted reference
    assert plan["01-kick"]["name"] == "Kick (rebuilt)" and plan["01-kick"]["sound"]["oneshot"]
    assert plan["01-kick"]["sound"]["src"].name == "recreated.wav" and not plan["01-kick"]["muted"]
    assert plan["01-kick~ref"]["name"] == "Kick (cut from the song, reference)" and plan["01-kick~ref"]["muted"]
    assert plan["01-kick~ref"]["sound"]["src"].name == "sample.wav" and plan["01-kick~ref"]["reference"]
    assert all(t["muted"] and t["sound"]["how"] == "sample" for k, t in plan.items() if k.endswith("~ref"))
    assert all(t["sound"]["how"] != "sample" for k, t in plan.items() if not k.endswith("~ref"))
    assert len(plan["02-reverse-bass~ref"]["notes"]) > len(plan["02-reverse-bass"]["notes"])     # the swell, fired per beat
    assert plan["02-reverse-bass"]["name"].startswith("Pumping bass (rebuilt synth")
    assert plan["melody"]["name"].startswith("Melody: lead sound (")
    # no instrument of the song plays chords (a lead plays a line) and no chord stem confirms them: the
    # chord reading is a MUTED sketch, never a phantom part over the song's own
    assert plan["chords"]["muted"] and plan["chords"]["sketch"] and plan["chords"]["name"].startswith("Chord sketch")
    assert all(t["name"].endswith(HOWS) for t in plan.values())
    # the melody was read two octaves high: it is moved to where the lead was measured
    assert plan["melody"]["octaves"] == -2 and {n["pitch"] for n in plan["melody"]["notes"]} == {60, 63, 67, 70}
    # the lead's own track would double the Melody: kept, muted
    assert plan["03-lead"]["muted"] and "its own notes" in plan["03-lead"]["name"] and not plan["melody"]["muted"]
    # an audition result is honoured: sound, level, and a measured pump
    sounds = {"02-reverse-bass": {"how": "synth", "gain": 0.5}, "melody": {"how": "synth", "gain": 0.7,
              "ducks": [{"start": 8.0, "end": 16.0, "depth_db": 9.0, "profile_db": [-9.0] + [0.0] * 15}]}}
    plan = {t["key"]: t for t in li.plan(track, out, sounds)}
    assert plan["02-reverse-bass"]["sound"]["how"] == "synth" and plan["02-reverse-bass"]["gain"] == 0.5
    assert plan["melody"]["sound"]["how"] == "synth" and plan["melody"]["ducks"][0]["depth_db"] == 9.0


@needs_soundfont
def test_fake_project_xml(fake):
    track, out = fake
    sounds = {"02-reverse-bass": {"how": "synth", "gain": 1.0}}
    root = ET.fromstring(lmms.build(track, out, sounds=sounds))
    tr = _tracks(root)
    kick = tr["Kick (rebuilt)"]
    a = kick.find("instrumenttrack/instrument/audiofileprocessor")
    assert kick.find("instrumenttrack/instrument").get("name") == "audiofileprocessor" and kick.get("muted") == "0"
    assert Path(a.get("src")) == (out / "remake/instruments/01-kick/recreated.wav").absolute() and Path(a.get("src")).exists()
    ref = tr["Kick (cut from the song, reference)"]
    assert ref.get("muted") == "1" and Path(ref.find("instrumenttrack/instrument/audiofileprocessor").get("src")) == \
        (out / "remake/instruments/01-kick/sample.wav").absolute()
    names = [t.get("name") for t in _inst_tracks(root)]
    assert names.index("Kick (cut from the song, reference)") == names.index("Kick (rebuilt)") + 1     # beside its rebuild
    notes = [n for p in kick.findall("pattern") for n in p.findall("note")]
    assert len(notes) == 32 and {n.get("len") for n in notes} == {"-192"} and {p.get("type") for p in kick.findall("pattern")} == {"0"}
    assert {n.get("vol") for n in notes} == {"100", str(li.note_vol(96))}                      # accents kept
    assert [int(n.get("pos")) for n in kick.findall("pattern")[0].findall("note")][:5] == [0, 48, 96, 144, 192]
    bass = tr["Pumping bass (rebuilt synth)"]
    osc = bass.find("instrumenttrack/instrument/tripleoscillator")
    assert osc is not None and osc.get("wavetype0") == "2" and bass.find("instrumenttrack/eldata/elvol").get("amt") == "1"
    assert bass.find("instrumenttrack/eldata").get("fwet") == "1"
    bnotes = [(int(p.get("pos")) + int(n.get("pos")), int(n.get("len")), int(n.get("key"))) for p in bass.findall("pattern") for n in p.findall("note")]
    assert bnotes[0] == (0, 192, 24) and bnotes[1] == (192, 192, 20) and len(bnotes) == 8      # held, C2 = key 24
    # the pump: an automation track drives the bass track's volume, a tenth of it on the beat
    vol = bass.find("instrumenttrack/vol")
    pump = [t for t in root.iter("track") if t.get("type") == "5" and t.get("name").startswith("Pump: Pumping bass")]
    assert vol is not None and len(pump) == 1 and "20 dB" in pump[0].get("name")
    ap = pump[0].find("automationpattern")
    assert ap.find("object").get("id") == vol.get("id") and ap.get("prog") == "1" and int(ap.get("pos")) == 4 * 192
    vals = [float(e.get("value")) for e in ap.findall("time")]
    assert min(vals) == pytest.approx(float(vol.get("value")) / 10, rel=0.02) and max(vals) == float(vol.get("value"))
    # the "as a sample" way: a rendered note under remake/lmms, played at the pitch it was rendered at
    root2 = ET.fromstring(lmms.build(track, out, sounds={"02-reverse-bass": {"how": "synth-sample", "gain": 1.0}}))
    b2 = _tracks(root2)["Pumping bass (rebuilt synth, as a sample)"]
    src = Path(b2.find("instrumenttrack/instrument/audiofileprocessor").get("src"))
    assert src.parent == (out / "remake" / "lmms").absolute() and src.exists()
    assert b2.find("instrumenttrack").get("basenote") in ("20", "24")
    # every referenced file exists; tracks are named in plain words
    for e in root.iter():
        for k in ("src", "userwavefile0"):
            if e.get(k):
                assert Path(e.get(k)).is_absolute() and Path(e.get(k)).exists(), e.get(k)
    assert all(t.get("name").endswith(HOWS) for t in _inst_tracks(root))
    notes_ = root.find("song/projectnotes").text
    assert "Pump" in notes_ and "cut from the song, reference" in notes_ and "made by rea-audio" in notes_
    # nothing that plays reads audio cut from the song
    for t in _inst_tracks(root):
        a = t.find("instrumenttrack/instrument/audiofileprocessor")
        if t.get("muted") == "0" and a is not None:
            assert Path(a.get("src")).name != "sample.wav", t.get("name")


def test_write_puts_the_project_in_the_folder_and_prunes_helpers(fake):
    track, out = fake
    rel = lmms.write(track, out, sounds={"02-reverse-bass": {"how": "synth-sample", "gain": 1.0}})
    assert rel == "fake-song.mmp" and (out / rel).exists()
    kept = sorted(f.name for f in (out / "remake" / "lmms").glob("*.wav"))
    assert any(n.startswith("02-reverse-bass-note-") for n in kept)
    stale = out / "remake" / "lmms" / "old-note-00000000.wav"
    write_wav(stale, np.zeros(100, np.float32), SR)
    lmms.write(track, out, sounds={"02-reverse-bass": {"how": "synth", "gain": 1.0}})
    now = sorted(f.name for f in (out / "remake" / "lmms").glob("*.wav"))
    assert not stale.exists() and not any(n.startswith("02-reverse-bass-note-") for n in now)
    xml = (out / rel).read_text(encoding="utf-8")
    assert all((out / "remake" / "lmms" / n).absolute().as_posix() in xml for n in now)
    # the listening guide: the project's absolute path, what to solo against what, how to grade
    g = (out / "LISTENING-GUIDE.md").read_text(encoding="utf-8")
    assert (out / rel).absolute().as_posix() in g and f"-m rea_audio.grade {out.absolute().as_posix()}" in g
    assert "| `Kick (rebuilt)` | `Kick (cut from the song, reference)` |" in g and "`Pump: ...`" in g
    for head in ("## What changed since the last version", "## What the numbers predict", "## Still weak", "## Grade it"):
        assert head in g


def test_no_instruments_falls_back_to_general_midi(scratch):
    track = _per_bar_track()
    root = ET.fromstring(lmms.build(track, scratch))
    tr = _tracks(root)
    assert "Bass" in tr and tr["Bass"].find("instrumenttrack/instrument").get("name") == "sf2player"


@pytest.mark.skipif(li.lmms_exe() is None, reason="lmms.exe not found")
def test_lmms_renders_every_track_and_the_pump(fake):
    """LMMS loads the project, every track makes sound on its own, the drum hits land on the beats,
    and the bass is ~20 dB down on the beat in the drop but not in the intro."""
    import soundfile as sf
    track, out = fake
    plan = li.plan(track, out, {"02-reverse-bass": {"how": "synth", "gain": 1.0}})
    for t in plan:
        t["muted"] = False
    files = li.render_many(track, out, plan, out / "render", jobs=2)
    assert set(files) == {t["name"] for t in plan}
    lead_in = midi.Clock(track).shift
    for name, f in files.items():
        y, sr = sf.read(str(f), always_2d=True)
        assert len(y) / sr > 15.0 and float(np.sqrt(np.mean(y ** 2))) > 1e-3, name
    y, sr = sf.read(str(files["Kick (cut from the song, reference)"]), always_2d=True)
    env = np.abs(y).max(axis=1)
    for beat in (0, 1, 5, 17, 31):                          # a hit starts within 15 ms of each beat
        i = int((lead_in + beat * 0.5) * sr)
        assert env[i:i + int(0.015 * sr)].max() > 0.2 and env[max(0, i - int(0.1 * sr)):max(1, i - int(0.02 * sr))].max() < 0.1, beat
    y, sr = sf.read(str(files["Pumping bass (rebuilt synth)"]), always_2d=True)
    y = y.mean(axis=1)

    def db(t0, t1):
        return 10 * math.log10(float(np.mean(y[int((lead_in + t0) * sr):int((lead_in + t1) * sr)] ** 2)) + 1e-12)
    drop = [db(b * 0.5 + 0.40, b * 0.5 + 0.47) - db(b * 0.5 + 0.005, b * 0.5 + 0.03) for b in range(17, 31) if b % 4]
    intro = [db(b * 0.5 + 0.40, b * 0.5 + 0.47) - db(b * 0.5 + 0.005, b * 0.5 + 0.03) for b in range(1, 8) if b % 4]
    assert np.median(drop) > 12.0 and abs(np.median(intro)) < 4.0, (np.median(drop), np.median(intro))
    assert all(p > 0 for p in li.PIDS)


@pytest.mark.skipif(li.lmms_exe() is None, reason="lmms.exe not found")
def test_drum_steps_play_past_bar_two_in_two_four(scratch):
    """2/4: a Beat pattern written with 16 steps is cut to two bars by LMMS. Every bar must sound."""
    import soundfile as sf
    out = scratch / "two-four"
    bars = 12
    track = {"rhythm": {"beats_per_bar": 2, "bpm": 120.0},
             "bars": [{"n": i + 1, "t0": float(i), "t1": float(i + 1), "beats": 2} for i in range(bars)],
             "sections": [{"id": "sec_01", "label": "verse", "pattern": "A", "start": 0.0, "end": float(bars)}],
             "harmony": {"chords": []}, "_notes": {"melody": [], "bass": [], "drums": []}, "source": {"duration": float(bars)}}
    write_wav(out / "remake/instruments/01-kick/sample.wav", _kick(), SR)
    write_json(out / "work" / "instruments.json", {"instruments": [
        {"id": "01-kick", "role": "kick", "stem": "drums", "pitch": None, "sample": {"sample": "remake/instruments/01-kick/sample.wav"}}]})
    track["patterns"] = {"01-kick": {"role": "kick", "name": "Kick", "kind": "drum", "stem": "drums", "ducks": [], "realised_notes": [
        {"start": b * 0.5, "end": b * 0.5 + 0.1, "pitch": 36, "vel": 112, "bar": b // 2 + 1, "step": (b % 2) * 4, "len": 1}
        for b in range(2 * bars)]}}
    root = ET.fromstring(lmms.build(track, out))
    assert root.find("head").get("timesig_numerator") == "2"
    assert {p.get("steps") for p in root.iter("pattern")} == {"8"}
    pl = li.plan(track, out)
    assert [t["key"] for t in pl] == ["01-kick~ref"]             # no patch, no rebuild: only the reference, and it is muted
    pl[0]["muted"] = False
    files = li.render_many(track, out, pl, out / "render", jobs=1)
    y, sr = sf.read(str(files["Kick (cut from the song, reference)"]), always_2d=True)
    env = np.abs(y).max(axis=1)
    for beat in (0, 3, 9, 17, 23):
        i = int(beat * 0.5 * sr)
        assert env[i:i + int(0.02 * sr)].max() > 0.2, beat


# ------------------------------------------------------------------------------------------ the real breakdowns

@pytest.fixture(scope="module", params=REAL)
def real(request):
    out = ROOT / "out" / request.param
    if not (out / "track.json").exists():
        pytest.skip(f"out/{request.param} is not on this machine")
    track = read_json(out / "track.json")
    # build, not write, with the helper audio sent to scratch: nothing in out/ is touched
    import shutil
    import tempfile
    root = config.SCRATCH / "rea-audio-tests"
    root.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=root))
    li.HELPER_DIR = tmp
    try:
        yield track, out, None, ET.fromstring(lmms.build(track, out))
    finally:
        li.HELPER_DIR = None
        shutil.rmtree(tmp, ignore_errors=True)


def test_project_skeleton(real):
    track, out, path, root = real
    assert root.tag == "lmms-project" and root.get("type") == "song" and root.get("creatorversion") == "1.2.2"
    assert root.find("head") is not None and root.find("song/trackcontainer").get("type") == "song"
    assert root.find("song/projectnotes") is not None


def test_tempo_and_meter(real):
    track, out, path, root = real
    clock = midi.Clock(track)
    head = root.find("head")
    pts = clock.tempo_points()
    assert head.get("timesig_numerator") == str(pts[0]["num"]) and head.get("timesig_denominator") == str(pts[0]["den"])
    if clock.mode == "constant" and len(lmms.tempo_map(clock)) == 1:
        assert head.get("bpm") == str(round(track["rhythm"]["bpm"]))
        assert not [t for t in root.iter("track") if t.get("type") == "5" and t.get("name").startswith("Tempo")]


def test_constant_fractional_bpm_does_not_drift():
    for bpm in [120, 120.45, 190.04]:
        span = 240 / bpm
        clock = midi.Clock({"bars": [{"t0": i * span, "t1": (i + 1) * span} for i in range(160)]})
        assert clock.mode == "constant"
        points = lmms.tempo_map(clock)
        assert {b for _, b in points} == ({120} if bpm == 120 else {int(bpm), int(bpm) + 1})
        for i in range(161):
            assert abs(li._lmms_seconds(points, i * 192) - i * span) < 0.009


def test_reference_tracks_muted_and_aligned(real):
    track, out, path, root = real
    tr = _tracks(root)
    ref = tr["Original (reference)"]
    assert ref.get("type") == "2" and ref.get("muted") == "1"
    tco = ref.find("sampletco")
    # the kit copy is already padded by the clock's offset: it starts at tick 0
    want = 0 if Path(tco.get("src")).parent.name == "kit" else lmms.lmms_tick(midi.Clock(track), 0.0)
    assert int(tco.get("pos")) == want
    stems = [t for n, t in tr.items() if n.endswith("only (from the song)")]
    assert stems and all(t.get("muted") == "1" and t.find("sampletco").get("pos") == "0" for t in stems)


def test_one_track_per_instrument_with_its_own_sound(real):
    track, out, path, root = real
    tr = _tracks(root)
    parts = li.load_parts(track, out)
    assert parts, "the lab's instruments were not found"
    for p in parts:
        mine = [t for n, t in tr.items() if n.startswith(p["name"] + " (") or n.startswith(p["name"] + ",")]
        refs = [t for t in mine if t.get("name").endswith("(cut from the song, reference)")]
        made = [t for t in mine if t not in refs]
        # A band-limited synth may have a physical track per octave. They share one
        # mixer channel and must partition the part, never multiply its notes.
        channels = {}
        for t in made:
            channels.setdefault(t.find("instrumenttrack").get("fxch"), []).append(t)
        assert len(refs) == 1 and len(channels) <= 2, p["name"]
        for group in channels.values():
            assert sum(len(list(t.iter("note"))) for t in group) == len(p["notes"])
            if len(group) > 1:
                assert all(" keys " in t.get("name") or t.get("name").endswith(" other keys") for t in group)
        assert all(t.get("name").split(" keys ")[0].removesuffix(" other keys").endswith(HOWS) for t in mine)
        r = refs[0]
        a = r.find("instrumenttrack/instrument/audiofileprocessor")
        assert r.get("muted") == "1" and Path(a.get("src")) == p["sample"].absolute()
        rnotes = [n for pt in r.findall("pattern") for n in pt.findall("note")]
        assert len(rnotes) >= len(p["notes"])             # a pumped bass played by its sample is re-fired per beat
        if p["kind"] != "pitched":
            assert {n.get("len") for n in rnotes} == {"-192"}
        for t in made:                                    # nothing that can play reads audio cut from the song
            inst = t.find("instrumenttrack/instrument")
            assert inst.get("name") in ("audiofileprocessor", "tripleoscillator", "sf2player", "kicker")
            a = inst.find("audiofileprocessor")
            assert a is None or Path(a.get("src")) not in (p["sample"].absolute(), (p["sample"].parent / "best_hit.wav").absolute())
            assert any(t.iter("pattern"))
    assert any(n.startswith("Melody") for n in tr) and any(n.startswith("Chord") for n in tr)
    live = [t for t in _inst_tracks(root) if t.get("muted") == "0"]
    assert len(live) >= 3


def test_positions_monotonic_and_in_range(real):
    track, out, path, root = real
    clock = midi.Clock(track)
    tpb = 192 * clock.tempo_points()[0]["num"] // 4
    names = {lmms._section_name(s) for s in track["sections"]}
    for t in root.iter("track"):
        last_pos = -1
        for p in t.findall("pattern"):
            pos = int(p.get("pos"))
            assert pos % tpb == 0, "pattern not on a bar line"
            assert pos >= last_pos, "patterns out of order"
            assert p.get("name") in names
            last_pos = pos
            prev = -1
            for n in p.findall("note"):
                a, ln, key, vol = (int(n.get(k)) for k in ("pos", "len", "key", "vol"))
                assert a >= 0 and a >= prev and (ln >= 1 or ln == -192) and 0 <= key < 108 and 0 < vol <= 200
                prev = a


def test_drum_steps_sit_on_the_pattern_grid(real):
    """A drum note's LMMS tick is its pattern bar + step, exactly (48 ticks per beat)."""
    track, out, path, root = real
    clock = midi.Clock(track)
    tr = _tracks(root)
    drums = [p for p in li.load_parts(track, out) if p["kind"] == "drum"]
    if not drums:
        pytest.skip("no drums in this breakdown")
    p = drums[0]
    t = next(t for n, t in tr.items() if n.startswith(p["name"] + " (") and t.get("muted") == "0")
    got = sorted(int(pt.get("pos")) + int(n.get("pos")) for pt in t.findall("pattern") for n in pt.findall("note"))
    want = sorted(round(midi.note_ticks(n, clock)[0] * 48 / 480) for n in p["notes"])
    assert got == want


def test_file_references_exist(real):
    track, out, path, root = real
    srcs = [e.get(k) for e in root.iter() for k in ("src", "userwavefile0", "userwavefile1", "userwavefile2") if e.get(k)]
    assert srcs
    for s in srcs:
        assert Path(s).is_absolute() and Path(s).exists(), s


def test_pump_automation_links_to_a_track_volume(real):
    track, out, path, root = real
    pumps = [t for t in root.iter("track") if t.get("type") == "5" and t.get("name").startswith("Pump:")]
    if not pumps:
        pytest.skip("nothing is ducked in this breakdown")
    ids = {v.get("id"): float(v.get("value")) for v in root.iterfind(".//instrumenttrack/vol")}
    for t in pumps:
        for ap in t.findall("automationpattern"):
            oid = ap.find("object").get("id")
            assert oid in ids
            vals = [float(e.get("value")) for e in ap.findall("time")]
            assert max(vals) <= ids[oid] + 0.01 and min(vals) < 0.6 * ids[oid]


# ------------------------------------------------------------------------------------------ General MIDI layout

def _per_bar_track() -> dict:
    """Bars that speed up from 100 to ~118 BPM: Clock goes per-bar."""
    bars, t = [], 0.5
    for i in range(12):
        L = 4 * 60.0 / (100 + i * 1.7)
        bars.append({"t0": t, "t1": t + L})
        t += L
    return {"rhythm": {"beats_per_bar": 4, "bpm": 108.0}, "bars": bars,
            "sections": [{"label": "intro", "pattern": "A", "start": 0.0, "end": 4.0},
                         {"label": "drop", "pattern": "B", "start": 4.0, "end": t}],
            "harmony": {"chords": [{"root_pc": 0, "quality": "maj", "t0": 1.0, "t1": 3.0, "label": "C"}]},
            "_notes": {"bass": [{"pitch": 36, "start": 1.0 + i, "end": 1.4 + i, "vel": 100} for i in range(20)],
                       "melody": [], "drums": []},
            "source": {"duration": t}}


def test_gm_layout_notes_and_soundfont(scratch):
    track = _per_bar_track()
    root = ET.fromstring(lmms.build_gm(track, scratch))
    clock = midi.Clock(track)
    bass = _tracks(root)["Bass"]
    sf = bass.find("instrumenttrack/instrument/sf2player")
    assert (int(sf.get("bank")), int(sf.get("patch"))) == (0, midi.PARTS["bass"][1])
    assert Path(sf.get("src")) == Path(config.SOUNDFONT).absolute()
    got = sorted((int(p.get("pos")) + int(n.get("pos")), int(n.get("key"))) for p in bass.findall("pattern") for n in p.findall("note"))[:5]
    want = sorted((round(clock.tick(n["start"]) * 48 / 480), n["pitch"] - 12) for n in track["_notes"]["bass"])[:5]
    assert got == want


def test_per_bar_tempo_automation(scratch):
    track = _per_bar_track()
    clock = midi.Clock(track)
    assert clock.mode == "per-bar"
    root = ET.fromstring(lmms.build(track, scratch))
    bpm = root.find("head/bpm")
    assert bpm is not None and bpm.get("id") == str(lmms.TEMPO_ID)
    auto = [t for t in root.iter("track") if t.get("type") == "5"]
    assert len(auto) == 1
    ap = auto[0].find("automationpattern")
    assert ap.find("object").get("id") == str(lmms.TEMPO_ID)
    pts = [(int(e.get("pos")), int(e.get("value"))) for e in ap.findall("time")]
    assert pts == lmms.tempo_map(clock) and len(pts) > 3
    # error carried forward: every downbeat stays within one bar's half-BPM rounding of the song
    # (4 beats at ~100 BPM: 2.4 s * 0.5 / 100 = 12 ms), it never accumulates
    def lmms_secs(k):
        secs = 0.0
        for i, (k0, b) in enumerate(pts):
            k1 = pts[i + 1][0] if i + 1 < len(pts) else k
            secs += max(0, min(k, k1) - k0) * 60 / (b * 48)
        return secs
    for p in clock.tempo_points():
        assert abs(lmms_secs(p["tick"] * 48 // 480) - p["t"]) < 0.0125
        assert abs(li._lmms_seconds(pts, p["tick"] * 48 // 480) - p["t"]) < 0.0125


@pytest.mark.skipif(li.lmms_exe() is None, reason="lmms.exe not found")
def test_headless_render_gm(scratch):
    """LMMS itself loads the General MIDI project and renders sound (synthetic per-bar track)."""
    import soundfile as sf
    track = _per_bar_track()
    proj = scratch / "t.mmp"
    proj.write_text(lmms.build(track, scratch), encoding="utf-8")
    wav = li.render_mix(proj, scratch / "t.wav", timeout=90)
    assert wav is not None and wav.exists()
    y, sr = sf.read(str(wav))
    assert len(y) / sr > 20.0  # last bass note ends at 20.4 s (DAW time ~21 s)
    assert float(np.sqrt(np.mean(np.square(y)))) > 1e-3


# ------------------------------------------------------------------------------------------ the rebuilds (dsynth) in the project

def add_rebuilds(out: Path) -> None:
    """What instruments.rebuild leaves, made by hand: a fitted pitched patch (params, single cycle,
    key-by-key renders in a SoundFont) for the bass and a rendered one-shot for the kick."""
    from rea_audio import instruments
    from rea_audio.dsynth import pitched, sf2
    b = out / "remake/instruments/02-reverse-bass/rebuilt"
    params = dict(pitched.default_params(), ref_hz=65.41, voices=3, detune_cents=9.0, cutoff_hz=900.0, sustain=0.8,
                  pump={"bins": 32, "curve_db": [-30.0 + 30.0 * min(1.0, i / 20) for i in range(32)], "depth_db": 30.0,
                        "dip_at": 0.0, "peak_at": 0.7})
    write_json(b / "params.json", params)
    write_wav(b / "cycle.wav", np.sin(np.linspace(0, 2 * np.pi, 2048, endpoint=False)).astype(np.float32), 48000)
    zones = []
    for m in (32, 36):
        f = 440.0 * 2 ** ((m - 69) / 12)
        t = np.arange(48000) / 48000
        write_wav(b / "multisample" / f"n{m:03d}_hard.wav", (0.5 * np.sin(2 * np.pi * f * t)).astype(np.float32), 48000)
        per = 48000 / f
        zones.append({"key": m, "lokey": 0 if m == 32 else m, "hikey": m if m == 32 else 127, "wav": b / "multisample" / f"n{m:03d}_hard.wav",
                      "loop": (24000, 24000 + int(round(20 * per)) - 1)})
    sf2.write(b / "02-reverse-bass.sf2", "bass", zones, 0.1)
    k = out / "remake/instruments/01-kick/rebuilt"
    write_json(k / "params.json", {"layers": [{}]})
    write_wav(k / "oneshot" / "01-kick_v1_rr1.wav", _kick() * 0.7, 48000)
    write_json(out / "work" / "rebuild.json", {"version": instruments.REBUILD_VERSION, "instruments": {
        "02-reverse-bass": {"kind": "pitched", "dir": "remake/instruments/02-reverse-bass/rebuilt", "signature": [1],
                            "files": {"sf2": "remake/instruments/02-reverse-bass/rebuilt/02-reverse-bass.sf2"}},
        "01-kick": {"kind": "drum", "dir": "remake/instruments/01-kick/rebuilt", "signature": [1],
                    "files": {"oneshot": "remake/instruments/01-kick/rebuilt/oneshot/01-kick_v1_rr1.wav"}}}})


def test_rebuilt_sounds_play_and_the_cut_samples_are_references(fake):
    track, out = fake
    add_rebuilds(out)
    plan = {t["key"]: t for t in li.plan(track, out)}
    assert plan["01-kick"]["sound"]["how"] == "rebuilt-hit" and plan["01-kick"]["name"] == "Kick (rebuilt)"
    assert plan["02-reverse-bass"]["sound"]["how"] == "rebuilt" and plan["02-reverse-bass"]["name"] == "Pumping bass (rebuilt synth)"
    # the pump is the curve the fit measured, over the stretch the pattern layer found pumping
    d = plan["02-reverse-bass"]["ducks"]
    assert len(d) == 1 and (d[0]["start"], d[0]["end"], d[0]["depth_db"]) == (8.0, 16.0, 30.0) and len(d[0]["profile_db"]) == 32
    root = ET.fromstring(lmms.build(track, out))
    tr = _tracks(root)
    osc = tr["Pumping bass (rebuilt synth)"].find("instrumenttrack/instrument/tripleoscillator")
    assert osc.get("wavetype0") == "7" and Path(osc.get("userwavefile0")) == (out / "remake/instruments/02-reverse-bass/rebuilt/cycle.wav").absolute()
    assert tr["Pumping bass (rebuilt synth)"].find("instrumenttrack/eldata").get("fwet") == "1"
    pump = [t for t in root.iter("track") if t.get("type") == "5" and t.get("name").startswith("Pump: Pumping bass")]
    assert len(pump) == 1 and "30 dB" in pump[0].get("name") and len(pump[0].find("automationpattern").findall("time")) == 16 * 16 + 1
    a = tr["Kick (rebuilt)"].find("instrumenttrack/instrument/audiofileprocessor")
    assert Path(a.get("src")) == (out / "remake/instruments/01-kick/rebuilt/oneshot/01-kick_v1_rr1.wav").absolute()
    # the audition's other pick: the SoundFont of our own renders, through the Sf2 Player
    sounds = {"02-reverse-bass": {"how": "rebuilt-sampler", "gains": {"rebuilt-sampler": 3.0, "sample": 0.4}}}
    plan = {t["key"]: t for t in li.plan(track, out, sounds)}
    assert plan["02-reverse-bass"]["name"] == "Pumping bass (rebuilt synth, recorded key by key)" and plan["02-reverse-bass"]["gain"] == 3.0
    assert plan["02-reverse-bass~ref"]["gain"] == 0.4 and plan["02-reverse-bass"]["law"] == "sf2"
    root = ET.fromstring(lmms.build(track, out, sounds=sounds))
    t = _tracks(root)["Pumping bass (rebuilt synth, recorded key by key)"]
    sf = t.find("instrumenttrack/instrument/sf2player")
    # the pump drives the track volume, so it stays under LMMS's 200% stop (VOL_CEIL); the gain left over
    # goes to the track's mixer fader, after the instrument: the level is the same 3.0 in all
    vol = float(t.find("instrumenttrack/vol").get("value"))
    ch = _channel(root, t)
    assert Path(sf.get("src")).name == "02-reverse-bass.sf2" and vol <= li.VOL_CEIL
    assert vol / 100 * float(sf.get("gain")) * float(ch.get("volume")) / li.DEFAULT_TRIM == pytest.approx(3.0, rel=1e-3)
    pump = [x for x in root.iter("track") if x.get("type") == "5" and x.get("name").startswith("Pump: Pumping bass")][0]
    assert max(float(e.get("value")) for e in pump.iter("time")) <= li.VOL_CEIL
    assert {n.get("vol") for p_ in t.findall("pattern") for n in p_.findall("note")} == {str(li.note_vol(110, "sf2"))}
    # a person's grade outranks the ear: the graded sound plays, the ear's pick sits beside it, muted
    sounds = {"02-reverse-bass": {"how": "synth", "gain": 1.0, "alt": {"how": "rebuilt"}}}
    plan = [t for t in li.plan(track, out, sounds) if t["key"].startswith("02-")]
    assert [(t["key"], t["sound"]["how"], t["muted"]) for t in plan] == [
        ("02-reverse-bass", "synth", False), ("02-reverse-bass~alt", "rebuilt", True), ("02-reverse-bass~ref", "sample", True)]
    assert plan[1]["name"] == "Pumping bass, the ear's pick (rebuilt synth)"
    # every candidate is auditioned on its own track; a note of the lab's patch "as a sample" only when there is nothing else
    keys = [c["key"] for c in li.audition_plan(track, out)]
    assert {"01-kick~sample", "01-kick~rebuilt-hit", "01-kick~synth-hit", "02-reverse-bass~rebuilt",
            "02-reverse-bass~rebuilt-sampler", "02-reverse-bass~synth", "03-lead~synth"} <= set(keys)
    assert "02-reverse-bass~synth-sample" not in keys and "03-lead~synth-sample" not in keys


def test_choose_by_ear_then_by_a_persons_grade():
    sc = {h: {"mel_db": m, "onset_f": 0.5} for h, m in (("sample", 2.0), ("rebuilt", 6.0), ("rebuilt-sampler", 7.0), ("synth", 5.0),
                                                        ("synth-sample", 4.0))}
    ears = {"sample": {"score": 80.0}, "rebuilt": {"score": 55.0}, "rebuilt-sampler": {"score": 61.0}, "synth": {"score": 40.0},
            "synth-sample": {"score": 70.0}}
    # the cut sample never plays, however well it scores; one rendered note as a sample only when alone
    assert li.choose(sc, ears)[0] == "rebuilt-sampler"
    assert li.choose({"sample": sc["sample"], "synth-sample": sc["synth-sample"]}, ears)[0] == "synth-sample"
    assert li.choose({"sample": sc["sample"]}, ears)[0] is None
    how, why, other = li.choose(sc, ears, {"synth": 5.0})                  # loved by a person: it stays, the ear's pick is offered
    assert (how, other) == ("synth", "rebuilt-sampler") and "graded it 5" in why
    assert li.choose(sc, ears, {"rebuilt-sampler": 1.0})[0] == "rebuilt"   # graded bad: out while another is left
    assert li.choose({"sample": sc["sample"], "synth": sc["synth"]}, ears, {"synth": 1.0})[0] == "synth"
    no_ear = {h: {"score": None} for h in ears}
    assert li.choose(sc, no_ear)[0] == "synth" and "spectral" in li.choose(sc, no_ear)[1]


def test_a_live_synth_close_to_a_rendered_pick_plays():
    sc = {h: {"mel_db": 5.0, "onset_f": 0.5} for h in ("sample", "rebuilt", "rebuilt-sampler", "synth")}
    ears = {"sample": {"score": 50.0}, "rebuilt": {"score": 31.0}, "rebuilt-sampler": {"score": 35.0}, "synth": {"score": 14.0}}
    how, why, _ = li.choose(sc, ears)
    assert how == "rebuilt" and "live synth within" in why                   # 4 points behind: the live synth plays
    ears["rebuilt"]["score"] = 28.0
    assert li.choose(sc, ears)[0] == "rebuilt-sampler"                       # 7 points behind: the ear's pick stands
    ears["synth"]["score"] = 33.0
    assert li.choose(sc, ears)[0] == "synth"                                 # the best live one within the margin


def test_declick_removes_the_rendertracks_start_spike(scratch):
    import soundfile as sf
    sr = 44100
    y = np.zeros((sr, 2), np.float32)
    y[110, 0] = 1.0                                                          # the spike: one sample, one channel, 2.5 ms in
    t = np.arange(4410) / sr
    y[22050:22050 + 4410, :] = 0.2 * np.sin(2 * np.pi * 110 * t)[:, None]   # a real note later on
    sf.write(str(scratch / "a.wav"), y, sr, subtype="PCM_16")
    assert li.declick(scratch / "a.wav") and not li.declick(scratch / "a.wav")
    z, _ = sf.read(str(scratch / "a.wav"), always_2d=True)
    assert np.abs(z[:400]).max() == 0.0 and np.abs(z[22050:]).max() > 0.19
    # a note that really starts at 0 s rings on past the head: left alone
    y = np.zeros((sr, 2), np.float32)
    y[:8820, :] = 0.3 * np.sin(2 * np.pi * 110 * np.arange(8820) / sr)[:, None]
    sf.write(str(scratch / "b.wav"), y, sr, subtype="PCM_16")
    assert not li.declick(scratch / "b.wav")


def test_a_rebuilt_patch_plays_at_the_level_lmms_was_checked_at(fake):
    track, out = fake
    add_rebuilds(out)
    from rea_audio import instruments
    rb = read_json(out / "work" / "rebuild.json")
    rb["instruments"]["02-reverse-bass"]["lmms_level"] = 4.0
    write_json(out / "work" / "rebuild.json", rb)
    plan = {t["key"]: t for t in li.plan(track, out, {"02-reverse-bass": {"how": "rebuilt", "gain": 0.5}})}
    s = plan["02-reverse-bass"]["sound"]
    assert s["level"] == 4.0 and plan["02-reverse-bass"]["gain"] == 0.5
    it, vol = li.instrument_track(s, 0.5)
    osc = it.find("instrument/tripleoscillator")
    total = vol / 100.0 * sum(float(osc.get(f"vol{i}")) for i in range(3)) / 100.0
    plain = li.instrument_track(s, 0.5 / 4.0)[1] / 100.0 * sum(float(li.instrument_track(s, 0.5 / 4.0)[0].find(
        "instrument/tripleoscillator").get(f"vol{i}")) for i in range(3)) / 100.0
    assert total == pytest.approx(4.0 * plain, rel=0.02)                     # gain 0.5 of a level-4 patch = 2.0 of the raw patch
    assert instruments.REBUILD_VERSION >= 2


def test_note_volume_laws():
    assert li.note_vol(112) == 100 and li.note_vol(112, "sf2") == 200 and li.note_vol(56, "sf2") == 100
    assert li.note_vol(40, "flat") == 100 and li.note_vol(127, "sf2") == 200


def test_soundfont_is_well_formed(scratch):
    import struct
    from rea_audio.dsynth import sf2
    t = np.arange(24000) / 48000
    st = np.stack([np.sin(2 * np.pi * 220 * t), 0.5 * np.sin(2 * np.pi * 221 * t)], axis=1).astype(np.float32)
    info = sf2.write(scratch / "x.sf2", "x", [{"key": 57, "lokey": 0, "hikey": 60, "wav": (st, 48000), "loop": (12000, 23999)},
                                              {"key": 69, "lokey": 61, "hikey": 127, "wav": (st[:, 0], 48000)}])
    assert info == {"file": "x.sf2", "zones": 2, "samples": 3, "seconds": 1.0, "stereo": True}
    b = (scratch / "x.sf2").read_bytes()
    assert b[:4] == b"RIFF" and b[8:12] == b"sfbk" and struct.unpack("<I", b[4:8])[0] == len(b) - 8
    i = b.index(b"shdr")
    n = struct.unpack("<I", b[i + 4:i + 8])[0]
    assert n == 46 * 4                                                   # left, right, mono + the terminal record
    rec = [struct.unpack("<20sIIIIIBbHH", b[i + 8 + 46 * k:i + 8 + 46 * (k + 1)]) for k in range(3)]
    assert [r[9] for r in rec] == [4, 2, 1] and (rec[0][8], rec[1][8]) == (1, 0) and [r[6] for r in rec] == [57, 57, 69]
    assert rec[0][3] - rec[0][1] == 12000 and rec[0][4] - rec[0][1] == 24000 and rec[2][5] == 48000
    j = b.index(b"smpl")
    assert struct.unpack("<I", b[j + 4:j + 8])[0] == 3 * (24000 + sf2.PAD) * 2


@pytest.mark.skipif(li.lmms_exe() is None, reason="lmms.exe not found")
def test_lmms_plays_the_rebuilt_sounds(fake):
    """LMMS renders the TripleOscillator rebuild, the SoundFont and the rebuilt one-shot: each makes
    sound, the SoundFont plays the right notes, and the measured pump is in the rebuilt bass."""
    import soundfile as sf
    track, out = fake
    add_rebuilds(out)
    cands = [c for c in li.audition_plan(track, out) if c["key"] in ("02-reverse-bass~rebuilt", "02-reverse-bass~rebuilt-sampler",
                                                                     "01-kick~rebuilt-hit")]
    assert len(cands) == 3
    files = li.render_many(track, out, cands, out / "render", jobs=2)
    lead_in = midi.Clock(track).shift
    got = {}
    for c in cands:
        y, sr = sf.read(str(files[c["name"]]), always_2d=True)
        got[c["key"]] = (y.mean(axis=1), sr)
        assert float(np.sqrt(np.mean(y ** 2))) > 1e-3, c["key"]
    y, sr = got["02-reverse-bass~rebuilt-sampler"]
    for bar, hz in ((0, 65.41), (1, 51.91)):                             # C2 then G#1, a bar each (intro: no pump)
        seg = y[int((lead_in + bar * 2.0 + 0.7) * sr):int((lead_in + bar * 2.0 + 1.7) * sr)]
        S = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
        assert abs(np.fft.rfftfreq(len(seg), 1 / sr)[int(np.argmax(S))] - hz) < 1.5, (bar, hz)
    for key in ("02-reverse-bass~rebuilt", "02-reverse-bass~rebuilt-sampler"):
        y, sr = got[key]
        db = lambda t0, t1: 10 * math.log10(float(np.mean(y[int((lead_in + t0) * sr):int((lead_in + t1) * sr)] ** 2)) + 1e-12)
        drop = [db(b * 0.5 + 0.40, b * 0.5 + 0.47) - db(b * 0.5 + 0.005, b * 0.5 + 0.03) for b in range(17, 31) if b % 4]
        assert np.median(drop) > 12.0, (key, np.median(drop))


# ------------------------------------------------------------------------------------------ the remake fixes (2026-12-12)
# clipping / gain staging, melody octaves, phantom chords, drum hit lists, the riser, the fit check,
# drum lag, round robins, the melody's pump, width

def _saw_notes(notes, sr=22050, secs=None):
    """A band-limited saw (8 harmonics) per note: the stem of a lead that plays `notes`."""
    n = int((secs or max(x["end"] for x in notes) + 0.5) * sr)
    y = np.zeros(n, np.float32)
    for x in notes:
        f = 440.0 * 2 ** ((x["pitch"] - 69) / 12)
        i0, i1 = int(x["start"] * sr), int(x["end"] * sr)
        t = np.arange(i1 - i0) / sr
        y[i0:i1] += sum(np.sin(2 * np.pi * h * f * t) / h for h in range(1, 9)).astype(np.float32) * 0.2
    return y


def test_octave_check_moves_octave_errors_to_the_stem_pitch():
    true = [{"start": 0.5 * i, "end": 0.5 * i + 0.4, "pitch": [60, 64, 67, 72][i % 4], "vel": 100} for i in range(12)]
    y = _saw_notes(true)
    read = [dict(n) for n in true]
    read[1]["pitch"] += 12          # the reader named the right note an octave high ...
    read[6]["pitch"] -= 12          # ... and one an octave low
    read[9]["pitch"] += 2           # a wrong note: not an octave error, flagged and left
    got, rep = li.octave_check(read, y, 22050)
    assert [n["pitch"] for n in got][:9] == [n["pitch"] for n in true][:9]
    assert got[9]["pitch"] == read[9]["pitch"] and got[9]["octave_checked"].startswith("flagged")
    assert rep["moved_up"] == 1 and rep["moved_down"] == 1 and rep["flagged"] == 1 and rep["by_pyin"] == 12
    # the lab's own pitch track of the stem is the first witness: no pYIN where it measured the note
    wit = [(n["start"], float(n["pitch"])) for n in true]
    got2, rep2 = li.octave_check(read, None, 22050, wit)
    assert [n["pitch"] for n in got2][:9] == [n["pitch"] for n in true][:9] and rep2["by_lab"] == 12 and rep2["by_pyin"] == 0
    # an instrument that plays another line is no witness: nothing moves
    other = [(n["start"], float(n["pitch"] + 5)) for n in true]
    got3, rep3 = li.octave_check(read, None, 22050, other)
    assert rep3["not_the_melody"] and [n["pitch"] for n in got3] == [n["pitch"] for n in read]


def _fake_parts(track, out, extra):
    """make_breakdown + one more lab instrument (role, stem, notes, patch)."""
    lab = read_json(out / "work" / "instruments.json")
    iid, role, stem, notes = extra
    d = out / "remake" / "instruments" / iid
    write_wav(d / "sample.wav", _tone(261.63, 0.4), SR)
    write_json(d / "patch.json", {"type": "tonal", "f0_hz": 261.63, "wave": 0, "voices": 1, "cutoff_hz": 16000.0,
                                  "attack_ms": 20.0, "decay_ms": 300.0, "sustain": 0.8, "release_ms": 200.0, "length_ms": 400})
    lab["instruments"].append({"id": iid, "role": role, "stem": stem, "pitch": {"hz": 261.63},
                               "sample": {"sample": f"remake/instruments/{iid}/sample.wav"}, "recreation": {}})
    write_json(out / "work" / "instruments.json", lab)
    track["patterns"][iid] = {"role": role, "name": role.title(), "kind": "pitched", "stem": stem, "realised_notes": notes}


def test_chords_play_only_with_a_chord_instrument_or_a_chord_stem(fake):
    track, out = fake
    assert li.plan(track, out)[1]["key"] == "chords" and li.plan(track, out)[1]["muted"]            # lead only: a sketch
    # a piano stem that carries the mix confirms chords: they play, in a rebuilt sound of that stem
    _fake_parts(track, out, ("04-keys", "piano/keys", "piano", [{"start": 0.0, "end": 4.0, "pitch": 60, "vel": 90}]))
    pl = {t["key"]: t for t in li.plan(track, out)}
    assert not pl["chords"]["muted"] and pl["chords"]["name"].startswith("Chords: piano/keys sound")
    assert pl["chords"]["chords_by"] == "a chord instrument"
    # a lead is never a chord instrument; a guitar stem at -10 dB over half the bars confirms
    assert li.chord_source([{"kind": "pitched", "role": "lead", "stem": "other", "patch": {"type": "tonal"}, "notes": [1]}]) is None
    assert li.chord_stem_confirms({"stems": {"presence": {"guitar": {"share_db": -10.0, "bars_on": 0.5}}}}) == "guitar"
    assert li.chord_stem_confirms({"stems": {"presence": {"guitar": {"share_db": -25.4, "bars_on": 1.0}}}}) is None


def test_melody_pumps_wherever_its_instrument_was_measured_pumping():
    secs = [{"id": f"s{i}", "start": 4.0 * i, "end": 4.0 * (i + 1)} for i in range(4)]
    mel = [{"start": 0.5 * i, "end": 0.5 * i + 0.4, "pitch": 72} for i in range(32)]
    prof = [-9.0] + [0.0] * 15
    own = [{"sec": "s1", "start": 4.0, "end": 8.0, "depth_db": 9.0, "profile_db": prof}]
    lead = [{"sec": s, "start": 4.0 * k, "end": 4.0 * (k + 1), "depth_db": 12.0, "profile_db": [-12.0] + [0.0] * 15}
            for k, s in ((1, "s1"), (2, "s2"), (3, "s3"))]
    got = li._merge_ducks(own, lead, mel, secs)
    assert [(d.get("sec"), d["depth_db"]) for d in got] == [("s1", 9.0), ("s2", 12.0), ("s3", 12.0)]    # its own wins in s1


def _kit_rebuild(out: Path) -> None:
    """A drum rebuild with 3 velocity layers x 3 round robins (soft layers quieter, every file different)."""
    from rea_audio import instruments
    k = out / "remake/instruments/01-kick/rebuilt"
    write_json(k / "params.json", {"layers": [{}]})
    for L in (1, 2, 3):
        for r in (1, 2, 3):
            write_wav(k / "oneshot" / f"01-kick_v{L}_rr{r}.wav", _kick() * (0.3 * L) * (1 - 0.05 * r), 48000)
    write_json(out / "work" / "rebuild.json", {"version": instruments.REBUILD_VERSION, "instruments": {
        "01-kick": {"kind": "drum", "dir": "remake/instruments/01-kick/rebuilt", "signature": [1],
                    "files": {"oneshot": "remake/instruments/01-kick/rebuilt/oneshot/01-kick_v3_rr1.wav"}}}})


def test_drums_play_round_robins_and_velocity_layers_inside_lmms(fake):
    from rea_audio.dsynth import sf2  # noqa: F401  (the writer)
    track, out = fake
    _kit_rebuild(out)
    sounds = {"01-kick": {"how": "rebuilt-hit", "gains": {"rebuilt-hit": 0.8}}}
    pl = {t["key"]: t for t in li.plan(track, out, sounds)}
    k = pl["01-kick"]
    assert k["sound"]["how"] == "rebuilt-kit" and k["gain"] == 0.8 and k["name"] == "Kick (rebuilt, round robins)"
    assert k["sound"]["sf2"].exists() and k["sound"]["kit"]["round_robins"] == 3 and k["sound"]["kit"]["layers"] == 3
    rows = li.rows(k["notes"], k["sound"], midi.Clock(track), k["law"])
    assert [r[2] for r in rows[:6]] == [48, 49, 50, 48, 49, 50]                           # the keys in turn
    assert all(r[1] > 0 for r in rows)                                                     # held for the one-shot
    assert li.kit_velocity(127) == 126 and li.kit_velocity(43) < li.kit_velocity(86)
    root = ET.fromstring(lmms.build(track, out, sounds=sounds))
    s2 = _tracks(root)["Kick (rebuilt, round robins)"].find("instrumenttrack/instrument/sf2player")
    assert Path(s2.get("src")) == k["sound"]["sf2"].absolute()
    it = _tracks(root)["Kick (rebuilt, round robins)"].find("instrumenttrack")
    assert float(it.get("vol")) / 100 * float(s2.get("gain")) == pytest.approx(0.8 * li.KIT_CAL, rel=1e-3)


def test_kit_level_matches_the_single_file_track_in_lmms(fake):
    """LMMS renders the kit (Sf2 Player, its hard layer) and the same one-shot through the Audio
    File Processor: a hard hit is as loud both ways (KIT_CAL), a soft one quieter, every hit sounds."""
    if li.lmms_exe() is None:
        pytest.skip("lmms.exe not on this machine")
    import soundfile as sf
    track, out = fake
    _kit_rebuild(out)
    for n in track["patterns"]["01-kick"]["realised_notes"]:
        n["vel"] = 127
    a = {t["key"]: t for t in li.plan(track, out, {"01-kick": {"how": "rebuilt-hit", "gain": 0.5}})}["01-kick"]
    b = dict(a, sound=li.rebuilt_sounds(li.load_parts(track, out)[0])["rebuilt-hit"], name="Kick single", law="level")
    files = li.render_many(track, out, [a, b], out / "kitrender", jobs=1)
    ya, sr = sf.read(str(files[a["name"]]), always_2d=True)
    yb, _ = sf.read(str(files["Kick single"]), always_2d=True)
    pa, pb = np.abs(ya).max(), np.abs(yb).max()
    assert pa == pytest.approx(pb, rel=0.12)
    env = np.abs(ya).max(axis=1)
    lead = int(round(midi.Clock(track).tick(0.0) * li.TPQ / midi.PPQ * 60 / (120 * li.TPQ) * sr))
    for beat in (0, 5, 17, 30):
        i = lead + int(beat * 0.5 * sr)
        assert env[i:i + int(0.03 * sr)].max() > 0.2 * pa, beat


def test_riser_fit_follows_a_noise_sweep_under_a_held_tone():
    sr = 44100
    rng = np.random.default_rng(1)
    secs = 3.0
    n = int(secs * sr)
    y = np.zeros(n + sr, np.float32)
    import scipy.signal as ss
    noise = rng.standard_normal(n).astype(np.float32)
    out_ = np.zeros(n, np.float32)
    blk = 2048
    for i in range(0, n, blk):                   # a band-pass sweeping 400 Hz -> 6 kHz, rising level
        fc = 400 * 15 ** (i / n)
        sos = ss.butter(2, (fc / 1.5, min(fc * 1.5, 20000)), btype="bandpass", fs=sr, output="sos")
        out_[i:i + blk] = ss.sosfilt(sos, noise[max(0, i - 4096):i + blk])[-len(noise[i:i + blk]):] * (0.2 + 0.8 * i / n)
    y[sr // 2:sr // 2 + n] = out_ * 0.3
    t = np.arange(len(y)) / sr
    y += (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)           # a lead held through it (HPSS keeps it out)
    fit = li.riser_fit(y, sr, [(0.5, 0.5 + secs)])
    pts = fit["segments"][0]["points"]
    fcs = np.array([p[1] for p in pts])
    assert fcs[-5:].mean() > 4 * fcs[:5].mean()                 # the cutoff climbs with the sweep
    assert fit["centroid_r"] > 0.8 and pts[-1][2] > pts[0][2]    # ... and so does the level
    clock = midi.Clock(_track(120.0, 8))
    snd = {"how": "rebuilt-riser", "riser": fit}
    autos = dict((p, segs) for p, _, segs in li.sound_automation(snd, clock, 100.0))
    assert set(autos) == {"fcut", "vol"}
    assert all(0 < v <= li.VOL_CEIL for _, _, pts_ in autos["vol"] for _, v in pts_)
    assert all(1.0 <= v <= 14000.0 for _, _, pts_ in autos["fcut"] for _, v in pts_)


def test_riser_plays_as_an_lmms_noise_sweep(fake):
    import soundfile as sf
    track, out = fake
    sr = 44100
    stem = np.zeros(int(16.5 * sr), np.float32)
    rng = np.random.default_rng(2)
    seg = rng.standard_normal(int(2.0 * sr)).astype(np.float32) * np.linspace(0.05, 0.4, int(2.0 * sr)).astype(np.float32)
    stem[int(6.0 * sr):int(8.0 * sr)] = seg
    (out / "work" / "stems").mkdir(parents=True, exist_ok=True)
    sf.write(str(out / "work" / "stems" / "other.wav"), stem, sr)
    _fake_parts(track, out, ("09-riser-FX", "riser-FX", "other", [{"start": 6.0, "end": 8.0, "pitch": 60, "vel": 112}]))
    lab = read_json(out / "work" / "instruments.json")
    track["patterns"]["09-riser-FX"]["kind"] = "unpitched"
    (out / "remake/instruments/09-riser-FX/patch.json").unlink()
    write_json(out / "work" / "instruments.json", lab)
    pl = {t["key"]: t for t in li.plan(track, out)}
    r = pl["09-riser-FX"]
    assert r["sound"]["how"] == "rebuilt-riser" and not r["muted"] and r["name"] == "Riser-Fx (rebuilt noise sweep)"
    root = ET.fromstring(lmms.build(track, out))
    tr = _tracks(root)["Riser-Fx (rebuilt noise sweep)"]
    osc = tr.find("instrumenttrack/instrument/tripleoscillator")
    assert osc.get("wavetype0") == "6" and tr.find("instrumenttrack/eldata/fcut") is not None
    ids = {tr.find("instrumenttrack/eldata/fcut").get("id"), tr.find("instrumenttrack/vol").get("id")}
    autos = [t for t in root.iter("track") if t.get("type") == "5" and t.get("name").startswith("Riser-Fx:")]
    assert {a.find("automationpattern/object").get("id") for a in autos} == ids


def test_gain_staging_channels_bus_limiter_and_widths(fake):
    track, out = fake
    lv = {"trims": {"01-kick": 0.25}, "width": {"03-lead": 0.5}, "shift_ms": {"01-kick": 7.0},
          "bus": {"gain_db": 6.5, "limit_db": -1.0, "release_s": 0.06}}
    root = ET.fromstring(lmms.build(track, out, levels=lv))
    assert root.find("head").get("mastervol") == "100"
    chans = {c.get("num"): c for c in root.iter("fxchannel")}
    bus = chans[str(lmms.FX_BUS)]
    lim = bus.find("fxchain/effect")
    assert lim.get("name") == "ladspaeffect" and lim.find("ladspacontrols/port00").get("data") == "6.5"
    assert lim.find("ladspacontrols/port01").get("data") == "-1"
    assert {a.get("value") for a in lim.iter("attribute")} == set(li.LIMITER)
    tr = _tracks(root)
    kick = tr["Kick (rebuilt)"]
    assert float(_channel(root, kick).get("volume")) == 0.25 and _channel(root, kick).find("send").get("channel") == str(lmms.FX_BUS)
    bass = tr["Pumping bass (rebuilt synth)"]
    assert float(_channel(root, bass).get("volume")) == li.DEFAULT_TRIM                    # never staged: the default
    ref = tr["Kick (cut from the song, reference)"]
    assert _channel(root, ref).find("send").get("channel") == "0"                         # references skip the limiter
    lead = tr[[n for n in tr if n.startswith("Lead, its own notes")][0]]
    m = _channel(root, lead).find("fxchain/effect/stereomatrixcontrols")
    assert float(m.get("l-l")) == 0.75 and float(m.get("l-r")) == 0.25
    first = min(int(p.get("pos")) + int(n.get("pos")) for p in kick.findall("pattern") for n in p.findall("note"))
    assert first == 0                                                                      # moved earlier, never before 0
    # the per-track renders measure a track as it leaves its channel: no limiter on the bus
    root2 = ET.fromstring(lmms.build(track, out, levels=lv, master=False, reference=False))
    assert [c for c in root2.iter("fxchannel") if c.get("num") == str(lmms.FX_BUS)][0].find("fxchain/effect") is None


def test_rows_shift_moves_notes_earlier():
    track = _track()
    clock = midi.Clock(track)
    notes = [{"start": 2.0, "end": 2.25, "pitch": 48, "vel": 100}]
    a = li.rows(notes, {"how": "synth", "oneshot": False}, clock)[0][0]
    b = li.rows(notes, {"how": "synth", "oneshot": False}, clock, shift_s=0.0625)[0][0]     # a 32nd at 120 BPM = 6 ticks
    assert a - b == 6


def test_track_lag_and_hit_landing():
    sr = li.MSR
    rng = np.random.default_rng(0)
    y = np.zeros(sr * 12, np.float32)
    times = [0.5 + 0.5 * i for i in range(20)]
    hit = (rng.standard_normal(int(0.05 * sr)) * np.exp(-np.arange(int(0.05 * sr)) / (0.01 * sr))).astype(np.float32)
    for t in times:
        y[int(t * sr):int(t * sr) + len(hit)] += hit
    late = np.roll(y, int(0.012 * sr))
    lag = li.track_lag(late, y, [{"start": t} for t in times], band=(1000.0, 8000.0))
    assert lag["lag_ms"] == pytest.approx(12.0, abs=1.5)
    assert li.hit_landing(times, y, (1000.0, 8000.0)) == 1.0
    assert li.hit_landing([t + 0.21 for t in times], y, (1000.0, 8000.0)) == 0.0


def test_automation_stays_under_its_ceiling(fake):
    track, out = fake
    sounds = {"02-reverse-bass": {"how": "synth", "gain": 3.13}}           # would be a 313% track volume
    root = ET.fromstring(lmms.build(track, out, sounds=sounds))
    bass = _tracks(root)["Pumping bass (rebuilt synth)"]
    vol = float(bass.find("instrumenttrack/vol").get("value"))
    pump = [t for t in root.iter("track") if t.get("type") == "5" and t.get("name").startswith("Pump: Pumping bass")][0]
    assert vol <= li.VOL_CEIL and max(float(e.get("value")) for e in pump.iter("time")) <= li.VOL_CEIL
    # the gain that did not fit under the ceiling is on the track's mixer fader: the level is still 313%
    assert vol * float(_channel(root, bass).get("volume")) / li.DEFAULT_TRIM == pytest.approx(313.0, rel=0.01)


def test_lmms_stage_headroom_limiter_and_a_failing_measure(fake):
    """LMMS renders: an untouched track at DEFAULT_TRIM is the old render (mastervol 80, no mixer)
    divided by exactly 2, bit for bit; stage() leaves every track at or under HEADROOM_DB and the
    limited mix without a clipped sample; measure() FAILS on a clipped render."""
    if li.lmms_exe() is None:
        pytest.skip("lmms.exe not on this machine")
    import soundfile as sf
    track, out = fake
    sounds = {"02-reverse-bass": {"how": "synth", "gain": 1.6}, "01-kick": {"how": "synth-hit", "gain": 3.0}}
    pl = [t for t in li.plan(track, out, sounds, levels={}) if t["key"] == "02-reverse-bass"]
    new = lmms.build(track, out, tracks=pl, reference=False, master=False, levels={})
    root = ET.fromstring(new)
    root.find("head").set("mastervol", "80")                                # the old project: mastervol 80, all on the master
    root.find("song").remove(root.find("song/fxmixer"))
    for it in root.iter("instrumenttrack"):
        it.set("fxch", "0")
    (out / "old").mkdir()
    (out / "old" / "old.mmp").write_text('<?xml version="1.0"?>\n<!DOCTYPE lmms-project>\n' + ET.tostring(root, encoding="unicode"))
    (out / "new").mkdir()
    (out / "new" / "new.mmp").write_text(new)
    a = li.render_tracks(out / "old" / "old.mmp", out / "old" / "t", [pl[0]["name"]])
    b = li.render_tracks(out / "new" / "new.mmp", out / "new" / "t", [pl[0]["name"]])
    ya, _ = sf.read(str(a[pl[0]["name"]]), dtype="float32")
    yb, _ = sf.read(str(b[pl[0]["name"]]), dtype="float32")
    assert np.abs(ya).max() > 0.05 and np.array_equal(yb * 2, ya)
    # stage: headroom per track, a limited mix at the master's loudness with no clipped sample
    write_wav(out / "work" / "master.wav", (0.7 * np.sin(2 * np.pi * 110 * np.arange(16 * SR) / SR)).astype(np.float32), SR)
    lv = li.stage(track, out, out / "stage", sounds, log=lambda *_: None)
    assert all(v["peak_db"] <= li.HEADROOM_DB + 0.05 for k, v in lv["measured"].items() if "peak_db" in v)
    mix = sorted((out / "stage").glob("mix*.wav"))[-1]
    assert li.clip_stats(mix)["clipped"] == 0 and li.clip_stats(mix)["peak_db"] <= li.LIMIT_DB + 0.1
    # a project that clips fails the measure step
    hot = dict(lv, trims={k: 50.0 for k in lv["trims"]})
    with pytest.raises(RuntimeError, match="measure failed"):
        li.measure(track, out, out / "hot", sounds, log=lambda *_: None, levels=hot)


def test_fit_check_mutes_a_part_that_explains_nothing_of_its_stem():
    sr = li.MSR
    t = np.arange(sr * 16) / sr
    beats = np.arange(0, 16, 0.5)
    swell = np.zeros_like(t)
    for b in beats:                                             # a pumped bass: swells between the beats
        k = (t >= b) & (t < b + 0.5)
        swell[k] = np.sin(np.pi * (t[k] - b) / 0.5) ** 2
    bass = (np.sin(2 * np.pi * 55 * t) * swell).astype(np.float32)
    thump = np.zeros_like(t)
    for b in beats:                                             # short thumps on the beats, where the stem is at its quietest
        k = (t >= b) & (t < b + 0.05)
        thump[k] = 1.0
    sub = (np.sin(2 * np.pi * 50 * t) * thump * 0.3).astype(np.float32)
    notes = {"bass": [{"start": b, "end": b + 0.5} for b in beats], "sub": [{"start": b, "end": b + 0.05} for b in beats]}
    fit, muted = li.fit_check({"bass": bass, "sub": sub}, notes, bass + 0.001 * sub)
    assert list(muted) == ["sub"] and fit["parts"]["bass"]["r_alone_where_it_plays"] > 0.5
    fit, muted = li.fit_check({"bass": bass, "sub": sub}, notes, bass, keep={"sub"})
    assert muted == {}


def test_a_pitched_rebuild_plays_drum_read_hits_at_the_measured_pitch(fake, scratch):
    """dragonborn's "pitched kick tail": the pattern layer reads it as drum hits (drum key 35), the
    lab measured 49 Hz and dsynth rebuilt it as a pitched patch: the rebuild plays, retuned, each hit
    held to the next one (or the rebuild's own note length), not the lab's old one-shot."""
    from rea_audio.dsynth import pitched
    track, out = fake
    b = out / "remake/instruments/01-kick/rebuilt"
    write_json(b / "params.json", dict(pitched.default_params(), ref_hz=49.2))
    write_wav(b / "cycle.wav", np.sin(np.linspace(0, 2 * np.pi, 2048, endpoint=False)).astype(np.float32), 48000)
    write_wav(b / "note.wav", np.zeros(int(0.3 * 48000), np.float32), 48000)
    from rea_audio import instruments
    write_json(out / "work" / "rebuild.json", {"version": instruments.REBUILD_VERSION, "instruments": {
        "01-kick": {"kind": "pitched", "dir": "remake/instruments/01-kick/rebuilt", "signature": [1], "lmms_level": 1.0,
                    "files": {"note": "remake/instruments/01-kick/rebuilt/note.wav"}}}})
    lab = read_json(out / "work" / "instruments.json")
    lab["instruments"][0]["pitch"] = {"hz": 49.2}
    write_json(out / "work" / "instruments.json", lab)
    sounds = {"01-kick": {"how": "synth-hit", "gain": 0.7, "ear": {"sample": {"score": 30}, "synth-hit": {"score": 28}}}}
    k = {t["key"]: t for t in li.plan(track, out, sounds)}["01-kick"]
    assert k["sound"]["how"] == "rebuilt" and k["sound"]["retune"] == pytest.approx(31.0, abs=0.1)
    r = li.rows(k["notes"], k["sound"], midi.Clock(track), k["law"])
    assert {x[2] for x in r} == {31 - li.KEY_OFFSET} and all(28 <= x[1] <= 30 for x in r)     # held 0.3 s (28.8 ticks): the next hit is 0.5 s away


# ------------------------------------------------------------------------------------------ the rerun (2026-12-12)
# the lead fit's cycle per octave, its octave naming, and the previous fit kept as a candidate

def _octave_cycles(b: Path) -> None:
    """Two per-octave cycles (the same wave, so a split render must sum back to the unsplit one)."""
    p = read_json(b / "params.json")
    p.pop("pump", None)
    p.update(reverb_db=-60.0, post_mix=0.0, voices=1, detune_cents=0.0)
    write_json(b / "params.json", p)
    (b / "cycles").mkdir(exist_ok=True)
    for name in ("cycle-keys-024-035.wav", "cycle-keys-036-047.wav"):
        (b / "cycles" / name).write_bytes((b / "cycle.wav").read_bytes())
    write_json(b / "fit.json", {"made": {"cycles": [{"file": "cycles/cycle-keys-024-035.wav", "keys": [24, 35]},
                                                    {"file": "cycles/cycle-keys-036-047.wav", "keys": [36, 47]}]}})


def test_a_cycle_per_octave_plays_one_track_per_octave_on_one_channel_and_one_pump(fake):
    track, out = fake
    add_rebuilds(out)
    b = out / "remake/instruments/02-reverse-bass/rebuilt"
    _octave_cycles(b)
    pl = [t for t in li.plan(track, out) if t["key"] == "02-reverse-bass"]
    assert pl[0]["sound"]["how"] == "rebuilt" and pl[0]["ducks"]
    groups = li.octave_split(pl[0]["sound"], pl[0]["notes"])
    assert [g[2] for g in groups] == ["keys 24-35", "keys 36-47"] and sum(len(g[1]) for g in groups) == len(pl[0]["notes"])
    root = ET.fromstring(lmms.build(track, out, tracks=pl, reference=False))
    subs = [t for t in root.iter("track") if t.get("type") == "0"]
    assert [t.get("name") for t in subs] == ["Pumping bass (rebuilt synth) keys 24-35", "Pumping bass (rebuilt synth) keys 36-47"]
    assert len({t.find("instrumenttrack").get("fxch") for t in subs}) == 1
    assert [Path(t.find("instrumenttrack/instrument/tripleoscillator").get("userwavefile0")).name for t in subs] == \
        ["cycle-keys-024-035.wav", "cycle-keys-036-047.wav"]
    ids = sorted(t.find("instrumenttrack/vol").get("id") for t in subs)
    pump = [t for t in root.iter("track") if t.get("type") == "5" and t.get("name").startswith("Pump: ")]
    assert len(pump) == 1 and sorted(o.get("id") for o in pump[0].find("automationpattern").findall("object")) == ids
    # a sound without per-octave cycles, or one that pumps by itself, stays one track
    assert len(li.octave_split(dict(pl[0]["sound"], params=dict(pl[0]["sound"]["params"], pump={"curve_db": [0]})), pl[0]["notes"])) == 1
    assert li.octave_split({"how": "synth"}, pl[0]["notes"])[0][2] is None


@pytest.mark.skipif(li.lmms_exe() is None, reason="lmms.exe not found")
def test_the_tracks_of_a_split_part_render_and_sum_back_to_the_part(fake):
    """render_many renders every per-octave track and sums them into the part's one render; with the
    same wave on every octave that sum has the unsplit render's level, 100 ms by 100 ms, within 1 dB.
    Not sample for sample: measured on this fixture, LMMS 1.2.2 starts a note's oscillator at another
    phase when its neighbours are on another track (up to 19% of the peak, sample by sample, with one
    voice); with detuned unison voices that also moves where the voices beat (up to 1.7 dB per 100 ms
    with 3 voices at 9 cents), so this check runs on one voice."""
    import soundfile as sf
    track, out = fake
    add_rebuilds(out)
    b = out / "remake/instruments/02-reverse-bass/rebuilt"
    _octave_cycles(b)
    pl = [t for t in li.plan(track, out) if t["key"] == "02-reverse-bass"]
    split = li.render_many(track, out, pl, out / "split", jobs=1)
    (b / "fit.json").unlink()
    one = li.render_many(track, out, [t for t in li.plan(track, out) if t["key"] == "02-reverse-bass"], out / "one", jobs=1)
    name = pl[0]["name"]
    assert split[name].parent.name == "summed" and one[name].parent.name == "tracks"
    x, _ = sf.read(str(split[name]), always_2d=True)
    y, _ = sf.read(str(one[name]), always_2d=True)
    n = min(len(x), len(y))
    assert abs(len(x) - len(y)) < 4410 and float(np.abs(y).max()) > 1e-3
    w = 4410
    rms = lambda z: 10 * np.log10(np.mean(z[:n // w * w].reshape(-1, w, z.shape[1]) ** 2, axis=(1, 2)) + 1e-12)
    a_, b_ = rms(x), rms(y)
    loud = b_ > b_.max() - 40.0
    assert loud.sum() > 20 and float(np.max(np.abs(a_[loud] - b_[loud]))) < 1.0


def test_notes_take_the_octave_the_fit_names_them_by(scratch):
    d = scratch / "rebuilt"
    write_json(d / "params.json", {"fit": {"octave_layers": {"moved_up": 2, "moved_down": 0}}})
    write_json(d / "notes.json", {"notes": [{"t": 1.0, "midi": 72}, {"t": 2.0, "midi": 60}, {"t": 3.0, "midi": 67}]})
    s = {"how": "rebuilt", "folder": d}
    ns = [{"start": 1.03, "end": 1.3, "pitch": 60}, {"start": 2.0, "end": 2.2, "pitch": 60},
          {"start": 3.0, "end": 3.2, "pitch": 60}, {"start": 5.0, "end": 5.2, "pitch": 62}]
    got = li.fit_named(ns, s)
    assert [n["pitch"] for n in got] == [72, 60, 60, 62] and got[0]["fit_named_from"] == 60
    write_json(d / "params.json", {"fit": {"octave_layers": {"moved_up": 0, "moved_down": 0}}})
    assert li.fit_named(ns, s) == ns                   # a fit that renamed nothing keeps the notes' own names
    assert li.fit_named(ns, {"how": "synth"}) is ns


def test_the_previous_fit_is_a_candidate_beside_the_new_one(fake):
    import shutil
    track, out = fake
    add_rebuilds(out)
    b = out / "remake/instruments/02-reverse-bass"
    shutil.copytree(b / "rebuilt", b / "rebuilt-v1")
    rbj = read_json(out / "work" / "rebuild.json")
    rbj["instruments"]["02-reverse-bass"]["previous"] = {"dir": "remake/instruments/02-reverse-bass/rebuilt-v1", "lmms_level": 0.5}
    write_json(out / "work" / "rebuild.json", rbj)
    part = next(p for p in li.load_parts(track, out) if p["id"] == "02-reverse-bass")
    opts = li.options(part, out)
    assert opts["rebuilt-v1"]["folder"] == b / "rebuilt-v1" and opts["rebuilt-v1"]["level"] == 0.5 and "rebuilt-v1" in li.LIVE
    assert "02-reverse-bass~rebuilt-v1" in {c["key"] for c in li.audition_plan(track, out)}
    pl = {t["key"]: t for t in li.plan(track, out, {"02-reverse-bass": {"how": "rebuilt-v1", "gain": 1.0}})}
    assert pl["02-reverse-bass"]["name"] == "Pumping bass (rebuilt synth, previous fit)"
    tr = _tracks(ET.fromstring(lmms.build(track, out, sounds={"02-reverse-bass": {"how": "rebuilt-v1", "gain": 1.0}})))
    osc = tr["Pumping bass (rebuilt synth, previous fit)"].find("instrumenttrack/instrument/tripleoscillator")
    assert Path(osc.get("userwavefile0")).parent.name == "rebuilt-v1"


def test_track_band_of_a_part_that_enters_late_and_of_silence():
    """A part silent for its first 30 s (dragonborn's Screech 2) still gets the band its energy is in."""
    sr = li.MSR
    y = np.zeros(sr * 70, np.float32)
    t = np.arange(sr * 10) / sr
    y[sr * 45:sr * 55] = np.sin(2 * np.pi * 440.0 * t)
    lo, hi = li._band_of(y)
    assert lo < 440.0 < hi and hi < 2000.0
    assert li._band_of(np.zeros(sr * 40, np.float32)) == (20.0, 0.45 * sr)
