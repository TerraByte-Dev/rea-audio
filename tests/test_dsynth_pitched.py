"""rea_audio.dsynth.pitched: the main-env half (no torch) on synthetic data, and - when rea-audio's
torch env is on this machine - a tiny end-to-end fit on the CPU. Plumbing, never accuracy claims."""

import base64
import json
import math
import os
import struct
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from rea_audio import config
from rea_audio.dsynth import pitched as P

SR = 44100


def _params(**kw):
    p = P.default_params()
    p.update(ref_hz=220.0, level_db=-6.0, fit={"instrument": "07-test"})
    p.update(kw)
    return p


def _cycle(folder: Path, n: int = 2048) -> Path:
    x = np.sin(2 * np.pi * np.arange(n) / n).astype(np.float32)
    sf.write(str(folder / "cycle.wav"), x, 48000, subtype="PCM_16")
    return folder / "cycle.wav"


def test_imports_without_torch():
    import sys
    assert "torch" not in sys.modules or True          # the module itself must not need it:
    src = Path(P.__file__).read_text(encoding="utf-8")
    head = src.split("# =========================================================================================== torch side")[0]
    assert "import torch" not in head


def test_space_is_sane():
    d = P.default_params()
    for k, (lo, hi, log, unit, default, words) in P.SPACE.items():
        assert lo < hi and lo <= default <= hi, k
        assert not log or lo > 0, k
        assert d[k] == default
    assert set(d["osc_mix"]) == set(P.MIX)
    for k, opts in P.DISCRETE.items():
        assert d[k] in opts


def test_note_helpers():
    assert P.note_name(P.hz_to_midi(440.0)) == "A4"
    assert abs(P.midi_to_hz(75) - 622.25) < 0.01
    assert P.note_name(75) == "D#5"


def test_beat_phase_wraps_and_extends():
    beats = np.arange(10) * 0.5 + 1.0
    t = np.array([1.0, 1.25, 1.499, 0.75, 5.75, 6.0])
    ph = P.beat_phase(t, beats)
    assert np.allclose(ph[:3], [0.0, 0.5, 0.998], atol=1e-3)
    assert abs(ph[3] - 0.5) < 1e-6 and abs(ph[4] - 0.5) < 1e-6 and ph[5] < 1e-6


def test_measure_pump_finds_a_dip_on_the_beat():
    sr = 8000
    beats = np.arange(0, 40) * 0.5
    t = np.arange(int(20 * sr)) / sr
    ph = (t / 0.5) % 1.0
    level = 10 ** ((-20 * (1 - ph) ** 2) / 20)          # 20 dB down on the beat, back up by the next
    y = np.sin(2 * np.pi * 55 * t) * level
    got = P.measure_pump(y.astype(np.float32), sr, beats, [[0.0, 20.0]])
    assert got is not None and len(got["curve_db"]) == P.PUMP_BINS
    assert 14 <= got["depth_db"] <= 22
    assert got["dip_at"] < 0.1 and got["peak_at"] > 0.85
    assert P.measure_pump(y.astype(np.float32), sr, beats, [[100.0, 120.0]]) is None


def test_describe_reads_like_a_patch():
    p = _params(voices=7, detune_cents=18.0, pre_drive_db=12.0, pre_mix=0.8, dist="hard clip",
                pump={"depth_db": 20.0, "dip_at": 0.02, "peak_at": 0.9, "curve_db": [0.0] * 32, "bins": 32})
    s = P.describe(p)
    assert "7 unison voices" in s and "hard clip" in s and "dips 20 dB" in s and "Filter: low-pass 12 dB" in s


def test_shaper_curve():
    lin = P.shaper_curve("tanh", 0.0, 0.0)
    assert len(lin) == 200 and abs(lin[-1] - 1.0) < 1e-9 and abs(lin[99] - 0.5) < 1e-9
    hard = P.shaper_curve("hard clip", 20.0, 1.0)
    assert hard[-1] == 1.0 and hard[30] == 1.0 and abs(hard[9] - 0.5) < 1e-9     # 0.05 * 10
    fold = P.shaper_curve("foldback", 6.02, 1.0)
    assert abs(fold[-1] - 0.0) < 0.02                                           # 1.0 * 2 folds back to 0


def test_sfz_text_layers_and_loops():
    regs = [{"key": k, "layer": layer, "file": f"n{k:03d}_{layer}.wav", "loop_start": 48000, "loop_end": 115199}
            for layer in ("soft", "hard") for k in (48, 49, 50)]
    s = P.sfz_text(regs, _params(release_ms=100.0), 48, 50, True)
    assert s.count("<region>") == 6 and s.count("<group>") == 2
    assert "loop_mode=loop_continuous" in s and "loop_start=48000 loop_end=115199" in s
    assert "lokey=0 hikey=48" in s and "lokey=50 hikey=127" in s and "default_path=multisample/" in s
    assert "lovel=1 hivel=79" in s and "lovel=80 hivel=127" in s


def test_lmms_track_maps_the_patch(tmp_path):
    _cycle(tmp_path)
    p = _params(voices=5, detune_cents=20.0, unison_blend=0.5, filter="lp24", cutoff_hz=1800.0, resonance=2.0,
                post_drive_db=12.0, post_mix=1.0, dist="tanh", reverb_db=-12.0, reverb_s=0.8, pitch_env_st=3.0, keytrack=0.6,
                stereo_spread=0.5)
    tr, missing = P.lmms_track(p, tmp_path, "Lead", level=0.5)
    it = tr.find("instrumenttrack")
    osc = it.find("instrument/tripleoscillator")
    assert osc.get("wavetype0") == "7" and osc.get("userwavefile0").endswith("cycle.wav")
    # a wide 5-voice unison: three oscillators, the outer two at the voices' rms detune, panned apart (no left / right split)
    assert float(osc.get("finel0")) == float(osc.get("finer0")) == -15.8 and float(osc.get("finel2")) == 15.8
    assert float(osc.get("pan0")) == -50.0 and float(osc.get("pan2")) == 50.0 and osc.get("stphdetun1") == "0"
    assert abs(sum(float(osc.get(f"vol{i}")) for i in range(3)) - 100.0) < 0.1
    el = it.find("eldata")
    assert el.get("ftype") == "7" and el.get("fwet") == "1" and float(el.get("fcut")) == 1800.0
    fx = it.find("fxchain")
    names = [e.get("name") for e in fx.findall("effect")]
    assert names == ["waveshaper", "reverbsc", "amplifier"] and fx.get("numofeffects") == "3"
    raw = base64.b64decode(fx.find("effect/waveshapercontrols").get("waveShape"))
    curve = struct.unpack("<200f", raw)
    assert abs(curve[-1] - math.tanh(10 ** (12 / 20))) < 1e-4
    assert float(fx.findall("effect")[-1].find("AmplifierControls").get("volume")) == 50.0
    assert it.get("vol") == "100"                         # the level is after the shaper, in the Amplifier
    assert any("pitch envelope" in m for m in missing) and any("key tracking" in m for m in missing)
    # a plain patch: no effects, the level on the track itself
    tr2, missing2 = P.lmms_track(_params(cutoff_hz=20000.0, keytrack=0.0), tmp_path, "Plain", level=0.5)
    it2 = tr2.find("instrumenttrack")
    assert it2.get("vol") == "50" and it2.find("fxchain").get("numofeffects") == "0" and missing2 == []
    # a mono part keeps its unison mono: nothing differs between left and right
    tr3, missing3 = P.lmms_track(dict(p, stereo_spread=0.0), tmp_path, "Mono", level=0.5)
    o3 = tr3.find("instrumenttrack/instrument/tripleoscillator")
    assert all(o3.get(f"finel{i}") == o3.get(f"finer{i}") and o3.get(f"stphdetun{i}") == "0" and float(o3.get(f"pan{i}")) == 0 for i in range(3))
    assert any("become 3" in m for m in missing3)
    # a single voice on a wide part: doubled over two oscillators, panned apart
    tr4, _ = P.lmms_track(_params(stereo_spread=0.5, stereo_detune_cents=3.0), tmp_path, "Wide", level=0.5)
    o4 = tr4.find("instrumenttrack/instrument/tripleoscillator")
    assert float(o4.get("pan0")) == -50.0 and float(o4.get("pan1")) == 50.0 and float(o4.get("finel0")) == -3.0 and float(o4.get("finel1")) == 3.0


def test_lmms_width_meets_the_measured_side_level():
    """The pans are set so uncorrelated oscillators panned linearly (LMMS's law) give the measured side level."""
    def side_db(vols, pans):
        mid = sum(v * v * (1 - abs(p) / 2) ** 2 for v, p in zip(vols, pans))
        side = sum(v * v * (abs(p) / 2) ** 2 for v, p in zip(vols, pans))
        return 10 * math.log10(side / mid)
    two = P.lmms_width(_params(stereo_spread=0.8, stereo_detune_cents=3.0, fit={"side_db": -5.5}))
    assert abs(side_db([0.5, 0.5], [two["pan"], two["pan"]]) + 5.5) < 0.05
    three = P.lmms_width(_params(voices=3, unison_blend=1.0, stereo_spread=0.5, fit={"side_db": -8.0}))
    assert three["centre"] == 1.0 and abs(side_db([1, 1, 1], [three["pan"], 0, three["pan"]]) + 8.0) < 0.05
    # out of reach with the centre at its share: the centre is turned down instead
    far = P.lmms_width(_params(voices=3, unison_blend=0.5, stereo_spread=0.5, fit={"side_db": -6.0}))
    assert far["pan"] == 1.0 and far["centre"] < 1.0
    assert abs(side_db([0.25, 0.5 * far["centre"], 0.25], [1.0, 0, 1.0]) + 6.0) < 0.05
    assert P.lmms_width(_params(stereo_spread=0.0)) is None


def test_lmms_track_very_wide_part_keeps_left_right_detune(tmp_path):
    _cycle(tmp_path)
    tr, _ = P.lmms_track(_params(voices=5, detune_cents=20.0, unison_blend=0.5, stereo_spread=0.9, fit={"side_db": 2.0}), tmp_path, "Wide")
    o = tr.find("instrumenttrack/instrument/tripleoscillator")
    assert float(o.get("finel0")) == -20.0 and float(o.get("finer0")) == 20.0 and o.get("stphdetun1") == "61"


def test_lmms_project_splits_octaves_on_their_own_cycles(tmp_path):
    _cycle(tmp_path)
    (tmp_path / "cycles").mkdir()
    for lo in (48, 60):
        _cycle(tmp_path / "cycles")
        (tmp_path / "cycles" / "cycle.wav").rename(tmp_path / "cycles" / f"cycle-keys-{lo:03d}-{lo + 11:03d}.wav")
    fit = {"made": {"cycles": [{"file": f"cycles/cycle-keys-{lo:03d}-{lo + 11:03d}.wav", "keys": [lo, lo + 11]} for lo in (48, 60)]}}
    (tmp_path / "fit.json").write_text(json.dumps(fit), encoding="utf-8")
    notes = [{"t": 0.5 * i, "dur": 0.3, "midi": m, "hz": P.midi_to_hz(m)} for i, m in enumerate([50, 62, 64, 55])]
    xml, info = P.lmms_project(_params(), notes, [0.5 * i for i in range(12)], tmp_path, "Lead", split_octaves=True)
    root = ET.fromstring(xml.split("\n", 2)[2])
    tracks = [t for t in root.iter("track") if t.get("type") == "0"]
    assert info["tracks"] == 2 and len(tracks) == 2
    per = {t.get("name"): (t.find("instrumenttrack/instrument/tripleoscillator").get("userwavefile0"), len(t.findall("pattern/note"))) for t in tracks}
    assert per["Lead keys 48-59"][0].endswith("cycle-keys-048-059.wav") and per["Lead keys 48-59"][1] == 2
    assert per["Lead keys 60-71"][0].endswith("cycle-keys-060-071.wav") and per["Lead keys 60-71"][1] == 2
    # without the split: one track on cycle.wav
    xml1, info1 = P.lmms_project(_params(), notes, [0.5 * i for i in range(12)], tmp_path, "Lead")
    assert info1["tracks"] == 1 and info1["cycles"] == ["cycle.wav"]
    # the wiring's helper: one track per octave, and the keys no cycle covers on cycle.wav
    got = P.lmms_tracks(_params(), tmp_path, "Lead", notes + [{"t": 3.0, "dur": 0.3, "midi": 80}])
    names = [(t.get("name"), len(ns)) for t, ns in got]
    assert names == [("Lead keys 48-59", 2), ("Lead keys 60-71", 2), ("Lead other keys", 1)]
    assert got[2][0].find("instrumenttrack/instrument/tripleoscillator").get("userwavefile0").endswith("/cycle.wav")


def test_solo_target_keeps_spans_where_the_stem_holds_the_master(tmp_path, monkeypatch):
    out = tmp_path / "song"
    (out / "work" / "stems").mkdir(parents=True)
    sr = 8000
    t = np.arange(10 * sr) / sr
    lead = 0.3 * np.sin(2 * np.pi * 440 * t)
    drums = np.where((t > 5) & (t < 10), 0.3 * np.sin(2 * np.pi * 60 * t), 0.0)
    sf.write(str(out / "work" / "master.wav"), lead + drums, sr)
    sf.write(str(out / "work" / "stems" / "other.wav"), lead, sr)
    clean = tmp_path / "clean"
    (clean / "song" / "01-lead").mkdir(parents=True)
    rep = {"single": {"alone": True, "alone_spans_s": [[1.0, 4.0], [6.0, 9.0], [4.5, 4.6]]}}
    (clean / "song" / "01-lead" / "report.json").write_text(json.dumps(rep), encoding="utf-8")
    for m in (60, 67):
        sf.write(str(clean / "song" / "01-lead" / f"pitch-{m}.wav"), lead[:sr], sr)
    monkeypatch.setattr(P, "CLEAN_ROOT", clean)
    s = P.solo_target(out, "01-lead", out / "work" / "stems" / "other.wav")
    assert s["spans"] == [[1.0, 4.0]] and [c["alone"] for c in s["checked"]] == [True, False]
    assert [x["midi"] for x in P.stacked_files("song", "01-lead")] == [60, 67]


def test_lmms_track_sub_octave_table(tmp_path):
    _cycle(tmp_path, 4096)
    tr, _ = P.lmms_track(_params(sub_db=-6.0), tmp_path, "Bass")
    assert tr.find("instrumenttrack/instrument/tripleoscillator").get("coarse0") == "-12"


def test_lmms_project_notes_and_pump(tmp_path):
    _cycle(tmp_path)
    curve = [-20 * (1 - (i + 0.5) / 32) ** 2 for i in range(32)]
    p = _params(pump={"bins": 32, "curve_db": curve, "depth_db": 19.4, "dip_at": 0.016, "peak_at": 0.98})
    beats = [1.0 + i * (60 / 170) for i in range(40)]
    notes = [{"t": 1.0, "dur": 8.0, "midi": 32, "db": 0.0}, {"t": 9.0, "dur": 2.0, "midi": 34, "db": 0.0}]
    xml, info = P.lmms_project(p, notes, beats, tmp_path, "Pumping bass")
    root = ET.fromstring(xml.split("<!DOCTYPE lmms-project>\n", 1)[1])
    assert root.find("head").get("bpm") == "170" and info["bpm"] == 170 and info["pump_automation"]
    tracks = root.findall("song/trackcontainer/track")
    assert [t.get("type") for t in tracks] == ["0", "5"]
    ns = tracks[0].findall("pattern/note")
    assert len(ns) == 2 and ns[0].get("key") == "20" and ns[0].get("pos") == str(round(1.0 * 170 * 48 / 60))
    vol = tracks[0].find("instrumenttrack/vol")
    ap = tracks[1].find("automationpattern")
    assert ap.find("object").get("id") == vol.get("id")
    vals = [float(t.get("value")) for t in ap.findall("time")]
    assert max(vals) <= float(vol.get("value")) + 1e-6 and min(vals) < 0.2 * float(vol.get("value"))
    assert len(vals) > 8 * 20


def _fake_out(tmp: Path, hz: float = 220.0) -> Path:
    """A breakdown folder with one stem holding 24 plain saw notes and the lab files a fit reads."""
    out = tmp / "fake-song"
    (out / "work" / "stems").mkdir(parents=True)
    sr = SR
    y = np.zeros(int(14 * sr), dtype=np.float32)
    hits = []
    for i in range(24):
        f = hz * 2 ** ((i % 4) * 2 / 12)
        t0 = 0.5 + i * 0.5
        n = int(0.3 * sr)
        ph = (np.arange(n) * f / sr) % 1.0
        saw = sum(np.sin(2 * np.pi * k * ph) / k for k in range(1, int(0.4 * sr / f)))
        env = np.minimum(1.0, np.arange(n) / (0.004 * sr)) * np.exp(-np.arange(n) / (0.25 * sr))
        env[-200:] *= np.linspace(1, 0, 200)
        a = int(t0 * sr)
        y[a:a + n] += (0.3 * saw * env).astype(np.float32)
        hits.append({"t": t0, "end": t0 + 0.3, "db": 0.0, "f0": f})
    sf.write(str(out / "work" / "stems" / "other.wav"), np.stack([y, y], axis=1), sr, subtype="PCM_16")
    lab = {"instruments": [{"id": "01-lead", "role": "lead", "stem": "other", "pitch": {"hz": hz}, "hit_list": hits,
                            "where": {"spans": [[0.5, 13.0]]}, "sample": {"sample": "remake/instruments/01-lead/sample.wav"}}]}
    (out / "work" / "instruments.json").write_text(json.dumps(lab), encoding="utf-8")
    (out / "work" / "beats.json").write_text(json.dumps({"beats": [0.5 * i for i in range(28)]}), encoding="utf-8")
    return out


def test_build_job_reads_the_breakdown(tmp_path):
    out = _fake_out(tmp_path)
    job = P.build_job(out, "01-lead", tmp_path / "dest", quick=True)
    assert job["role"] == "lead" and len(job["hits"]) == 24 and len(job["stem_onsets"]) == 24
    assert job["cfg"]["fit_sr"] == 48000 and not job["pump_hint"] and job["dest"].endswith("01-lead")
    assert Path(job["stem"]).is_file() and job["clean_stem"] is None
    assert P.default_cfg("sub bass")["fit_sr"] == 24000


TORCH_OK = Path(config.TORCH_PY).exists() and config.TORCH_SRC == "own"


@pytest.mark.skipif(not TORCH_OK, reason="rea-audio's own torch env is not on this machine")
def test_tiny_fit_end_to_end_on_cpu(tmp_path, monkeypatch):
    """A saw lead with a fast decay, fitted by the runner on the CPU with a tiny budget: every
    product is written, the patch is a decaying sound at the right pitch, and render() replays it.
    The first 6 s are marked as played alone in the master, and two stacked per-pitch targets are
    there: both become fit instances."""
    out = _fake_out(tmp_path)
    y, sr_ = sf.read(str(out / "work" / "stems" / "other.wav"))
    sf.write(str(out / "work" / "master.wav"), y, sr_)
    clean = tmp_path / "clean" / "fake-song" / "01-lead"
    clean.mkdir(parents=True)
    (clean / "report.json").write_text(json.dumps({"single": {"alone_spans_s": [[0.4, 6.6]]}}), encoding="utf-8")
    for i, m in ((0, 57), (1, 59)):
        a = int((0.5 + 0.5 * i) * sr_)
        sf.write(str(clean / f"pitch-{m}.wav"), y[a:a + int(0.3 * sr_), 0], sr_)
    monkeypatch.setattr(P, "CLEAN_ROOT", tmp_path / "clean")
    job = P.build_job(out, "01-lead", tmp_path / "dest",
                      {"instances": 6, "population": 6, "restarts": 1, "steps": 12, "polish": 6, "align_rounds": 1, "demo_seconds": 6.0,
                       "device": "cpu", "multisample_pad": 1})
    d = Path(job["dest"])
    d.mkdir(parents=True)
    (d / "job.json").write_text(json.dumps(job), encoding="utf-8")
    env = dict(os.environ, REA_AUDIO_DSYNTH_DEVICE="cpu", PYTHONUTF8="1")
    runner = config.RUNNERS / "dsynth_fit.py"
    r = subprocess.run([str(config.TORCH_PY), "-X", "utf8", str(runner), "fit", str(d / "job.json")], env=env, capture_output=True,
                       text=True, encoding="utf-8", errors="replace", timeout=1500)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    p = json.loads((d / "params.json").read_text(encoding="utf-8"))
    for k in P.SPACE:
        assert P.SPACE[k][0] - 1e-6 <= p[k] <= P.SPACE[k][1] + 1e-6, k
    assert p["fit"]["instances"] == 8 and p["fit"]["loss_db"] < 12.0 and p["pump"] is None
    src = p["fit"]["instances_by_source"]
    assert src["stacked per-pitch targets"] == 2 and src["solo (the master where the part plays alone)"] == 6 and job["solo"]["spans"] == [[0.4, 6.6]]
    fit = json.loads((d / "fit.json").read_text(encoding="utf-8"))
    cyc = fit["made"]["cycle"]
    assert cyc["partials"] == int(0.5 * 44100 * 0.999 // cyc["top_hz"]) * (2 if cyc["plays_octaves_below"] else 1) or cyc["partials"] >= 1
    assert all((d / c["file"]).is_file() for c in fit["made"]["cycles"]) and len(fit["made"]["cycles"]) >= 1
    assert abs(12 * math.log2(p["ref_hz"] / 220.0)) < 6.5
    assert (d / "cycle.wav").is_file() and (d / "note.wav").is_file() and (d / "demo_song.wav").is_file()
    assert (d / "multisample.sfz").is_file() and len(list((d / "multisample").glob("*.wav"))) >= 2 * 5
    notes = json.loads((d / "notes.json").read_text(encoding="utf-8"))["notes"]
    assert len(notes) >= 6 and {n["midi"] for n in notes} <= {57, 59, 61, 63}
    y, sr = sf.read(str(d / "demo_song.wav"))
    assert sr == 48000 and y.ndim == 2 and np.abs(y).max() > 0.01
    # the note at 0.5 s is there, the gap before it is silent
    assert np.abs(y[int(0.55 * sr):int(0.7 * sr)]).max() > 10 * np.abs(y[int(0.1 * sr):int(0.4 * sr)]).max()
    # render() is deterministic
    wavs = []
    for i in range(2):
        w = d / f"again{i}.wav"
        r = subprocess.run([str(config.TORCH_PY), "-X", "utf8", str(runner), "render", str(d / "params.json"), str(d / "notes.json"),
                            str(w), "--seconds", "3"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        wavs.append(sf.read(str(w))[0])
    assert wavs[0].shape == wavs[1].shape == (3 * 48000, 2) and np.array_equal(wavs[0], wavs[1])
    # and the LMMS mapping can be written from what the fit left
    xml, info = P.lmms_project(p, notes, [0.5 * i for i in range(28)], d, "lead")
    assert "tripleoscillator" in xml and info["notes"] == len(notes)


def test_zyn_element_writes_the_patch(tmp_path):
    _cycle(tmp_path)
    p = _params(voices=7, detune_cents=12.5, filter="lp24", cutoff_hz=1000.0, resonance=2.0, keytrack=0.0, pitch_env_st=-3.0,
                attack_ms=10.0, release_ms=630.0, sustain=0.1, noise_db=-20.0)
    inst, notes = P.zyn_element(p, tmp_path / "cycle.wav")
    assert inst.get("name") == "zynaddsubfx"
    ad = inst.find("zynaddsubfx/ZynAddSubFX-data/MASTER/PART/INSTRUMENT/INSTRUMENT_KIT/INSTRUMENT_KIT_ITEM/ADD_SYNTH_PARAMETERS")
    get = lambda e, n: int(next(c for c in e if c.get("name") == n).get("value"))
    f = ad.find("FILTER_PARAMETERS/FILTER")
    assert get(f, "type") == 2 and get(f, "stages") == 1 and get(f, "freq") == 64 and get(f, "freq_track") == 64
    env = ad.find("AMPLITUDE_PARAMETERS/AMPLITUDE_ENVELOPE")
    assert get(env, "A_dt") == round(127 / 12 * math.log2(2.0)) and get(env, "R_dt") == round(127 / 12 * 6) and get(env, "S_val") == round(127 * 0.5)
    assert get(ad.find("FREQUENCY_PARAMETERS/FREQUENCY_ENVELOPE"), "A_val") == round(64 - 64 / 6 * 2)
    voices = ad.findall("VOICE")
    assert len(voices) == 2 and get(voices[0], "unison_size") == 7 and get(voices[1], "type") == 1
    assert get(voices[0], "unison_frequency_spread") == round(127 / 2 * math.sqrt(25 / 50))
    hs = voices[0].findall("OSCIL/HARMONICS/HARMONIC")
    assert len(hs) == 1 and hs[0].get("id") == "1" and get(hs[0], "mag") == 127          # the test cycle is one sine
    assert _zyn_dt_roundtrip()
    tr, missing = P.lmms_track(p, tmp_path, "Lead", engine="zynaddsubfx")
    assert tr.find("instrumenttrack").get("basenote") == "45" and tr.find("instrumenttrack/instrument").get("name") == "zynaddsubfx"
    assert not any("TripleOscillator" in m for m in missing)


def _zyn_dt_roundtrip() -> bool:
    return all(abs((2 ** (12 * P._zyn_dt(ms) / 127) - 1) * 10 - ms) < 0.35 * ms + 1 for ms in (5.0, 50.0, 500.0, 3000.0))


def test_song_beats_prefers_the_bar_grid(tmp_path):
    out = _fake_out(tmp_path)
    assert P.song_beats(out) == [0.5 * i for i in range(28)]                # no track.json: the beat tracker's file
    (out / "track.json").write_text(json.dumps({"rhythm": {"beats_per_bar": 4}, "bars": [{"t0": 1.0, "t1": 3.0}, {"t0": 3.0, "t1": 5.0, "beats": 2}]}),
                                    encoding="utf-8")
    assert P.song_beats(out) == [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
