"""Instruments: synth patches recovered from their own renders, and a synthetic kit inventoried,
cut and rebuilt. Plumbing on known-by-construction audio, not accuracy claims on records."""

import json

import numpy as np
import pytest
from conftest import needs_ffmpeg

from rea_audio import instruments, synth
from rea_audio.util import write_wav

SR = 44100


@pytest.fixture(autouse=True)
def _small_budget(monkeypatch):
    """Plumbing tests fit with a third of the renders a real run uses (two search runs of 200)."""
    monkeypatch.setattr(instruments, "FIT_BUDGET", 400)

KICK = {"type": "kick", "pitch_start_hz": 300.0, "pitch_end_hz": 52.0, "sweep_ms": 45.0, "hold_ms": 120.0,
        "decay_ms": 250.0, "drive_db": 12.0, "lowpass_hz": 8000.0, "click_db": -24.0, "length_ms": 450}
CLAP = {"type": "clap", "bursts": 4, "spacing_ms": 9.0, "noise_hz": 1400.0, "noise_width_oct": 1.5,
        "tail_decay_ms": 250.0, "drive_db": 2.0, "length_ms": 350}
HAT = {"type": "hat", "highpass_hz": 7000.0, "lowpass_hz": 16000.0, "attack_ms": 0.5, "decay_ms": 60.0,
       "metal_db": -30.0, "length_ms": 150}
SUPERSAW = {"type": "tonal", "f0_hz": 220.0, "wave": 0, "voices": 7, "detune_cents": 25.0, "cutoff_hz": 5000.0,
            "attack_ms": 10.0, "decay_ms": 400.0, "sustain": 0.6, "release_ms": 80.0, "drive_db": 0.0,
            "glide_st": 0.0, "glide_ms": 20.0, "length_ms": 800}


def test_render_is_deterministic_and_normalised():
    for p in (KICK, CLAP, HAT, SUPERSAW):
        a, b = synth.render(p, SR), synth.render(p, SR)
        assert np.array_equal(a, b)
        assert 0.85 < np.abs(a).max() <= 0.9 + 1e-6
        assert len(a) == int(p["length_ms"] / 1000 * SR)


def test_distance_is_zero_on_itself_and_grows_with_pitch_error():
    y = synth.render(KICK, 22050)
    assert synth.score(y, y, 22050) > 0.999
    off = synth.render({**KICK, "pitch_end_hz": 52.0 * 0.85}, 22050)
    assert synth.score(y, off, 22050) < 0.95


def test_kick_fit_recovers_tail_pitch_and_sweep():
    """Render a known kick, then measure + fit it as the pipeline does: end pitch +-5%, sweep +-25%."""
    y = synth.render(KICK, SR, seed=1)          # the fitter renders its noise with seed 0: not the same click
    res = instruments.recreate(y, SR, "kick")
    p = res["patch"]
    assert abs(p["pitch_end_hz"] / KICK["pitch_end_hz"] - 1) <= 0.05, p
    assert abs(p["sweep_ms"] / KICK["sweep_ms"] - 1) <= 0.25, p
    assert res["match"] >= 0.85, res
    assert res["evals"] <= instruments.FIT_BUDGET


def test_clap_bursts_are_counted_and_fitted():
    y = synth.render(CLAP, SR, seed=1)
    assert 3 <= instruments.clap_bursts(y, SR) <= 5
    res = instruments.recreate(y, SR, "clap", extra_init={"bursts": instruments.clap_bursts(y, SR)})
    assert res["match"] >= 0.85, res
    assert 3 <= res["patch"]["bursts"] <= 5


def test_supersaw_pitch_and_fit():
    y = synth.render(SUPERSAW, SR)
    f0 = instruments.sample_pitch(y, SR)
    assert abs(f0 / 220.0 - 1) < 0.02
    res = instruments.recreate(y, SR, "tonal", f0=f0)
    assert res["match"] >= 0.85, res
    assert res["patch"]["wave_name"] == "saw"
    assert res["patch"]["voices"] >= 3          # a stack, not a single oscillator


def test_tonal_without_pitch_is_skipped_not_guessed():
    y = synth.render(CLAP, SR)
    assert "skipped" in instruments.recreate(y, SR, "tonal", f0=None)


def test_how_to_and_describe_speak_units():
    res = instruments.recreate(synth.render(KICK, SR), SR, "kick", budget=40)
    txt = instruments.how_to(res["patch"])
    assert "Hz" in txt and "ms" in txt and "drive" in txt
    knobs = synth.describe(res["patch"])
    assert any(k.startswith("pitch_end_hz:") and "Hz" in k for k in knobs)


def test_trim_cuts_at_the_next_hit_or_where_the_hit_dies():
    one = synth.render(KICK, SR)                 # 450 ms, -40 dB at 370 ms
    y = np.zeros(int(0.9 * SR), np.float32)
    y[: len(one)] += one
    t = instruments._trim(y, SR)                 # alone: cut where it falls 45 dB under its peak
    assert 0.37 * SR < len(t) <= 0.46 * SR
    y[int(0.3 * SR): int(0.3 * SR) + len(one)] += one
    assert 0.28 * SR < len(instruments._trim(y, SR)) < 0.31 * SR             # the next hit starts at 300 ms
    assert len(instruments._trim(y, SR, new_hit_after_ms=400)) > 0.45 * SR  # not where the hit may still be swelling


def _song(scratch, bars=8, bpm=120.0):
    """Drums stem: kick on 1 and 3, clap on 2 and 4, hats on the off-beats; 'other' stem: a saw
    pluck on every beat (A3). A track dict with just what the inventory reads."""
    beat = 60.0 / bpm
    n = int((bars * 4 * beat + 1.0) * SR)
    drums, other = np.zeros(n, np.float32), np.zeros(n, np.float32)
    kick, clap, hat = synth.render(KICK, SR), synth.render(CLAP, SR) * 0.6, synth.render(HAT, SR) * 0.35
    pluck = synth.render({**SUPERSAW, "voices": 1, "attack_ms": 2.0, "decay_ms": 150.0, "sustain": 0.0,
                          "length_ms": 300}, SR) * 0.5
    truth = {"kick": [], "clap": [], "hat": []}
    for b in range(bars * 4):
        t = 0.5 + b * beat
        a = int(t * SR)
        if b % 2 == 0:
            drums[a:a + len(kick)] += kick
            truth["kick"].append(t)
        else:
            drums[a:a + len(clap)] += clap
            truth["clap"].append(t)
        h = int((t + beat / 2) * SR)
        drums[h:h + len(hat)] += hat
        truth["hat"].append(t + beat / 2)
        other[a:a + len(pluck)] += pluck
    out = scratch / "song"
    write_wav(out / "work" / "stems" / "drums.wav", drums)
    write_wav(out / "work" / "stems" / "other.wav", other)
    write_wav(out / "work" / "master.wav", drums + other)
    dur = n / SR
    track = {"kind": "song", "source": {"path": "synthetic.wav", "duration": dur},
             "rhythm": {"bpm": bpm, "beats": [0.5 + i * beat for i in range(bars * 4)]},
             "sections": [{"id": "sec_01", "label": "intro", "start": 0.0, "end": dur / 2},
                          {"id": "sec_02", "label": "drop", "start": dur / 2, "end": dur}],
             "stems": {"files": {"drums": "work/stems/drums.wav", "other": "work/stems/other.wav"},
                       "presence": {"drums": {"share_db": -3.0, "bars_on": 1.0}, "other": {"share_db": -6.0, "bars_on": 1.0}}},
             "_notes": {"drums": []}, "sound": {}}
    return out, track, truth


@needs_ffmpeg
def test_inventory_kit_and_outputs_on_a_synthetic_song(scratch):
    out, track, truth = _song(scratch)
    res = instruments.analyse(out, track, force=True)
    roles = {i["role"]: i for i in res["instruments"]}
    assert {"kick", "snare-clap", "hat"} <= set(roles), [(i["role"], i["hits"]) for i in res["instruments"]]
    assert abs(roles["kick"]["hits"] - len(truth["kick"])) <= 2
    assert abs(roles["snare-clap"]["hits"] - len(truth["clap"])) <= 2
    assert abs(roles["hat"]["hits"] - len(truth["hat"])) <= 4
    assert roles["snare-clap"]["label"].startswith("clap")
    # drums replay one recording: the sample is a median of aligned hits, and it sounds like the source
    k = roles["kick"]
    assert k["sample"]["from"].startswith("median of")
    import soundfile as sf
    smp, sr = sf.read(str(out / k["sample"]["sample"]))
    assert sr == SR and 0.2 < len(smp) / SR < 1.1 and np.abs(smp).max() > 0.5
    # up to the hat that always follows 250 ms later (a locked pattern a median cannot remove)
    on = int(np.argmax(np.abs(smp) > 0.05))
    assert on < int(0.004 * SR)                 # ~2 ms of pre-roll, no more
    assert synth.score(synth.render(KICK, SR)[: int(0.22 * SR)], smp[on: on + int(0.22 * SR)], SR) > 0.85
    assert abs(k["pitch"]["hz"] / KICK["pitch_end_hz"] - 1) < 0.06 and k["pitch"]["note"] == "G#1"
    assert k["recreation"]["match"] >= 0.75
    # the pluck in 'other' is pitched A3
    tonal = [i for i in res["instruments"] if i["stem"] == "other"]
    assert tonal and tonal[0]["pitch"]["note"] == "A3"
    # where it plays
    assert k["where"]["first"] == pytest.approx(truth["kick"][0], abs=0.06)
    assert {s["id"] for s in k["where"]["sections"]} == {"sec_01", "sec_02"}
    # files
    w = instruments.write(track, out)
    d = out / instruments.DIR
    sfz = (d / "kit.sfz").read_text(encoding="utf-8")
    assert "key=36" in sfz and "key=39" in sfz and "key=42" in sfz
    assert (d / "README.txt").read_text(encoding="utf-8").count("~") >= 3
    man = json.loads((d / "instruments.json").read_text(encoding="utf-8"))
    assert man["n"] == res["n"] == w["n"]
    for i in man["instruments"]:
        assert (out / i["sample"]["sample"]).exists() and (out / i["sample"]["best_hit"]).exists()
        if i["recreation"].get("patch"):
            pj = json.loads((out / i["sample"]["patch"]).read_text(encoding="utf-8"))
            assert pj["type"] == i["recreation"]["patch"]["type"] and 0 <= pj["match"] <= 1
            assert (out / i["sample"]["recreated"]).exists()
    assert (d / tonal[0]["id"] / "instrument.sfz").exists()
    s = track["instruments"]
    assert s["n"] == res["n"] and all({"id", "role", "hits", "match", "sample"} <= set(x) for x in s["list"])
    # cached: a second call does not redo the work
    assert instruments.analyse(out, track)["seconds"] == res["seconds"]


def test_attach_never_raises(tmp_path):
    t = {"kind": "song", "stems": {"files": {"drums": "missing.wav"}, "presence": {}}}
    instruments.attach(t, tmp_path / "nothing")
    assert t["instruments"]["n"] == 0


# ------------------------------------------------------------------ dedupe, DC / clip guard, inharmonic

@needs_ffmpeg
def test_one_sound_in_two_stems_is_one_instrument_and_an_offset_stem_is_empty(scratch):
    """The same pluck written into 'other' and (quieter) 'piano', as separation smears one synth over
    two bins -> one instrument measured on both; a 'vocals' stem that is only a DC offset -> dropped."""
    out, track, truth = _song(scratch)
    other, _ = __import__("soundfile").read(str(out / "work" / "stems" / "other.wav"))
    write_wav(out / "work" / "stems" / "piano.wav", (other * 0.5).astype(np.float32))
    rng = np.random.default_rng(3)
    write_wav(out / "work" / "stems" / "vocals.wav", (0.03 + 1e-5 * rng.standard_normal(len(other))).astype(np.float32))
    track["stems"]["files"].update({"piano": "work/stems/piano.wav", "vocals": "work/stems/vocals.wav"})
    track["stems"]["presence"].update({"piano": {"share_db": -12.0, "bars_on": 1.0}, "vocals": {"share_db": -25.0, "bars_on": 1.0}})
    res = instruments.analyse(out, track, force=True)
    tonal = [i for i in res["instruments"] if i["stem"] in ("other", "piano")]
    assert len(tonal) == 1, [(i["stem"], i["role"], i["hits"]) for i in res["instruments"]]
    t = tonal[0]
    assert t["stems"] == ["other", "piano"] and "spread it across" in t["why"] and "summed" in t["measured_on"]
    assert abs(t["hits"] - len(truth["kick"]) - len(truth["clap"])) <= 2          # one pluck per beat, not two
    assert any(p["merged"] and p["coincide"] >= 0.9 for p in res["dedupe"])
    assert not any(i["stem"] == "vocals" for i in res["instruments"])
    gone = [x for x in res["dropped"] if x["stem"] == "vocals"]
    assert gone and "empty" in gone[0]["why"] and "DC offset" in gone[0]["why"]
    # exported samples peak at -1 dBFS and carry no offset
    import soundfile as sf
    for i in res["instruments"]:
        y, _ = sf.read(str(out / i["sample"]["sample"]))
        assert abs(np.abs(y).max() - 10 ** (-1 / 20)) < 0.01
        assert i["sample"]["sanity"]["dc_share"] < 0.1 and i["sample"]["sanity"]["reject"] is None


def _hits_track(hits: list[np.ndarray], gap=0.5, dc=0.0):
    y = np.full(int((len(hits) * gap + 1.0) * SR), dc, np.float64)
    ts = []
    for k, h in enumerate(hits):
        a = int((0.3 + k * gap) * SR)
        y[a:a + len(h)] += h
        ts.append(0.3 + k * gap)
    return y, ts


def test_dc_and_clipping_never_make_hits_one_recording():
    rng = np.random.default_rng(0)
    t = np.arange(int(0.3 * SR)) / SR
    env = np.exp(-t / 0.15)
    # (a) different tones, each clipped into a square, on a big DC offset: alike only through the offset
    diff = [np.clip(20 * np.sin(2 * np.pi * rng.uniform(80, 900) * t + rng.uniform(0, 6)), -1, 1) * env * 0.5 for _ in range(12)]
    y, ts = _hits_track(diff, dc=0.4)
    w = [y[int(x * SR): int(x * SR) + int(0.2 * SR)] for x in ts[:2]]
    assert w[0] @ w[1] / np.linalg.norm(w[0]) / np.linalg.norm(w[1]) > 0.6   # the trap: raw, the offset makes them 'match'
    ex = instruments.extract(y, ts, np.ones(len(ts)), 0.3)
    assert not ex["same_recording"] and "same recording" not in ex["how"].replace("no 3 replay the same recording", "")
    # (b) one clipped square replayed: alike, but the likeness is the clipper's flat tops -> not 'one recording'
    sq = np.clip(30 * np.sin(2 * np.pi * 110 * t), -1, 1) * 0.8
    y, ts = _hits_track([sq] * 12)
    ex = instruments.extract(y, ts, np.ones(len(ts)), 0.3)
    assert ex["flat_top"] > instruments.FLAT_TOP_MAX and not ex["same_recording"] and "NOT proof" in ex["how"]
    # (c) a clean replayed one-shot still IS one recording (the guard is not a blanket refusal)
    kick = synth.render(KICK, SR)[: int(0.3 * SR)].astype(np.float64)
    y, ts = _hits_track([kick] * 12, dc=0.4)
    ex = instruments.extract(instruments._hp(y, SR), ts, np.ones(len(ts)), 0.3)
    assert ex["same_recording"] and ex["how"].startswith("median of")


def test_sanity_rejects_offsets_and_clipped_blocks_but_passes_a_kick():
    rng = np.random.default_rng(1)
    dc = 0.8 + 1e-3 * rng.standard_normal(SR // 3)
    assert "DC" in (instruments.sanity(dc, SR)["reject"] or "")
    block = np.sign(np.sin(2 * np.pi * 50 * np.arange(SR // 3) / SR))
    assert instruments.sanity(block, SR)["reject"]
    ok = instruments.sanity(synth.render(KICK, SR), SR)
    assert ok["reject"] is None and not ok["flags"]


def test_inharmonic_bell_is_rebuilt_from_its_partials():
    """Two partials at a non-whole-number ratio (a bell / cowbell), no stable pitch: the partials are
    measured within 3%, a partials / FM patch is fitted, and the recipe says metal-like."""
    t = np.arange(int(0.8 * SR)) / SR
    y = np.sin(2 * np.pi * 540 * t) * np.exp(-t / 0.15) + 0.5 * np.sin(2 * np.pi * 845 * t + 1) * np.exp(-t / 0.08)
    y = (y / np.abs(y).max() * 0.9).astype(np.float32)
    res = instruments.recreate(y, SR, "tonal", f0=None)
    assert "skipped" not in res, res
    got = sorted(p["hz"] for p in res["partials"][:2])
    assert abs(got[0] / 540 - 1) < 0.03 and abs(got[1] / 845 - 1) < 0.03, res["partials"]
    p = res["patch"]
    assert p["type"] in ("partials", "fm") and res["alternative"]["type"] in ("partials", "fm")
    if p["type"] == "partials":
        assert abs(sorted([p["f1_hz"], p["f2_hz"]])[0] / 540 - 1) < 0.03 and abs(sorted([p["f1_hz"], p["f2_hz"]])[1] / 845 - 1) < 0.03
    assert res["match"] >= 0.8, res["match"]
    txt = instruments.how_to(p)
    assert "Hz" in txt and ("metal" in txt) and "FL" in txt
    r = synth.render(p, SR)
    assert np.abs(r).max() > 0.5 and synth.describe(p)


def test_bass_low_end_names_kick_bass_and_pumping_bass_from_evidence():
    s = {"f0": 55.0, "density": 0.7, "peak_pos": 0.3, "dur": 0.3}
    role, label, why = instruments.name_role("bass", s, {"on_beat": 0.9, "drop_share": 0.8, "drop_st": 7.0, "drop_n": 30})
    assert role == "kick-bass" and "distorted" in label and "on the beat" in why
    pump = {"where": "chorus sec_03", "pump_db": 18.0, "dip_at": 0.0, "peak_at": 0.88}
    role, label, why = instruments.name_role("bass", s, {"on_beat": 0.2, "drop_share": 0.0, "drop_st": 0.5, "drop_n": 20,
                                                         "pump": pump})
    assert role == "reverse bass" and "dips 18 dB" in why and "20%" in why
    role, _, _ = instruments.name_role("bass", s, {"on_beat": 0.2, "drop_share": 0.1, "drop_st": 0.0, "drop_n": 20})
    assert role == "bass"


# ------------------------------------------------- richer models, wavetable, hybrid, multisample, refresh

def _cycle_sound(f0, harm, seconds=0.5, sr=SR, decay=None):
    """A steady tone from a harmonic recipe [(harmonic number, level, phase)], optionally fading."""
    t = np.arange(int(seconds * sr)) / sr
    y = sum(a * np.cos(2 * np.pi * h * f0 * t + ph) for h, a, ph in harm)
    y *= np.clip(t / 0.005, 0, 1) * np.clip((seconds - t) / 0.01, 0, 1) * (np.exp(-t / decay) if decay else 1.0)
    return (y / np.abs(y).max() * 0.9).astype(np.float32)


RECIPE = [(1, 1.0, 0.3), (2, 0.5, 1.1), (3, 0.8, -0.7), (5, 0.25, 2.0), (8, 0.1, 0.4)]


def test_old_patches_render_unchanged_by_the_new_knobs():
    """Every knob added later is neutral at its default: a first-version patch.json still renders the
    sound it was fitted as."""
    for p in (KICK, CLAP, HAT):
        full = {**synth.DEFAULTS[p["type"]], **p}
        assert np.array_equal(synth.render(p, SR), synth.render(full, SR))
    k = synth.render(KICK, SR)
    assert not np.allclose(k, synth.render({**KICK, "punch_st": 7.0, "punch_ms": 150.0}, SR))
    assert not np.allclose(k, synth.render({**KICK, "shape": 2, "drive_db": 20.0}, SR))


def test_wavetable_measures_the_cycle_and_plays_it_back():
    y = _cycle_sound(196.0, RECIPE)
    wt = synth.extract_wavetable(y, SR, 199.0)             # the pitch handed in is 1.5% off
    assert abs(wt["f0_hz"] / 196.0 - 1) < 0.003 and wt["harmonic_share"] > 0.95 and not wt.get("sub_octave")
    db = wt["harmonics_db"]
    for h, a, _ in RECIPE:
        assert abs(db[h - 1] - 20 * np.log10(a)) < 1.0, (h, db[:8])
    assert db[3] < -40 and db[5] < -40                      # harmonics that are not there stay off
    assert len(wt["frames_db"]) >= 2 and len(wt["frames_db"]) == len(wt["frame_times_ms"])
    cyc = synth.wavetable_cycle(wt)
    assert cyc.shape == (synth.WT_SIZE,) and abs(np.abs(cyc).max() - 0.9) < 1e-3
    assert synth.wavetable_cycle(wt, all_frames=True).shape == (synth.WT_SIZE * len(wt["frames_db"]),)
    # the exported cycle IS the waveform: tiled at the note's period it matches the sound
    patch = {"type": "tonal", "f0_hz": wt["f0_hz"], "wave": 3, "wavetable": wt, "voices": 1, "cutoff_hz": 16000.0,
             "attack_ms": 5.0, "decay_ms": 100.0, "sustain": 1.0, "release_ms": 10.0, "length_ms": 500}
    assert synth.score(y, synth.render(patch, SR), SR) > 0.95


def test_wavetable_names_the_textbook_wave_and_finds_a_sub_octave():
    base = {"type": "tonal", "f0_hz": 220.0, "voices": 1, "cutoff_hz": 16000.0, "attack_ms": 2.0, "decay_ms": 100.0,
            "sustain": 1.0, "release_ms": 5.0, "length_ms": 400}
    assert synth.wavetable_shape(synth.extract_wavetable(synth.render({**base, "wave": 1}, SR), SR, 220.0))["like"] == "square"
    assert synth.wavetable_shape(synth.extract_wavetable(synth.render({**base, "wave": 0}, SR), SR, 220.0))["like"] == "saw"
    # a tone an octave below, read an octave high: the odd harmonics of f0 / 2 give it away
    y = _cycle_sound(110.0, [(1, 0.5, 0.0), (2, 1.0, 0.5), (3, 0.4, 1.0), (4, 0.6, 0.2)])
    wt = synth.extract_wavetable(y, SR, 220.0)
    assert wt["sub_octave"] and abs(wt["f0_hz"] / 110.0 - 1) < 0.01


def test_pitched_sound_is_rebuilt_as_its_wavetable_with_a_knob_recipe_beside_it():
    y = _cycle_sound(196.0, RECIPE, seconds=0.45, decay=0.25)
    res = instruments.recreate(y, SR, "tonal", f0=196.0)
    p = res["patch"]
    assert p["wave_name"] == "wavetable" and res["wavetable"]["used"] and res["match"] >= 0.88, (p["wave_name"], res["match"])
    alt = res["alternative"]
    assert alt["patch"]["wave_name"] in ("saw", "square", "sine") and alt["match"] <= res["match"]
    assert res["evals"] <= instruments.FIT_BUDGET
    txt = instruments.how_to(p)
    assert "wavetable.wav" in txt and "Vital" in txt
    assert np.abs(synth.render(p, SR)).max() > 0.5                      # the patch carries its own table


def test_two_stage_kick_with_a_swelling_tail_is_fitted():
    hard = {**KICK, "punch_st": 9.0, "punch_ms": 160.0, "shape": 1, "drive_db": 18.0, "click_db": -12.0, "click_ms": 5.0,
            "air_db": -30.0, "length_ms": 400}
    y = synth.render(hard, SR, seed=1)
    res = instruments.recreate(y, SR, "kick")
    p = res["patch"]
    assert abs(p["pitch_end_hz"] / hard["pitch_end_hz"] - 1) <= 0.05, p
    assert res.get("match_synth", res["match"]) >= 0.78, res["match"]      # the synth alone, 400 renders
    txt = instruments.how_to(p)
    assert "Hz" in txt and "drive" in txt and ("clipper" in txt or "wavefolder" in txt)


def test_tuned_snare_body_is_found():
    sn = {"type": "snare", "body_hz": 205.0, "body_decay_ms": 90.0, "body2_ratio": 1.6, "body2_db": -8.0, "noise_hz": 4000.0,
          "noise_width_oct": 2.5, "noise_decay_ms": 160.0, "body_db": 3.0, "snap_db": -6.0, "drive_db": 2.0, "length_ms": 260}
    y = synth.render(sn, SR, seed=1)
    init = instruments.snare_init(y.astype(np.float64), SR)
    assert abs(init["body_hz"] / 205.0 - 1) < 0.06, init
    res = instruments.recreate(y, SR, "snare")
    assert abs(res["patch"]["body_hz"] / 205.0 - 1) < 0.08 and res["match"] >= 0.8, res


def test_every_search_method_keeps_the_budget_and_finds_the_kick():
    """The default (two independent sparse runs), one long run and CMA-ES: none may render more than
    its budget, and each gets a known kick close from a rough start. Which one is closest on real
    sounds is measured by scripts/eval_recreation.py --search, not asserted here."""
    y = synth.render({**KICK, "punch_st": 6.0, "punch_ms": 120.0}, 22050, seed=1).astype(np.float64)
    y /= np.abs(y).max()
    init = {"pitch_end_hz": 50.0, "pitch_start_hz": 200.0}
    for method in ("restarts", "es", "cma"):
        res = synth.fit(y, 22050, "kick", init=init, budget=400, method=method)
        assert res["evals"] <= 400 and res["match"] >= 0.8, (method, res["match"], res["evals"])
    assert synth.fit(y, 22050, "kick", init=init, budget=40)["evals"] <= 40


def test_onset_finds_the_attack_behind_pre_roll_and_on_top_of_a_held_tone():
    rng = np.random.default_rng(0)
    kick = synth.render(KICK, SR).astype(np.float64)
    pre = int(0.04 * SR)
    y = np.concatenate([1e-3 * rng.standard_normal(pre), kick])               # 40 ms of quiet bleed first
    assert abs(synth.onset(y, SR) - pre) <= int(0.003 * SR)
    t = np.arange(pre + len(kick)) / SR
    held = 0.6 * np.sin(2 * np.pi * 50 * t)                                    # as loud as the hit, from sample 0
    y2 = held + np.concatenate([np.zeros(pre), kick])
    assert abs(synth.onset(y2, SR) - pre) <= int(0.006 * SR)
    assert synth.onset(kick, SR) <= int(0.003 * SR)                            # a clean one-shot starts at once
    res = instruments.recreate(y.astype(np.float32), SR, "kick", budget=120)
    assert 34 <= res["onset_ms"] <= 41 and res["background_ignored"]
    assert abs(res["patch"]["pitch_end_hz"] / KICK["pitch_end_hz"] - 1) <= 0.07


def test_bleed_under_a_clean_note_is_not_rebuilt_as_a_noise_layer():
    """A held note cut from a busy stem: 40 ms of the stem's background before it, the same background
    under it, and the note let go 150 ms before the cut ends. The patch must be the note (no noise
    layer painted in to match the bleed; it stops where the note stops), with the background measured
    and set aside."""
    rng = np.random.default_rng(4)
    note = _cycle_sound(330.0, RECIPE, seconds=0.2).astype(np.float64)
    pre = int(0.04 * SR)
    y = np.zeros(pre + len(note) + int(0.15 * SR))
    y[pre: pre + len(note)] = note
    from scipy.signal import butter, sosfilt
    y += 0.05 * sosfilt(butter(2, 1500.0, btype="low", fs=SR, output="sos"), rng.standard_normal(len(y)))   # ~-25 dB bleed
    res = instruments.recreate(y.astype(np.float32), SR, "tonal", f0=330.0)
    p = res["patch"]
    assert res["background_ignored"] and 34 <= res["onset_ms"] <= 42, res["onset_ms"]
    assert p["noise_db"] <= -30, p["noise_db"]
    r = synth.render(p, SR).astype(np.float64)            # the note stops in the rebuild too (gate or decay)
    lvl = lambda a, b: 10 * np.log10(np.mean(r[int(a * SR): int(b * SR)] ** 2) + 1e-12)   # noqa: E731
    assert lvl(0.06, 0.18) - lvl(0.27, 0.34) >= 12, (lvl(0.06, 0.18), lvl(0.27, 0.34), p)
    assert abs(p["f0_hz"] / 330.0 - 1) < 0.01 and res["match"] >= 0.6, (p["f0_hz"], res["match"])


def test_hybrid_keeps_the_real_transient_and_lines_the_body_up():
    t = np.arange(int(0.3 * SR)) / SR
    rng = np.random.default_rng(1)
    body = np.sin(2 * np.pi * 60 * t) * np.exp(-t / 0.12)
    target = body + 0.8 * rng.standard_normal(len(t)) * np.exp(-t / 0.004)    # a noise transient the synth lacks
    lag = int(0.003 * SR)
    synth_body = 0.5 * np.concatenate([np.zeros(lag), body[:-lag]])            # 3 ms late and 6 dB down
    hyb, info = synth.hybridize(target, synth_body, SR)
    assert np.allclose(hyb[: int(0.02 * SR)], target[: int(0.02 * SR)])        # the first 20 ms ARE the sample
    assert abs(info["lag_ms"] - 3.0) < 0.3 and abs(info["gain_db"] - 6.0) < 0.5 and info["join_r"] > 0.95
    a = int(0.03 * SR)
    assert np.corrcoef(hyb[a:], target[a:])[0, 1] > 0.99                       # no cancelled or doubled join


def test_multisample_is_five_pitches_on_adjoining_keys():
    ms = instruments.multisample({**SUPERSAW, "note": "A3"}, hit_f0=[110.0] * 5 + [220.0] * 10 + [440.0] * 5)
    assert len(ms) == 5 and ms[0]["lokey"] == 0 and ms[-1]["hikey"] == 127
    assert all(a["hikey"] + 1 == b["lokey"] for a, b in zip(ms, ms[1:]))
    assert ms[0]["midi"] <= 46 and ms[-1]["midi"] >= 68                        # spans the notes it plays
    assert all(m["audio"].ndim == 2 and m["audio"].shape[1] == 2 for m in ms)  # a unison stack comes out stereo
    mid = ms[2]
    f = instruments.sample_pitch(mid["audio"].mean(axis=1), SR)
    assert abs(1200 * np.log2(f / (440.0 * 2 ** ((mid["midi"] - 69) / 12)))) < 30
    dr = instruments.multisample(KICK, center_midi=32)
    assert [d["midi"] for d in dr] == [28, 30, 32, 34, 36]
    assert synth.transpose(KICK, 12)["pitch_end_hz"] == pytest.approx(KICK["pitch_end_hz"] * 2)
    assert instruments.multisample({"type": "riser", **synth.DEFAULTS["riser"]}) == []


def test_rebuild_one_writes_the_instrument_folder(scratch):
    y = _cycle_sound(196.0, RECIPE, seconds=0.4, decay=0.2)
    inst = {"id": "01-lead", "role": "lead", "label": "lead~", "pitch": {"hz": 196.0, "note": "G3", "midi": 55},
            "hit_list": [{"t": 0.0, "f0": 196.0}, {"t": 1.0, "f0": 392.0}]}
    d = scratch / "inst" / "01-lead"
    rec = instruments.rebuild_one(inst, y, SR, d, budget=200)
    files = rec.pop("_files")
    assert rec.pop("_pitch") is None and not any(k.startswith("_") for k in rec)
    json.dumps(rec)                                                            # what is stored is plain JSON
    for name in ("recreated.wav", "patch.json", "wavetable.wav", "multisample.sfz"):
        assert (d / name).is_file(), name
    assert files["wavetable"].endswith("01-lead/wavetable.wav") and files["recreated"].startswith(instruments.DIR)
    import soundfile as sf
    cyc, sr = sf.read(str(d / "wavetable.wav"))
    assert len(cyc) == synth.WT_SIZE and sr == SR
    pj = json.loads((d / "patch.json").read_text(encoding="utf-8"))
    assert pj["how_to"] and pj["multisample"]["notes"] and len(list((d / "multisample").glob("*.wav"))) == len(pj["multisample"]["notes"])
    sfz = (d / "multisample.sfz").read_text(encoding="utf-8")
    assert sfz.count("<region>") == len(pj["multisample"]["notes"]) and "pitch_keycenter=" in sfz
    # a voice is extraction only, and an earlier rebuild's files do not linger
    (d / "transient.wav").write_bytes(b"stale")
    voc = instruments.rebuild_one({**inst, "role": "vocal", "label": "vocal~"}, y, SR, d)
    assert "skipped" in voc and not (d / "recreated.wav").exists() and not (d / "transient.wav").exists()
    assert not (d / "multisample").exists()


@needs_ffmpeg
def test_refresh_rebuilds_patches_and_leaves_the_inventory_alone(scratch):
    out, track, _ = _song(scratch, bars=4)
    res = instruments.analyse(out, track, force=True)
    assert res["recreation_version"] == instruments.RECREATION_VERSION
    cache = out / "work" / "instruments.json"
    old = json.loads(cache.read_text(encoding="utf-8"))
    old["recreation_version"] = 1
    for i in old["instruments"]:                      # as an older run left it
        i["recreation"] = {"patch": {"type": "kick"}, "match": 0.1}
    cache.write_text(json.dumps(old), encoding="utf-8")
    new = instruments.analyse(out, track)
    assert new["recreation_version"] == instruments.RECREATION_VERSION and new["seconds"] == res["seconds"]
    for a, b in zip(res["instruments"], new["instruments"]):
        assert a["id"] == b["id"] and a["hit_list"] == b["hit_list"] and a["hits"] == b["hits"]
        assert a["sample"]["sample"] == b["sample"]["sample"]
        if a["recreation"].get("patch"):
            assert b["recreation"]["patch"]["type"] == a["recreation"]["patch"]["type"] and b["recreation"]["match"] > 0.5
            assert (out / b["sample"]["patch"]).is_file() and (out / b["sample"]["multisample"]).is_file()
    assert instruments.analyse(out, track)["fit_seconds"] == new["fit_seconds"]   # and now it is cached again


# ------------------------------------------------------------------------------------------ the rebuild (dsynth) wired in

def _fake_fits(scratch, monkeypatch, slug="song"):
    """A breakdown folder with three instruments and, in scratch, what the dsynth fits leave behind
    for two of them (no torch: the files are made by hand)."""
    from rea_audio import clean
    from rea_audio.dsynth import drums, pitched
    from rea_audio.util import write_json
    out = scratch / slug
    monkeypatch.setattr(pitched, "DEFAULT_DEST", scratch / "fits" / "pitched")
    monkeypatch.setattr(drums, "DEST", scratch / "fits" / "drums")
    monkeypatch.setattr(clean, "clean_root", lambda: scratch / "clean")
    t = np.arange(SR) / SR
    insts = []
    for iid, role, hz, n in (("01-kick", "kick", None, 5), ("02-bass", "bass", 65.4, 6), ("03-riser-FX", "riser-FX", None, 2),
                             ("04-hat", "hat", None, 7)):
        write_wav(out / "remake" / "instruments" / iid / "sample.wav", (0.3 * np.sin(2 * np.pi * 110 * t[:8000])).astype(np.float32), SR)
        insts.append({"id": iid, "role": role, "stem": "drums", "pitch": {"hz": hz} if hz else None,
                      "hit_list": [{"t": 0.5 * k, "end": 0.5 * k + 0.2, "db": 0.0, "f0": hz} for k in range(n)],
                      "sample": {"sample": f"remake/instruments/{iid}/sample.wav"}})
    write_json(out / "work" / "instruments.json", {"version": instruments.VERSION, "instruments": insts})
    k = scratch / "fits" / "drums" / slug / "01-kick"
    write_json(k / "params.json", {"layers": [{}, {}], "round_robins": [{}], "describe": ["a sine falling 200 -> 50 Hz"]})
    write_json(k / "job.json", {"hits": insts[0]["hit_list"]})
    for v in (1, 2):
        write_wav(k / "oneshot" / f"01-kick_v{v}_rr1.wav", (0.4 * v * np.sin(2 * np.pi * 60 * t[:9000])).astype(np.float32), 48000)
    (k / "01-kick.sfz").write_text(drums.sfz_text("01-kick", [{"file": f"01-kick_v{v}_rr1.wav", "vel": v, "rr": 1} for v in (1, 2)], key=36), encoding="utf-8")
    write_json(k / "lmms.json", {"how": "audiofileprocessor", "afp_score": 95.0})
    write_json(k / "numbers.json", {"ear": {"after": {"score": 51.0, "verdict": "ok"}, "span": [0, 1]}})
    write_wav(scratch / "clean" / slug / "01-kick" / "target.wav", (0.2 * np.sin(2 * np.pi * 60 * t[:9000])).astype(np.float32), SR)
    b = scratch / "fits" / "pitched" / slug / "02-bass"
    write_json(b / "params.json", {"words": "Oscillator: saw.", "release_ms": 80.0, "pump": None})
    write_json(b / "job.json", {"hits": insts[1]["hit_list"]})
    write_json(b / "notes.json", {"notes": [], "beats": []})
    write_json(b / "fit.json", {"loss_db": 1.5, "device": "cuda"})
    for name in ("cycle.wav", "note.wav", "demo_song.wav"):
        write_wav(b / name, (0.5 * np.sin(2 * np.pi * 65.4 * t[:2048])).astype(np.float32), 48000)
    for m in (36, 37):
        write_wav(b / "multisample" / f"n{m:03d}_hard.wav", (0.5 * np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * t)).astype(np.float32), 48000)
        write_wav(b / "multisample" / f"n{m:03d}_soft.wav", (0.1 * np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * t)).astype(np.float32), 48000)
    (b / "multisample.sfz").write_text(
        "<control> default_path=multisample/\n<global> loop_mode=loop_continuous\n<group> lovel=1 hivel=79\n"
        "<region> sample=n036_soft.wav pitch_keycenter=36 lokey=0 hikey=36\n<region> sample=n037_soft.wav pitch_keycenter=37 lokey=37 hikey=127\n"
        "<group> lovel=80 hivel=127\n<region> sample=n036_hard.wav pitch_keycenter=36 lokey=0 hikey=36 loop_start=20000 loop_end=39999\n"
        "<region> sample=n037_hard.wav pitch_keycenter=37 lokey=37 hikey=127\n", encoding="utf-8")
    return out


def test_rebuild_imports_the_fits_and_names_the_references(scratch, monkeypatch):
    out = _fake_fits(scratch, monkeypatch)
    res = instruments.rebuild(out, fit=False, log_=lambda *_: None)["instruments"]
    assert res["01-kick"]["kind"] == "drum" and res["02-bass"]["kind"] == "pitched"
    assert "no differentiable synth" in res["03-riser-FX"]["skipped"] and "not fitted yet" in res["04-hat"]["skipped"]
    d = out / "remake" / "instruments"
    # made by rea-audio: under rebuilt/; the cut sample and the clean stack: beside it, named as references
    assert sorted(p.name for p in (d / "01-kick" / "rebuilt" / "oneshot").iterdir()) == ["01-kick_v1_rr1.wav", "01-kick_v2_rr1.wav"]
    assert res["01-kick"]["files"]["oneshot"].endswith("rebuilt/oneshot/01-kick_v2_rr1.wav")          # the hardest layer
    assert (d / "01-kick" / "reference-from-song.wav").read_bytes() == (d / "01-kick" / "sample.wav").read_bytes()
    assert (d / "01-kick" / "reference-clean-stack.wav").exists() and not (d / "02-bass" / "reference-clean-stack.wav").exists()
    assert res["01-kick"]["ear"]["after"]["score"] == 51.0 and res["01-kick"]["lmms"]["how"] == "audiofileprocessor"
    b = d / "02-bass" / "rebuilt"
    assert {p.name for p in b.iterdir()} >= {"params.json", "cycle.wav", "note.wav", "demo-on-the-song.wav", "multisample.sfz",
                                             "multisample", "02-bass.sf2", "rebuild.json"}
    assert res["02-bass"]["sf2"]["zones"] == 2 and res["02-bass"]["words"] == "Oscillator: saw." and res["02-bass"]["loss_db"] == 1.5
    assert (b / "02-bass.sf2").read_bytes()[8:12] == b"sfbk"
    assert set(instruments.rebuilt_of(out)) == {"01-kick", "02-bass"}
    # cached: a second call copies nothing again; another hit count is another instrument, and the old fit is not taken for it
    stamp = (b / "params.json").stat().st_mtime_ns
    assert instruments.rebuild(out, fit=False, log_=lambda *_: None)["instruments"]["02-bass"]["signature"] == [instruments.REBUILD_VERSION, "bass", 6]
    assert (b / "params.json").stat().st_mtime_ns == stamp
    lab = json.loads((out / "work" / "instruments.json").read_text(encoding="utf-8"))
    lab["instruments"][1]["hit_list"] = lab["instruments"][1]["hit_list"][:4]
    (out / "work" / "instruments.json").write_text(json.dumps(lab), encoding="utf-8")
    assert "not fitted yet" in instruments.rebuild(out, fit=False, log_=lambda *_: None)["instruments"]["02-bass"]["skipped"]
    assert set(instruments.rebuilt_of(out)) == {"01-kick"}                # the lab's own patch is the fallback again


def test_rebuild_without_a_torch_env_falls_back(scratch, monkeypatch):
    from rea_audio import config
    out = _fake_fits(scratch, monkeypatch)
    monkeypatch.setattr(config, "TORCH_PY", scratch / "no-such-python.exe")
    res = instruments.rebuild(out, only=["04-hat"], log_=lambda *_: None)["instruments"]
    assert "no torch env" in res["04-hat"]["skipped"] and instruments.rebuilt_of(out) == {}


def test_kit_gets_the_rebuilt_instruments(scratch, monkeypatch):
    from rea_audio.remake import kit
    out = _fake_fits(scratch, monkeypatch)
    instruments.rebuild(out, fit=False, log_=lambda *_: None)
    rows = {r["id"]: r for r in kit.write_rebuilt(out, out / "remake" / "kit")}
    root = out / "remake" / "kit" / "rebuilt"
    assert rows["01-kick"]["sfz"] == "rebuilt/01-kick/01-kick.sfz" and rows["02-bass"]["sf2"] == "rebuilt/02-bass/02-bass.sf2"
    assert (root / "01-kick" / "oneshot" / "01-kick_v2_rr1.wav").exists() and (root / "02-bass" / "multisample" / "n036_hard.wav").exists()
    assert (root / "02-bass" / "cycle.wav").exists() and (root / "02-bass" / "multisample.sfz").exists()
    sfz = (root / "drums.sfz").read_text(encoding="utf-8")
    assert "sample=01-kick/oneshot/01-kick_v2_rr1.wav" in sfz and "key=36" in sfz and "default_path" not in sfz
    assert "<global>" not in sfz and "<master>" in sfz                    # each drum's settings stay with its own regions
    assert not list(root.rglob("sample.wav")) and not list(root.rglob("reference-*.wav"))       # nothing cut from the song
