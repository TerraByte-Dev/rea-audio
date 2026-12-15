"""rea_audio.clean on synthetic audio: plumbing and the physics of stacking, never accuracy claims
about real songs. No torch, no GPU: the separator runner is only checked for its pure parts."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from rea_audio import clean
from rea_audio.util import SR, write_json, write_wav

RNG = np.random.default_rng(7)


def kick(n=int(0.25 * SR)):
    t = np.arange(n) / SR
    f = 50 + 120 * np.exp(-t / 0.03)
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.07)).astype(np.float64)


def saw_note(f0, n=int(0.3 * SR), phase=0.0):
    t = np.arange(n) / SR
    y = sum(np.sin(2 * np.pi * k * (f0 * t + phase)) / k for k in range(1, 16))
    env = np.minimum(1, t / 0.004) * np.minimum(1, (n / SR - t) / 0.02)
    return (y * env * 0.4).astype(np.float64)


def lay(total_s, times, sound, bleed_db=None, jitter=0.0, gains=None):
    """A stem: `sound` at each time (+- jitter s), over noise `bleed_db` under the sound's RMS."""
    y = np.zeros(int(total_s * SR))
    true = []
    for k, t in enumerate(times):
        a = int(round((t + RNG.uniform(-jitter, jitter)) * SR))
        true.append(a / SR)
        y[a:a + len(sound)] += sound * (gains[k] if gains is not None else 1.0)
    if bleed_db is not None:
        rms = np.sqrt(np.mean(sound[: int(0.1 * SR)] ** 2))
        y += RNG.normal(0, rms * 10 ** (bleed_db / 20), len(y))
    return y.astype(np.float32), true


def test_stack_recovers_the_one_shot_and_drops_bleed_by_about_10logN():
    k = kick()
    times = 0.5 + 0.4 * np.arange(40)
    y, _ = lay(17.5, times, k, bleed_db=-6, jitter=0.012, gains=RNG.uniform(0.6, 1.2, 40))
    s = clean.stack(y, times, np.full(40, 0.39), 0.3)
    assert s and s["mode"] == "replayed" and s["hits"] >= 30
    # one hit carries the bleed; the stack carries ~1/N of it
    assert s["single_hit_noise_db"] > -12
    gain = s["single_hit_noise_db"] - s["stack_noise_db"]
    assert 10 <= gain <= 22, (s["single_hit_noise_db"], s["stack_noise_db"])
    # and it IS the kick: what the stack holds that the clean one-shot does not, after alignment
    assert clean.noise_against(s["coherent"], k[: int(0.2 * SR)]) < -14
    assert clean.noise_against(s["target"], k[: int(0.2 * SR)]) < -10
    assert s["coherent_share"] > 0.8
    assert s["target"].dtype == np.float32 and abs(np.abs(s["target"]).max() - clean.PEAK) < 1e-3


def test_sub_sample_alignment_beats_integer_alignment():
    # a bright click train: half-sample offsets cancel highs unless the fit is sub-sample
    n = int(0.05 * SR)
    t = np.arange(n) / SR
    snd = np.sin(2 * np.pi * 9000 * t) * np.exp(-t / 0.004)
    total = int(8 * SR)
    y = np.zeros(total + 8)
    times = 0.3 + 0.25 * np.arange(28)
    for i, tt in enumerate(times):
        a = int(tt * SR)
        seg = np.zeros(n + 16)
        seg[8:8 + n] = snd
        y[a:a + n + 16] += clean._shift(seg[None, :], np.array([(i % 4) * 0.25]))[0]
    y = (y + RNG.normal(0, 1e-3, len(y))).astype(np.float32)
    s = clean.stack(y, times + 8 / SR, np.full(len(times), 0.2), 0.12)
    assert s["mode"] == "replayed"
    assert s["single_hit_noise_db"] < -20      # with integer lags a 9 kHz burst would leave ~ -6 dB


def test_foreign_hits_do_not_leak_into_the_tail():
    k = kick(int(0.2 * SR))
    hat = RNG.normal(0, 0.5, int(0.05 * SR)) * np.exp(-np.arange(int(0.05 * SR)) / (0.01 * SR))
    times = 0.5 + 0.5 * np.arange(30)
    y, _ = lay(16.5, times, k)
    late = times[:24] + 0.12                   # a hat 120 ms after 24 of the 30 kicks, always the same one
    for t in late:
        a = int(t * SR)
        y[a:a + len(hat)] += hat
    limits = np.full(30, 0.49)
    limits[:24] = 0.12
    s = clean.stack(y, times, limits, 0.4)
    tgt = s["target"].astype(np.float64)
    a0 = clean._attack(tgt, SR, 0.03)
    w = lambda lo, hi: np.sqrt(np.mean(tgt[a0 + int(lo * SR): a0 + int(hi * SR)] ** 2))
    naive = np.median(np.array([y[int(t * SR): int(t * SR) + int(0.2 * SR)] for t in times]), axis=0)
    hf = lambda x: np.sqrt(np.mean(np.diff(x, 2) ** 2))       # the hat is the only bright thing here
    seg = tgt[a0 + int(0.125 * SR): a0 + int(0.16 * SR)] / np.abs(tgt).max()
    assert hf(seg) < 0.2 * hf(naive[int(0.125 * SR): int(0.16 * SR)] / np.abs(naive).max())
    assert w(0.0, 0.05) > 0


def test_varied_sound_keeps_its_noise_as_a_stochastic_layer():
    # a noise burst is new every time: the coherent mean cancels it, the stochastic layer must not
    n = int(0.12 * SR)
    env = np.exp(-np.arange(n) / (0.03 * SR))
    times = 0.4 + 0.3 * np.arange(40)
    y = np.zeros(int(13 * SR))
    for t in times:
        a = int(t * SR)
        y[a:a + n] += RNG.normal(0, 0.3, n) * env
    y = y.astype(np.float32)
    s = clean.stack(y, times, np.full(40, 0.29), 0.2)
    assert s["coherent_share"] < 0.5
    tgt = s["target"].astype(np.float64)
    a0 = clean._attack(tgt, SR, 0.1)
    e = lambda lo, hi: 10 * np.log10(np.mean(tgt[a0 + int(lo * SR): a0 + int(hi * SR)] ** 2) + 1e-12)
    assert 12 < e(0.0, 0.02) - e(0.06, 0.08) < 23         # the true envelope falls 17.4 dB over 60 ms (30 ms time constant)


def test_cycle_from_notes_with_random_phase_and_bleed():
    f0 = 110.0
    notes = []
    for _ in range(20):
        x = saw_note(f0, phase=RNG.uniform(0, 1))[int(0.02 * SR): int(0.25 * SR)]
        notes.append(x + RNG.normal(0, 0.15, len(x)))
    c = clean.cycle(notes, f0 * 1.01)          # the nominal pitch is a little off, as a MIDI note is
    assert c and abs(c["f0"] - f0) < 0.3 and c["cycles"] >= 100
    H = np.abs(np.fft.rfft(c["cycle"].astype(np.float64)))
    ratios = H[1:9] / H[1]
    assert np.allclose(ratios, 1 / np.arange(1, 9), rtol=0.12)   # a saw: 1/k
    assert c["coherence"] > 0.8 and c["between_harmonics_db"] < -6
    assert np.median(H[17:200]) < 0.25 * H[15]                   # the bleed above the 15 partials is taken off, not kept


def test_measure_and_noise_against():
    k = kick()
    dirty = np.concatenate([RNG.normal(0, 0.05, int(0.03 * SR)), k + RNG.normal(0, 0.05, len(k))])
    m = clean.measure(dirty)
    assert 25 < m["pre_ms"] < 35 and -30 < m["pre_floor_db"] < -5
    assert clean.measure(np.concatenate([np.zeros(50), k]))["pre_floor_db"] is None
    assert clean.noise_against(np.concatenate([np.zeros(700), 0.5 * k]), k) < -40      # shifted + scaled = the same
    nz = clean.noise_against(k + RNG.normal(0, np.sqrt(np.mean(k[:2000] ** 2)) * 0.1, len(k)), k)
    assert -30 < nz < -8
    tone = saw_note(220.0, int(0.4 * SR))
    clean_h = clean.measure(tone, f0=220.0)["inharmonic_db"]
    noisy_h = clean.measure(tone + RNG.normal(0, 0.1, len(tone)), f0=221.0)["inharmonic_db"]
    assert clean_h < -30 and noisy_h > clean_h + 10


def _fake_track(tmp_path: Path):
    """out/<slug> with a drums stem (kick + hat), an 'other' stem (a saw lead at two pitches, alone
    in the last bars) and a master, plus instruments.json in the shape instruments.analyse writes."""
    d = tmp_path / "out" / "fake"
    total = 30.0
    k = kick(int(0.2 * SR))
    kt = 0.5 + 0.5 * np.arange(40)
    drums, _ = lay(total, kt, k, bleed_db=-14, jitter=0.008)
    f = {57: 220.0, 60: 261.63}
    lt = [(1.0 + 0.5 * i, 57 if i % 3 else 60) for i in range(50)]
    other = np.zeros(int(total * SR))
    for t, m in lt:
        a = int(t * SR)
        nt = saw_note(f[m], int(0.3 * SR))
        other[a:a + len(nt)] += nt
    other_stem = (other + RNG.normal(0, 0.01, len(other))).astype(np.float32)
    master = drums.astype(np.float64) * 0.0 + other     # built below: the kick stops at 20.5 s, the lead goes on
    dr = np.zeros(int(total * SR))
    for t in kt:
        a = int(t * SR)
        dr[a:a + len(k)] += k
    master = (dr + other) * 0.5
    st = lambda y: np.stack([y, y], axis=1).astype(np.float32) * 0.5
    write_wav(d / "work" / "stems" / "drums.wav", st(drums))
    write_wav(d / "work" / "stems" / "other.wav", st(other_stem))
    write_wav(d / "work" / "master.wav", np.stack([master, master], axis=1).astype(np.float32))
    write_wav(d / "remake" / "instruments" / "01-kick" / "sample.wav", (drums[int(0.48 * SR): int(0.7 * SR)] * 0.9).astype(np.float32))
    insts = [
        {"id": "01-kick", "role": "kick", "label": "kick~", "stem": "drums", "measured_on": "drums stem",
         "pitch": {"midi": 35}, "sample": {"sample": "remake/instruments/01-kick/sample.wav", "from": "test"},
         "hit_list": [{"t": float(t), "end": float(t + 0.2), "db": 0.0, "f0": 60.0} for t in kt]},
        {"id": "02-lead", "role": "lead", "label": "lead~", "stem": "other", "measured_on": "other stem",
         "pitch": {"midi": 57}, "sample": {},
         "hit_list": [{"t": float(t), "end": float(t + 0.3), "db": 0.0, "f0": f[m]} for t, m in lt]},
        {"id": "03-riser-FX", "role": "riser-FX", "label": "riser~", "stem": "other", "measured_on": "other stem",
         "sample": {}, "hit_list": [{"t": 26.2, "end": 26.45, "db": 0.0, "f0": None}]},
    ]
    write_json(d / "work" / "instruments.json", {"version": 3, "instruments": insts})
    return d


def test_targets_end_to_end(tmp_path):
    d = _fake_track(tmp_path)
    root = tmp_path / "clean"
    got = clean.targets(d, root=root)
    assert set(got) == {"01-kick", "02-lead", "03-riser-FX"}
    kp = got["01-kick"]
    assert kp["target"].is_file() and kp["report"].is_file() and kp["separator"] == "demucs"
    rep = json.loads(kp["report"].read_text(encoding="utf-8"))
    v = rep["variants"]["demucs"]
    assert v["mode"] == "replayed" and v["hits"] >= 30 and v["stack_noise_db"] < v["single_hit_noise_db"] - 8
    assert rep["sample"]["noise_vs_stack_db"]["demucs"] > v["stack_noise_db"]      # the old cut is dirtier than the stack
    assert rep["sample"]["pre_ms"] > 10 and v["pre_ms"] < 6                        # and starts late; the target does not
    lp = got["02-lead"]
    assert set(lp["pitches"]) == {57, 60} and all(p.is_file() for p in lp["pitches"].values())
    assert lp["cycle"].is_file()
    lrep = json.loads(lp["report"].read_text(encoding="utf-8"))
    assert abs(lrep["cycle"]["f0"] - 220.0) < 1.0
    # after 20.5 s the lead plays alone: the single instance is cut from the master itself
    assert lrep["single"]["alone"] and "master" in lrep["single"]["cut_from"] and lrep["single"]["at_s"] > 20.4
    assert lp["single"].is_file()
    # too few hits to stack: the single hit is the target, and it says so
    rrep = json.loads(got["03-riser-FX"]["report"].read_text(encoding="utf-8"))
    assert rrep["mode"] == "single" and got["03-riser-FX"]["target"].is_file()
    # nothing was written into the track folder
    assert not (d / "work" / "clean").exists() and not list(d.rglob("target*.wav"))
    # second call reads the cache back
    before = kp["target"].stat().st_mtime_ns
    again = clean.targets(d, root=root)
    assert again["01-kick"]["target"].stat().st_mtime_ns == before and again["02-lead"]["separator"] == "demucs"


def test_stem_sets_and_drumsep_mapping(tmp_path):
    d = _fake_track(tmp_path)
    root = tmp_path / "clean"
    for name, stems in (("sw", ["drums", "other", "bass"]), ("sw-drumsep", ["kick", "snare", "hh"]), ("broken", ["drums"])):
        for s in stems:
            write_wav(root / "fake" / "stems" / name / f"{s}.wav", np.zeros((100, 2), np.float32))
        write_json(root / "fake" / "stems" / name / "separator.json", {"ok": name != "broken"})
    sets = clean.stem_sets(d, root)
    assert set(sets) == {"demucs", "sw", "sw+drumsep"}
    names = set(sets["sw+drumsep"])
    assert clean.inst_stems({"role": "kick", "stem": "drums"}, names) == ["drumsep:kick"]
    assert clean.inst_stems({"role": "perc", "stem": "drums"}, names) == ["drums"]
    assert clean.inst_stems({"role": "kick", "stem": "drums", "measured_on": "drums + bass stems (split)"}, names) == ["drumsep:kick", "bass"]
    assert clean.inst_stems({"role": "guitar", "stem": "guitar"}, {"drums", "bass", "other", "vocals"}) == ["other"]
    # a raw drums stem still holds what DrumSep pulled out: the kick limits the perc, not the other way round
    insts = [{"id": "k", "hit_list": [{"t": 1.0}, {"t": 2.0}]}, {"id": "p", "hit_list": [{"t": 0.9}, {"t": 1.5}]}]
    lim = clean._limits(insts, {"k": ["drumsep:kick"], "p": ["drums"]})
    assert np.allclose(lim["k"], [1.0, np.inf]) and np.allclose(lim["p"], [0.1, 0.5])


def test_pick_prefers_cleaner_and_guards_empty_stems():
    v = {"demucs": {"single_hit_excess_db": -8.0, "level_db": -15.0, "hits": 40},
         "sw": {"single_hit_excess_db": -14.0, "level_db": -14.0, "hits": 40},
         "sw+drumsep": {"single_hit_excess_db": -20.0, "level_db": -60.0, "hits": 40}}   # DrumSep lost the sound
    assert clean._pick(v)[0] == "sw"
    v["htdemucs_ft"] = {"single_hit_excess_db": -14.5, "level_db": -14.0, "hits": 40}      # a tie goes to the preferred one
    assert clean._pick(v)[0] == "sw"


def test_runner_pure_parts(tmp_path):
    spec = importlib.util.spec_from_file_location("roformer_runner", Path(clean.config.RUNNERS) / "roformer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)                     # imports no torch at module level
    lock = tmp_path / "gpu.lock"
    with mod.GpuLock(lock) as g:
        assert g.held and lock.read_text() == str(__import__("os").getpid())
        with pytest.raises(TimeoutError):
            with mod.GpuLock(lock, wait_s=0.0):
                pass
        assert lock.exists()                         # a waiter that gave up must not delete our lock
    assert not lock.exists()
    assert set(mod.MODELS) == {"sw", "htdemucs_ft", "drumsep"}
    y = tmp_path / "t.yaml"
    y.write_text("model:\n  freqs_per_bands: !!python/tuple\n  - 2\n  - 4\n", encoding="utf-8")
    assert mod._load_yaml(y)["model"]["freqs_per_bands"] == (2, 4)


def test_compare_splits_dirt_from_loss():
    k = kick()
    same = clean.compare(np.concatenate([np.zeros(300), 0.3 * k]), k)
    assert same["extra_db"] < -15 and same["missing_db"] < -15
    hiss = RNG.normal(0, 0.08, len(k) + int(0.05 * SR))
    dirty = hiss.copy()
    dirty[int(0.05 * SR):] += k                       # 50 ms of pre-roll + hiss all over it
    d = clean.compare(dirty, k)
    assert d["extra_db"] > same["extra_db"] + 10 and d["missing_db"] < -12 and 30 <= d["lead_in_ms"] <= 70
    from scipy.signal import butter, sosfilt
    dull = sosfilt(butter(4, 120, btype="low", fs=SR, output="sos"), k)      # the click and the sweep's top are gone
    lost = clean.compare(dull, k)
    assert lost["missing_db"] > same["missing_db"] + 8 and lost["missing_db"] > lost["extra_db"]


def test_tail_ends_at_the_stacks_own_noise_floor():
    # a 60 ms click alone in its stem, hits 1 s apart, over a hiss: nothing but hiss follows the click,
    # and the target must not keep a second of it
    n = int(0.06 * SR)
    snd = np.sin(2 * np.pi * 180 * np.arange(n) / SR) * np.exp(-np.arange(n) / (0.012 * SR))
    times = 0.5 + 1.0 * np.arange(24)
    y, _ = lay(25.0, times, snd, bleed_db=-20)
    s = clean.stack(y, times, np.full(24, 0.99), 0.9)
    assert s["mode"] == "replayed" and s["tail_cut_by"] == "the stack's own noise floor"
    assert len(s["target"]) / SR < 0.2


def test_start_ignores_what_precedes_the_listed_onset():
    # every sub hit follows a kick click by 25 ms: the click repeats too, but it is not the sub
    n = int(0.15 * SR)
    t = np.arange(n) / SR
    sub = np.sin(2 * np.pi * 60 * t) * np.minimum(1, t / 0.01) * np.exp(-t / 0.08)
    click = np.sin(2 * np.pi * 900 * np.arange(int(0.012 * SR)) / SR) * np.exp(-np.arange(int(0.012 * SR)) / (0.003 * SR)) * 1.5
    times = 0.5 + 0.6 * np.arange(30)
    y, _ = lay(19.0, times, sub)
    for tt in times:
        a = int((tt - 0.025) * SR)
        y[a:a + len(click)] += click
    s = clean.stack(y, times, np.full(30, 0.59), 0.3)
    tgt = s["target"].astype(np.float64)
    head = tgt[: int(0.02 * SR)]
    H = np.abs(np.fft.rfft(head * np.hanning(len(head)))) ** 2
    f = np.fft.rfftfreq(len(head), 1 / SR)
    assert H[f > 400].sum() < 0.05 * H.sum()                   # the 900 Hz click is not in the target's first 20 ms
    # and a late listed onset is repaired: the attack is not cut off
    late = clean.stack(y, times + 0.012, np.full(30, 0.57), 0.3)["target"].astype(np.float64)
    assert clean._onset(late) < int(0.02 * SR) and np.abs(late[: int(0.004 * SR)]).max() < 0.5 * np.abs(late).max()
