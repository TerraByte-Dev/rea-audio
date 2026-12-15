"""remake/chain.py on synthetic audio: a chain built from a measured medium, applied to a clean
source and measured again, must land inside the closed-loop tolerances docs/MEDIUM.md states; a clean
target must add nothing. Plumbing and recovery only."""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import pytest
from scipy.signal import butter, sosfilt

from rea_audio import medium as M
from rea_audio.remake import chain as C
from rea_audio.util import read_json, write_json, write_wav

from test_medium import SR, _hum, clicks, gate, programme, tones, white


def old_disc(dur: float = 40.0) -> np.ndarray:
    """A made-up carrier: 280 Hz - 3.2 kHz programme, hiss at -42 dBFS to 9 kHz, 60 Hz hum, 5 clicks/s, mono."""
    n = int(dur * SR)
    y = sosfilt(butter(6, 3200, "lp", fs=SR, output="sos"), programme(dur, level_db=-18))
    y = sosfilt(butter(6, 280, "hp", fs=SR, output="sos"), y)
    hiss = sosfilt(butter(6, 9000, "lp", fs=SR, output="sos"), white(n, -42.0))
    return y + hiss + _hum(n, 60.0, (-48, -54)) + clicks(n, 5.0, -14.0)[0]


def clean_source(dur: float = 40.0) -> np.ndarray:
    """A clean, wide-band, stereo source that pauses (so a floor laid on it can be read back)."""
    held = 0.3 * tones(dur, seed=3) * gate(int(dur * SR))     # the notes stop with the rest
    L = programme(dur, seed=11, level_db=-14) + held
    R = programme(dur, seed=12, level_db=-14) + held
    return np.stack([L, R], axis=1).astype(np.float32)


@pytest.fixture(scope="module")
def target(tmp_path_factory):
    from rea_audio import config
    import shutil, tempfile
    root = config.SCRATCH / "rea-audio-tests"
    root.mkdir(parents=True, exist_ok=True)
    d = tempfile.mkdtemp(dir=root)
    from pathlib import Path
    d = Path(d)
    y = old_disc().astype(np.float32)
    write_wav(d / "target.wav", np.repeat(y[:, None], 2, axis=1), SR)
    write_wav(d / "clean.wav", clean_source(), SR)
    med = M.analyse(d / "target.wav")
    yield d, med
    shutil.rmtree(d, ignore_errors=True)


def ops(chain, enabled_only=True):
    return [s["op"] for s in chain["steps"] if s.get("enabled", True) or not enabled_only]


def test_build_from_old_disc(target):
    _, med = target
    ch = C.build(med, name="synthetic-disc")
    assert ch["format"] == "chain/1"
    on = ops(ch)
    for op in ("mono", "bandlimit", "level", "hum", "noise_bed", "crackle", "guard"):
        assert op in on, op
    assert "tilt" not in on and "tilt" in ops(ch, False)     # tone matching is opt-in
    assert "room" not in on                                  # a room belongs to the performance
    assert on.index("bandlimit") < on.index("level") < on.index("noise_bed") < on.index("guard")
    left_out = {o["op"] for o in ch["omitted"]}
    assert "wow_flutter" in left_out and "saturate" in left_out
    assert all(s["from"] for s in ch["steps"])               # every step names the descriptor it came from
    json.dumps(ch)


def test_closed_loop(target):
    """Chain from the synthetic disc -> clean stereo source -> analysed again. Tolerances: -20 dB edges
    within 0.35 octave, floor within 3 dB, hum within 3 dB, click rate within a factor of 2.5, mono."""
    d, med = target
    ch = C.build(med, name="synthetic-disc")
    rep = C.apply(ch, d / "clean.wav", d / "rebuilt.wav", seed=3)
    assert (d / "rebuilt.wav").exists() and read_json(d / "rebuilt.chain.json")["format"] == "chain-report/1"
    rb = M.analyse(d / "rebuilt.wav")
    cmp_ = C.compare(med, rb, rep)
    b = cmp_["bandwidth_oct"]
    assert abs(b["high_20db_hz"]["error_oct"]) <= 0.35
    assert abs(b["low_20db_hz"]["error_oct"]) <= 0.35
    assert abs(b["high_3db_hz"]["error_oct"]) <= 0.5
    assert cmp_["floor"]["error_db"] is not None and abs(cmp_["floor"]["error_db"]) <= 3.0
    assert abs(cmp_["floor"]["tilt_error_db_per_oct"]) <= 1.0
    assert cmp_["hum"]["present_match"] and abs(cmp_["hum"]["error_db"]) <= 3.0
    ratio = cmp_["clicks"]["rebuilt_per_s"] / cmp_["clicks"]["target_per_s"]
    assert 1 / 2.5 <= ratio <= 2.5
    assert cmp_["mono"]["match"] and rb["stereo"]["reading"] == "mono"
    assert abs(cmp_["programme_rms_error_db"]) <= 1.0
    assert cmp_["wow"]["match"] and not cmp_["wow"]["rebuilt_detected"]
    # the rebuilt file reads as the same family of carrier
    assert rb["reading"]["candidates"][0]["key"] in ("acoustic_78", "electrical_78", "transcription_disc", "am_broadcast")


def test_clean_target_adds_nothing(scratch):
    """The chain of a clean modern recording has no noise, hum, crackle, wow or band-limit in it, and
    its output is the input at another level."""
    src = clean_source(24)
    write_wav(scratch / "t.wav", src[:, ::-1] * 0.7, SR)     # a different clean recording as the target
    med = M.analyse(scratch / "t.wav")
    ch = C.build(med, name="clean")
    on = ops(ch)
    for op in ("noise_bed", "hum", "crackle", "wow_flutter", "tones", "mono", "ceiling", "bitcrush", "resample"):
        assert op not in on, op
    y, rep = C.process(ch, src, SR, seed=0)
    a, b = src[:, 0].astype(np.float64), y[:, 0].astype(np.float64)
    assert float(np.corrcoef(a, b)[0, 1]) > 0.999


def test_solver_hits_edges_on_any_input():
    """solve_shape lands the -20 dB edges on the target for a bright and for a dull input alike."""
    fc = np.array([c for c in M.THIRD_FC if c >= 40])
    for tilt in (0.0, -3.0, 2.0):
        tdb = -30 + tilt * np.log2(fc / 1000)
        sol = C.solve_shape(fc, tdb, {"low_20db_hz": 200.0, "high_20db_hz": 4000.0, "low_3db_hz": 400.0,
                                      "high_3db_hz": 2200.0, "low_order": 4, "high_order": 4}, None)
        assert abs(math.log2(sol["predicted"]["high_20db_hz"] / 4000.0)) <= 0.08
        assert abs(math.log2(sol["predicted"]["low_20db_hz"] / 200.0)) <= 0.08
        assert sol["lp_hz"] and sol["hp_hz"] and 1 <= sol["lp_order"] <= 8
    # an input that already ends inside the target band is left alone
    narrow = -30 + C._bw_db(fc, 1500.0, 6, "lp") + C._bw_db(fc, 500.0, 6, "hp")
    sol = C.solve_shape(fc, narrow, {"low_20db_hz": 100.0, "high_20db_hz": 8000.0, "low_order": 2, "high_order": 2}, None)
    assert sol["lp_hz"] is None and sol["hp_hz"] is None


def test_shaped_noise_levels():
    """The noise bed follows its third-octave table: each band within 1 dB, the total within 0.3 dB."""
    table = [[c, -60.0 - 3.0 * math.log2(c / 1000.0)] for c in M.THIRD_FC if 40 <= c <= 8000]
    y = C._shaped_noise(20 * SR, SR, table, np.random.default_rng(0))
    P = M._stft_power(y, M.NFFT, M.HOP).mean(axis=0)
    fc, tb = M.third_octave(np.fft.rfftfreq(M.NFFT, 1 / SR), P)
    want = dict(table)
    for c, v in zip(fc, tb):
        if 80 <= c <= 6300:
            assert abs(10 * math.log10(v) - want[float(c)]) <= 1.0, c
    total = 10 * math.log10(sum(10 ** (v / 10) for _, v in table))
    assert abs(10 * math.log10(float(np.mean(y.astype(np.float64) ** 2))) - total) <= 0.3


def test_each_op_runs_and_is_reported():
    x = clean_source(8)
    steps = [
        {"op": "mono", "enabled": True, "params": {}, "from": "t"},
        {"op": "room", "enabled": True, "params": {"rt60_s": 0.5, "wet_db": -12.0}, "from": "t"},
        {"op": "bandlimit", "enabled": True, "params": {"low_20db_hz": 200.0, "high_20db_hz": 5000.0, "low_order": 2, "high_order": 4}, "from": "t"},
        {"op": "resonance", "enabled": True, "params": {"curve": [[500.0, 0.0], [1000.0, -6.0], [2000.0, 4.0], [4000.0, 0.0]], "max_db": 12.0}, "from": "t"},
        {"op": "tilt", "enabled": True, "params": {"passband_tilt_db_per_oct": -2.0, "max_change_db_per_oct": 4.0}, "from": "t"},
        {"op": "compress", "enabled": True, "params": {"crest_short_db": 8.0, "ratio": 6.0, "time_ms": 5.0}, "from": "t"},
        {"op": "saturate", "enabled": True, "params": {"near_peak_share": 0.01}, "from": "t"},
        {"op": "level", "enabled": True, "params": {"programme_rms_dbfs": -20.0}, "from": "t"},
        {"op": "wow_flutter", "enabled": True, "params": {"wow": {"depth_pct": 0.3, "rate_hz": 1.3}}, "from": "t"},
        {"op": "hum", "enabled": True, "params": {"lines": [{"hz": 60.0, "dbfs": -50.0}]}, "from": "t"},
        {"op": "sprocket", "enabled": True, "params": {"lines": [{"hz": 24.0, "dbfs": -70.0}, {"hz": 96.0, "dbfs": -55.0}]}, "from": "t"},
        {"op": "noise_bed", "enabled": True, "params": {"third_octave_dbfs": [[c, -70.0] for c in (250.0, 1000.0, 4000.0)], "rotation": {"rate_hz": 1.3, "depth_db": 2.0}}, "from": "t"},
        {"op": "crackle", "enabled": True, "params": {"rate_per_s": 5.0, "peak_dbfs_p50": -20.0, "peak_dbfs_p90": -14.0, "peak_dbfs_max": -8.0, "cutoff_hz": 6000.0, "rotation_hz": 1.3}, "from": "t"},
        {"op": "tones", "enabled": True, "params": {"lines": [{"hz": 15625.0, "dbfs": -50.0}]}, "from": "t"},
        {"op": "widen", "enabled": False, "params": {"side_mid_db": -8.0, "lag_ms": 0.0}, "from": "t"},
        {"op": "limit", "enabled": True, "params": {"lufs_i": -12.0, "ceiling_dbfs": -0.5, "lookahead_ms": 1.5, "release_ms": 60.0}, "from": "t"},
        {"op": "ceiling", "enabled": True, "params": {"hz": 7000.0, "order": 16}, "from": "t"},
        {"op": "resample", "enabled": True, "params": {"rate_hz": 22050}, "from": "t"},
        {"op": "bitcrush", "enabled": True, "params": {"bits": 8}, "from": "t"},
        {"op": "guard", "enabled": True, "params": {"peak_dbfs": -0.1}, "from": "t"},
    ]
    assert [s["op"] for s in steps] == list(C.OPS)           # the documented order is the order tested
    y, rep = C.process({"format": "chain/1", "steps": steps}, x, SR, seed=1)
    assert y.shape == x.shape and np.isfinite(y).all() and float(np.max(np.abs(y))) <= 1.0
    assert [s["op"] for s in rep["steps"]] == list(C.OPS)
    assert float(np.max(np.abs(y[:, 0] - y[:, 1]))) == 0.0   # mono stays mono through noise and crackle
    assert len(np.unique(np.round(y[:, 0] * 128))) <= 257    # 8 bits
    crack = next(s for s in rep["steps"] if s["op"] == "crackle")
    assert 20 <= crack["clicks"] <= 60
    # skip / enable overrides, and the same seed gives the same file
    y2, rep2 = C.process({"format": "chain/1", "steps": steps}, x, SR, seed=1, skip=("crackle", "noise_bed"))
    assert not next(s for s in rep2["steps"] if s["op"] == "crackle")["applied"]
    y3, _ = C.process({"format": "chain/1", "steps": steps}, x, SR, seed=1)
    assert np.array_equal(y, y3)
    with pytest.raises(ValueError):
        C.process({"format": "nope", "steps": []}, x, SR)


def test_wow_step_is_what_the_analyser_reads(scratch):
    """The wow the chain writes is the wow medium.analyse reads back: 0.5% at 0.56 Hz within 30%."""
    x = np.repeat(tones(40)[:, None], 2, axis=1).astype(np.float32)
    ch = {"format": "chain/1", "steps": [{"op": "wow_flutter", "enabled": True, "from": "t",
                                          "params": {"wow": {"depth_pct": 0.5, "rate_hz": 0.56}}}]}
    y, _ = C.process(ch, x, SR, seed=2)
    write_wav(scratch / "w.wav", y, SR)
    w = M.analyse(scratch / "w.wav", reading=False)["wow_flutter"]["wow"]
    assert w["detected"] and abs(w["line_hz"] - 0.56) <= 0.1 and abs(w["line_depth_pct"] / 0.5 - 1) <= 0.30


def test_cli_apply_and_show(target, capsys):
    d, med = target
    bd = d / "bd"
    (bd / "work").mkdir(parents=True, exist_ok=True)
    write_json(bd / "work" / "medium.json", med)
    p = argparse.ArgumentParser()
    C.add_parser(p.add_subparsers(dest="cmd", required=True))
    args = p.parse_args(["chain", "show", str(bd)])
    assert args.fn(args) == 0
    out = capsys.readouterr().out
    assert "bandlimit" in out and "left out" in out
    assert read_json(bd / "remake" / "chain.json")["format"] == "chain/1"
    args = p.parse_args(["chain", "apply", str(bd), str(d / "clean.wav"), "-o", str(d / "cli.wav"), "--skip", "crackle", "--verify"])
    assert args.fn(args) == 0
    assert (d / "cli.wav").exists() and (d / "cli.verify.json").exists()
    rep = read_json(d / "cli.chain.json")
    assert not next(s for s in rep["steps"] if s["op"] == "crackle")["applied"]
    # a bare chain.json works too
    args = p.parse_args(["chain", "apply", str(bd / "remake" / "chain.json"), str(d / "clean.wav"), "-o", str(d / "cli2.wav")])
    assert args.fn(args) == 0 and (d / "cli2.wav").exists()
    args = p.parse_args(["chain", "apply", str(bd), str(d / "missing.wav")])
    assert args.fn(args) == 2


def test_build_refuses_unmeasurable():
    with pytest.raises(ValueError):
        C.build({"format": "medium/1", "measurable": False, "why": "silent"})


# ------------------------------------------------------------ round-1 expert fixes (2026-12-12)

def test_mono_carrier_folds_a_widened_copy(target):
    """old-caruso: a 1907 disc remastered to pseudo-stereo. The carrier chain is mono; the width is opt-in."""
    import copy
    _, med = target
    m = copy.deepcopy(med)
    m["stereo"] = {"reading": "one source on two channels~", "side_mid_db": -6.5, "corr": 0.6, "coherence": 0.9, "lag_ms": 0.0}
    ch = C.build(m, name="widened-disc")
    st = {s["op"]: s for s in ch["steps"]}
    assert st["mono"]["enabled"] and not st["widen"]["enabled"]
    x = clean_source(10)
    y, _ = C.process(ch, x, SR, seed=0, skip=("crackle", "noise_bed", "hum"))
    assert float(np.max(np.abs(y[:, 0] - y[:, 1]))) == 0.0
    y, _ = C.process(ch, x, SR, seed=0, enable=("widen",), skip=("crackle", "noise_bed", "hum"))
    mid, side = (y[:, 0] + y[:, 1]) / 2, (y[:, 0] - y[:, 1]) / 2
    assert abs(10 * math.log10(np.mean(side ** 2) / np.mean(mid ** 2)) - (-6.5)) <= 1.5


def test_sfx_clicks_are_the_sound_not_crackle(target):
    """gravel-footsteps: the grains its own AUDIO.md calls 'the sound itself' are never added as crackle."""
    _, med = target
    st = {s["op"]: s for s in C.build(med, name="gravel", kind="sfx")["steps"]}
    assert st["crackle"]["enabled"] is False and "the sound" in st["crackle"]["note"]
    assert {s["op"]: s for s in C.build(med, name="disc")["steps"]}["crackle"]["enabled"]


def _horn(y):
    g = C._curve_gain([[500.0, 0.0], [1100.0, -10.0], [1500.0, -6.0], [2200.0, 8.0], [3000.0, 0.0]], 12.0)
    return C._fft_gain(y, SR, g)


@pytest.fixture(scope="module")
def horn_target(tmp_path_factory):
    """A disc whose every stem shares a horn-like dip at 1.1 kHz and peak at 2.2 kHz."""
    d = tmp_path_factory.mktemp("horn")
    n = 30 * SR
    parts = []
    stems = {}
    for i, name in enumerate(("vocals", "other", "piano")):
        y = sosfilt(butter(6, 3600, "lp", fs=SR, output="sos"), programme(30, seed=30 + i, level_db=-22))
        y = sosfilt(butter(6, 250, "hp", fs=SR, output="sos"), y)
        y = _horn(np.repeat(y[:, None], 2, axis=1).astype(np.float32))
        stems[name] = write_wav(d / f"{name}.wav", y, SR)
        parts.append(y)
    mix = sum(parts) + np.repeat((white(n, -44.0) + clicks(n, 4.0, -16.0)[0])[:, None], 2, axis=1)
    master = write_wav(d / "master.wav", mix.astype(np.float32), SR)
    write_wav(d / "clean.wav", clean_source(30), SR)
    return d, M.analyse(master, stems, kind="song")


def test_resonance_closes_the_colour_gap(horn_target):
    """old-bessie / old-caruso: band edges alone leave the horn's colour out (archivist: 7.3 / 4.9 dB shape error).
    With the resonance step the rebuilt colour comes within 3 dB rms over 250 Hz - 4 kHz, and closer than without."""
    d, med = horn_target
    assert med["colour"]["measurable"] and med["reading"]["candidates"][0]["key"] in M.DISCS
    ch = C.build(med, name="horn")
    assert {s["op"]: s for s in ch["steps"]}["resonance"]["enabled"]
    errs = {}
    for tag, skip in (("with", ()), ("without", ("resonance",))):
        rep = C.apply(ch, d / "clean.wav", d / f"r-{tag}.wav", seed=1, skip=skip + ("crackle",))
        errs[tag] = C.compare(med, M.analyse(d / f"r-{tag}.wav"), rep)["shape_error_db"]
    assert errs["with"] <= 3.0 and errs["with"] < errs["without"] - 1.0, errs


def test_as_carrier_puts_back_what_a_restorer_took(target):
    """A restored disc (no crackle, quiet floor): `as-this-copy` adds none; `as-carrier~` adds archetype crackle,
    surface noise and wow, each marked as typical values, and the result counts clicks again."""
    import copy
    d, med = target
    m = copy.deepcopy(med)
    m["clicks"] = {"count": 0, "rate_per_s": 0.0, "threshold_x": 10.0}
    ch = C.build(m, name="restored-disc")
    assert "crackle" not in ops(ch)
    ac = ch["as_carrier~"]
    assert ac["available"] and ac["inferred"] and {"crackle", "wow_flutter"} <= set(ac["filled"])
    assert all("archetype" in s["from"] for s in ac["steps"] if s.get("archetype"))
    run_ = C.variant(ch, "carrier")
    rep = C.apply(run_, d / "clean.wav", d / "as-carrier.wav", seed=2)
    assert next(s for s in rep["steps"] if s["op"] == "crackle")["clicks"] > 20
    ck = M.analyse(d / "as-carrier.wav")["clicks"]                  # a lower bound: a dense source hides most
    assert ck["rate_per_s"] >= 0.3 and (ck.get("rate_est_per_s~") or 0) >= 1.0
    clean = C.build(M.analyse(d / "clean.wav"), name="clean")
    assert clean["as_carrier~"]["available"] is False
    with pytest.raises(ValueError):
        C.variant(clean, "carrier")


def test_limit_rebuilds_a_loud_master(scratch):
    """anime-gurenge: -6 LUFS, limited. The chain gets a `limit` step and the result lands within 1 dB of the
    target's integrated loudness with no sample over the ceiling; a gentle wide top is left alone."""
    src = clean_source(20)
    loud = np.clip(src * 8.0, -0.99, 0.99).astype(np.float32)
    write_wav(scratch / "loud.wav", loud, SR)
    med = M.analyse(scratch / "loud.wav")
    assert med["dynamics"]["lufs_i"] >= C.LOUD_MASTER_LUFS
    ch = C.build(med, name="loud")
    assert "limit" in ops(ch)
    y, rep = C.process(ch, src, SR, seed=0)
    got = C._lufs_i(y, SR)
    assert abs(got - med["dynamics"]["lufs_i"]) <= 1.0, (got, med["dynamics"]["lufs_i"])
    assert float(np.max(np.abs(y))) <= 10 ** (-0.1 / 20) + 1e-4
    m = dict(med, bandwidth=dict(med["bandwidth"], high_20db_hz=14144.0, high_3db_hz=3183.0, high_slope_db_per_oct=7.9,
                                 low_20db_hz=None, low_3db_hz=None))
    left = {o["op"]: o["why"] for o in C.build(m, name="gentle")["omitted"]}
    assert "bandlimit" in left and "mix's own spectrum" in left["bandlimit"]


def test_sprocket_step_round_trip(scratch):
    """speech-fdr: the perforation lines the chain adds are read back as the same film rate."""
    from test_medium import _lines, _speechlike
    y = _speechlike(40) + _lines(40 * SR, 23.976, (-66, -60, -58, -44)) + white(40 * SR, -62.0)
    write_wav(scratch / "t.wav", np.repeat(y[:, None], 2, axis=1).astype(np.float32), SR)
    med = M.analyse(scratch / "t.wav")
    ch = C.build(med, name="newsreel")
    assert "sprocket" in ops(ch) and "hum" not in ops(ch)
    src = _speechlike(40, seed=9)
    C.apply(ch, write_wav(scratch / "s.wav", np.repeat(src[:, None], 2, axis=1).astype(np.float32), SR), scratch / "o.wav", seed=0)
    sp = M.analyse(scratch / "o.wav", reading=False)["sprocket"]
    assert sp["detected"] and abs(sp["frame_rate_hz"] - 23.976) <= 0.03


def test_verify_names_what_it_missed():
    cmp_ = {"bandwidth_oct": {"low_20db_hz": {"target": 288, "rebuilt": 576, "error_oct": 1.0, "source_limited": False},
                              "high_20db_hz": {"target": 5000, "rebuilt": 5100, "error_oct": 0.03, "source_limited": False}},
            "floor": {"error_db": 0.5}, "clicks": {"in_chain": True, "target_per_s": 0.694, "rebuilt_per_s": 0.05},
            "hum": {"present_match": True}, "shape_error_db": 6.1}
    lines = C.missed(cmp_)
    assert any("low_20db_hz" in x for x in lines) and any("clicks" in x for x in lines) and any("colour" in x for x in lines)
    assert not any("high_20db_hz" in x for x in lines)


def test_cli_apply_as_carrier(target, capsys):
    d, med = target
    bd = d / "bd2"
    (bd / "work").mkdir(parents=True, exist_ok=True)
    write_json(bd / "work" / "medium.json", med)
    p = argparse.ArgumentParser()
    C.add_parser(p.add_subparsers(dest="cmd", required=True))
    args = p.parse_args(["chain", "apply", str(bd), str(d / "clean.wav"), "--as", "carrier", "-o", str(d / "cli-c.wav"), "--verify"])
    assert args.fn(args) == 0 and (d / "cli-c.wav").exists()
    out = capsys.readouterr().out
    assert "as-carrier~" in out and "tone colour" in out


def test_compress_does_not_make_clicks(scratch):
    """speech-fdr: a 5 ms follower riding a voice's low partials made 7 clicks/s of gain ripple. With the 12 ms
    hold the compressor reaches its crest without adding any."""
    from test_medium import _speechlike
    n = 30 * SR
    t = np.arange(n) / SR
    voice = (0.25 * np.sin(2 * np.pi * 110 * t) + 0.12 * np.sin(2 * np.pi * 220 * t)) * gate(n, 1.2, 0.5)
    x = np.repeat((voice + _speechlike(30, seed=4))[:, None], 2, axis=1).astype(np.float32)
    have = C._crest_short(x.mean(axis=1), SR)
    y, info = C._compress(x, SR, have - 4.0, 6.0, 5.0)
    assert info["applied"] and info["output_crest_short_db"] <= have - 0.5
    write_wav(scratch / "c.wav", y, SR)
    assert M.analyse(scratch / "c.wav", reading=False)["clicks"]["rate_per_s"] <= 0.1


def _voice_like(dur: float, seed: int = 0) -> np.ndarray:
    """Loud low 'vowels' (harmonics of 120 Hz) and quiet bright 'consonants' (noise over 3 kHz), with pauses: the
    contrast a fast compressor upsets."""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    y = np.zeros(n)
    syl, k = int(0.25 * SR), 0
    for a in range(0, n - syl, syl):
        seg = slice(a, a + syl)
        if k % 3 == 2:
            y[seg] = 0.02 * sosfilt(butter(4, 3000, "hp", fs=SR, output="sos"), rng.standard_normal(syl))
        elif k % 7 != 6:
            breath = 0.03 * sosfilt(butter(2, 1500, "lp", fs=SR, output="sos"), rng.standard_normal(syl))
            f0 = 120.0 * (1 + 0.03 * np.sin(2 * np.pi * 4 * t[seg]))     # a moving pitch, so no band sits empty
            ph = 2 * np.pi * np.cumsum(f0) / SR
            y[seg] = (0.3 * sum(np.sin(h * ph) / h ** 1.5 for h in range(1, 20)) + breath) * np.hanning(syl)
        k += 1
    return y


def test_compress_keeps_the_band_edges(monkeypatch):
    """radio-hindenburg: bandlimit -> resonance -> compress refilled the band edges (shape error 2.1 -> 3.9 dB, the
    rebuild 6 dB too loud at 3.2 kHz). The compressor now gives the programme back the colour it had before it, so
    a band-limited voice keeps the level of the bands past its -20 dB edges within 2 dB, and the crest still comes
    down. Without that step the same compressor moves them further."""
    y = _voice_like(30)
    band = sosfilt(butter(6, [250, 3000], "bandpass", fs=SR, output="sos"), y)
    x = np.repeat(band[:, None], 2, axis=1).astype(np.float32)
    have = C._crest_short(x.mean(axis=1), SR)
    fc, t0, _ = C._programme_spectrum(x.mean(axis=1), SR)
    mid = (fc >= 250) & (fc <= 3000)
    idx = [int(np.argmin(np.abs(fc - e))) for e in (200.0, 4000.0)]     # the bands past the -20 dB edges

    def moved(z):
        _, t1, _ = C._programme_spectrum(z.mean(axis=1), SR)
        d = t1 - t0
        d = d - np.mean(d[mid])
        return [float(abs(d[i])) for i in idx], float(np.sqrt(np.mean((d[mid] - d[mid].mean()) ** 2)))

    comp, info = C._compress(x, SR, have - 4.0, 6.0, 5.0)
    assert info["applied"] and info["output_crest_short_db"] <= have - 2.0 and info["colour_restored_db"] is not None
    edges, shape = moved(comp)
    assert max(edges) <= 2.0 and shape <= 1.0, (edges, shape)
    monkeypatch.setattr(C, "_keep_colour", lambda before, after, sr, max_db=12.0: (after, None))
    raw, _ = C._compress(x, SR, have - 4.0, 6.0, 5.0)
    edges_raw, shape_raw = moved(raw)
    assert max(edges_raw) > max(edges) + 1.0 or shape_raw > shape + 1.0, (edges_raw, shape_raw, edges, shape)


def test_speech_resonance_is_target_minus_input(scratch):
    """speech-fdr / speech-jfk: the target's curve is its talker's departure from the standard speech spectrum, and a
    bright input voice departs too (+4-7 dB at 4-5 kHz), so a fixed EQ copied the thinness twice (rebuild colour
    range 19.5 / 24.7 dB against 12.1 / 12.3). The step applies target minus input: a talker already shaped like
    the target comes out (nearly) unchanged, and a flat target flattens a bumped input."""
    table = [[float(c), M.LTASS_SPECTRUM_DB[c] + 10 * math.log10(c * (2 ** (1 / 6) - 2 ** (-1 / 6))) - 80]
             for c in sorted(M.LTASS_SPECTRUM_DB)]
    y = C._shaped_noise(20 * SR, SR, table, np.random.default_rng(4))
    bump = C._curve_gain([[800.0, 0.0], [1600.0, 8.0], [3200.0, 0.0]], 12.0)
    x = C._fft_gain(np.repeat(y[:, None], 2, axis=1).astype(np.float32), SR, bump)
    fc = [c for c in sorted(M.LTASS_SPECTRUM_DB) if 200 <= c <= 6300]
    have = M.speech_departure(x.mean(axis=1), SR, fc)
    assert have is not None and float(have.max() - have.min()) >= 6.0
    flat_target = {"format": C.FORMAT, "steps": [{"op": "resonance", "enabled": True, "from": "test",
                                                  "params": {"curve": [[c, 0.0] for c in fc], "max_db": 12.0,
                                                             "reference": "speech_ltass"}}]}
    out, rep = C.process(flat_target, x, SR)
    got = M.speech_departure(out.mean(axis=1), SR, fc)
    assert rep["steps"][0].get("adaptive") and float(got.max() - got.min()) <= 0.5 * float(have.max() - have.min())
    same = {"format": C.FORMAT, "steps": [dict(flat_target["steps"][0], params=dict(flat_target["steps"][0]["params"],
                                                                                    curve=[[c, float(v)] for c, v in zip(fc, have)]))]}
    out2, _ = C.process(same, x, SR)
    assert float(np.max(np.abs(M.speech_departure(out2.mean(axis=1), SR, fc) - have))) <= 1.5


def test_gentle_edge_with_no_carrier_named_is_left_alone(target):
    """folk-tuva: a 2017 studio session whose reading names no carrier, with a gentle 7.6 dB/oct fall to 6.3 kHz. The
    chain put a 1.7 kHz low-pass on a clean modern clip; a gentle edge with no carrier named is the music's own fall."""
    import copy
    d, med = target
    m = copy.deepcopy(med)
    m["bandwidth"].update({"high_20db_hz": 6346.0, "high_3db_hz": 1333.0, "high_slope_db_per_oct": 7.6,
                           "top_octave_drop_db": 7.7, "low_20db_hz": None, "low_3db_hz": None})
    m["reading"] = dict(m["reading"], candidates=[], ruled_out=[dict(med["reading"]["candidates"][0])], **{"no_carrier~": True})
    ch = C.build(m, name="tuva-like")
    assert ch["target"]["carrier~"] is None and "bandlimit" not in ops(ch, enabled_only=False)
    assert "no band-limiting carrier" in {o["op"]: o["why"] for o in ch["omitted"]}["bandlimit"]
    kept = C.build(dict(m, reading=med["reading"]), name="disc")             # the same edge under a named disc: kept
    assert "bandlimit" in ops(kept)


def test_verify_skips_what_the_chain_left_off():
    """folk-tuva: crackle was disabled on purpose (the ticks are the playing), yet verify printed 'MISSED: clicks';
    radio-hindenburg: hum was added but the meter could not see it under the input, and verify printed 'MISSED: hum'."""
    base = {"bandwidth_oct": {}, "floor": {}, "shape_error_db": 1.0}
    off = dict(base, clicks={"in_chain": False, "target_per_s": 0.155, "rebuilt_per_s": 0.0}, hum={"present_match": True})
    assert C.missed(off) == []
    hum = dict(base, clicks={"in_chain": False}, hum={"present_match": False, "added": True, "target": -59.2, "rebuilt": None})
    lines = C.missed(hum)
    assert len(lines) == 1 and lines[0].startswith("NOTE:") and "below what the meter can see" in lines[0]
    col = dict(base, clicks={"in_chain": False}, hum={"present_match": True}, shape_error_db=9.2, colour_steps_ran=False)
    assert C.missed(col)[0].startswith("NOTE:") and "your recording's own tone" in C.missed(col)[0]
