"""rea_audio.dsynth.drums on synthetic audio: the renderer, the hit preparation, the measured start
and the files. Plumbing only (CPU, numpy); the two torch tests skip where torch is not installed
(the main env), and run in rea-audio's torch env:

    D:/cache/rea-audio/envs/torch/Scripts/python.exe -m pytest tests/test_dsynth_drums.py -q -p no:cacheprovider
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from rea_audio.dsynth import drums as D

SR = 44100


def _doc(role="kick", ms=300.0, **params):
    cfg = D.role_config(role)
    return D.to_doc(cfg, params, ms)


def _kick_doc():
    return _doc("kick", 300.0, f_hz=[50.0, 50.0, 80.0, 300.0], drop1_st=[24.0, 12.0, 0.0, 0.0],
                level_db=[-3.0, -60.0, -60.0, -60.0], decay_ms=[120.0] * 4, noise_db=[-80.0] * D.NB,
                click_db=[-80.0] * D.NB)


def test_band_masks_are_a_partition():
    m = D.band_masks(4096, SR)
    assert m.shape == (D.NB, 2049)
    f = np.fft.rfftfreq(4096, 1 / SR)
    assert np.allclose(m.sum(0)[f >= 20.0], 1.0)
    assert m[:, 0].sum() == 0.0 and m[:, 1].sum() < 0.5       # no DC, no rumble under 20 Hz


def test_render_is_deterministic_and_finite():
    for role in ("kick", "snare", "hat", "perc", "foley"):
        doc = _doc(role)
        a, b = D.render(doc, SR), D.render(doc, SR)
        assert a.shape == (int(round(0.3 * SR)),)
        assert np.isfinite(a).all() and np.abs(a).max() > 1e-4
        assert np.array_equal(a, b)
    doc = _doc("snare")
    assert not np.allclose(D.render(doc, SR, seed=0), D.render(doc, SR, seed=1))


def test_a_biased_shaper_leaves_no_dc_in_the_one_shot():
    doc = _doc("kick", 300.0, f_hz=[50.0] * 4, bias=[0.5] * 4, drive_db=[24.0] * 4, level_db=[-6.0] * 4,
               decay_ms=[150.0] * 4, noise_db=[-80.0] * D.NB, click_db=[-80.0] * D.NB)
    y = D.render(doc, SR)
    assert abs(y.mean()) < 0.03 * np.sqrt(np.mean(y ** 2))                      # a raw biased shaper leaves ~30 %
    assert abs(y[0]) < 0.05 * np.abs(y).max()                                   # and it still starts from silence


def test_render_rate_does_not_change_the_sound():
    doc = _kick_doc()
    a, b = D.render(doc, 44100), D.render(doc, 48000)
    fa = np.fft.rfftfreq(1 << 16, 1 / 44100)[np.argmax(np.abs(np.fft.rfft(a[4000:], 1 << 16)))]
    fb = np.fft.rfftfreq(1 << 16, 1 / 48000)[np.argmax(np.abs(np.fft.rfft(b[4400:], 1 << 16)))]
    assert abs(fa - 50.0) < 3.0 and abs(fb - 50.0) < 3.0
    assert abs(len(a) / 44100 - len(b) / 48000) < 1e-3


def test_kick_pitch_drops_from_start_to_end():
    y = D.render(_kick_doc(), SR)
    first_half_cycle = int(np.where(np.diff(np.signbit(y[1:])))[0][0])
    late = np.where(np.diff(np.signbit(y[6000:12000])))[0]
    assert first_half_cycle < np.median(np.diff(late)) / 3                      # starts over 3x higher than it ends


def test_variation_moves_level_colour_and_decay():
    doc = _doc("snare")
    doc["layers"] = [{"gain_db": -6.0, "band_db": [0.0] * D.NB, "decay_scale": 1.0}, {"gain_db": 0.0}]
    doc["round_robins"] = [{}, {"band_db": [0.0] * 6 + [6.0] * 6, "decay_scale": 0.5, "seed": 3}]
    hard, soft = D.render(doc, SR, D.variation(doc, 1, 0)), D.render(doc, SR, D.variation(doc, 0, 0))
    assert np.allclose(soft, hard * 10 ** (-6 / 20), atol=1e-9)
    rr = D.render(doc, SR, D.variation(doc, 1, 1))
    cen = lambda y: float((np.abs(np.fft.rfft(y)) * np.fft.rfftfreq(len(y), 1 / SR)).sum() / np.abs(np.fft.rfft(y)).sum())
    assert cen(rr) > cen(hard)
    assert np.sum(rr[SR // 10:] ** 2) < np.sum(hard[SR // 10:] ** 2)


def test_stereo_render_has_the_measured_width():
    doc = _doc("hat")
    assert np.array_equal(*D.render_stereo(doc, SR).T)                          # no measurement: mono on both sides
    doc["stereo"] = {"band_corr": [0.2] * D.NB}
    doc["params"]["metal_db"] = [-90.0] * D.NB
    doc["params"]["click_db"] = [-90.0] * D.NB
    y = D.render_stereo(doc, SR)
    r = float(np.corrcoef(y[:, 0], y[:, 1])[0, 1])
    assert 0.0 < r < 0.45


def test_stereo_partials_get_the_band_width_and_keep_their_pitch():
    doc = _kick_doc()
    doc["stereo"] = {"band_corr": [0.5] * D.NB}                                 # side / mid power = 1 / 3
    y = D.render_stereo(doc, SR)
    mid, side = y.mean(axis=1), (y[:, 0] - y[:, 1]) / 2
    assert 0.2 < np.sum(side ** 2) / np.sum(mid ** 2) < 0.5
    mono = D.render(doc, SR)
    f = np.fft.rfftfreq(1 << 16, 1 / SR)
    peak = lambda v: f[np.argmax(np.abs(np.fft.rfft(v[4000:], 1 << 16)))]
    assert abs(peak(mid) - peak(mono)) < 1.0


def test_measure_width_reads_a_stereo_stem():
    rs = np.random.RandomState(0)
    n = SR
    common, a, b = rs.standard_normal(n), rs.standard_normal(n), rs.standard_normal(n)
    wide = np.stack([common + a, common + b], axis=1)
    w = D.measure_width(wide, SR, [(0.1, 0.15), (0.3, 0.15), (0.5, 0.15), (0.7, 0.15)])
    assert w and 0.3 < float(np.mean(w["band_corr"][4:])) < 0.7                 # true correlation 0.5
    mono = np.stack([common, common], axis=1)
    assert min(D.measure_width(mono, SR, [(0.1, 0.15), (0.3, 0.15), (0.5, 0.15)])["band_corr"]) > 0.99
    assert D.measure_width(common[:, None], SR, [(0.1, 0.15)] * 3) is None


def _stem(template, times, sr=SR, seconds=6.0, bleed=0.2, seed=0):
    rs = np.random.RandomState(seed)
    y = rs.standard_normal(int(seconds * sr)) * bleed * np.sqrt(np.mean(template ** 2))
    for t in times:
        a = int(round(t * sr))
        y[a:a + len(template)] += template
    return y


def test_cut_and_align_recovers_a_replayed_hit():
    tpl = D.render(_kick_doc(), SR)[:int(0.2 * SR)]
    true = np.arange(12) * 0.45 + 0.2
    rs = np.random.RandomState(1)
    listed = true + rs.uniform(-0.004, 0.004, len(true))                        # the hit list is a few ms off
    y = _stem(tpl, true)
    picks = D.pick_hits([{"t": float(t), "db": 0.0} for t in listed], [], 0.2)
    al = D.cut_and_align(y, SR, picks, 0.2)
    assert al["same"] and al["group"].all() and np.median(al["corr"]) > 0.9
    pre = int(D.PRE_S * SR)
    st = al["stack"][pre:pre + 4000]
    c = np.correlate(st, tpl[:4000], "full")
    assert c.max() / np.sqrt(np.sum(st ** 2) * np.sum(tpl[:4000] ** 2)) > 0.95
    assert abs(int(np.argmax(c)) - 3999) <= int(0.003 * SR)                     # the attack sits PRE_S into the frame


def test_pick_hits_prefers_hits_without_a_neighbour():
    hits = [{"t": 1.0, "db": 0.0}, {"t": 2.0, "db": 0.0}, {"t": 3.0, "db": 0.0}]
    picks = D.pick_hits(hits, [1.99, 3.1], 0.3)
    assert picks[0]["t"] == 1.0 and picks[0]["clean"]
    assert not next(p for p in picks if p["t"] == 2.0)["clean"]
    assert next(p for p in picks if p["t"] == 3.0)["valid_s"] < 0.11            # cut short by the hit at 3.1


def test_detect_onsets_finds_separate_bursts():
    rs = np.random.RandomState(0)
    y = rs.standard_normal(4 * SR) * 1e-3
    for t in (0.5, 1.3, 2.4, 3.1):
        a = int(t * SR)
        y[a:a + 4000] += rs.standard_normal(4000) * np.exp(-np.arange(4000) / 800.0)
    got = D.detect_onsets(y, SR)
    assert len(got) == 4
    assert all(abs(g - t) < 0.02 for g, t in zip(got, (0.5, 1.3, 2.4, 3.1)))


def test_clap_bursts_are_measured():
    rs = np.random.RandomState(0)
    n = int(0.2 * SR)
    hits = []
    for _ in range(8):
        y = np.zeros(n)
        for d in (0.002, 0.014, 0.026):
            a = int(d * SR)
            y[a:] += rs.standard_normal(n - a) * np.exp(-np.arange(n - a) / (0.002 * SR))
        hits.append(y)
    b = D.clap_bursts(np.stack(hits), SR)
    assert len(b) == 3 and abs(b[1] - 12.0) < 2.5 and abs(b[2] - 24.0) < 2.5
    one = np.stack([rs.standard_normal(n) * np.exp(-np.arange(n) / (0.02 * SR)) for _ in range(8)])
    assert D.clap_bursts(one, SR) == [0.0]


def test_measured_start_reads_the_kick():
    tpl = D.render(_kick_doc(), SR)
    true = np.arange(10) * 0.5 + 0.2
    y = _stem(tpl, true, bleed=0.05)
    al = D.cut_and_align(y, SR, D.pick_hits([{"t": float(t), "db": 0.0} for t in true], [], 0.28), 0.28)
    cfg, start, notes = D.measured_start(al, SR, "kick")
    assert cfg["K"] == 4 and abs(notes["f_end_hz"] - 50.0) < 6.0
    assert notes["f_start_hz"] > 2 * notes["f_end_hz"]
    doc = D.to_doc(cfg, start, 280.0)
    assert set(doc["params"]) == set(D.active(cfg))
    assert np.isfinite(D.render(doc, SR)).all()


def test_units_round_trip():
    cfg = D.role_config("snare")
    for k in D.active(cfg):
        v = D.complete({}, cfg)[k]
        assert np.allclose(D.from_unit_np(k, cfg, D.to_unit(k, cfg, v)), v, rtol=1e-3, atol=1e-3)


def test_layers_follow_what_was_measured():
    var = {"loudness_quantiles_db": [-9.0, -4.0, 0.0], "loudness_spread_db": 9.0, "band_slope_db_per_db": [0.0] * 6 + [0.3] * 6,
           "band_scatter_db": [2.0] * D.NB, "decay_slope_log_per_db": 0.01, "decay_scatter_log": 0.1, "same_recording": False}
    layers, rr = D.layers_from(var)
    assert [l["gain_db"] for l in layers] == [-9.0, -4.0, 0.0]
    assert layers[0]["band_db"][-1] == pytest.approx(-2.7) and layers[-1]["band_db"] == [0.0] * D.NB   # soft hits are darker
    assert rr[0]["band_db"] == [0.0] * D.NB and rr[1]["seed"] != rr[2]["seed"]
    assert max(abs(v) for v in rr[1]["band_db"]) <= 3.0
    flat, same = D.layers_from({**var, "loudness_spread_db": 0.5, "same_recording": True})
    assert [l["gain_db"] for l in flat] == [-8.0, -4.0, 0.0] and all(r["seed"] == 0 for r in same)


def test_one_shots_and_sfz(scratch):
    import soundfile as sf
    doc = _doc("snare", 150.0)
    doc["layers"], doc["round_robins"] = D.layers_from({
        "loudness_quantiles_db": [-6.0, -3.0, 0.0], "loudness_spread_db": 6.0, "band_slope_db_per_db": [0.1] * D.NB,
        "band_scatter_db": [1.0] * D.NB, "decay_slope_log_per_db": 0.0, "decay_scatter_log": 0.05, "same_recording": False})
    files = D.render_set(doc, scratch / "oneshot", "02-snare")
    assert len(files) == 9
    info = sf.info(str(scratch / "oneshot" / "02-snare_v3_rr1.wav"))
    assert info.samplerate == 48000 and info.subtype == "PCM_24"
    assert files[-3]["peak_dbfs"] == pytest.approx(-1.0, abs=0.05)             # hardest layer, first round robin
    assert files[0]["peak_dbfs"] < files[-3]["peak_dbfs"] - 3
    sfz = D.sfz_text("02-snare", files, key=38)
    assert sfz.count("<region>") == 9 and sfz.count("<group>") == 3
    assert "key=38" in sfz and "seq_position=3" in sfz and "lovel=1 " in sfz and "hivel=127" in sfz


def test_lmms_test_project_and_kicker():
    doc = _kick_doc()
    k = D.kicker_guess(doc)
    assert k["endfreq"] == pytest.approx(50.0) and k["startfreq"] == pytest.approx(200.0)
    assert all(lo <= k[n] <= hi for n, (lo, hi) in D.KICKER_RANGE.items())
    xml = D.test_project([("kick", D.kicker_xml(k), 57)])
    root = ET.fromstring(xml.split("<!DOCTYPE lmms-project>")[1])
    el = root.find(".//instrument[@name='kicker']/kicker")
    assert el is not None and el.get("version") == "1" and float(el.get("endfreq")) == pytest.approx(50.0)
    assert root.find(".//pattern/note").get("key") == "57"


def test_describe_names_every_layer():
    lines = D.describe(_doc("hat"))
    assert any(l.startswith("metal") for l in lines) and any(l.startswith("noise") for l in lines)
    assert sum(l.startswith("partial") for l in D.describe(_kick_doc())) == 4


def test_torch_and_numpy_render_the_same_sound():
    torch = pytest.importorskip("torch")
    for role in ("kick", "snare", "hat"):
        doc = _doc(role, 120.0)
        cfg = doc["config"]
        n = D.length_samples(doc, SR)
        p = D.complete(doc["params"], cfg)
        B = D.TorchBackend(torch, "cpu")
        nz, ck = D.white(n, 0)[None], D.white(n, 7919)[None]
        a = D.synth({k: v[None] for k, v in p.items()}, cfg, n, SR, D.NumpyBackend(), nz, ck)[0]
        b = D.synth({k: B.A(v[None]) for k, v in p.items()}, cfg, n, SR, B, B.A(nz), B.A(ck))[0].numpy()
        assert np.max(np.abs(a - b)) < 2e-3 * max(1.0, np.max(np.abs(a)))


def test_fit_lowers_the_loss_on_a_known_kick():
    pytest.importorskip("torch")
    tpl = D.render(_kick_doc(), SR)
    true = np.arange(8) * 0.5 + 0.2
    y = _stem(tpl, true, bleed=0.05)
    al = D.cut_and_align(y, SR, D.pick_hits([{"t": float(t), "db": 0.0} for t in true], [], 0.25), 0.25)
    cfg, start, _ = D.measured_start(al, SR, "kick")
    res = D.fit(al["hits"], al["valid"], np.ones(len(al["hits"])), SR, cfg, start, steps=60, pop=4, device="cpu")
    assert res["history"][-1][1] < res["history"][0][1] * 0.8
    assert set(res["params"]) == set(D.active(cfg)) and len(res["hit_gain_db"]) == len(al["hits"])
