"""The ear and the grade page on synthetic audio: plumbing and direction (which of two candidates is
closer), never an accuracy claim about real songs."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from rea_audio import config, ear, grade
from rea_audio.util import write_json, write_wav

SR = 44100
DUR = 12.0
BEAT = 0.5


@pytest.fixture(autouse=True)
def _own_home(scratch, monkeypatch):
    """Never the real ~/.rea-audio: no test reads the fitted weights or writes a grade there."""
    monkeypatch.setattr(config, "HOME", scratch / "home")


def _saw(f0: float, n: int, sr: int = SR, harmonics: int = 18) -> np.ndarray:
    t = np.arange(n) / sr
    y = np.zeros(n)
    for k in range(1, harmonics + 1):
        if k * f0 < sr / 2.2:
            y += np.sin(2 * np.pi * k * f0 * t) / k
    return y


def _note(f0: float, secs: float, decay: float = 0.12) -> np.ndarray:
    n = int(secs * SR)
    env = np.exp(-np.arange(n) / (decay * SR))
    env[: int(0.004 * SR)] *= np.linspace(0, 1, int(0.004 * SR))
    return _saw(f0, n) * env


def _song(pitches=(110.0, 110.0), semis: float = 0.0, clicks: bool = False, seed: int = 0):
    """(instrument, hits): a plucked saw on every beat."""
    rng = np.random.default_rng(seed)
    y = np.zeros(int(DUR * SR))
    hits = []
    for i in range(int(DUR / BEAT) - 1):
        t = 0.25 + i * BEAT
        f0 = pitches[i % len(pitches)]
        nt = _note(f0 * 2 ** (semis / 12), 0.3)
        a = int(t * SR)
        y[a:a + len(nt)] += 0.5 * nt
        hits.append({"t": t, "end": t + 0.3, "f0": f0})
        if clicks:
            c = int((t + 0.33) * SR)
            y[c:c + 40] += 0.6 * rng.standard_normal(40)
    return y.astype(np.float32), hits


def _others(seed: int = 1) -> np.ndarray:
    """What else is in the mix: a pad chord that comes and goes, and noise bursts off the beat."""
    rng = np.random.default_rng(seed)
    n = int(DUR * SR)
    t = np.arange(n) / SR
    pad = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) for f in (392.0, 494.0, 587.0, 784.0)) / 4
    pad *= 0.5 + 0.5 * np.sin(2 * np.pi * 0.23 * t) ** 2
    y = 0.35 * pad
    for i in range(int(DUR / BEAT)):
        if rng.random() < 0.5:
            a = int((0.1 + i * BEAT + rng.uniform(0, 0.3)) * SR)
            b = min(n, a + int(0.08 * SR))
            y[a:b] += 0.3 * rng.standard_normal(b - a) * np.exp(-np.arange(b - a) / (0.02 * SR))
    return y.astype(np.float32)


@pytest.fixture
def mix(scratch):
    inst, hits = _song()
    oth = _others()
    stem = inst + 0.2 * oth                       # the "separated" stem keeps a fifth of everything else
    master = inst + oth
    write_wav(scratch / "stem.wav", stem, SR)
    write_wav(scratch / "master.wav", master, SR)
    ref = {"stem": str(scratch / "stem.wav"), "master": str(scratch / "master.wav")}
    return {"dir": scratch, "inst": inst, "hits": hits, "oth": oth, "stem": stem, "ref": ref,
            "ctx": {"hits": hits, "pitched": True, "beats": [0.25 + i * BEAT for i in range(int(DUR / BEAT))]}}


def test_f0():
    f, clarity = ear.f0_of(_saw(110.0, 4096, ear.MSR), 50.0, 250.0)
    assert abs(f - 110.0) < 1.0 and clarity > 0.8
    assert ear.f0_of(np.zeros(4096), 50.0, 250.0)[0] is None


def test_the_instrument_itself_scores_high(mix):
    res = ear.compare((mix["inst"], SR), mix["ref"], mix["ctx"])
    assert res["score"] > 80, res["errs"]
    assert res["aspects"]["notes"]["err"] < 2 and res["aspects"]["tone"]["err"] < 3 and res["aspects"]["grit"]["err"] < 2
    assert res["reference"].startswith("stem, judged where")
    assert set(res["errs"]) == set(ear.ASPECTS) and res["verdict"] in ("great", "good")
    json.dumps(res)                                # the whole result is plain JSON


def test_wrong_notes_cost_notes(mix):
    good = ear.compare((mix["inst"], SR), mix["ref"], mix["ctx"])
    bad = ear.compare((_song(semis=3.0)[0], SR), mix["ref"], mix["ctx"])
    assert bad["aspects"]["notes"]["err"] > good["aspects"]["notes"]["err"] + 6
    assert bad["score"] < good["score"] - 15
    assert "not the note" in bad["aspects"]["notes"]["words"]


def test_clicks_cost_grit(mix):
    good = ear.compare((mix["inst"], SR), mix["ref"], mix["ctx"])
    bad = ear.compare((_song(clicks=True)[0], SR), mix["ref"], mix["ctx"])
    assert bad["aspects"]["grit"]["err"] > good["aspects"]["grit"]["err"] + 3
    assert "clicks" in bad["aspects"]["grit"]["words"]


def test_clean_rebuild_beats_a_cut_out_with_bleed(mix):
    """The point of the module: the stem is dirty, and a hit cut out of it (bleed and all) replayed on
    every beat must not beat the clean instrument, though a plain distance to the stem says it does."""
    stem, hits = mix["stem"], mix["hits"]
    # the hit of the stem with the most bleed under it
    worst = max(hits, key=lambda h: float(np.sum(mix["oth"][int(h["t"] * SR): int((h["t"] + 0.3) * SR)] ** 2)))
    a = int(worst["t"] * SR)
    cut = stem[a: a + int(0.3 * SR)] + 0.8 * mix["oth"][a: a + int(0.3 * SR)]     # separation left a lot under this one
    cand = ear.place((cut, SR), hits, DUR)
    clean = ear.compare((mix["inst"], SR), mix["ref"], mix["ctx"])
    dirty = ear.compare((cand, SR), mix["ref"], mix["ctx"])
    assert clean["score"] > dirty["score"] + 5, (clean["errs"], dirty["errs"])
    assert dirty["aspects"]["tone"]["numbers"]["extra_db"] > clean["aspects"]["tone"]["numbers"]["extra_db"]


def test_pump_is_movement(scratch):
    n = int(DUR * SR)
    t = np.arange(n) / SR
    body = (0.4 * _saw(55.0, n)).astype(np.float32)
    duck = (10 ** (-14 * (1 - ((t - 0.25) % BEAT) / BEAT) ** 2 / 20)).astype(np.float32)
    write_wav(scratch / "stem.wav", body * duck, SR)
    beats = [0.25 + i * BEAT for i in range(int(DUR / BEAT))]
    ctx = {"hits": [{"t": b, "end": b + BEAT, "f0": 55.0} for b in beats[:-1]], "beats": beats, "pitched": True}
    with_pump = ear.compare((body * duck, SR), str(scratch / "stem.wav"), ctx)
    flat = ear.compare((body, SR), str(scratch / "stem.wav"), ctx)
    assert with_pump["aspects"]["movement"]["err"] < 2
    assert flat["aspects"]["movement"]["err"] > with_pump["aspects"]["movement"]["err"] + 3
    assert "pump" in flat["aspects"]["movement"]["words"]
    assert with_pump["aspects"]["movement"]["numbers"]["ref_pump_db"] > 8
    assert with_pump["score"] > flat["score"]


def test_one_shot_and_silence(scratch):
    hit = (0.6 * _note(220.0, 0.4)).astype(np.float32)
    write_wav(scratch / "hit.wav", hit, SR)
    same = ear.compare(str(scratch / "hit.wav"), str(scratch / "hit.wav"))
    assert same["score"] > 95 and same["hits"] == 1
    late = np.concatenate([np.zeros(int(0.05 * SR), np.float32), hit])
    assert ear.compare((late, SR), str(scratch / "hit.wav"))["score"] > 90          # lined up on its own attack
    dull = np.convolve(hit, np.ones(24) / 24, mode="same").astype(np.float32)
    assert ear.compare((dull, SR), str(scratch / "hit.wav"))["aspects"]["tone"]["err"] > 2
    silent = ear.compare((np.zeros(len(hit), np.float32), SR), str(scratch / "hit.wav"))
    assert silent["score"] == 0.0 and silent["verdict"] == "bad"


def test_warp_and_offset_put_a_candidate_on_song_time(mix):
    # the candidate starts 1 s late on its own clock: both an offset and a warp undo it
    late = np.concatenate([np.zeros(SR, np.float32), mix["inst"]])
    a = ear.compare((late, SR), mix["ref"], dict(mix["ctx"], offset=-1.0))
    b = ear.compare((late, SR), mix["ref"], dict(mix["ctx"], warp={"song": [0.0, DUR], "cand": [1.0, DUR + 1.0]}))
    assert a["score"] > 80 and b["score"] > 80
    part = ear.compare((mix["inst"], SR), mix["ref"], dict(mix["ctx"], span=[4.0, 9.0]))
    assert part["score"] > 80 and 8 <= part["hits"] <= 11


def test_place_and_pick_moment(mix):
    hit = (0.5 * _note(110.0, 0.2)).astype(np.float32)
    y = ear.place((hit, SR), [{"t": 1.0, "end": 1.2, "f0": 220.0}, {"t": 2.0, "end": 2.05, "f0": 110.0}], 3.0,
                  root_hz=110.0, pitched=True)
    assert y.shape == (3 * SR, 2)
    assert np.abs(y[int(0.5 * SR)]).max() == 0 and np.abs(y[int(1.0 * SR): int(1.1 * SR)]).max() > 0.1
    assert np.abs(y[int(2.08 * SR): int(2.5 * SR)]).max() < 1e-6                  # let go at the note's end
    t0, t1 = ear.pick_moment(mix["ref"], mix["ctx"], 4.0)
    assert 0.0 <= t0 < t1 <= DUR and abs((t1 - t0) - 4.0) < 0.01


def _rows(n: int, seed: int = 0, version: int = ear.VERSION) -> list[dict]:
    """Grades by a listener who hears tone and nothing else."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        errs = {a: float(rng.uniform(0, 9)) for a in ear.ASPECTS}
        errs["level"] = errs["embed"] = None
        d = 2.0 * errs["tone"] / ear.UNIT
        rows.append({"id": f"r{seed}-{i}", "ts": f"2026-01-01T00:00:{i:02d}", "by": "t", "slug": "s", "instrument": "i",
                     "candidate": {"id": f"c{i}", "sha": f"sha{seed}-{i}"}, "grade": int(round(ear.grade_of(d))),
                     "ear_version": version, "errs": errs})
    return rows


def test_calibrate_moves_toward_the_grades(scratch, monkeypatch):
    monkeypatch.setattr(config, "HOME", scratch / "home")
    assert ear.weights() == ear.PRIOR
    none = ear.calibrate(save=False)
    assert none["used"] == 0 and none["beta"] == ear.PRIOR
    few = ear.calibrate(rows=_rows(4), save=False)
    many = ear.calibrate(rows=_rows(60), save=True)
    b0, bf, bm = ear.PRIOR, few["beta"], many["beta"]
    assert bm["tone"] > b0["tone"] and bm["grit"] < b0["grit"] and bm["notes"] < b0["notes"]
    assert abs(bf["grit"] - b0["grit"]) < abs(bm["grit"] - b0["grit"])            # four grades move it less than sixty
    assert many["pair_accuracy"] > 0.85 and many["pair_accuracy_loo"] > 0.8 and many["used"] == 60
    assert ear.weights_file().exists() and ear.weights()["tone"] == pytest.approx(bm["tone"], abs=1e-3)
    old = ear.calibrate(rows=_rows(10, version=ear.VERSION - 1), save=False)
    assert old["used"] == 0 and old["skipped"] == 10                              # another version's errors are not mixed in
    assert all(v >= 0 for v in bm.values())


def test_read_grades_last_one_wins(scratch, monkeypatch):
    monkeypatch.setattr(config, "HOME", scratch / "home")
    rows = _rows(3)
    again = dict(rows[0], id="later", ts="2026-02-01T00:00:00", grade=5)
    grade.append_grades(ear.grades_file(), rows + [again])
    with open(ear.grades_file(), "a", encoding="utf-8") as f:
        f.write("not json\n")
    got = ear.read_grades()
    assert len(got) == 3 and next(r for r in got if r["candidate"]["id"] == "c0")["grade"] == 5


# ------------------------------------------------------------------------------------------ the grade page

@pytest.fixture
def breakdown(scratch, mix, monkeypatch):
    monkeypatch.setattr(config, "HOME", scratch / "home")
    out = scratch / "out" / "fake-song"
    (out / "work" / "stems").mkdir(parents=True)
    write_wav(out / "work" / "stems" / "bass.wav", mix["stem"], SR)
    write_wav(out / "work" / "master.wav", mix["inst"] + mix["oth"], SR)
    hits = [{"t": h["t"], "end": h["end"], "db": 0.0, "f0": h["f0"]} for h in mix["hits"]]
    write_json(out / "work" / "instruments.json", {"instruments": [
        {"id": "01-bass", "role": "bass", "stem": "bass", "pitch": {"hz": 110.0}, "hit_list": hits,
         "recreation": {"patch": {"type": "tonal"}}}]})
    write_json(out / "track.json", {"bars": [{"n": i + 1, "t0": 0.25 + 2.0 * i, "t1": 2.25 + 2.0 * i, "beats": 4} for i in range(5)]})
    d = out / "remake" / "instruments" / "01-bass"
    write_wav(d / "sample.wav", mix["stem"][int(0.25 * SR): int(0.55 * SR)], SR)
    write_wav(d / "recreated.wav", 0.5 * _note(110.0, 0.3), SR)
    write_wav(scratch / "full.wav", mix["inst"], SR)
    write_json(out / "work" / "candidates.json", {"version": 1, "instruments": {"01-bass": [
        {"id": "exact", "label": "the instrument itself", "how": "synth", "wav": str(scratch / "full.wav"), "time": "song"}]}})
    return out


def _get(url: str):
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.status, r.headers.get("Content-Type"), r.read()


def _post(url: str, obj):
    req = urllib.request.Request(url, data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status, json.loads(r.read())


def test_grade_page_end_to_end(breakdown):
    found = grade.discover(breakdown)
    assert [c["id"] for c in found["01-bass"]] == ["exact", "lab-sample", "lab-patch"]
    s = grade.Session(breakdown, seconds=4.0, seed=3)
    assert len(s.instruments) == 1 and len(s.instruments[0]["cands"]) == 3
    assert not any(s.cache.iterdir())                                                    # nothing cut before the page starts
    assert s.wait(120)
    assert all(c["ear"] and c["ear"]["errs"] for c in s.instruments[0]["cands"])
    srv, url = grade.serve(s)
    assert url.startswith("http://127.0.0.1:") and srv.server_address[0] == "127.0.0.1"
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    th.start()
    try:
        code, ctype, html = _get(url)
        page = html.decode("utf-8")
        assert code == 200 and ctype.startswith("text/html")
        assert "http://" not in page and "https://" not in page and "//fonts" not in page    # no external requests
        assert all(ord(ch) < 0x2190 for ch in page)                                          # no emoji, no icon glyphs
        assert "placeholder" not in page and "border-radius:2px" in page and "Instrument Serif" in page
        st = json.loads(_get(url + "state")[2])
        ins = st["instruments"][0]
        assert ins["id"] == "01-bass" and sorted(c["blind"] for c in ins["cands"]) == ["A", "B", "C"]
        assert all(set(c) == {"blind", "token"} for c in ins["cands"])                       # blind until graded
        for tok in (ins["master"], ins["stem"], ins["cands"][0]["token"]):
            code, ctype, wav = _get(url + "clip/" + tok)
            assert code == 200 and ctype == "audio/wav" and wav[:4] == b"RIFF" and len(wav) > 100000
        with pytest.raises(urllib.error.HTTPError):
            _get(url + "clip/nope")
        with pytest.raises(urllib.error.HTTPError):
            _post(url + "grade", {"instrument": "99-nope", "grades": []})
        exact = next(c["blind"] for c in s.instruments[0]["cands"] if c["cand"]["id"] == "exact")
        grades = [{"blind": b, "grade": 5 if b == exact else 2, "word": "same" if b == exact else "rough"} for b in "ABC"]
        code, res = _post(url + "grade", {"instrument": "01-bass", "grades": grades + [{"blind": "Z", "grade": 9}]})
        assert code == 200 and res["saved"] == 3 and res["fit"]["used"] == 3
        assert {r["label"] for r in res["reveal"]} >= {"the instrument itself"}
        st = json.loads(_get(url + "state")[2])
        assert st["saved"] == 3 and all("label" in c and "ear_score" in c for c in st["instruments"][0]["cands"])
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)
        s.close()
    assert not s.cache.exists()
    for p in (breakdown / "work" / "grades.jsonl", ear.grades_file()):
        rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 3
        r = next(r for r in rows if r["candidate"]["id"] == "exact")
        assert r["grade"] == 5 and r["word"] == "same" and r["slug"] == "fake-song" and r["instrument"] == "01-bass"
        assert r["ear_version"] == ear.VERSION and set(r["errs"]) == set(ear.ASPECTS) and r["moment"][1] - r["moment"][0] == pytest.approx(4.0, abs=0.01)
    assert ear.weights_file().exists() and len(ear.read_grades()) == 3
    # the ear itself already puts the instrument above the two one-shot rebuilds
    by = {c["cand"]["id"]: c["ear"]["score"] for c in s.instruments[0]["cands"]}
    assert by["exact"] > by["lab-patch"]


def test_grade_main_refuses_a_folder_that_is_no_breakdown(scratch):
    with pytest.raises(SystemExit):
        grade.main([str(scratch)])


# ------------------------------------------------------------------------------------------ v3: clipping, octaves, hit lists, honesty

def test_clipping_costs_clip(mix):
    good = ear.compare((mix["inst"], SR), mix["ref"], mix["ctx"])
    hard = np.clip(4.0 * mix["inst"], -1.0, 1.0)
    bad = ear.compare((hard, SR), mix["ref"], mix["ctx"])
    quiet = ear.compare((0.4 * hard, SR), mix["ref"], mix["ctx"])             # clipped, then turned down: still flat tops
    assert good["aspects"]["clip"]["err"] == 0.0 and good["aspects"]["clip"]["words"] == "no clipping"
    assert bad["aspects"]["clip"]["err"] > 4 and quiet["aspects"]["clip"]["err"] > 4
    assert "clipped" in bad["aspects"]["clip"]["words"] and bad["aspects"]["clip"]["numbers"]["clipped_samples"] > 100
    assert quiet["aspects"]["clip"]["numbers"]["clipped_samples"] == 0
    assert bad["score"] < good["score"] - 10
    st = ear.clip_stats((hard, SR))
    assert st["share"] > 0.3 and ear.clip_stats((mix["inst"], SR))["share"] == 0.0


def test_octaves_against_the_stem(mix):
    good = ear.compare((mix["inst"], SR), mix["ref"], mix["ctx"])
    jumpy = ear.compare((_song(pitches=(110.0, 220.0))[0], SR), mix["ref"], mix["ctx"])   # every other note an octave up
    up = ear.compare((_song(semis=12.0)[0], SR), mix["ref"], mix["ctx"])                  # the whole part an octave up
    n = jumpy["aspects"]["notes"]["numbers"]
    assert good["independent"]["octave_agreement"] > 0.9
    assert 0.3 <= jumpy["independent"]["octave_agreement"] <= 0.7 and n["octave_off"] >= 5
    assert "jumps between octaves" in jumpy["aspects"]["notes"]["words"]
    assert up["independent"]["octave_agreement"] < 0.2 and "octave away" in up["aspects"]["notes"]["words"]
    assert jumpy["aspects"]["notes"]["err"] > up["aspects"]["notes"]["err"] > good["aspects"]["notes"]["err"] + 4


def _drums(times, n, seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros(n, np.float32)
    for t in times:
        a = int(t * SR)
        m = min(n - a, int(0.06 * SR))
        y[a:a + m] += (0.5 * rng.standard_normal(m) * np.exp(-np.arange(m) / (0.012 * SR))).astype(np.float32)
    return y


def test_a_bad_hit_list_is_caught_and_replaced(scratch):
    n = int(DUR * SR)
    times = [0.25 + i * 0.25 for i in range(int((DUR - 0.5) / 0.25))]
    write_wav(scratch / "hat.wav", _drums(times, n), SR)
    good_hits = [{"t": t, "end": t + 0.06} for t in times]
    rng = np.random.default_rng(3)
    bad_hits = [{"t": t + (0.11 if rng.random() < 0.5 else 0.0), "end": t + 0.17} for t in times]
    cand = (_drums(times, n, seed=1), SR)
    ok = ear.compare(cand, str(scratch / "hat.wav"), {"hits": good_hits, "pitched": False})
    bad = ear.compare(cand, str(scratch / "hat.wav"), {"hits": bad_hits, "pitched": False})
    assert ok["hit_check"]["used"] == "hit list" and ok["hit_check"]["landed"] >= 0.9 and not ok["warnings"]
    assert bad["hit_check"]["landed"] < ear.HIT_LAND_MIN and bad["hit_check"]["used"] == "stem onsets"
    assert bad["warnings"] and "land on an onset" in bad["warnings"][0]
    assert abs(bad["judged_hits"] - len(times)) <= 6                  # judged on the stem's own hits
    trusted = ear.compare(cand, str(scratch / "hat.wav"), {"hits": bad_hits, "pitched": False, "trust_hits": True})
    assert trusted["hit_check"] is None


def test_independent_numbers_and_confidence(mix):
    flat = {a: 0.0 for a in ear.ASPECTS}                              # an ear that likes everything
    same = ear.compare((mix["inst"], SR), mix["ref"], dict(mix["ctx"], weights=flat))
    late = np.concatenate([np.zeros(int(0.23 * SR), np.float32), mix["inst"]])[:len(mix["inst"])]
    off = ear.compare((late, SR), mix["ref"], dict(mix["ctx"], weights=flat))
    for r in (same, off):
        assert r["score"] == 100.0 and set(r["independent"]) >= {"envelope_r", "onset_f", "logmel_to_clean_db", "octave_agreement"}
    assert same["independent"]["envelope_r"] > 0.8 and same["independent"]["onset_f"] > 0.8
    assert off["independent"]["onset_f"] < 0.5 and off["confidence"] < same["confidence"] - 0.3
    assert off["confidence_words"].startswith("the score says 100/100, but")
    assert same["calibration"]["grades"] == 0 and "prior" in same["calibration"]["note"]


def test_clean_target_number(mix, scratch):
    one = mix["inst"][int(0.25 * SR): int(0.55 * SR)]
    write_wav(scratch / "target.wav", one, SR)
    ctx = dict(mix["ctx"], clean_target=str(scratch / "target.wav"))
    good = ear.compare((mix["inst"], SR), mix["ref"], ctx)
    dull = np.convolve(mix["inst"], np.ones(32) / 32, mode="same").astype(np.float32)
    bad = ear.compare((dull, SR), mix["ref"], ctx)
    assert good["independent"]["logmel_to_clean_db"] < 2.0 < bad["independent"]["logmel_to_clean_db"]


def test_calibration_is_held_near_the_prior_until_20_grades(scratch, monkeypatch):
    monkeypatch.setattr(config, "HOME", scratch / "home")
    rows = _rows(9)
    for i, r in enumerate(rows):                                      # the seed set: nearly all 2s
        r["grade"] = 5 if i == 0 else 1 if i == 1 else 2
        r["source"] = "said about the whole project; the number is Claude's reading of the words"
    few = ear.calibrate(rows=rows, save=True)
    for a, b in few["beta"].items():
        p = ear.PRIOR[a]
        assert p * 0.5 - 1e-9 <= b <= p * 1.5 + 1e-9, (a, b)
    assert few["grades"] == 9 and few["anchors"] == 2 and few["common_grade"] == 2 and few["blind"] == 0
    assert few["from_words"] == 9 and few["max_move"] == ear.MAX_MOVE and few["beats_constant"] is not None
    assert "2 of them away from the common grade 2" in few["note"] and "within 50%" in few["note"]
    cal = ear.calibration()
    assert cal["grades"] == 9 and cal["anchors"] == 2
    many = ear.calibrate(rows=_rows(60), save=False)
    assert many["max_move"] is None and "within 50%" not in many["note"]


def test_remeasure_writes_an_overlay_not_the_grades(breakdown, scratch):
    old = {"id": "old1", "ts": "2026-01-01T00:00:00", "by": "listener", "slug": "fake-song", "instrument": "01-bass",
           "candidate": {"id": "exact", "wav": str(scratch / "full.wav"), "time": "song", "sha": "x"},
           "grade": 4, "weight": 1.0, "ear_version": ear.VERSION - 1, "errs": {"notes": 1.0}, "moment": [2.0, 6.0]}
    grade.append_grades(ear.grades_file(), [old])
    before = ear.grades_file().read_text(encoding="utf-8")
    assert ear.calibrate(save=False)["used"] == 0
    rep = ear.remeasure(breakdown.parent)
    assert rep["remeasured"] == 1 and ear.remeasured_file().exists()
    assert ear.grades_file().read_text(encoding="utf-8") == before
    got = ear.read_grades()[0]
    assert got["ear_version"] == ear.VERSION and set(got["errs"]) == set(ear.ASPECTS) and got["grade"] == 4
    assert ear.calibrate(save=False)["used"] == 1 and ear.remeasure(breakdown.parent)["remeasured"] == 0


def test_set_file_pairs_mix_and_whole_tracks(breakdown, scratch):
    write_wav(scratch / "half.wav", 0.5 * _song(semis=3.0)[0], SR)
    write_wav(scratch / "a.wav", 0.5 * _others(), SR)
    sp = scratch / "set.json"
    write_json(sp, {"version": 1, "name": "first", "seconds": 3, "rows": [
        {"id": "bass-1", "kind": "pair", "instrument": "01-bass", "title": "Bass", "moment": [2.0, 5.0],
         "cands": [{"candidate": "exact"}, {"label": "wrong notes", "wav": str(scratch / "half.wav"), "time": "song"}]},
        {"id": "mix-1", "kind": "pair", "instrument": "mix", "title": "Mix", "moment": [1.0, 4.0],
         "cands": [{"label": "old", "wav": [str(scratch / "full.wav"), str(scratch / "a.wav")], "time": "song"},
                   {"label": "new", "wav": str(scratch / "full.wav"), "time": "song"}]},
        {"id": "heard-1", "kind": "heard", "instrument": "01-bass", "title": "Bass, heard in the project",
         "cands": [{"label": "bass track", "wav": str(scratch / "full.wav"), "time": "song"}]},
        {"id": "gone", "kind": "pair", "instrument": "01-bass", "cands": [{"label": "x", "wav": str(scratch / "nope.wav")}]},
        {"id": "nocand", "kind": "pair", "instrument": "01-bass", "cands": [{"candidate": "nope"}]}]})
    t0 = time.monotonic()
    s = grade.Session(breakdown, seed=1, set_file=sp)
    assert time.monotonic() - t0 < 5 and not any(s.cache.iterdir())
    assert [x["id"] for x in s.instruments] == ["bass-1", "mix-1", "heard-1"] and len(s.skipped) == 2
    st = s.state()
    assert st["set"] == "first" and [len(x["cands"]) for x in st["instruments"]] == [2, 2, 1]
    assert [r["label"] for r in st["instruments"][1]["refs"]] == ["original mix"]
    tok = st["instruments"][2]["cands"][0]["token"]
    p = s.clip_path(tok)
    import soundfile as sf
    assert p.exists() and abs(sf.info(str(p)).duration - DUR) < 0.05                     # a whole track is the whole song
    assert s.wait(180)
    bass = s.instruments[0]
    by = {c["cand"]["label"]: c["ear"]["score"] for c in bass["cands"]}
    assert by["the instrument itself"] > by["wrong notes"]
    assert s.instruments[1]["cands"][0]["ear"]["errs"] and s.instruments[2]["cands"][0]["ear"]["errs"]
    res = s.grade("bass-1", [{"blind": "A", "grade": 4}, {"blind": "B", "grade": 2}])
    assert res["saved"] == 2 and "rests on 2 grades" in res["fit"]["note"]
    rows = [json.loads(x) for x in (breakdown / "work" / "grades.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {r["section"] for r in rows} == {"bass-1"} and all(r["set"] == "first" and r["kind"] == "pair" for r in rows)
    assert all(r["moment"] == [2.0, 5.0] and r["source"] == "grade-page set first" for r in rows)
    s.close()
