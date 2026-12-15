"""sfx / foley events on synthetic sounds with known anatomy."""

import numpy as np
import pytest

from rea_audio import events

SR = 44100


def burst(kind, length=0.3, f=440.0, decay=0.08, seed=0):
    t = np.arange(int(length * SR)) / SR
    rng = np.random.default_rng(seed)
    if kind == "noise":
        x = rng.standard_normal(len(t))
    elif kind == "tone":
        x = np.sin(2 * np.pi * f * t)
    else:  # thump: low sine
        x = np.sin(2 * np.pi * 60 * t)
    return (x * np.exp(-t / decay)).astype(np.float32)


def scene():
    y = np.zeros(int(4 * SR), np.float32)
    for k, (kind, at) in enumerate([("noise", 0.5), ("tone", 1.5), ("thump", 2.5), ("noise", 3.3)]):
        b = burst(kind, seed=k)
        a = int(at * SR)
        y[a:a + len(b)] += b
    return y


def test_finds_each_event():
    res = events.analyse(scene(), SR)
    starts = [e["start"] for e in res["events"]]
    for at in (0.5, 1.5, 2.5, 3.3):
        assert any(abs(s - at) < 0.03 for s in starts), (at, starts)


def test_anatomy_words_and_pitch():
    res = events.analyse(scene(), SR)
    by = {round(e["start"], 1): e for e in res["events"]}
    tone = min(res["events"], key=lambda e: abs(e["start"] - 1.5))
    thump = min(res["events"], key=lambda e: abs(e["start"] - 2.5))
    noise = min(res["events"], key=lambda e: abs(e["start"] - 0.5))
    assert tone["f0_hz"] == pytest.approx(440, rel=0.03)
    assert "tonal" in tone["character"]
    assert "low thump" in thump["character"]
    assert "noisy / broadband" in noise["character"]


def test_repeated_sound_shares_a_family():
    res = events.analyse(scene(), SR)
    ns = [e for e in res["events"] if abs(e["start"] - 0.5) < 0.03 or abs(e["start"] - 3.3) < 0.03]
    assert len(ns) == 2 and ns[0]["family"] == ns[1]["family"]


def test_recipe_resynthesis_matches_better_than_wrong_recipe():
    e = burst("tone")
    a = events.anatomy(e, SR)
    rc = events.recipe(a)
    good = events.similarity(e, events.render(rc, SR), SR)
    wrong = events.similarity(e, burst("noise"), SR)
    assert good > wrong + 0.1
