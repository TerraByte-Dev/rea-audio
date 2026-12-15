"""Generated fixtures only. No setup, model weights, LMMS, network or listening device."""

from pathlib import Path
import json

import numpy as np
import pytest
import soundfile as sf

from rea_audio import form, quick, rhythm, studio
from rea_audio.dsynth import oneshot
from rea_audio.inspect import brief
from rea_audio.util import write_json


def test_clock_recovers_first_bar_without_shifting_real_pickup():
    fit = {"bar_len": 1.84, "phase": -0.007}
    bars = rhythm.grid_bars(fit, np.arange(0, 29.44, 0.46), 29.44, 4)
    assert len(bars) == 16 and bars[0]["t0"] == 0
    assert bars[0]["t1"] == bars[1]["t0"] == 1.833
    assert rhythm.grid_bars(fit, np.arange(0.46, 29.44, 0.46), 29.44, 4)[0]["t0"] == 1.833


def test_short_break_under_sustained_music():
    bars = [dict(n=i + 1, t0=2 * i, t1=2 * i + 2) for i in range(16)]
    sections = form.sections_from(bars, 32, [(0, 32, "intro")], np.ones((16, 12)))
    levels = dict(
        drums=[-8] * 8 + [-40, -26] + [-8] * 6,
        other=[-40] * 4 + [-11] * 12,
        bass=[-8] * 12 + [-55] + [-9] * 3,
        guitar=[-99] * 2 + [-44] * 14,
    )
    form.split_on_parts(sections, bars, levels, [-6] * 16)
    assert [(s["bar0"], s["bar1"]) for s in sections] == [(1, 4), (5, 8), (9, 10), (11, 16)]
    assert sections[-1]["boundary_by"] == "drums in"
    assert all(a["end"] == b["start"] for a, b in zip(sections, sections[1:]))
    assert form.novelty_bounds(np.ones((24, 12))) == [0]


def test_quick_steady_grid_and_pitch():
    sr = 8000
    t = np.arange(12 * sr) / sr
    attack = t % 0.48
    y = np.sin(2 * np.pi * 156 * t) * np.exp(-attack * 36)
    beats = quick.pulse(y, sr)
    assert 60 / np.median(np.diff(beats["beats"])) == pytest.approx(125, abs=0.2)
    assert quick.pulse(y * 0, sr)["beats"] == []
    assert quick.pulse(np.zeros(100), sr)["beats"] == []
    note = quick.pitches(np.sin(2 * np.pi * 440 * t[:sr]), sr)
    assert note["notes"][0]["pitch"] == 69
    assert quick.pitches(np.zeros(sr), sr)["notes"] == []


def test_stereo_sum_across_block_boundary(tmp_path):
    n = 512 * 640 + 999
    y = np.random.default_rng(5).normal(size=(n, 2)).astype("f") * 0.13
    quick.split(y, tmp_path)
    parts = [sf.read(tmp_path / f"{key}.wav", dtype="float32")[0] for key in ("bass", "drums", "other")]
    assert all(x.shape == y.shape and np.std(x) > 0.001 for x in parts)
    assert np.max(abs(sum(parts) - y)) < 1e-6


def test_resynthesis_is_deterministic_and_changes_phase(tmp_path):
    sr = 22050
    t = np.arange(sr // 5) / sr
    x = np.random.default_rng(44).normal(size=len(t)) * np.exp(-t * 20)
    recipe = json.loads(json.dumps(oneshot.analyse(x, sr)))
    a, b = [oneshot.render(recipe, seed) for seed in (1, 2)]
    assert np.array_equal(oneshot.render(recipe, 1), a)
    assert not np.allclose(a, b)
    assert abs(np.corrcoef(a, x)[0, 1]) < 0.25
    assert 0.9 < np.max(abs(a)) < 1
    assert len(oneshot.render(recipe, 1, pitch=12)) == round(len(x) / 2)
    sample = tmp_path / "hit.wav"
    sf.write(sample, x / 4, sr)
    item = dict(id="01-hat", role="hat", stem="drums", sample={"sample": "hit.wav"}, sfz_key=42)
    write_json(tmp_path / "work/instruments.json", {"instruments": [item, dict(item, stem="vocals")]})
    result = oneshot.write(tmp_path, tmp_path / "kit")
    assert len(result) == 1 and min(result[0]["spectral_match"]) > 0.75
    assert (tmp_path / "kit/drums.sfz").read_text().count("seq_position=") == 3


def _fixture(out: Path):
    y = np.zeros(44100)
    y[2000:24000] = 0.4
    sf.write(out / "drums.wav", y, 44100)
    (out / "listen").mkdir()
    for f in ("original", "stem-drums"):
        (out / "listen" / f"{f}.mp3").write_bytes(b"fake")
    doc = dict(
        kind="song",
        source=dict(title="A </script> {{DATA}}", duration=1),
        stems=dict(
            files={"drums": "drums.wav"}, presence={"drums": {"share_db": -4}}, per_bar_db={"drums": [-30, -9]}
        ),
        mix_per_bar_db=[-18, -8],
        analysis={"quick": True},
        rhythm=dict(bpm=120),
        harmony={"key": {"name": "D minor"}, "chords": [dict(t0=0.5, t1=1, label="Dm")]},
        bars=[dict(t0=0), dict(t0=0.5)],
        sections=[
            dict(id="sec_01", label="intro", start=0, end=0.5, bar0=1, bar1=1),
            dict(id="sec_02", label="drop", start=0.5, end=1, bar0=2, bar1=2),
        ],
    )
    write_json(out / "track.json", doc)
    return doc


def test_studio_is_portable_and_escapes_title(tmp_path):
    doc = _fixture(tmp_path)
    assert studio.write(doc, tmp_path) == "studio.html"
    html = (tmp_path / "studio.html").read_text(encoding="utf8")
    assert str(tmp_path) not in html and "A </script>" not in html
    assert "A &lt;/script&gt;" in html and "ZmFrZQ==" in html
    assert "{{KIT}}" not in html
    assert studio.write({"kind": "speech"}, tmp_path) is None


def test_inspect_only_the_requested_passage(tmp_path):
    _fixture(tmp_path)
    row = brief(tmp_path, at=0.5)["passage"]
    assert row["sounding_chord~"] == "Dm" and row["entry_parts"]["drums"]["change_db"] == 21
    assert brief(tmp_path, section="drop")["passage"]["section"] == "sec_02"
    assert brief(tmp_path, section="1")["passage"]["chords~"] == "unconfirmed"
    with pytest.raises(ValueError):
        brief(tmp_path, section="chorus")
    with pytest.raises(ValueError):
        brief(tmp_path, at=1)
