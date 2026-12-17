"""rea-audio stems: the split checks, the DeFormer hook and 12-stem diff, without a GPU or the real weights."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from rea_audio import separators, stem_diff
from rea_audio.util import SR

RUNNER = Path(separators.__file__).parent / "runners" / "deformer_sep.py"


def _part(seed, f0, n=6 * SR, rate=2.0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SR
    gate = (np.sin(2 * np.pi * rate * t + seed) > 0).astype(float)
    x = (np.sin(2 * np.pi * f0 * t) + 0.3 * rng.normal(size=n)) * gate * 0.1
    return np.stack([x, 0.8 * x], 1).astype(np.float32)


@pytest.fixture(scope="module")
def stems():
    return {"drums": _part(1, 90, rate=4.0), "bass": _part(2, 55, rate=1.3), "vocals": _part(3, 300, rate=0.7),
            "strings": _part(4, 660, rate=0.45), "sitar": np.zeros((6 * SR, 2), np.float32)}


def test_a_clean_split_sums_back_and_flags_only_the_silent_stem(stems):
    mix = sum(stems.values())
    r = separators.check(mix, stems)
    assert r["sum_back_db"] < -100 and r["silent"] == ["sitar"] and not r["warnings"]
    assert r["stems"]["strings"]["active_s"] > 1


def test_lost_sound_and_a_part_split_in_two_are_reported(stems):
    mix = sum(stems.values())
    lost = {k: v for k, v in stems.items() if k not in ("drums", "bass")}
    assert any("sum back" in w for w in separators.check(mix, lost)["warnings"])
    doubled = dict(stems, vocals=stems["vocals"] * 0.5, strings=stems["strings"] * 0.1 + stems["vocals"] * 0.5)
    r = separators.check(mix, doubled)
    assert any(set(p["stems"]) == {"vocals", "strings"} for p in r["bleed"])


def test_twelve_stem_folders_load_and_diff_part_by_part(stems, tmp_path):
    for k, v in stems.items():
        sf.write(tmp_path / f"{k}.wav", v, SR, subtype="FLOAT")
    got = separators.load_dir(tmp_path)
    assert set(got) == set(stems)
    b = {k: v for k, v in stems.items() if k != "vocals"}
    res, summary = stem_diff.compare(got, b)
    assert summary["only_in_a"] == ["vocals"] and res["rows"]["sitar"]["verdict"] == "silent"


def test_checkpoint_lookup_says_where_and_what_licence(monkeypatch, tmp_path):
    monkeypatch.delenv("REA_AUDIO_DEFORMER_CKPT", raising=False)
    monkeypatch.setattr(separators.config, "MODELS", tmp_path)
    with pytest.raises(FileNotFoundError, match="CC-BY-NC"):
        separators.deformer_checkpoint()
    (tmp_path / "deformer").mkdir()
    (tmp_path / "deformer" / "deformer_s.pt").write_bytes(b"x")
    assert separators.deformer_checkpoint().name == "deformer_s.pt"
    (tmp_path / "deformer" / "deformer_m.pt").write_bytes(b"x")
    assert separators.deformer_checkpoint().name == "deformer_m.pt"       # the stronger one wins
    monkeypatch.setenv("REA_AUDIO_DEFORMER_CKPT", str(tmp_path / "mine.pt"))
    assert separators.deformer_checkpoint().name == "mine.pt"


def test_runner_without_its_packages_exits_3_with_setup(tmp_path):
    sf.write(tmp_path / "in.wav", np.zeros((SR, 2), np.float32), SR)
    p = subprocess.run([sys.executable, "-X", "utf8", str(RUNNER), str(tmp_path / "in.wav"), str(tmp_path / "o"),
                        "--ckpt", str(tmp_path / "x.pt")], capture_output=True, text=True, check=False)
    facts = json.loads((tmp_path / "o" / "separator.json").read_text())
    if p.returncode == 3:
        assert "setup" in facts and "CC-BY-NC" in facts["licence"]
    else:                                  # an env that has torch and deformer: the checkpoint is missing
        assert "checkpoint not found" in facts["error"]


def test_cli_writes_a_checked_split(stems, tmp_path, monkeypatch):
    from rea_audio.cli import main
    mix = sum(stems.values())
    sf.write(tmp_path / "song.wav", mix, SR, subtype="FLOAT")
    monkeypatch.setattr(separators, "separate", lambda src, work, model, ckpt=None: (
        stems, {"model": model, "checkpoint": "test.pt", "device": "cpu", "seconds": 0}))
    assert main(["stems", str(tmp_path / "song.wav"), "--model", "deformer", "-o", str(tmp_path / "s")]) == 0
    out = tmp_path / "s"
    d = json.loads((out / "stems.json").read_text())
    assert d["format"] == "audio-stems/1" and d["separator"] == "deformer" and "non-commercial" in d["licence"]
    assert (out / "strings.wav").exists() and (out / "Residual.wav").exists()
    assert "| strings |" in (out / "STEMS.md").read_text()


@pytest.mark.skipif(not os.environ.get("REA_AUDIO_TEST_DEFORMER_PY"),
                    reason="set REA_AUDIO_TEST_DEFORMER_PY (a python with torch + deformer) and _CKPT to run DeFormer")
def test_real_deformer_runner(tmp_path):
    sf.write(tmp_path / "in.wav", np.random.default_rng(0).normal(size=(5 * 44100, 2)).astype(np.float32) * 0.1, 44100)
    p = subprocess.run([os.environ["REA_AUDIO_TEST_DEFORMER_PY"], "-X", "utf8", str(RUNNER), str(tmp_path / "in.wav"),
                        str(tmp_path / "o"), "--ckpt", os.environ["REA_AUDIO_TEST_DEFORMER_CKPT"], "--device", "cpu"],
                       check=False)
    assert p.returncode == 0
    facts = json.loads((tmp_path / "o" / "separator.json").read_text())
    assert facts["ok"] and len(facts["stems"]) == 12
    assert all((tmp_path / "o" / f"{s}.wav").exists() for s in separators.MODELS["deformer"]["stems"])
