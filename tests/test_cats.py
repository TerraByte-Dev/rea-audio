"""The same commands work in the main CLI, installed wheel and small agent kit."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest

from conftest import needs_ffmpeg
from rea_audio import cats, cli, episode, quick
from scripts.cat_kit import MEOW, package


def test_prompt_entrypoint(capsys):
    cli.main(["tools", "cats"])
    doc = json.loads(capsys.readouterr().out)
    args = {row["name"]: row for row in doc["arguments"]}
    assert not args["song"]["required"] and not args["out"]["required"]
    assert args["bars"]["choices"] == [4, 8, 12, 16]
    with pytest.raises(SystemExit, match="Pass a local song"):
        cli.main(["cats", "--bpm", "110", "-o", "missing-destination-for-cats"])
    assert cats._title(Path("für_elise! (1).flac")) == "FUR ELISE! 1"


def test_hook_ignores_silence_and_finds_repetition(monkeypatch):
    monkeypatch.setattr(
        quick, "pulse", lambda *_: {"beats": [0, 0.5, 1, 1.5], "downbeats": [0]}
    )
    t = np.arange(episode.SR // 2) / episode.SR
    motif = np.concatenate(
        [np.sin(2 * np.pi * hz * t) for hz in [440, 660, 587, 554] * 4]
    )
    gap = np.zeros_like(motif)
    y = np.repeat(np.concatenate([gap, motif, gap, motif, gap])[:, None], 2, axis=1)
    start, bpm, bars = cats.pick_hook(y, None, 4)
    assert bpm == 120 and bars == 4 and start in (8, 24)
    assert cats.pick_hook(y[8 * episode.SR : 16 * episode.SR], 120, None) == (0, 120, 4)
    with pytest.raises(ValueError, match="too short"):
        cats.pick_hook(y[: episode.SR], 120, 4)
    with pytest.raises(ValueError, match="No clear melody"):
        cats.pick_hook(y[: 8 * episode.SR], 120, 4)


def test_kit_reproducible_and_allowlisted(scratch):
    kit = scratch / "cats.zip"
    assert package(kit) == package(scratch / "copy.zip")
    with ZipFile(kit) as z:
        assert hashlib.sha256(z.read("rea_audio/show/meow.mp3")).hexdigest() == MEOW
        assert {
            "AGENT.md",
            "run.py",
            "NOTICE",
            "LICENSE",
            "rea_audio/show/stage.js",
        } <= set(z.namelist())
        assert not any(
            Path(n).suffix in (".midi", ".wav", ".mp4") for n in z.namelist()
        )
        assert {n for n in z.namelist() if n.endswith(".mid")} == {
            f"scores/{s}.mid" for s in ("bells", "folk", "mountain", "joy")
        }
        assert [n for n in z.namelist() if n.endswith(".mp3")] == [
            "rea_audio/show/meow.mp3"
        ]
        assert all(b"Users/" not in z.read(n) for n in z.namelist())
        assert len(kit.read_bytes()) < 128 * 1024


@needs_ffmpeg
@pytest.mark.skipif(not shutil.which("node"), reason="Node unavailable")
def test_kit_runs_without_checkout(scratch):
    kit = scratch / "cats.zip"
    package(kit)
    with ZipFile(kit) as z:
        z.extractall(scratch)

    def run(*args):
        data = subprocess.check_output(
            [sys.executable, "-B", "run.py", "--no-video", *args], cwd=scratch
        )
        doc = json.loads(data)
        folder = Path(doc["folder"])
        assert (folder / doc["player"]).is_file()
        assert (folder / "Show/Kit.zip").is_file()
        assert doc["video"] is None
        return doc

    assert run()["seconds"] == 22.5
    take = run(
        "cat-band/Band/Score.mid", "--start-beat", "24", "--bars", "4", "-o", "quiz"
    )
    assert take["method"] == "MIDI performance" and take["start"] == 24
    rough = run("cat-band/Band/Mix.wav", "-o", "automatic")
    assert rough["auto_hook"] and rough["start_unit"] == "seconds"
    assert 0 <= rough["start"] <= 22.5 - 16 * 60 / rough["bpm"]
    with pytest.raises(SystemExit, match="new output folder"):
        cli.main(["cats", "-o", str(scratch / "quiz")])
