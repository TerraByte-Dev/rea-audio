"""Build a clean local source archive and wheel. Does not upload anything.

Run from a checkout with Python 3.11+ and uv. Include the approved original
and CC0 demos. Keep private covers, working files and session notes out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import tomllib
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = (
    "README.md",
    "pyproject.toml",
    "LICENSE",
    "NOTICE",
    ".gitignore",
    ".agents/plugins/marketplace.json",
    ".codex-plugin/plugin.json",
    ".claude-plugin/plugin.json",
    ".claude-plugin/icon.png",
    ".claude-plugin/marketplace.json",
    "docs/Switchback.html",
    "docs/listening-room.png",
    "docs/audiomd.md",
    "docs/MEDIUM.md",
    "docs/LAYERS.md",
    "docs/One-Meow.html",
    "docs/One-Meow.gif",
    "docs/Pads.html",
    "examples/one-meow/README.md",
    "examples/one-meow/meow.mp3",
    "examples/one-meow/build.cjs",
    "examples/one-meow/stage.js",
    "eval/RESULTS.md",
    "skills/rea-audio/SKILL.md",
    "skills/rea-audio/references/*.md",
    "skills/rea-audio/references/*.yaml",
    "rea_audio/**/*.py",
    "rea_audio/capabilities/*.yaml",
    "rea_audio/*.html",
    "scripts/demo_song.py",
    "scripts/pocket_break.py",
    "scripts/hidden_edit.py",
    "scripts/cat_kit.py",
    "examples/one-meow/run.py",
    "examples/one-meow/AGENT.md",
    "examples/one-meow/CAT-KIT.md",
    "examples/one-meow/scores/*.mid",
    "scripts/afterimage.py",
    "scripts/afterimage_club.py",
    "scripts/release.py",
    "scripts/eval_recreation.py",
    "tests/**/*.py",
)


def package(dest: Path):
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf8"))["project"]["version"]
    name = f"rea-audio-{version}"
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        tree = Path(tmp) / name
        archive = Path(tmp) / (name + ".zip")
        files = set()
        for pattern in PATTERNS:
            matched = list(ROOT.glob(pattern))
            if not matched:
                raise ValueError(f"Missing {pattern}")
            files.update(matched)
        # The local T3 production harness and its workstation tests stay private.
        files.discard(ROOT / "tests/test_cat_radio.py")
        with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
            for src in sorted(files):
                rel = src.relative_to(ROOT)
                if not src.resolve().is_relative_to(ROOT) or src.is_symlink():
                    raise ValueError(f"Unexpected link {rel}")
                target = tree / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, target)
                z.write(target, arcname=f"{name}/{rel.as_posix()}")
        for client in ("codex", "claude"):
            meta = json.loads((tree / f".{client}-plugin/plugin.json").read_text(encoding="utf8"))
            if meta["name"] != "rea-audio" or meta["version"] != version:
                raise ValueError(f"Check {client} plugin name and version")
        subprocess.run(["uv", "build", "--wheel", "--out-dir", tmp], cwd=tree, check=True)
        (wheel,) = Path(tmp).glob("*.whl")
        with ZipFile(wheel) as z:
            for item in (
                "studio.html",
                "kit.py",
                "pads.html",
                "difference.py",
                "difference.html",
                "isolate.py",
                "isolate.html",
                "runners/faint.py",
                "guide/references/isolate.md",
                "guide/references/difference.md",
                "flip.py",
                "flip.html",
                "episode.py",
                "cats.py",
                "show/meow.mp3",
                "show/stage.js",
                "show/build.cjs",
                "rebuild.py",
                "dsynth/performance.py",
                "dsynth/voices.py",
                "dsynth/native.py",
                "remake/native_lmms.py",
                "dsynth/standalone.py",
                "remake/standalone.py",
                "dsynth/balance.py",
                "remake/playable.py",
                "audition.html",
                "guide/SKILL.md",
                "guide/references/episodes.md",
                "guide/references/explain.yaml",
                "runners/beats.py",
                "capabilities/models.yaml",
            ):
                z.getinfo("rea_audio/" + item)
        lines = []
        for file in (wheel, archive):
            lines.append(f"{hashlib.sha256(file.read_bytes()).hexdigest()}  {file.name}")
            file.replace(dest / file.name)
        (dest / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
        print(*lines, sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--out", type=Path, default=ROOT / "dist")
    package(parser.parse_args().out.absolute())
