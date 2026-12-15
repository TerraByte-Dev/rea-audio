"""Build an allowlisted portable source kit, optionally with the web sampler media."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
SHOW = ROOT / "examples/one-meow"
MEOW = "f03862bbf71599e324b4091381acb34915f38fb459f0a3ae62413bd05c6ee4b5"
# Avoid loading any configuration from the user's main rea-audio installation.
LOCAL_CONFIG = b"""from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def ffmpeg():
    return "ffmpeg"
"""


def package(target: Path):
    files = {
        **{name: ROOT / name for name in ("LICENSE", "NOTICE")},
        **{name: SHOW / name for name in ("run.py", "AGENT.md")},
        "README.md": SHOW / "CAT-KIT.md",
        **{
            f"scores/{name}.mid": SHOW / f"scores/{name}.mid"
            for name in ("folk", "bells", "mountain", "joy")
        },
        **{
            "rea_audio/" + name: ROOT / "rea_audio" / name
            for name in (
                "__init__.py",
                "cats.py",
                "episode.py",
                "flip.py",
                "flip.html",
                "quick.py",
                "util.py",
            )
        },
        **{
            "rea_audio/show/" + name: SHOW / name
            for name in ("meow.mp3", "stage.js", "build.cjs")
        },
    }
    with ZipFile(target, "x") as z:

        def add(name, data):
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)

        add("rea_audio/config.py", LOCAL_CONFIG)
        for name, src in sorted(files.items()):
            if src.resolve() != src or src.is_symlink():
                raise ValueError(f"Unexpected link {src.name}")
            data = src.read_bytes()
            if name.endswith(".mp3"):
                if hashlib.sha256(data).hexdigest() != MEOW:
                    raise ValueError("Expected the original CC0 recording.")
            elif name.endswith(".mid"):
                if not data.startswith(b"MThd"):
                    raise ValueError(f"Expected MIDI in {name}")
            else:
                data = data.replace(b"\r\n", b"\n")
            add(name, data)
    return hashlib.sha256(target.read_bytes()).hexdigest()


def build(out: Path, web: bool):
    out = out.absolute()
    if out.exists() or out.is_symlink():
        raise ValueError("Choose a fresh destination.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        tmp = Path(scratch)
        dest = tmp / "assets"
        dest.mkdir()
        kit = dest / "cats.zip"
        digest = package(kit)
        (dest / "SHA256SUMS").write_text(
            f"{digest}  cats.zip\n", encoding="ascii", newline="\n"
        )
        if web:
            # Render from the actual distribution. Do not ingest an existing user project.
            with ZipFile(kit) as z:
                z.extractall(tmp)
            subprocess.run(
                [sys.executable, "-B", "run.py"],
                cwd=tmp,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            subprocess.run(
                [
                    "node",
                    "rea_audio/show/build.cjs",
                    "cat-band/Band",
                    "solos",
                    "--solos",
                ],
                cwd=tmp,
                check=True,
            )
            for role in ("kick", "snare", "hat", "bass", "keys", "lead", "source"):
                shutil.copyfile(tmp / "solos" / (role + ".mp4"), dest / (role + ".mp4"))
            for ext in ("png", "mp4"):
                shutil.copyfile(
                    tmp / "cat-band/Show" / ("One Meow." + ext), dest / ("band." + ext)
                )
        dest.rename(out)
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--out", type=Path, required=True)
    parser.add_argument(
        "--web",
        action="store_true",
        help="also render the demo and seven short listening clips",
    )
    args = parser.parse_args()
    print(build(args.out, args.web))
