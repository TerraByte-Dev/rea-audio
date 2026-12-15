# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "mido==1.3.3", "numpy==2.4.6", "pyloudnorm==0.2.0",
#   "scipy==1.17.1", "soundfile==0.14.0"
# ]
# ///
"""Entry point inside the portable One Meow source kit."""

import argparse
import json
import shutil
import subprocess

from rea_audio import cats


def main():
    parser = argparse.ArgumentParser(description=cats.DESCRIPTION)
    cats.options(parser)
    args = parser.parse_args()
    if not shutil.which("ffmpeg") or not shutil.which("node"):
        parser.error("Put Node 18+ and FFmpeg with libmp3lame, libx264 and AAC on PATH.")
    try:
        print(json.dumps(cats.write(args), indent=2))
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
