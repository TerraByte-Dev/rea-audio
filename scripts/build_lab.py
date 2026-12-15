"""Rebuild the public listening examples from a checkout with python -m scripts.build_lab."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from rea_audio import difference, kit, restore
from .night_bus import make

DOCS = Path(__file__).resolve().parents[1] / "docs"


def build(work):
    make(work / "night")
    mix = work / "night/mix.wav"
    bed = work / "night/bed.wav"
    noisy = work / "night/noisy.wav"
    drums = work / "night/break.wav"
    difference.write(mix, bed, work / "delta")
    restore.write(noisy, work / "clean")
    kit.write(drums, work / "pads", bpm=120, pads=4)
    (DOCS / 'Pads.html').write_bytes((work / 'pads/Pads.html').read_bytes())
    (DOCS / "Lead.mid").write_bytes((work / "night/Lead.mid").read_bytes())
    peaks = {}
    for path in [mix, bed, work / "delta/Difference.wav", noisy, work / "clean/Restored.wav",
                 work / "clean/Removed.wav", drums, work / "pads/Groove.wav"]:
        audio, rate = sf.read(path)
        audio = resample_poly(audio, 24000, rate)
        # Preserve the level relationship within each comparison.
        audio *= .55 if len(audio) == 96000 else 1
        assert abs(audio).max() < 1
        sf.write(DOCS / path.name, audio, 24000, subtype="PCM_16")
        peaks[path.stem] = np.round(abs(audio.reshape(480, -1)).max(axis=1)*255).astype(int).tolist()
    (DOCS / "wave.json").write_text(json.dumps(peaks, separators=(",", ":")), encoding="utf8")
    with ZipFile(DOCS / "Pocket.zip", "w") as archive:
        for file in sorted((work / "pads").iterdir()):
            if file.name not in ("Groove.wav", "Pads.html"):
                archive.writestr(file.name, file.read_bytes())


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        build(Path(folder))
