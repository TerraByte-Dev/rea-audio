"""Regenerate the fourth listening experiment with FluidSynth and a local GM bank."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import mido
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from rea_audio import cli
from .keyboard_example import example

DOCS = Path(__file__).resolve().parents[1] / "docs"


def build(folder):
    band = folder / "Band.mid"
    example(band)
    out = folder / "piano"
    cli.main(
        [
            "arrange",
            str(band),
            "--track",
            "1",
            "--backing",
            "--range",
            "36",
            "84",
            "--listen",
            "-o",
            str(out),
        ]
    )
    roll = {}
    with ZipFile(DOCS / "Piano.zip", "w") as archive:
        for path in [band, out / "Arrangement.json", *sorted(out.glob("*.mid"))]:
            archive.writestr(path.name, path.read_bytes())
    for name in ("Melody", "Held", "Answer"):
        take = []
        active = {}
        sec = 0
        for msg in mido.MidiFile(out / (name + ".mid")):
            sec += msg.time
            if msg.type == "note_on":
                active[msg.channel, msg.note] = sec
            if msg.type == "note_off":
                take.append(
                    [
                        round(active.pop((msg.channel, msg.note)), 5),
                        round(sec, 5),
                        msg.note,
                        msg.channel,
                    ]
                )
        roll[name] = take
        x, rate = sf.read(out / (name + ".wav"))
        x = resample_poly(x, 24000, rate)[: 12 * 24000]
        assert len(x) == 12 * 24000 and abs(x).max() < 1
        x[-2400:] *= np.linspace(1, 0, 2400)[:, None]
        sf.write(DOCS / (name + ".wav"), x, 24000, subtype="PCM_16")
    (DOCS / "roll.json").write_text(
        json.dumps(roll, separators=(",", ":")), encoding="utf8"
    )


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        build(Path(tmp))
