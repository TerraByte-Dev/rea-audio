"""Frame controls derived from local sound. The media clock starts on decoded audio sample zero."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from . import cues, kit
from .util import publish_folder, write_json


def controls(audio, fps, events):
    sr = kit.SR
    # Peak in the midrange, not a fundamental-frequency or vocal inference.
    n = 4096
    freq = np.fft.rfftfreq(n, 1 / sr)
    bins = [
        np.where((freq >= a) & (freq < b))[0]
        for a, b in [(32, 155), (155, 2600), (2600, 15000), (240, 1800)]
    ]
    window = np.hanning(n)[:, None]
    padded = np.pad(audio, ((n // 2, n // 2), (0, 0)))
    rows = []
    prev = np.zeros(n // 2 + 1)
    for frame in range((len(audio) * fps + sr - 1) // sr):
        start = frame * sr // fps
        x = padded[start : start + n] * window
        energy = np.mean(abs(np.fft.rfft(x, axis=0)) ** 2, axis=1)
        spectrum = np.sqrt(energy)
        flux = np.linalg.norm(np.maximum(spectrum - prev, 0))
        prev = spectrum
        peak = bins[-1][np.argmax(energy[bins[-1]])]
        level = np.sqrt(np.mean(x * x))
        rows.append(
            [
                level,
                *[np.sqrt(energy[b].sum()) for b in bins[:3]],
                freq[peak] if level > 1e-5 else 0,
                flux,
            ]
        )
    y = np.array(rows)
    y[:, :4] = np.minimum(
        1, y[:, :4] / np.maximum(1e-8, np.percentile(y[:, :4], 98, axis=0))
    )
    y[:, 5] /= max(1e-9, y[:, 5].max())
    for item in events:
        item["frame"] = min(len(y) - 1, round(fps * item["time"]))
    return y.round(5).tolist()


def write(src, out, fps=30):
    if fps not in (24, 25, 30, 48, 50, 60):
        raise ValueError("Choose 24, 25, 30, 48, 50 or 60 fps.")
    if not src.is_file():
        raise ValueError("Provide local media.")
    with src.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    audio = kit.decode(src, 0, 120.1)
    if len(audio) > 120 * kit.SR:
        raise ValueError("Cut a section up to 120 seconds for frame controls.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as d:
        target = Path(d) / "result"
        cues.write(src, target)
        doc = json.loads((target / "Cues.json").read_text())
        rows = controls(audio, fps, doc["attacks"])
        data = dict(
            schema="rea-audio/motion/1",
            sha256=digest,
            fps=fps,
            frames=len(rows),
            seconds=len(audio) / kit.SR,
            columns=["level", "bass", "mid", "air", "peak_hz", "flux"],
            values=rows,
            events=doc["attacks"],
            quiet=doc["quiet"],
            regions=doc["regions"],
        )
        with src.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError("The recording changed during analysis.")
        write_json(target / "Motion.json", data, compact=True)
        publish_folder(target, out)
    return dict(frames=len(rows), events=len(doc["attacks"]), fps=fps, sha256=digest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=int, default=30)
    a = ap.parse_args()
    print(json.dumps(write(a.source, a.out, a.fps)))
