"""An open index of short sounds for browsing and reuse outside a DAW."""

from __future__ import annotations

import base64
import csv
import io
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import soundfile as sf
from scipy import fft

from . import config
from .util import decode, publish_folder, read_json, write_json, write_text

RATE = 22050
SCHEMA = "rea-audio/sound-map/1"
EDGES = np.unique(np.rint(np.geomspace(2, 496, 33)).astype(int))
CODECS = {
    "wav": "pcm_f32le",
    "aiff": "pcm_s24be",
    "flac": "flac",
    "mp3": "libmp3lame",
    "m4a": "aac",
    "ogg": "libvorbis",
    "opus": "libopus",
}


def _unit(x):
    return x / max(1e-12, np.linalg.norm(x))


def _describe(x):
    # Hann spectra at 11.6 ms hops. Compare both average tone and change
    # within a sound. Separate loudness from the similarity calculation.
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, 512), 1024)[::256]
    power = abs(fft.rfft(frames * np.hanning(1024))) ** 2
    freq = np.arange(power.shape[1]) * RATE / 1024
    centroid = (power.sum(0) @ freq) / max(power.sum(), 1e-10)
    bands = np.add.reduceat(power, EDGES, axis=1)[:, :-1]
    tone = _unit(bands.mean(0) ** 0.32)
    chunks = np.array_split(bands, 4)
    movement = np.stack([s.mean(0) ** 0.32 for s in chunks])
    envelope = np.sqrt([s.mean() for s in chunks])
    v = _unit(np.r_[tone, 0.55 * _unit(movement.ravel()), 0.36 * _unit(envelope)])
    return v, round(float(centroid), 1)


def windows(y, seconds, source):
    size = round(seconds * RATE)
    if len(y) < RATE // 10 or not np.isfinite(y).all():
        raise ValueError("Use a finite recording at least 0.1 seconds long.")
    for a in range(0, len(y), size):
        x = y[a : a + size]
        if len(x) < RATE // 12:
            continue
        rms = float(np.sqrt(np.mean(x * x)))
        if rms < 1e-5:
            continue
        vector, centroid = _describe(x)
        yield (
            dict(
                source=source,
                start=round(a / RATE, 6),
                end=round((a + len(x)) / RATE, 6),
                rms_db=round(20 * np.log10(rms), 2),
                centroid_hz=centroid,
            ),
            vector,
        )


def _points(vectors):
    # PCA is for the display only. Searches use the entire normalized vector.
    centered = vectors - vectors.mean(0)
    _, basis = np.linalg.eigh(centered.T @ centered)
    points = centered @ basis[:, -2:]
    minimum = points.min(0)
    return (points - minimum + 1e-6) / (np.ptp(points, axis=0) + 2e-6)


def write(paths, folder, seconds=0.5, preview=True):
    if not 0.1 <= seconds <= 10:
        raise ValueError("Use a window from 0.1 to 10 seconds.")
    if folder.exists() or folder.is_symlink():
        raise ValueError("Choose a new folder for the sound map.")
    sources, rows, features, clips = [], [], [], []
    total = 0
    for i, path in enumerate(paths):
        if not path.is_file():
            raise ValueError(f"Missing local file: {path}")
        y = decode(path, sr=RATE, mono=True)
        sources.append(dict(id=i, name=path.name, seconds=round(len(y) / RATE, 6)))
        total += len(y)
        if preview:
            if total > RATE * 1200:
                raise ValueError("Use --data-only for more than 20 minutes of audio.")
            raw = io.BytesIO()
            sf.write(raw, y, RATE, format="WAV", subtype="PCM_16")
            clips.append(base64.b64encode(raw.getvalue()).decode("ascii"))
        for row, vector in windows(y, seconds, i):
            rows.append(dict(id=len(rows), **row))
            features.append(vector)
    if not rows:
        raise ValueError("No audible windows found.")
    vectors = np.asarray(features, dtype="float32")
    for row, (x, y) in zip(rows, _points(vectors)):
        row.update(x=round(float(x), 6), y=round(float(y), 6))
    doc = dict(
        schema=SCHEMA,
        sources=sources,
        window_seconds=seconds,
        regions=rows,
        vectors="Rows in vectors.npy correspond to region ids. Dot product gives cosine similarity.",
        features=dict(
            rate_hz=RATE,
            fft_size=1024,
            hop=256,
            band_edges_bins=EDGES.tolist(),
            layout="mean band shape, four consecutive band shapes, four energy values",
        ),
        view="Two principal components, scaled separately. Display distance is approximate.",
    )
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
        dest = Path(temp) / "index"
        dest.mkdir()
        write_json(dest / "map.json", doc)
        np.save(dest / "vectors.npy", vectors, allow_pickle=False)
        with (dest / "regions.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        if preview:
            data = json.dumps(
                dict(
                    **doc,
                    audio=clips,
                    matrix=base64.b64encode(vectors.tobytes()).decode("ascii"),
                ),
                separators=(",", ":"),
            ).replace("<", "\\u003c")
            html = Path(__file__).with_name("soundmap.html").read_text(encoding="utf8")
            write_text(dest / "Map.html", html.replace("__DATA__", data))
        publish_folder(dest, folder)
    return dict(
        folder=str(folder),
        sources=sources,
        regions=len(rows),
        dimensions=vectors.shape[1],
        player="Map.html" if preview else None,
        data=["map.json", "regions.csv", "vectors.npy"],
    )


def neighbors(folder, *, like=None, at=None, source=0, limit=6, other=False):
    doc = read_json(folder / "map.json")
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ValueError("Expected a sound map folder.")
    rows = doc["regions"]
    mat = np.load(folder / "vectors.npy", mmap_mode="r", allow_pickle=False)
    if mat.ndim != 2 or len(mat) != len(rows) or not 1 <= limit <= 100:
        raise ValueError("Check the map and use a limit of 1 to 100.")
    if at is not None:
        like = next(
            (
                r["id"]
                for r in rows
                if r["source"] == source and r["start"] <= at < r["end"]
            ),
            None,
        )
    if like is None or not 0 <= like < len(rows):
        raise ValueError("No region at that position. Quiet windows can be absent.")
    sim = mat @ mat[like]
    hits = []
    for j in np.argsort(-sim, kind="stable"):
        if j == like or (other and rows[j]["source"] == rows[like]["source"]):
            continue
        hits.append(dict(**rows[j], cosine=round(float(sim[j]), 6)))
        if len(hits) == limit:
            break
    return dict(query=rows[like], matches=hits, sources=doc["sources"])


def cut(src, dest, start=0.0, end=None):
    """Export from the specified original at its native quality, never from the map preview."""
    fmt = dest.suffix.lower().lstrip(".")
    if not src.is_file() or fmt not in CODECS:
        raise ValueError(
            "Use a local source and one of these output extensions: "
            + ", ".join(CODECS)
        )
    if dest.exists() or dest.is_symlink():
        raise ValueError("Choose a new destination file.")
    if (
        not np.isfinite(start)
        or start < 0
        or end is not None
        and (not np.isfinite(end) or end <= start)
    ):
        raise ValueError("Use an increasing time range in seconds.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / ("clip." + fmt)
        args = [
            config.ffmpeg(),
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(src.absolute()),
            "-ss",
            str(start),
        ]
        if end is not None:
            args += ["-t", str(end - start)]
        args += ["-map", "0:a:0", "-map_metadata", "-1", "-c:a", CODECS[fmt], str(path)]
        p = subprocess.run(args, capture_output=True)
        if p.returncode:
            raise ValueError(p.stderr.decode("utf8", errors="replace")[-500:])
        # Reject an empty container when the requested start is past EOF.
        check = subprocess.run(
            [
                config.ffmpeg(),
                "-v",
                "error",
                "-i",
                str(path),
                "-t",
                "0.05",
                "-f",
                "f32le",
                "-",
            ],
            capture_output=True,
            check=True,
        )
        if not check.stdout:
            raise ValueError("No samples in the selected interval.")
        # The temp file is a sibling. Linking fails if a concurrent edit won the name.
        dest.hardlink_to(path)
    return dict(
        file=str(dest.absolute()),
        codec=CODECS[fmt],
        requested_start=start,
        requested_end=end,
    )
