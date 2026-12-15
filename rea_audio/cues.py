"""Find quiet windows and attacks on the media clock, with bounded PCM memory."""

from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile

import mido
import numpy as np

from . import config
from .kit import SR, attacks
from .util import publish_folder, write_json, write_text

BLOCK = 10 * SR
PAD = SR // 4
FRAME = SR // 100


def analyze(stream):
    """Use context on both sides of block boundaries, emitting each event once."""
    levels, rises = [], []
    pos = 0
    chunk = np.empty((0, 2), np.float32)
    while True:
        before = min(PAD, pos)
        size = before + BLOCK + PAD
        raw = stream.read((size - len(chunk)) * 8)
        if len(raw) % 8:
            raise ValueError("Unexpected partial PCM sample.")
        chunk = np.concatenate((chunk, np.frombuffer(raw, "<f4").reshape(-1, 2)))
        n = min(BLOCK, len(chunk) - before)
        if n <= 0:
            break
        if not np.isfinite(chunk).all():
            raise ValueError("Non-finite audio.")
        if pos + n > 7200 * SR:
            raise ValueError("Split recordings over two hours into shorter takes.")
        body = chunk[before : before + n]
        full = n // FRAME * FRAME
        power = np.mean(body[:full].reshape(-1, 2 * FRAME) ** 2, axis=1)
        if full < n:
            power = np.append(power, np.mean(body[full:] ** 2))
        levels.append(10 * np.log10(np.maximum(power, 1e-12)))
        if len(chunk) >= SR // 10:
            for offset, strength in attacks(chunk):
                if before <= offset < before + n:
                    tick = pos + offset - before
                    if not rises or tick - rises[-1][0] >= SR * 0.035:
                        rises.append((tick, strength))
        pos += n
        chunk = chunk[max(0, before + n - PAD) :].copy()
        if n < BLOCK or (not raw and len(chunk) <= PAD):
            break
    if pos < SR // 10:
        raise ValueError("Supply at least 0.1 s of audio.")
    return pos, np.concatenate(levels), rises


def stamp(seconds):
    mins, ms = divmod(round(seconds * 1000), 60000)
    return f"{mins // 60:02}:{mins % 60:02}:{ms // 1000:02}.{ms % 1000:03}"


def markers(frames, levels, rises, gap, threshold):
    ref = float(np.percentile(levels, 95))
    if threshold is None:
        # Sparse impacts can leave the 95th percentile silent.
        threshold = max(-90, ref - 30, float(levels.max()) - 48)
    quiet = np.r_[False, levels <= threshold, False].astype(int)
    edges = np.flatnonzero(np.diff(quiet))
    windows = []
    for a, b in edges.reshape(-1, 2):
        start = int(a) * FRAME / SR
        end = min(frames, int(b) * FRAME) / SR
        if end - start + 1e-8 >= gap:
            windows.append(
                dict(start=start, end=end, midpoint=round((start + end) / 2, 6))
            )
    above = np.flatnonzero(levels > threshold)
    runs = []
    if len(above):
        cuts = np.flatnonzero((np.diff(above) - 1) * FRAME / SR >= gap) + 1
        for idx in np.split(above, cuts):
            peak = float(levels[idx].max())
            runs.append(
                dict(
                    start=int(idx[0]) * FRAME / SR,
                    end=min(frames, (int(idx[-1]) + 1) * FRAME) / SR,
                    velocity=min(122, max(20, round(110 + 1.6 * (peak - ref)))),
                )
            )
    strikes = []
    for tick, strength in rises:
        i = tick // FRAME
        db = float(max(levels[i : i + 4]))
        strikes.append(
            dict(
                time=round(tick / SR, 6),
                strength=round(strength, 3),
                level_dbfs=round(db, 2),
                velocity=min(122, max(20, round(110 + 1.6 * (db - ref)))),
            )
        )
    return dict(
        schema="rea-audio/cues/1",
        seconds=frames / SR,
        threshold_dbfs=round(threshold, 3),
        minimum_gap=gap,
        quiet=windows,
        regions=runs,
        attacks=strikes,
    )


def export(doc, folder, bpm, regions=False):
    labels = [(q["start"], q["end"], "Quiet") for q in doc["quiet"]]
    doc["mode"] = "regions" if regions else "attacks"
    if regions:
        labels.extend((a["start"], a["end"], "Sound") for a in doc["regions"])
        triggers = [
            dict(time=a["start"], velocity=a["velocity"]) for a in doc["regions"]
        ]
    else:
        labels.extend((a["time"], a["time"], "Attack") for a in doc["attacks"])
        triggers = doc["attacks"]
    write_text(
        folder / "Labels.txt",
        "".join(f"{a:.6f}\t{b:.6f}\t{name}\n" for a, b, name in sorted(labels)),
    )
    cues = ["WEBVTT\n\n"]
    for a, b, name in sorted(labels):
        end = b if b > a else min(doc["seconds"], a + 0.1)
        cues.append(f"{stamp(a)} --> {stamp(end)}\n{name}\n\n")
    write_text(folder / "Cues.vtt", "".join(cues))
    tempo = mido.bpm2tempo(bpm)
    midi = mido.MidiFile(ticks_per_beat=960)
    tr = midi.add_track("Region triggers" if regions else "Attack triggers")
    tr.append(mido.MetaMessage("set_tempo", tempo=tempo))
    last = 0

    def tick(t):
        return round(mido.second2tick(t, 960, tempo))

    for attack in triggers:
        when = tick(attack["time"])
        length = max(1, tick(0.025))
        tr.append(
            mido.Message(
                "note_on",
                channel=9,
                note=37,
                velocity=attack["velocity"],
                time=when - last,
            )
        )
        tr.append(mido.Message("note_off", channel=9, note=37, velocity=0, time=length))
        last = when + length
    tr.append(
        mido.MetaMessage("end_of_track", time=max(0, tick(doc["seconds"]) - last))
    )
    midi.save(folder / "Triggers.mid")
    doc["midi_bpm"] = bpm
    write_json(folder / "Cues.json", doc)


def write(src: Path, out: Path, gap=0.35, threshold=None, bpm=120, regions=False):
    if not src.is_file() or not 0.05 <= gap <= 7200 or not 30 <= bpm <= 300:
        raise ValueError(
            "Use a local file, gap of 0.05–7200 s and tempo of 30–300 BPM."
        )
    if threshold is not None and not -110 <= threshold <= 0:
        raise ValueError("Use a quiet threshold between -110 and 0 dBFS.")
    command = [
        config.ffmpeg(),
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(src.resolve()),
        "-map",
        "0:a:0",
        "-ac",
        "2",
        "-ar",
        str(SR),
        "-f",
        "f32le",
        "-",
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        try:
            data = analyze(proc.stdout)
        except BaseException:
            proc.kill()
            raise
        finally:
            proc.stdout.close()
        if proc.wait():
            raise ValueError("Could not decode the audio stream.")
    doc = markers(*data, gap, threshold)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        folder = Path(temp) / "cues"
        folder.mkdir()
        export(doc, folder, bpm, regions)
        publish_folder(folder, out)
    return dict(
        folder=str(out),
        seconds=doc["seconds"],
        attacks=len(doc["attacks"]),
        triggers=len(doc[doc["mode"]]),
        quiet=len(doc["quiet"]),
        report="Cues.json",
    )
