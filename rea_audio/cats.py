"""Catify a track or reproduce the original One Meow demo. Shared by CLI and kit."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import tempfile
import unicodedata

DESCRIPTION = "make the One Meow film or turn a local song or MIDI into a cat band quiz"


def options(parser):
    parser.add_argument(
        "--vertical",
        action="store_true",
        help="make a 9:16 short with an animated note roll",
    )
    parser.add_argument(
        "--round", type=int, help="round number (1 to 99) on a vertical quiz"
    )
    parser.add_argument(
        "song", type=Path, nargs="?", help="local audio or MIDI, omit for One Meow"
    )
    parser.add_argument("--title", help="quiz answer (default: short file name)")
    parser.add_argument("--artist", help="artist credit (default: Cat Band)")
    parser.add_argument(
        "--start", type=float, help="audio downbeat in seconds (default: find a hook)"
    )
    parser.add_argument(
        "--start-beat", type=float, help="MIDI downbeat in quarter notes (default: 0)"
    )
    parser.add_argument("--bpm", type=float, help="tempo override, 70 to 190")
    parser.add_argument(
        "--bars", type=int, choices=[4, 8, 12, 16], help="hook length (default: 8)"
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="render audio and interactive player only",
    )
    parser.add_argument(
        "-o",
        "--out",
        type=Path,
        default=Path("cat-band"),
        help="new folder (default: cat-band)",
    )


def pick_hook(audio, bpm, bars):
    """Rank downbeats by repetition, pitch movement and sustained energy in the lead range."""
    import numpy as np
    from .episode import SR, _range
    from .quick import pulse

    mono = audio.mean(axis=1)
    grid = pulse(mono, SR)
    if bpm is None:
        if not grid["beats"]:
            raise ValueError("No steady pulse. Supply --bpm and --start in seconds.")
        bpm = round(60 / np.median(np.diff(grid["beats"])), 2)
    _range(bpm, 70, 190, "BPM")
    beat = 60 / bpm
    length = len(mono) / SR
    first = next(iter(grid["downbeats"]), 0.0)
    if bars is None:
        bars = 8 if length >= 32 * beat - 0.01 else 4
    duration = bars * 4 * beat
    if length + 0.01 < duration:
        raise ValueError("Song too short for this hook. Try --bars 4 or a longer clip.")
    if first + duration > length:
        first = 0.0
    # Average spectral energy in semitone bands at eighth-note resolution.
    # Keep the FFT working set bounded even on a long recording.
    times = np.arange(first + beat / 4, length, beat / 2)
    indices = (times * SR).astype(int)
    view = np.lib.stride_tricks.sliding_window_view(np.pad(mono, 1024), 2048)
    bins = np.rint(440 * 2 ** ((np.arange(54, 91) - 69.5) / 12) * 2048 / SR).astype(int)
    chunks = []
    for i in range(0, len(indices), 128):
        frames = view[indices[i : i + 128]] * np.hanning(2048)
        mag = abs(np.fft.rfft(frames))
        chunks.append(np.maximum.reduceat(mag, bins, axis=1)[:, :-1])
    spectrum = np.vstack(chunks)
    level = np.linalg.norm(spectrum, axis=1)
    if level.max() < 1e-6:
        raise ValueError("No clear melody in this recording.")
    norm = spectrum / np.maximum(level[:, None], 1e-8)
    width = bars * 8
    features = np.lib.stride_tricks.sliding_window_view(norm, width, axis=0)[::8]
    windows = features.reshape(len(features), -1)
    # Neighbours share most of their notes. Only reward repeats a whole hook apart.
    distance = np.abs(
        np.subtract.outer(np.arange(len(windows)), np.arange(len(windows)))
    )
    repeat = np.where(distance >= bars, windows @ windows.T / width, 0).max(axis=1)
    change = 1 - np.mean(
        np.sum(features[:, :, :-1] * features[:, :, 1:], axis=1), axis=1
    )
    energy = np.clip(level / max(1e-8, np.percentile(level, 85)), 0, 1)
    body = np.lib.stride_tricks.sliding_window_view(energy, width)[::8].mean(axis=1)
    score = body * (0.5 + repeat + 0.6 * change)
    at = first + int(score.argmax()) * beat * 4
    return round(min(at, max(0, length - duration)), 5), float(bpm), bars


def _title(path):
    ascii_name = (
        unicodedata.normalize("NFKD", path.stem).encode("ascii", "ignore").decode()
    )
    return (
        re.sub(r"[^A-Z0-9.+/'!?&-]+", " ", ascii_name.upper()).strip()[:24]
        or "MYSTERY SONG"
    )


def write(args):
    from . import episode, flip
    from .util import publish_folder

    folder = args.out.absolute()
    if folder.exists() or folder.is_symlink():
        raise ValueError("Choose a new output folder with -o.")
    src = episode.show_dir() / "meow.mp3"
    if args.round is not None and (
        not 1 <= args.round <= 99 or not args.vertical or not args.song
    ):
        raise ValueError("Use --round 1 to 99 with a song and --vertical.")
    if args.song is not None:
        midi = args.song.suffix.lower() in (".mid", ".midi")
        opts = argparse.Namespace(**vars(args))
        opts.src, opts.sound_label = src, "meow"
        opts.title, opts.artist = (
            args.title or _title(args.song),
            args.artist or "Cat Band",
        )
        opts.score = args.song if midi else None
        opts.song = None if midi else args.song
        auto = not midi and args.start is None and args.start_beat is None
        if auto:
            opts.start, opts.bpm, opts.bars = pick_hook(
                episode.decode(args.song, 0, 240), args.bpm, args.bars
            )
        opts.bars = opts.bars or 8
        report = episode.write(opts)
        return dict(
            report,
            auto_hook=auto,
            start=opts.start if not midi else (opts.start_beat or 0),
            start_unit="beats" if midi else "seconds",
            bars=opts.bars,
        )

    if any(
        getattr(args, k) is not None
        for k in ("title", "artist", "start", "start_beat", "bpm", "bars")
    ):
        raise ValueError("Pass a local song or MIDI file to customize the quiz.")
    command = episode.renderer()
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        staged = Path(tmp) / "demo"
        band = staged / "Band"
        report = flip.write(src, band)
        command.extend([str(band), str(staged / "Show")])
        if args.vertical:
            command.append("--vertical")
        if args.no_video:
            command.append("--player-only")
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        publish_folder(staged, folder)
    return dict(
        folder=str(folder),
        method="written demo",
        seconds=report["seconds"],
        notes=report["notes"],
        player="Show/One Meow.html",
        video=None if args.no_video else "Show/One Meow.mp4",
    )
