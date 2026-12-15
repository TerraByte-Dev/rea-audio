"""Make short, audio-clocked song quizzes. The song contributes pitches, never PCM."""

from __future__ import annotations

from collections import defaultdict
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import mido
import numpy as np
from scipy import ndimage

from . import config, flip
from .util import publish_folder, read_json, write_json

TPB = 480
INTRO = 8  # beats before the first chorus downbeat
SR = 16000


def _range(value, lo, hi, name):
    if not lo <= value <= hi:
        raise ValueError(f"Use {name} between {lo} and {hi}.")
    return value


def _caption(value, limit, name):
    text = " ".join(value.upper().split())
    if not re.fullmatch(r"[A-Z0-9 .+/'!?&-]+", text) or len(text) > limit:
        raise ValueError(
            f"Use a {name} of up to {limit} letters, numbers, spaces or .+/'!?&-"
        )
    return text


def midi_notes(path, first, bars, bpm):
    """Extract a selection by musical tick, preserving fractional positions and velocity."""
    try:
        midi = mido.MidiFile(path)
    except (ValueError, EOFError, OSError, KeyError, IndexError) as error:
        raise ValueError("Cannot read episode MIDI.") from error
    if midi.type == 2 or midi.ticks_per_beat <= 0:
        raise ValueError("Use synchronous MIDI with ticks per beat.")
    notes, tempos = [], []
    for track in midi.tracks:
        role = track.name.strip().lower()
        tick, active = 0, {}
        for msg in track:
            tick += msg.time
            beat = tick / midi.ticks_per_beat - first
            if msg.type == "set_tempo":
                if not msg.tempo:
                    raise ValueError("Invalid MIDI tempo.")
                tempos.append((beat, msg.tempo))
            if msg.type not in ("note_on", "note_off"):
                continue
            if role not in flip.ROLES:
                if role == "source":
                    continue
                if sum(any(x.type == "note_on" for x in tr) for tr in midi.tracks) != 1:
                    raise ValueError(
                        "Name playing tracks lead, bass, keys, kick, snare or hat."
                    )
                role = "lead"
            k = (msg.channel, msg.note)
            if msg.type == "note_on" and msg.velocity:
                if k in active:
                    raise ValueError(f"Retrigger in {role} before note off.")
                active[k] = (beat, msg.velocity)
            elif k in active:
                a, v = active.pop(k)
                low = -2 if role == "lead" else 0
                end = min(beat, bars * 4)
                if a >= low and a < end and end - a >= 0.01:
                    notes.append((role, a, end - a, msg.note, v))
        if active:
            raise ValueError("Missing MIDI note off.")
    tempo = 500000
    for beat, t in sorted(tempos):
        if beat <= 0:
            tempo = t
        elif beat < bars * 4 and tempo != t and bpm is None:
            raise ValueError(
                "Choose --bpm to arrange changing tempo MIDI on a steady grid."
            )
    return notes, (mido.tempo2bpm(tempo) if bpm is None else bpm)


def _spectra(x, centers, length):
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, length // 2), length)
    frames = windows[np.minimum(np.rint(centers * SR).astype(int), len(x))]
    return abs(np.fft.rfft(frames * np.hanning(length), 8192))


def _harmonics(spectrum, keys):
    # Allow slight tuning offsets. Accumulate near the fundamental and overtones.
    bins = 440 * 2 ** ((keys - 69) / 12) * 8192 / SR
    smoothed = ndimage.maximum_filter1d(spectrum, 5, axis=1)
    return sum(
        smoothed[:, np.rint(bins * j).astype(int)] ** 0.72 / j**0.58
        for j in range(1, 6)
    )


def measure(x, bpm, bars):
    """Rough sixteenth-note reading of a steady, prominent melody and its bass."""
    step = 15 / bpm
    length = bars * 16
    if len(x) < round((length - 0.25) * step * SR):
        raise ValueError(
            "The song ends before the requested bars. Try a shorter selection."
        )
    times = (np.arange(length) + 0.46) * step
    mid = x.mean(axis=1)
    center = _spectra(mid, times, 1440)
    side = _spectra((x[:, 0] - x[:, 1]) * 0.5, times, 1440)
    lead = np.arange(55, 85)
    spec = np.maximum(center * 0.22, center - 0.7 * side)
    score = _harmonics(spec, lead)
    # A strong overtone can overshadow the fundamental of a sung note.
    # Energy at 1.5 times a candidate argues for the octave below it.
    bins = 440 * 2 ** ((lead[12:] - 69) / 12) * 8192 / SR
    peak = ndimage.maximum_filter1d(spec, 5, axis=1)
    odd = peak[:, np.rint(bins * 1.5).astype(int)]
    direct = peak[:, np.rint(bins).astype(int)]
    evidence = (
        (odd > 0.075 * direct)
        & (score[:, :-12] > score[:, 12:] * 0.74)
        & (direct > 0.17 * peak.max(axis=1, keepdims=True))
    )
    score[:, 12:] *= np.where(evidence, 0.56, 1.0)
    # Penalize octave jumps. Repeated attacks can have the same pitch.
    distance = np.abs(lead[:, None] - lead[None, :])
    change = np.minimum(1, distance * 0.09) + (distance > 0) * 0.18
    scale = np.percentile(score.max(1), 80)
    if scale < 1.0e-6:
        raise ValueError("No clear melody in the selected bars.")
    history = []
    prev = score[0]
    for row in score[1:]:
        vote = prev[:, None] - 0.49 * scale * change
        history.append(vote.argmax(0))
        prev = vote.max(0) + row
    path = [int(prev.argmax())]
    for pointer in reversed(history):
        path.append(pointer[path[-1]])
    pitch = lead[path[::-1]]
    level = score.max(1) / scale
    floor = min(0.32, max(0.18, np.percentile(level, 20) * 1.08))
    pitch[level < floor] = -1
    # Short gaps inside an otherwise steady phrase can be consonants.
    for j in range(1, length - 1):
        if pitch[j] < 0 and pitch[j - 1] == pitch[j + 1] and level[j] > 0.9 * floor:
            pitch[j] = pitch[j - 1]
    events = []
    i = 0
    while i < length:
        j = i + 1
        while j < length and pitch[j] == pitch[i] and j - i < 16:
            if j - i >= 2 and level[j] > 1.48 * level[j - 1] and level[j] > 0.48:
                break
            j += 1
        if pitch[i] > 0:
            events.append(
                (
                    "lead",
                    i / 4,
                    (j - i) * 0.232,
                    int(pitch[i]),
                    int(np.clip(84 + 31 * level[i:j].max(), 82, 123)),
                )
            )
        i = j
    bass = np.arange(27, 43)
    bottom = _spectra(mid, times + 0.03, 4096)
    bins = 440 * 2 ** ((bass - 69) / 12) * 8192 / SR
    weight = (
        bottom[:, np.rint(bins).astype(int)]
        + 0.25 * bottom[:, np.rint(bins * 2).astype(int)]
    )
    for bar in range(bars):
        a = 16 * bar
        select = a + np.array([2, 3, 6, 7, 10, 11, 14, 15])
        root = int(bass[np.argmax(np.median(weight[select], axis=0))])
        for b in range(4):
            events.append(("bass", bar * 4 + b, 0.84, root, 106))
    return events


def decode(path, start, seconds=58):
    if not path.is_file():
        raise ValueError("Pass a local song file.")
    cmd = [
        config.ffmpeg(),
        "-nostdin",
        "-v",
        "error",
        "-ss",
        str(start),
        "-i",
        str(path.resolve()),
        "-t",
        str(seconds),
        "-map",
        "0:a:0",
        "-ar",
        str(SR),
        "-ac",
        "2",
        "-f",
        "f32le",
        "-",
    ]
    pcm = subprocess.run(cmd, capture_output=True, check=True).stdout
    x = np.frombuffer(pcm, dtype="<f4").reshape(-1, 2)
    if len(x) < SR or not np.isfinite(x).all():
        raise ValueError("No usable audio here.")
    return x


def audio_notes(path, start, bpm, bars):
    x = decode(path, start)
    if bpm is None:
        from .quick import pulse

        beats = pulse(x.mean(1), SR)["beats"]
        if len(beats) < 4:
            raise ValueError("No clear pulse. Supply --bpm.")
        bpm = round(60 / float(np.median(np.diff(beats))), 2)
    _range(bpm, 70, 190, "BPM")
    return measure(x, bpm, bars), bpm


def arrange(notes, bpm, bars):
    """Keep the performance. Fill missing sections with an explicitly written backing."""
    _range(bpm, 70, 190, "BPM")
    total = 4 * bars
    if (total + INTRO) * 60 / bpm > 59.99:
        raise ValueError("Use fewer bars at this tempo to stay under 60 seconds.")
    roles = {n[0] for n in notes}
    if not any(r == "lead" and a >= 0 for r, a, *_ in notes):
        raise ValueError("No lead notes here. Check the hook start and track names.")
    if len(notes) > 2400:
        raise ValueError("Use fewer notes for a short episode.")
    filled = sorted(set(flip.ROLES) - roles)
    for b in range(bars):
        start = b * 4
        votes = np.zeros(12)
        roots = []
        for r, a, d, n, v in notes:
            if not start <= a < start + 4:
                continue
            if r == "lead":
                votes[n % 12] += d * v
            if r == "bass":
                roots.append(n % 12)
        allowed = roots[:1] or range(12)
        _, root, third = max(
            (votes[k] * 1.15 + votes[(k + i) % 12] + votes[(k + 7) % 12], k, i)
            for k in allowed
            for i in (3, 4)
        )
        low = 28 + (root - 28) % 12
        for j in range(4):
            a = start + j
            if "kick" in filled:
                notes.append(("kick", a, 0.18, 36, 119))
            if "snare" in filled and j % 2:
                notes.append(("snare", a, 0.21, 38, 111))
            if "hat" in filled:
                notes.extend(
                    [("hat", a, 0.095, 42, 64), ("hat", a + 0.5, 0.29, 42, 105)]
                )
            if "bass" in filled:
                notes.append(("bass", a, 0.82, low, 105))
            if "keys" in filled and j in (0, 2):
                for off in (0, third, 7):
                    notes.append(("keys", a, 1.62, 54 + (root + off - 54) % 12, 92))
    timeline = defaultdict(list)

    def emit(r, a, d, n, v):
        tick = round(TPB * a)
        end = round(TPB * min(total + INTRO, a + d))
        if end > tick:
            timeline[r].extend([(tick, n, v), (end, n, 0)])

    emit("source", 0, 3, 60, 121)
    for a in (3, 3.75, 4.5, 5.5):
        emit("kick", a, 0.21, 36, 119)
    for a, v in [(4, 109), (5, 98), (5.5, 62), (5.75, 83)]:
        emit("snare", a, 0.18, 38, v)
    for j in range(10):
        emit("hat", 3.5 + j * 0.25, 0.14, 42, 102 if j % 2 == 0 else 65)
    for r, a, d, n, v in notes:
        emit(r, a + INTRO, d, n, v)
        if r in ("bass", "keys") and 0 <= a < 1.5:
            emit(r, a + 4.5, min(d, 1.5 - a), n, v)
    if not any(role == "lead" and a < 0 for role, a, *_ in notes):
        # Give a hook without a pickup a rhythmic invitation.
        for j, v in enumerate((70, 84, 106, 80, 93, 115)):
            emit("snare", 6 + j * 0.25, 0.17, 38, v)
    m = mido.MidiFile(ticks_per_beat=TPB)
    tempo = m.add_track("Episode")
    tempo.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)))
    tempo.append(mido.MetaMessage("end_of_track", time=(total + INTRO) * TPB))
    for ch, r in enumerate(flip.LAYERS):
        track = m.add_track(r)
        last = 0
        for tick, key, vel in sorted(timeline[r]):
            track.append(
                mido.Message(
                    "note_on" if vel else "note_off",
                    time=tick - last,
                    channel=ch,
                    note=key,
                    velocity=vel,
                )
            )
            last = tick
    return m, filled


def show_dir():
    packaged = Path(__file__).with_name("show")
    return packaged if (packaged / "build.cjs").is_file() else config.ROOT / "examples" / "one-meow"


def renderer():
    node = shutil.which("node")
    if node is None:
        raise ValueError("Install Node 18+ for the offline animation renderer.")
    build = show_dir() / "build.cjs"
    if not build.is_file():
        raise ValueError("Missing the episode renderer.")
    return [node, str(build)]


def write(args):
    if args.out.exists() or args.out.is_symlink():
        raise ValueError("Choose a new episode folder.")
    command = renderer()
    title = _caption(args.title, 24, "title")
    artist = _caption(args.artist, 27, "artist name")
    sound = _caption(args.sound_label, 9, "sound label")
    if args.score:
        if args.start is not None:
            raise ValueError("Use --start-beat with MIDI.")
        at = _range(args.start_beat or 0, 0, 1.0e6, "start beat")
        notes, bpm = midi_notes(args.score, at, args.bars, args.bpm)
        method = "MIDI performance"
    else:
        if args.start_beat is not None:
            raise ValueError("Use --start in seconds with audio.")
        at = _range(args.start or 0, 0, 1.0e6, "start")
        notes, bpm = audio_notes(args.song, at, args.bpm, args.bars)
        method = "estimated melody and bass"
    midi, filled = arrange(notes, bpm, args.bars)
    timing = mido.tempo2bpm(mido.bpm2tempo(bpm))
    spec = dict(
        schema="rea-audio/episode/1",
        title=title,
        artist=artist,
        sound=sound,
        bpm=timing,
        bars=args.bars,
        intro=INTRO,
        method=method,
        generated=filled,
        reveal=INTRO + args.bars * 2,
        start=at,
        start_unit="beats" if args.score else "seconds",
    )
    folder = args.out.absolute()
    if getattr(args, "round", None):
        spec["round"] = args.round
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        staged = Path(tmp) / "episode"
        staged.mkdir()
        score = Path(tmp) / "arranged.mid"
        midi.save(score)
        band = staged / "Band"
        report = flip.write(args.src, band, custom=score, expressive=True)
        doc = read_json(band / "flip.json")
        spec["solo_meow"] = (
            doc["input_sha256"]
            == "f03862bbf71599e324b4091381acb34915f38fb459f0a3ae62413bd05c6ee4b5"
        )
        spec["regions"] = doc["regions"]
        write_json(staged / "episode.json", spec)
        cmd = [*command, str(band), str(staged / "Show"), "--episode"]
        if getattr(args, "vertical", False):
            cmd.append("--vertical")
        if args.no_video:
            cmd.append("--player-only")
        subprocess.run(cmd, stdout=subprocess.DEVNULL, check=True)
        publish_folder(staged, folder)
    return dict(
        folder=str(folder),
        method=method,
        bpm=round(bpm, 3),
        generated=filled,
        seconds=report["seconds"],
        notes=report["notes"],
        reveal_seconds=round(spec["reveal"] * 60 / timing, 4),
        player="Show/Play.html",
        video=None if args.no_video else "Show/Quiz.mp4",
    )
