"""Render the actual LMMS project, try a separate spectral arrangement and compare on song time."""
from __future__ import annotations

import base64
import html
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config, ear
from .dsynth import spectral
from .remake import lmms, midi
from .remake import lmms_instruments as li
from .util import log, read_json, sha256_head, write_json, write_text, write_wav


def _aligned(path: Path, shift: float, length: int) -> np.ndarray:
    """Only remove the DAW pickup. Keep any actual latency, drift and missing notes."""
    y, rate = sf.read(path, always_2d=True, dtype="float32")
    if rate != 44100:
        from scipy.signal import resample_poly
        y = resample_poly(y, 44100, rate, axis=0)
    a = round(shift * 44100)
    y = y[a:a+length, :2]
    if not np.isfinite(y).all() or not len(y) or np.max(abs(y)) < 1e-6:
        raise ValueError(f"{path.name} has no usable signal. Check LMMS instruments and sample paths.")
    if y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    if len(y) < length:
        y = np.pad(y, ((0, length - len(y)), (0, 0)))
    return y


def measure(ref, render):
    """Score the full mono mix and keep a time series for listening, with the same
    band limits, reference floor and global gain as lmms_instruments.score."""
    a = ear.load((ref, 44100)).mean(1)
    b = ear.load((render, 44100)).mean(1)
    metrics = li.score(b, a)
    A, B = li._mel_db(a), li._mel_db(b)
    floor = max(1e-12, A.max() * 1e-6)
    err = abs(10 * np.log10(np.maximum(A, floor) / np.maximum(B * metrics["gain"]**2, floor)))
    return metrics, err.mean(0)


def moments(errors, seconds, window=5.0):
    """One row per window, including the tail. The summary never excludes hard windows."""
    t = np.arange(len(errors)) * li.HOP / li.MSR
    starts = list(np.arange(0, seconds, window))
    if len(starts) > 1 and seconds - starts[-1] < window / 2:
        starts.pop()
    return [{"start": float(a), "end": round(float(b), 3),
             "mel_db": round(float(errors[(t >= a) & (t < b)].mean()), 2)}
            for a, b in zip(starts, starts[1:] + [seconds])]


def _mp3(path: Path):
    target = path.with_suffix(".mp3")
    subprocess.run([config.ffmpeg(), "-nostdin", "-v", "error", "-y", "-i", str(path),
                    "-b:a", "192k", str(target)], check=True)
    return base64.b64encode(target.read_bytes()).decode("ascii")


def _page(folder, data):
    audio = [_mp3(folder / f"{name}.wav") for name in data["versions"]]
    peaks = {}
    for name in data["versions"]:
        y, _ = sf.read(folder / f"{name}.wav", always_2d=True, dtype="float32")
        peaks[name] = [round(float(np.max(abs(piece))), 4) for piece in np.array_split(y[:, 0], 400)]
    payload = json.dumps(dict(data, audio=audio, peaks=peaks), ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    page = Path(__file__).with_name("audition.html").read_text(encoding="utf8")
    title = html.escape(data["title"]).replace("{", "&#123;")
    write_text(folder / "index.html", page.replace("{{TITLE}}", title).replace("{{DATA}}", payload))


def _reel(folder, waves, rows):
    """Source then proposed arrangement. Include a difficult and a typical passage."""
    ranked = sorted(rows, key=lambda r: r["mel_db"])
    clips, labels = [], []
    for row in [ranked[-1], ranked[len(ranked)//2], ranked[0]]:
        if row in labels:
            continue
        labels.append(row)
        a, b = round(row["start"] * 44100), round(min(row["end"], row["start"] + 5) * 44100)
        for wave in (waves[0], waves[-1]):
            clip = wave[a:b].copy()
            ramp = np.linspace(0, 1, min(441, len(clip)//2))[:, None]
            clip[:len(ramp)] *= ramp
            clip[-len(ramp):] *= ramp[::-1]
            clips.extend([clip, np.zeros((11025, 2), np.float32)])
    write_wav(folder / "comparison.wav", np.concatenate(clips))
    return [r["start"] for r in labels]


def compare(out, track, projects, changes):
    folder = out / "audition"
    master = out / "work/master.wav"
    length = round(sf.info(master).duration * 44100)
    shift = midi.Clock(track).shift
    source = _aligned(master, 0, length)
    waves = [source]
    versions = {"source": {"lufs": li.loudness(source, 44100)}}
    for key, (project, raw) in projects.items():
        y = _aligned(raw, shift, length)
        stats, errors = measure(source, y)
        waves.append(y)
        versions[key] = dict(stats, **li.clip_stats(raw), lufs=li.loudness(y, 44100),
                             project=project.name, windows=moments(errors, length/44100))
    # One gain per file. Make the whole group quieter together to leave headroom.
    levels = [r["lufs"] for r in versions.values()]
    if any(v is None for v in levels):
        raise ValueError("One mix is silent at the loudness meter. Check the rendered files.")
    target = min(-16, *(level - 20*np.log10(np.max(abs(y)) / 0.88) for y, level in zip(waves, levels)))
    for (key, row), wave in zip(versions.items(), waves):
        wave *= 10 ** ((target - row["lufs"]) / 20)
        write_wav(folder / f"{key}.wav", wave)
    last = next(reversed(versions))
    starts = _reel(folder, waves, versions[last]["windows"])
    data = {"title": str(track.get("source", {}).get("title") or out.name), "seconds": round(length/44100, 3),
            "pickup_s": round(shift, 6), "playback_lufs": round(float(target), 2), "versions": versions,
            "changes": changes, "reel": {"order": ["source", last], "starts": starts},
            "track_hash": sha256_head(out / "track.json"), "project_hash": sha256_head(projects["project"][0])}
    if "spectral" in projects:
        data["alternate_hash"] = sha256_head(projects["spectral"][0])
    _page(folder, data)
    write_json(folder / "comparison.json", data)
    return data


def files(out):
    """Never advertise an audition after analysis or the project has changed."""
    folder = out / "audition"
    if not (folder / "comparison.json").is_file():
        return None
    try:
        data = read_json(folder / "comparison.json")
    except ValueError:
        return None
    root = out / f"{out.name}.mmp"
    if (not root.is_file() or not (out / "track.json").is_file()
            or data.get("track_hash") != sha256_head(out / "track.json")
            or data.get("project_hash") != sha256_head(root)):
        return None
    paths = {"player": "index.html", "reel": "comparison.wav", "measurements": "comparison.json"}
    if "spectral" in data["versions"]:
        alternate = folder / "spectral.mmp"
        if data.get("alternate_hash") and (not alternate.is_file() or sha256_head(alternate) != data["alternate_hash"]):
            return None
        paths["alternate"] = "spectral.mmp"
    return {k: str(folder / f) for k, f in paths.items() if (folder / f).is_file()}


def run(out: Path):
    out = out.absolute()
    track = read_json(out / "track.json")
    if not track or track.get("kind") != "song":
        raise ValueError("Audition needs a song breakdown with an LMMS project.")
    root, master = out / f"{out.name}.mmp", out / "work/master.wav"
    if not root.is_file() or not master.is_file():
        raise ValueError("Missing project or master. Run rea-audio run with LMMS output enabled.")
    if sf.info(master).duration < 0.5:
        raise ValueError("Audition needs at least half a second for loudness matching.")
    if not li.lmms_exe():
        raise ValueError("Install LMMS or set REA_AUDIO_LMMS to its executable.")
    folder = out / "audition"
    scratch = out / "work/audition"
    previous = read_json(folder / "comparison.json") or {}
    alternate = folder / "spectral.mmp"
    if alternate.is_file() and previous.get("alternate_hash") and sha256_head(alternate) != previous["alternate_hash"]:
        raise ValueError("The alternate project was edited. Save it and its SoundFonts separately before regenerating.")
    folder.mkdir(exist_ok=True)
    scratch.mkdir(exist_ok=True)
    plan = li.plan(track, out, li.cached_sounds(track, out))
    roles = {row["id"]: row.get("role") for row in li.lab_of(out)}
    tracks, changes = spectral.refit(out, plan, folder, roles)
    candidates = {"project": root}
    if changes:
        candidates["spectral"] = write_text(alternate, lmms.build(track, out, tracks=tracks))
    projects = {}
    for name, project in candidates.items():
        log(f"-> LMMS rendering {project.name}")
        raw = li.render_mix(project, scratch / f"{name}.wav")
        if not raw:
            raise RuntimeError(f"LMMS failed to render {project.name}. See {scratch / 'lmms.log'}")
        projects[name] = project, raw
    data = compare(out, track, projects, changes)
    return {"files": files(out), "changed": list(changes), "reel": data["reel"],
            "versions": {k: {n: v for n, v in row.items() if n != "windows"} for k, row in data["versions"].items()}}
