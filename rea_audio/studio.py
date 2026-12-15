"""Offline listening desk. Keep the generated-only page separate from reference audio."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from .util import read_json, write_text


def _encoded(path):
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _peaks(path, n=800):
    """Stereo envelope in fixed time buckets, without loading a long stem into RAM."""
    with sf.SoundFile(path) as stream:
        step = max(1, (len(stream) + n - 1) // n)
        result = []
        for block in stream.blocks(step * 40, dtype="float32", always_2d=True):
            a = np.max(abs(block), axis=1)
            a = np.pad(a, (0, (-len(a)) % step))
            result.extend(a.reshape(-1, step).max(1))
    return np.round(np.array(result, dtype=float), 4).tolist()


def _kits(out):
    sounds = []
    for item in (read_json(out / "work/instruments.json") or {}).get("instruments", []):
        if item["role"].startswith("vocal"):
            continue
        sample = out / item["sample"]["sample"]
        if not sample.is_file() or sample.stat().st_size > 1_000_000:
            continue
        synth = sample.with_name("recreated.wav")
        spectral = out / "remake/kit/spectral-drums" / (item["id"] + "-1.wav")
        label = item["role"].replace("-", " ").title()
        if item["stem"] != "drums" and item.get("pitch"):
            label += " " + str(item["pitch"]["note"])
        sounds.append(
            dict(
                id=item["id"],
                name=label,
                spectral=_encoded(spectral) if spectral.is_file() else None,
                sample=_encoded(sample),
                synth=_encoded(synth) if synth.is_file() else None,
                hits=[h["t"] for h in item.get("hit_list", [])],
                stem=item["stem"],
            )
        )
    return sounds


def write(track, out):
    if track.get("kind") != "song":
        return
    out = Path(out)
    listen = out / "listen"
    if not (listen / "original.mp3").is_file():
        return
    if track["source"]["duration"] > 600:
        return  # bound decoded browser memory
    stems = []
    files = track["stems"]["files"]
    for name in ("drums", "bass", "other", "piano", "guitar", "vocals"):
        if name not in files:
            continue
        level = track["stems"]["presence"].get(name, {}).get("share_db", 0)
        audio = listen / f"stem-{name}.mp3"
        wav = out / files[name]
        if level < -35 or not audio.is_file() or not wav.is_file():
            continue
        stems.append(dict(name=name, audio=_encoded(audio), db=level, peaks=_peaks(wav)))
    if not stems:
        return
    title = track["source"].get("title") or Path(track["source"].get("filename") or out.name).stem
    title = title[:1].upper() + title[1:]
    visible = {part["name"] for part in stems}
    sections = []
    for s in track["sections"]:
        tr = s.get("transition_in") or {}
        label = s.get("label") or s.get("pattern") or "Passage"
        if s.get("boundary_by") and label == "section":
            label = {"other in": "Upper parts in", "other out": "Upper parts out"}.get(
                s["boundary_by"], s["boundary_by"]
            )
        sections.append(
            dict(
                label=label.capitalize(),
                a=s["start"],
                b=s["end"],
                bar=s["bar0"],
                jump=tr.get("jump_db"),
                parts=[k for k, v in s.get("stems", {}).items() if k in visible and v["on"]],
            )
        )
    modes = [{"name": "Original", "audio": _encoded(listen / "original.mp3")}]
    mix_gain = 1.0
    matched = None
    if (out / "audition/comparison.json").is_file():
        from .audition import files as current

        if current(out):
            for name, label in (("project", "MIDI project"), ("spectral", "Spectral MIDI")):
                path = out / f"audition/{name}.mp3"
                if path.exists():
                    modes.append({"name": label, "audio": _encoded(path)})
            # Use the same level-matched reference as the audition for A/B playback.
            ref = out / "audition/source.mp3"
            if ref.exists():
                modes[0]["audio"] = _encoded(ref)
                info = read_json(ref.with_name("comparison.json"))
                mix_gain = 10 ** ((info["playback_lufs"] - info["versions"]["source"]["lufs"]) / 20)
                matched = info["playback_lufs"]
    data = dict(
        title=title,
        slug=out.name,
        duration=track["source"]["duration"],
        bpm=track["rhythm"].get("bpm"),
        key=track["harmony"]["key"].get("name"),
        approx=bool(track["analysis"].get("quick")),
        bars=[] if track["rhythm"].get("pulse") == "free" else [bar["t0"] for bar in track["bars"]],
        parts=stems,
        sections=sections,
        sounds=_kits(out),
        modes=modes,
        mixGain=mix_gain,
        chords=[[c["t0"], c["t1"], c["label"]] for c in track["harmony"]["chords"]],
    )
    if (out / "rebuild/render.json").is_file():
        from . import rebuild

        proof = rebuild.current(track, out)
        if proof:
            _page(out / "source-stems.html", data)
            folder = out / "rebuild"
            synth_parts = []
            from .listen import _mp3

            for name in proof["parts"]:
                wav = folder / "parts" / f"{name}.wav"
                mp3 = wav.with_suffix(".mp3")
                if not mp3.exists() or mp3.stat().st_mtime < wav.stat().st_mtime:
                    _mp3(wav, mp3)
                synth_parts.append(dict(name=name, audio=_encoded(mp3), peaks=_peaks(wav)))
            for section in sections:
                section["parts"] = [k for k in section["parts"] if k in proof["parts"]]
            data.update(
                parts=synth_parts,
                generated=True,
                instrumental="vocal stem excluded" in proof["omissions"].get("vocals", ""),
            )
            _page(folder / "studio.html", dict(data, modes=[], sounds=[], mixGain=0.78, standalone=True))
            # Compare the actual sum of the synthesized parts to a matched reference.
            from .remake.lmms_instruments import loudness

            if data["duration"] >= 0.5:
                level = loudness(folder / "mix.wav")
                if matched is None:
                    source = loudness(out / "work/master.wav")
                    if source is not None and level is not None:
                        matched = min(source, level, -14.0)
                        modes[0]["level"] = 10 ** ((matched - source) / 20)
                if matched is not None and level is not None:
                    data["mixGain"] = min(1.0, 10 ** ((matched - level) / 20))
    _page(out / "studio.html", data)
    return "studio.html"


def _page(path, data):
    page = Path(__file__).with_name("studio.html").read_text(encoding="utf8")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    write_text(
        path,
        page.replace("{{TITLE}}", html.escape(data["title"]).replace("{", "&#123;")).replace("{{DATA}}", payload),
    )
