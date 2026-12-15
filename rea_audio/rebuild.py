"""Independent performance capture and synthesis. The player needs no input recordings."""

from __future__ import annotations

from pathlib import Path
import hashlib
import json
import xml.etree.ElementTree as ET

import numpy as np
import soundfile as sf

from .dsynth import performance as synth
from .util import log, read_json, write_json, write_text

FORMAT = "rea-audio.oscillators/1"
PARTS = ("bass", "drums", "other", "guitar", "piano")
SR = synth.RATE


def _load(path):
    y, sr = sf.read(path, always_2d=True, dtype="float32")
    if sr != SR:
        from scipy.signal import resample_poly

        y = resample_poly(y, SR, sr, axis=0)
    if y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    return y[:, :2]


def _sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _controls(bank):
    return {p.name: _sha(p) for p in sorted(bank.glob("*.np*")) if p.suffix in {".npy", ".npz"}}


def _digest(doc):
    return hashlib.sha256(json.dumps(doc, sort_keys=True, ensure_ascii=False).encode("utf8")).hexdigest()


def _source_id(track):
    return _digest(
        [
            track["source"].get("sha256_head"),
            track["source"]["duration"],
            track["stems"]["files"],
            track["stems"].get("model"),
            track.get("bars"),
        ]
    )


def _part(row, controls, n):
    steps = n // synth.HOP + 1
    shifts = np.full(steps, row["semitones"], dtype="f")
    levels = np.full(steps, row["gain_db"], dtype="f")
    for e in row.get("edits", []):
        a, b = [round(float(e[k]) * SR / synth.HOP) for k in ("start", "end")]
        if not 0 <= a < b <= steps:
            raise ValueError("Each edit needs a start and end in seconds inside the piece.")
        shifts[a:b] += float(e.get("semitones", 0))
        levels[a:b] += float(e.get("gain_db", 0))
    if np.max(abs(shifts)) > 24 or np.max(levels) > 24:
        raise ValueError("Keep pitch edits within two octaves and part gains below +24 dB.")
    x = synth.render(
        controls,
        n,
        seed=int(row["seed"]),
        semitones=shifts,
        colour=float(row["tone_db"]),
        width=float(row["width"]),
        noise=float(row.get("noise", 1)),
    )
    if np.any(levels):
        env = np.interp(np.arange(n), np.arange(steps) * synth.HOP, 10 ** (levels / 20))
        x *= env[:, None]
    pan = float(np.clip(row.get("pan", 0), -1, 1))
    x *= np.array([min(1, 1 - pan), min(1, 1 + pan)])
    return x


def _write_wave(path, y):
    if not np.isfinite(y).all() or abs(y).max() > 1.0:
        raise ValueError(f"Invalid signal in {path.name}.")
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp.wav")
    sf.write(tmp, y, SR, subtype="PCM_24")
    tmp.replace(path)


def _project(folder, doc, parts):
    """A completely independent multitrack. Only freshly synthesized prints are linked."""
    bpm = max(10, round(doc.get("bpm") or 120))
    length = round(doc["frames"] / SR * bpm * 48 / 60) + 1
    project = ET.Element("lmms-project", version="1.0", type="song", creator="LMMS", creatorversion="1.2.2")
    ET.SubElement(
        project, "head", bpm=str(bpm), timesig_numerator="4", timesig_denominator="4", mastervol="82", masterpitch="0"
    )
    song = ET.SubElement(project, "song")
    tc = ET.SubElement(song, "trackcontainer", type="song")
    for name in parts:
        t = ET.SubElement(tc, "track", type="2", name="Synth · " + name.title(), muted="0", solo="0")
        ET.SubElement(t, "sampletrack", vol="100", pan="0")
        ET.SubElement(
            t,
            "sampletco",
            pos="0",
            len=str(length),
            muted="0",
            src=(folder / "parts" / (name + ".wav")).absolute().as_posix(),
        )
    ET.indent(project, space=" ")
    write_text(
        folder / "generated.mmp",
        '<?xml version="1.0"?>\n<!DOCTYPE lmms-project>\n' + ET.tostring(project, encoding="unicode"),
    )


def _finish(doc, parts, mix, folder, bank):
    folder.mkdir(parents=True, exist_ok=True)
    if not np.any(mix):
        raise ValueError("The generated mix is silent.")
    for key, y in parts.items():
        _write_wave(folder / "parts" / (key + ".wav"), y)
    _write_wave(folder / "mix.wav", mix)
    _project(folder, doc, parts)
    proof = dict(
        score=_digest(doc),
        source_id=doc.get("source_id"),
        parts=list(parts),
        frames=len(mix),
        controls=_controls(bank),
        parts_sha256={k: _sha(folder / "parts" / (k + ".wav")) for k in parts},
        peak_dbfs=round(float(20 * np.log10(abs(mix).max())), 2),
        mix_sha256=_sha(folder / "mix.wav"),
        mmp_sha256=_sha(folder / "generated.mmp"),
        omissions=doc.get("omissions", {}),
    )
    write_json(folder / "render.json", proof)
    return proof


def render(score_path, folder):
    """The entire input contract is score.json and the adjacent numeric control files."""
    p = Path(score_path)
    if p.is_dir():
        p = p / "score.json"
    doc = read_json(p)
    if not doc or doc.get("format") != FORMAT:
        raise ValueError("Expected an oscillator score.json.")
    if doc.get("rate") != SR:
        raise ValueError("This score needs a different synthesis rate.")
    if any((Path(folder) / f).exists() for f in ("generated.mmp", "mix.wav", "render.json", "parts")):
        raise ValueError("This destination has a take already. Choose another --out folder.")
    parts = {}
    for row in doc["parts"]:
        name = row["id"]
        if name not in PARTS or name in parts:
            raise ValueError("Unrecognized or duplicate instrument.")
        if row.get("mute"):
            continue
        log(f"-> synthesizing {name}")
        with np.load(p.parent / (name + ".npz"), allow_pickle=False) as bank:
            parts[name] = _part(row, dict(bank), doc["frames"])
    if not parts:
        raise ValueError("There are no audible instrumental parts to synthesize.")
    eq = np.load(p.parent / "master.npy", allow_pickle=False) if doc.get("master_eq", True) else None
    mix = synth.master(parts, eq, float(doc.get("drive_db", 0)))
    if eq is not None and doc.get("punch"):
        curves = np.load(p.parent / "dynamics.npy", allow_pickle=False)
        mix = synth.attacks(parts, curves, float(doc["punch"]))
    return _finish(doc, parts, mix, Path(folder), p.parent)


def capture(track, out, folder):
    """Measure once. Only this stage is allowed to access the recording or stem WAVs."""
    folder = Path(folder)
    bank = folder / "score"
    bank.mkdir(parents=True, exist_ok=True)
    ref = _load(out / "work/master.wav")
    ref -= ref.mean(axis=0)
    n = len(ref)
    doc = dict(
        format=FORMAT,
        title=track["source"].get("title") or out.name,
        rate=SR,
        frames=n,
        bpm=track["rhythm"].get("bpm"),
        source_id=_source_id(track),
        drive_db=0.0,
        master_eq=True,
        parts=[],
        omissions={},
        sections=[{"start": s["start"], "end": s["end"], "label": s.get("label")} for s in track["sections"]],
    )
    parts = {}
    has_voice = False
    for j, key in enumerate((*PARTS, "vocals")):
        rel = track["stems"]["files"].get(key)
        if not rel:
            continue
        src = out / rel
        if not src.is_file():
            raise ValueError(f"Missing {key} analysis. Regenerate the breakdown.")
        x = _load(src)[:n]
        if len(x) < n:
            x = np.pad(x, ((0, n - len(x)), (0, 0)))
        strength = float(np.std(x, axis=0).mean()) / max(float(np.std(ref)), 1e-8)
        if strength < 0.009:
            doc["omissions"][key] = "below -41 dB relative to the mix after removing DC"
            continue
        if key == "vocals":
            has_voice = True
            doc["omissions"][key] = "vocal stem excluded, instrumental rendering"
            continue
        log(f"-> analyzing {key} and synthesizing new oscillators")
        data = synth.analyze(x, key == "drums")
        if not data:
            doc["omissions"][key] = "no usable energy"
            continue
        np.savez_compressed(bank / (key + ".npz"), **data)
        row = dict(
            id=key,
            seed=334 + j,
            gain_db=0.0,
            width=1.0,
            pan=0.0,
            semitones=0.0,
            tone_db=0.0,
            noise=1.0,
            mute=False,
            edits=[],
        )
        doc["parts"].append(row)
        parts[key] = _part(row, data, n)
    if not parts:
        raise ValueError("No instrumental parts available for resynthesis.")
    log("-> matching balance and printing the generated tracks")
    # If vocals were excluded, don't boost the instruments to fill their space.
    eq = synth.calibrate(ref, sum(parts.values())) if not has_voice else None
    doc["master_eq"] = eq is not None
    mix = synth.master(parts, eq)
    if eq is not None:
        np.save(bank / "master.npy", eq, allow_pickle=False)
        doc["punch"] = 0.6
        curves = synth.dynamics(ref, mix)
        np.save(bank / "dynamics.npy", curves, allow_pickle=False)
        mix = synth.attacks(parts, curves, doc["punch"])
    write_json(bank / "score.json", doc)
    write_text(bank / "EDITING.md", INSTRUCTIONS)
    return _finish(doc, parts, mix, folder, bank)


def current(track, out):
    folder = Path(out) / "rebuild"
    proof = read_json(folder / "render.json")
    if not proof or track.get("kind") != "song" or proof.get("source_id") != _source_id(track):
        return None
    score = read_json(folder / "score" / "score.json")
    if not score or proof["score"] != _digest(score):
        return None
    if proof.get("controls") != _controls(folder / "score"):
        return None
    files = {"generated.mmp": proof["mmp_sha256"], "mix.wav": proof["mix_sha256"]}
    for k in proof["parts"]:
        if k not in PARTS:
            return None
        files[f"parts/{k}.wav"] = proof["parts_sha256"][k]
    if any(not (folder / f).is_file() or _sha(folder / f) != expected for f, expected in files.items()):
        return None
    return proof


def paths(out):
    base = Path(out).absolute() / "rebuild"
    return {
        k: str(base / v)
        for k, v in {
            "mix": "mix.wav",
            "mixer": "studio.html",
            "generated_project": "generated.mmp",
            "score": "score/score.json",
            "parts": "parts",
            "measurements": "measurements.json",
        }.items()
        if (base / v).exists()
    }


def measure(out):
    """Measure the entire take, leaving both the controls and player source-free."""
    from . import audition

    base = Path(out) / "rebuild"
    ref = _load(Path(out) / "work/master.wav")
    y = _load(base / "mix.wav")
    if len(y) != len(ref):
        raise ValueError("The generated mix and the reference have different lengths.")
    metrics, errors = audition.measure(ref, y)
    result = dict(metrics, windows=audition.moments(errors, len(y) / SR))
    write_json(base / "measurements.json", result)
    return result


def write(track, out):
    if track.get("kind") != "song":
        return
    folder = Path(out) / "rebuild"
    if not current(track, out):
        if any((folder / f).exists() for f in ("score/score.json", "generated.mmp", "mix.wav", "parts")):
            raise ValueError("Existing take or edited score. Use render with a new output path or run a new slug.")
        capture(track, Path(out), folder)
    if not (folder / "measurements.json").is_file():
        measure(out)
    return paths(out)


INSTRUCTIONS = """# Make another take

Copy this score folder anywhere. Keep score.json and the .npz and .npy files
together. With rea-audio installed, run this from the copy.

```sh
rea-audio render score.json --out ../take-two
```

The mix is built from sine oscillators and fresh noise. The saved automation
is detailed enough to follow this specific performance, including effects and
timing. The .npz files hold pitch in quarter-Hz units, level in half-dB steps
above -96 dB, and 64 EQ envelopes. No oscillator phase or PCM is saved.
master.npy contains broad mid/side gain moves in quarter dB. dynamics.npy
automates three compressor bands. Change punch from 0 to 1 to adjust how much
of that automation is applied. Keep this transcription private.

In score.json change a part's seed for a new performance of the same controls.
Set mute to true, change gain_db, change width (0 for mono), or move pan between
-1 and 1. semitones transposes the part. tone_db tilts the spectrum brighter
or darker. Set master_eq to false for a dry edit. To change only one phrase,
put an object like this inside that part's edits list. Times are in seconds.

```json
{"start": 1.0, "end": 2.5, "semitones": -5, "gain_db": -3}
```

The output folder contains 24-bit mix.wav, a parts folder and generated.mmp.
The LMMS project plays only generated parts. Its audio paths are absolute.
Render again in a fresh folder if you move it to another machine.
"""
