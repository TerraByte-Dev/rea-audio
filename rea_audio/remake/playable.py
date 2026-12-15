"""Turn generated single-note voices into an editable, MIDI-only LMMS song."""

from __future__ import annotations
import copy
import math
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import mido
import numpy as np
import soundfile as sf
from .. import rebuild
from ..dsynth import voices, balance
from ..util import write_json, read_json, write_text, log
from . import lmms

NAMES = {"other": "Lead", "bass": "Bass", "drums": "Drums", "piano": "Keys", "guitar": "Guitar"}
COLORS = {"other": "#25ada5", "drums": "#cb6458", "bass": "#9476da", "piano": "#c6ac53", "guitar": "#689dd1"}


def _save(path, tree):
    ET.indent(tree, space="  ")
    write_text(path, '<?xml version="1.0"?>\n<!DOCTYPE lmms-project>\n' + ET.tostring(tree, encoding="unicode"))


def _track(name, preset, channel, volume):
    tr = ET.Element("track", type="0", name=name, muted="0", solo="0")
    it = ET.SubElement(
        tr,
        "instrumenttrack",
        vol=str(volume),
        pitch="0",
        pan="0",
        basenote="57",
        pitchrange="1",
        fxch=str(channel),
        usemasterpitch="1",
    )
    synth = lmms._sf2(0, 0)
    synth[0].set("src", preset.absolute().as_posix())
    synth[0].set("gain", "4")
    it.append(synth)
    return tr


def _preset(path, tr):
    root = ET.Element(
        "lmms-project", version="1.0", type="instrumenttracksettings", creator="LMMS", creatorversion="1.2.2"
    )
    ET.SubElement(root, "head")
    settings = copy.deepcopy(tr)
    settings.tag = "instrumenttracksettings"
    settings.find("instrumenttrack").set("fxch", "0")
    root.append(settings)
    _save(path, root)


def _session(bpm, master):
    root = ET.Element("lmms-project", version="1.0", type="song", creator="LMMS", creatorversion="1.2.2")
    ET.SubElement(
        root,
        "head",
        bpm=str(bpm),
        timesig_numerator="4",
        timesig_denominator="4",
        mastervol="100",
        masterpitch="0",
    )
    song = ET.SubElement(root, "song")
    tc = ET.SubElement(song, "trackcontainer", type="song")
    bus = [
        dict(
            num=0,
            name="Master",
            effects=[lmms.limiter_effect(master, limit_db=-0.8, release_s=0.04)] if master is not None else [],
        )
    ]
    return root, song, tc, bus


def preset_song(folder, doc):
    """Give each saved patch two bars, playing the same test phrase per instrument."""
    target = folder / "try-presets.mmp"
    if target.exists():
        raise ValueError("Preserving existing try-presets.mmp.")
    root, song, tc, bus = _session(doc["bpm"], 0)
    for key, part in doc["parts"].items():
        counts = Counter(n[2] for n in part["notes"])
        roots = part["anchors"] or part["keys"]
        pitches = sorted(roots, key=counts.get, reverse=True)
        if key == "drums":
            phrase = [pitches[i % len(pitches)] for i in range(8)]
        else:
            scale = sorted(pitches[:4] if key == "bass" else pitches[:5])
            phrase = [scale[round(i * (len(scale) - 1) / 4)] for i in (0, 2, 3, 4, 3, 2, 1, 0)]
        # Use the learned gate for each attack. A short stab held across a
        # whole beat can repeat an embedded pitch bend on every loop.
        gates = {}
        for pitch in set(phrase):
            lengths = Counter((length, v) for _, length, p, v in part["notes"] if p == pitch)
            gates[pitch] = lengths.most_common(1)[0][0]
        for suffix in ["", " Keys", " Synth"] if part["anchors"] else [""]:
            name = part["name"] + suffix
            track = ET.parse(folder / "presets" / (name + ".xpf")).find("instrumenttracksettings")
            track.tag = "track"
            track.find("instrumenttrack").set("fxch", str(len(bus)))
            pos = (len(bus) - 1) * 384
            # Balance the comparison in the mixer, leaving each patch intact.
            trim = 1.0
            if suffix == " Synth":
                trim = 0.22 if key == "bass" else 0.46
            elif not suffix and key != "drums":
                trim = 0.48 if key == "bass" else 0.65
            bus.append(dict(num=len(bus), name=name, volume=trim))
            tc.append(track)
            pat = ET.SubElement(
                track, "pattern", pos=str(pos), type="1", name=name, muted="0", steps="32", color=COLORS[key]
            )
            starts = [0, 48, 72, 144, 192, 216, 264, 312, 384]
            for pitch, a, b in zip(phrase, starts, starts[1:]):
                length, velocity = gates[pitch]
                volume = 100 if suffix else math.ceil(velocity * 100 / 63)
                ET.SubElement(
                    pat,
                    "note",
                    key=str(pitch - 12),
                    pos=str(a),
                    len=str(min(length, b - a - 4)),
                    vol=str(volume),
                    pan="0",
                )
    lmms._fx_mixer(song, bus)
    _save(target, root)


def project(folder, doc, filename="playable", volumes=None, master=0, solo=None):
    root, song, tc, bus = _session(doc["bpm"], master)
    midi = mido.MidiFile(type=1, ticks_per_beat=480)
    meta = mido.MidiTrack()
    midi.tracks.append(meta)
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(doc["bpm"])))
    for i, (key, part) in enumerate(doc["parts"].items(), 1):
        if solo and key != solo:
            continue
        name = part["name"]
        channel = 9 if key == "drums" else i - 1
        bus.append(dict(num=i, name=name))
        vol = (volumes or {}).get(key, 100)
        tr = _track(name, folder / "presets" / part["file"], i, vol)
        if filename == "playable":
            _preset(folder / "presets" / (name + ".xpf"), _track(name, folder / "presets" / part["file"], 0, 48))
            if part["anchors"]:
                keys = name + " Keys"
                _preset(
                    folder / "presets" / (keys + ".xpf"), _track(keys, folder / "presets" / (keys + ".sf2"), 0, 40)
                )
        tc.append(tr)
        mt = mido.MidiTrack()
        mt.append(mido.MetaMessage("track_name", name=name))
        midi.tracks.append(mt)
        events = []
        pats = {}
        for event in part["notes"]:
            a, n, k, velocity = event
            if n <= 0 or k < 12 or k > 119:
                raise ValueError("Invalid piano roll note")
            start = max(x for x in doc["clips"] if x <= a)
            if start not in pats:
                label = doc.get("labels", {}).get(str(start), "")
                pats[start] = ET.SubElement(
                    tr,
                    "pattern",
                    pos=str(start),
                    name=f"{name} {len(pats) + 1}  {label}".rstrip(),
                    type="1",
                    muted="0",
                    steps="16",
                    color=COLORS.get(key, "#4488BB"),
                )
            ET.SubElement(
                pats[start],
                "note",
                key=str(k - 12),
                pos=str(a - start),
                len=str(n),
                vol=str(math.ceil(velocity * 100 / 63)),
                pan="0",
            )
            events.extend([(a, velocity, k), (a + n, 0, k)])
        last = 0
        for pos, v, k in sorted(events):
            mt.append(
                mido.Message(
                    "note_on" if v else "note_off", channel=channel, note=k, velocity=v, time=(pos - last) * 10
                )
            )
            last = pos
    lmms._fx_mixer(song, bus)
    _save(folder / (filename + ".mmp"), root)
    midi.save(str(folder / (filename + ".mid")))


def build(track, out, folder):
    if track.get("kind") != "song" or not track.get("bars") or not track["rhythm"].get("bpm"):
        raise ValueError("A song with a measured beat grid is required.")
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("This folder already has files. Choose an empty output folder to protect your edits.")
    folder.mkdir(parents=True, exist_ok=True)
    source = out / "rebuild"
    proof = rebuild.current(track, out)
    if not proof:
        raise ValueError("Run rea-audio rebuild for an unedited instrumental performance first.")

    def read(k):
        return sf.read(source / "parts" / (k + ".wav"), always_2d=True, dtype="float32")[0]

    prints = {k: read(k) for k in proof["parts"]}
    drums = prints.get("drums")
    times, ticks, bpm = voices.timing(track, drums)
    if "vocal stem excluded" not in proof["omissions"].get("vocals", ""):
        balance.refine(prints, rebuild._load(out / "work/master.wav"))
    stops = {0: ""}
    for s in track["sections"]:
        start = int(ticks[np.argmin(abs(times - s["start"]))])
        stops[start] = (s.get("label") or "").title()
    clips = []
    labels = {}
    for a, b in zip(sorted(stops), sorted(stops)[1:] + [int(ticks[-1])]):
        for pos in range(a, b, 192 * 4):
            clips.append(pos)
            labels[str(pos)] = stops[a]
    doc = dict(bpm=bpm, start=float(times[0]), clips=clips, labels=labels, parts={})
    for k in NAMES:
        if k not in proof["parts"]:
            continue
        log("-> learning " + k)
        wave = prints[k]
        with np.load(source / "score" / (k + ".npz"), allow_pickle=False) as z:
            bank = {key: z[key] for key in z.files if key.endswith(("_pitch", "_level"))}
        if "mid_pitch" not in bank:
            bank["mid_pitch"] = bank["side_pitch"]
            bank["mid_level"] = bank["side_level"]
        notes = voices.events(wave, bank, times, ticks, k)
        if not notes:
            continue
        name = NAMES[k]
        stats = voices.instrument(name, notes, k, folder / "presets" / (name + ".sf2"))
        if stats["anchors"]:
            synth = voices.oscillator(name, notes, k, folder / "presets")
            if synth is not None:
                _preset(folder / "presets" / (name + " Synth.xpf"), synth)
        delay = round(0.017 * bpm * 48 / 60) if k == "bass" and times[0] > 0.01 else 0
        doc["parts"][k] = dict(name=name, **stats, notes=[[e.tick + delay, e.length, e.key, e.vel] for e in notes])
    if not doc["parts"]:
        raise ValueError("No usable instrument notes were detected.")
    write_json(folder / "song.json", doc)
    project(folder, doc)
    preset_song(folder, doc)
    return doc


def _guide(folder, doc):
    rows = []
    for part in doc["parts"].values():
        name = part["name"]
        rows.append(f"- **{name}** has {len(part['notes'])} notes. Load `{name}.xpf` to reuse the performance patch.")
        if part["anchors"]:
            rows.append(
                f"  `{name} Keys.xpf` gives an even keyboard response. `{name} Synth.xpf` opens the native TripleOscillator controls."
            )
    write_text(
        folder / "START HERE.md",
        f"""# Edit the song in LMMS

Open **playable.mmp** and use Save As for a new version. Double-click a colored
pattern on the Lead row. Drag a note up or down for pitch, move it sideways for
timing or drag its right edge to change how long it plays. The bass and drums
have their own tracks when detected. Each pattern is independent.

Open **try-presets.mmp** to hear each patch in turn. The same two bars repeat
for each version of an instrument. Pick a row and write your own pattern there.

## Sounds

{chr(10).join(rows)}

In LMMS, drag a preset from the file browser onto a new track. The main sound
is an SF2 Player instrument made from synthesized single-note attacks, sustain
loops and releases. Normal pencil notes use a stable keyboard layer where
available. Louder velocities select variations of the attacks, including slides.
Use Keys when writing new phrases that should respond evenly across the keyboard.
Use Synth for editable oscillator tuning, filters and envelopes. Its timbre is
an approximation of the more detailed performance instrument.

The project uses MIDI notes throughout. There is no backing recording.
The keys on the drum track select different hits. Each pitched track follows
one prominent line. Chords, overlaps and spill can color the learned sounds.
The MIDI file carries the notes and timing. Use the LMMS project for the sounds.

Keep `presets/` in place. The LMMS files use absolute paths to the SoundFonts
and single-cycle waves. If you relocate the folder, point LMMS to those assets
again. Keep these derivatives private if the recording is private.
""",
    )


def preview(folder, doc, out):
    """Measure a real LMMS bounce, aligned only for the detected first downbeat."""
    from . import lmms_instruments as li
    from .. import audition

    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        raw = li.render_mix(folder / "playable.mmp", Path(tmp) / "mix.wav")
        if not raw:
            raise ValueError("LMMS could not render playable.mmp.")
        stats = li.clip_stats(raw)
        if stats["clipped"]:
            raise ValueError("LMMS clipped during export. Check the master limiter.")
        dry = rebuild._load(raw)
    ref = rebuild._load(out / "work/master.wav")
    first = round(doc["start"] * voices.RATE)
    wave = np.zeros_like(ref)
    n = min(len(ref) - first, len(dry))
    if n < 1 or not np.any(dry[:n]):
        raise ValueError("LMMS produced no audible notes.")
    wave[first : first + n] = dry[:n]
    metrics, errors = audition.measure(ref, wave)
    rebuild._write_wave(folder / "mix.wav", wave)
    result = dict(
        metrics, **stats, offset_seconds=doc["start"], windows=audition.moments(errors, len(wave) / voices.RATE)
    )
    write_json(folder / "measurements.json", result)
    return result


def paths(folder):
    return {
        k: str((folder / f).absolute())
        for k, f in {
            "project": "playable.mmp",
            "try_presets": "try-presets.mmp",
            "midi": "playable.mid",
            "presets": "presets",
            "guide": "START HERE.md",
            "preview": "mix.wav",
            "measurements": "measurements.json",
        }.items()
        if (folder / f).exists()
    }


def write(track, out, folder=None, listen=False):
    """Reuse only intact exports. A saved project or preset must survive a rerun."""
    out = Path(out).absolute()
    folder = Path(folder).absolute() if folder else out / "playable"
    manifest = folder / "export.json"
    previous = read_json(manifest)
    if previous:
        proof = read_json(out / "rebuild/render.json")
        if (
            not proof
            or proof.get("mix_sha256") != previous["performance"]
            or proof.get("source_id") != rebuild._source_id(track)
        ):
            raise ValueError("Existing project belongs to another take. Use playable with --out.")
        for name, signature in previous["files"].items():
            path = folder / name
            if not path.is_file() or rebuild._sha(path) != signature:
                raise ValueError("Preserving an edited project. Use playable with a new --out directory.")
        doc = read_json(folder / "song.json")
    else:
        doc = build(track, out, folder)
        _guide(folder, doc)
        files = {p.relative_to(folder).as_posix(): rebuild._sha(p) for p in folder.rglob("*") if p.is_file()}
        write_json(manifest, dict(performance=read_json(out / "rebuild/render.json")["mix_sha256"], files=files))
    if listen and not (folder / "measurements.json").is_file():
        if (folder / "mix.wav").exists():
            raise ValueError("Preserving an existing mix. Choose a new output folder.")
        preview(folder, doc, out)
    return paths(folder)
