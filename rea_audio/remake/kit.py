"""The universal DAW kit: drag-in files that line up in FL Studio, Ableton, Logic, Cakewalk, LMMS,
Bitwig, Studio One or anything else, with no project format to fight.

out/<slug>/remake/kit/
  00-original.wav          the song, padded at the start by the clock's audio offset
  stem-<name>.wav          each separated stem, padded the same way
  melody.mid bass.mid chords.mid drums.mid full.mid
                           tempo-mapped MIDI; tick 0 = time 0 of the padded audio
  README.txt               tempo, meter, key~, where song bar 1 is, and per-DAW steps
  rebuilt/                 every instrument rea-audio rebuilt as a synth (instruments.rebuild), rendered:
    drums.sfz              all rebuilt drums on their General MIDI keys (velocity layers, round robins)
    <NN-role>/             drums: oneshot/*.wav + <NN-role>.sfz; pitched: multisample/ + multisample.sfz,
                           <NN-role>.sf2 (the same in one file), note.wav, cycle.wav (the oscillator's
                           single cycle: a wavetable for Vital / Serum), params.json (every knob)
                           No audio from the song is in this folder.

Every file starts at bar 1 / time 0: drop them all at the very start of an empty project and
everything is aligned. Constant-tempo songs (most of them) need one number typed in: the BPM.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from .. import config
from ..util import write_text
from . import midi

DAW_STEPS = {
    "FL Studio": "File > Import > MIDI file (full.mid) sets the tempo and makes one channel per part. "
                 "Drag the WAVs from the kit folder into the Playlist at bar 1.",
    "Ableton Live": "Set the project tempo (top left) to {bpm}. Drag the WAVs and the .mid files into separate "
                    "tracks at 1.1.1. Turn Warp OFF on the WAVs, or they stretch.",
    "Logic Pro": "File > Import > MIDI File (full.mid) imports the tempo. Drag the WAVs to bar 1 "
                 "(don't let Logic follow the audio's tempo).",
    "Cakewalk": "Open full.mid (it carries the tempo), then drag the WAVs to the start of the timeline.",
    "LMMS": "Skip the kit: open the ready-made <slug>.mmp at the top of the breakdown folder.",
}


def _pad(src: Path, dst: Path, shift: float) -> None:
    ms = int(round(shift * 1000))
    af = [] if ms <= 0 else ["-af", f"adelay={ms}:all=1"]
    tmp = dst.with_name(dst.stem + ".tmp.wav")
    subprocess.run([config.ffmpeg(), "-v", "error", "-y", "-i", str(src), *af, "-ar", "44100", "-c:a", "pcm_s16le",
                    str(tmp)], check=True)
    tmp.replace(dst)


def write(track: dict, out: Path) -> dict:
    d = out / "remake" / "kit"
    d.mkdir(parents=True, exist_ok=True)
    clock = midi.Clock(track)
    shift = clock.shift
    files = []
    # audio: original + stems (songs) or the speech / music / effects split (sound effects)
    audio = [("00-original.wav", out / "work" / "master.wav")]
    for name, rel in (track.get("stems") or {}).get("files", {}).items():
        audio.append((f"stem-{name}.wav", out / rel))
    for name, src in audio:
        if not src.exists():
            continue
        dst = d / name
        if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime or _stale(d, shift):
            _pad(src, dst, shift)
        files.append(name)
    # MIDI: already on the same clock (tick 0 = DAW time 0)
    mdir = out / "remake" / "midi"
    for p in sorted(mdir.glob("*.mid")):
        shutil.copy2(p, d / p.name)
        files.append(p.name)
    rebuilt = write_rebuilt(out, d)
    drums = []
    if track.get("kind") == "song":
        from ..dsynth import oneshot
        drums = oneshot.write(out, d / "spectral-drums")
    write_text(d / ".offset", f"{shift:.6f}\n")
    guide = readme(track, clock, files, out.name, rebuilt)
    if drums:
        guide += ("\n\nSPECTRAL DRUMS\nLoad spectral-drums/drums.sfz or drag the individual WAV files into your sampler. "
                  "Each key rotates through three hits resynthesized from the extracted drum's spectrum. "
                  "The JSON next to each sound holds its recipe. See comparison.json for the isolated-hit scores.\n")
    write_text(d / "README.txt", guide)
    return {"dir": str(d.relative_to(out)).replace("\\", "/"), "files": files, "audio_offset_s": round(shift, 4),
            "rebuilt": rebuilt, "spectral_drums": drums}


KIT_FILES = ("params.json", "note.wav", "cycle.wav", "multisample.sfz")


def write_rebuilt(out: Path, d: Path) -> list[dict]:
    """remake/kit/rebuilt/: the rebuilt instruments (remake/instruments/<id>/rebuilt/) as drag-in
    files, hard-linked where the disk allows so they cost no space twice. Rewritten whole each time.
    Returns [{id, kind, files, sfz, sf2}]."""
    from .. import instruments
    root = d / "rebuilt"
    if root.exists():
        shutil.rmtree(root)
    got, drums = [], []
    for iid, e in sorted(instruments.rebuilt_of(out).items()):
        src, dst = out / e["dir"], root / iid
        n = 0
        row = {"id": iid, "kind": e.get("kind"), "sfz": None, "sf2": None}
        for name in KIT_FILES + (f"{iid}.sfz", f"{iid}.sf2"):
            if (src / name).is_file():
                instruments._put(src / name, dst / name)
                n += 1
                if name.endswith(".sfz"):
                    row["sfz"] = f"rebuilt/{iid}/{name}"
                if name.endswith(".sf2"):
                    row["sf2"] = f"rebuilt/{iid}/{name}"
        for sub in ("oneshot", "multisample"):
            for f in sorted((src / sub).glob("*.wav")) if (src / sub).is_dir() else []:
                instruments._put(f, dst / sub / f.name)
                n += 1
        if e.get("kind") == "drum" and (dst / f"{iid}.sfz").is_file():
            body = [ln for ln in (dst / f"{iid}.sfz").read_text(encoding="utf-8").splitlines()
                    if not ln.startswith(("<control>", "default_path="))]
            # one file, many instruments: each one's <global> becomes a <master> (SFZ v2) so its settings
            # (key, one-shot, velocity tracking) reach only its own regions
            drums += [ln.replace("sample=", f"sample={iid}/oneshot/").replace("<global>", "<master>") for ln in body] + [""]
        row["files"] = n
        if n:
            got.append(row)
    if drums:
        write_text(root / "drums.sfz", "// every rebuilt drum of this track on its General MIDI key. Nothing here is cut from the song.\n"
                   + "\n".join(drums) + "\n")
    return got


def _stale(d: Path, shift: float) -> bool:
    """Re-pad when the offset changed since the last kit (a finer grid moves bar 1)."""
    p = d / ".offset"
    try:
        return abs(float(p.read_text(encoding="utf-8").strip()) - shift) > 1e-4
    except (OSError, ValueError):
        return True


def readme(track: dict, clock: midi.Clock, files: list[str], slug: str = "track", rebuilt: list[dict] | None = None) -> str:
    rh, k = track.get("rhythm") or {}, (track.get("harmony") or {}).get("key") or {}
    pts = clock.tempo_points()
    bpm = rh.get("bpm")
    first_bpm = f"{pts[0]['bpm']:.2f}" if pts else "?"
    title = (track.get("source") or {}).get("title") or (track.get("source") or {}).get("filename") or "track"
    if track.get("kind") == "sfx":
        tempo = "No tempo: this is a sound effect / foley clip. Drop the WAVs at time 0."
    elif clock.mode == "constant" and len(pts) == 1:
        tempo = f"Tempo: {pts[0]['bpm']:.2f} BPM, constant. Meter: {pts[0]['num']}/{pts[0]['den']}. Type this one number into your DAW."
    else:
        tempo = (f"Tempo: about {bpm:.1f} BPM with {len(pts)} tempo changes (the tracker found {rh.get('grid', 'a varying grid')}). "
                 "Import full.mid FIRST so your DAW picks up the tempo map; then add the WAVs.")
    lines = [
        f"rea-audio remake kit: {title}",
        "",
        tempo,
        f"Key (inferred, may be wrong): {k.get('name', 'unknown')}.",
        f"Song bar 1 = DAW bar {clock.first_bar_index + 1}. The {clock.first_bar_index} bar(s) before it hold the "
        f"intro / pickup; all audio here is already padded by {clock.shift:.3f} s so that bar lines land on the song's downbeats.",
        "",
        "Everything starts at time 0: put every file at the very start of an empty project.",
        "",
        "Files:",
        *[f"  {f}" for f in files],
        "",
        "The MIDI parts are sketches from measurements (melody from a model, bass and drums transcribed from the",
        "separated stems): good for timing, structure and learning the parts; not a note-perfect copy.",
        "",
        *(["Rebuilt instruments (rebuilt/): synths rea-audio fitted to the song and rendered. No audio from the song is in them.",
           "  Any sampler: load rebuilt/drums.sfz (all drums on General MIDI keys) or an instrument's own .sfz.",
           "  FL Studio: drag a .sf2 or .sfz onto the Channel Rack (it opens in DirectWave / Fruity Soundfont Player),",
           "    or drag the oneshot/*.wav files in as plain samples.",
           "  Ableton Live: drag oneshot/*.wav into a Drum Rack; for pitched ones drop the multisample/ WAVs into Sampler",
           "    (each file is named n<MIDI note>_<layer>.wav) or use a free SFZ / SF2 player.",
           *[f"  {r_['id']}: {r_['files']} files" + (f", {r_['sf2']}" if r_.get("sf2") else "") + (f", {r_['sfz']}" if r_.get("sfz") else "")
             for r_ in rebuilt], ""] if rebuilt else []),
        "Per DAW:",
        *[f"  {daw}: {step.format(bpm=first_bpm).replace('<slug>', slug)}" for daw, step in DAW_STEPS.items()],
        "",
        "Personal study only: the stems and MIDI come from someone else's recording. Don't redistribute them.",
        "",
    ]
    return "\n".join(lines)
