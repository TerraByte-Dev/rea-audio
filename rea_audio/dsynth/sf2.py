"""A minimal SoundFont 2 writer: a rebuilt multisample as ONE file LMMS's Sf2 Player (FluidSynth),
FL Studio, Ableton's Sampler, sforzando or any other sampler loads.

LMMS 1.2.2 has no SFZ player and its Audio File Processor plays one file, so a sound rendered key
by key (dsynth.pitched.write_multisample: every key its own render, no resampling artefacts, the
pitch envelope / key tracking / 7-voice unison a TripleOscillator cannot do) needs a container.
SoundFont 2.01 is that container: 16-bit PCM + a table of zones.

    write(path, name, zones, release_s=0.1)
    zones = [{"key": 36, "lokey": 0, "hikey": 36, "wav": Path | (samples, sr),
              "loop": (start, end) | None, "lovel": 0, "hivel": 127}]

What is written (SoundFont 2.01 spec, sections 5-7), and only that:
- RIFF sfbk = LIST INFO (ifil 2.01, isng, INAM) + LIST sdta (smpl: 16-bit mono samples, each
  followed by 46 zero samples) + LIST pdta (phdr pbag pmod pgen inst ibag imod igen shdr, each with
  its terminal record). One preset (bank 0, program 0) -> one instrument -> one zone per sample.
- A stereo file becomes two linked mono samples (left / right) in two zones panned hard apart; a
  file whose channels are the same is stored once.
- Per zone: key range, velocity range, pan, sampleModes (1 = loop while held), the release, the root
  key, the sample. A loop (start, end) is in samples of the file, end INCLUSIVE like SFZ's loop_end.
- Level follows velocity by the format's own rule (amplitude ~ (velocity / 127)^2); nothing else
  moves with velocity (FluidSynth ignores the format's velocity-to-filter default).

Pure numpy + soundfile; no torch.
"""

from __future__ import annotations

import math
import os
import struct
from pathlib import Path

import numpy as np

PAD = 46            # zero samples after every sample (the spec's minimum)


def _name(s: str) -> bytes:
    return s.encode("ascii", "replace")[:19].ljust(20, b"\0")


def _chunk(tag: bytes, data: bytes) -> bytes:
    return tag + struct.pack("<I", len(data)) + data + (b"\0" if len(data) % 2 else b"")


def _list(kind: bytes, chunks: list[bytes]) -> bytes:
    return _chunk(b"LIST", kind + b"".join(chunks))


def _gen(oper: int, amount: int) -> bytes:
    return struct.pack("<Hh", oper, amount)


def _rng(oper: int, lo: int, hi: int) -> bytes:
    return struct.pack("<HBB", oper, lo, hi)


def _read(src) -> tuple[np.ndarray, int]:
    if isinstance(src, (str, Path)):
        import soundfile as sf
        y, sr = sf.read(str(src), dtype="float32", always_2d=True)
        return y, int(sr)
    y = np.asarray(src[0], np.float32)
    return (y[:, None] if y.ndim == 1 else y), int(src[1])


def write(path: Path, name: str, zones: list[dict], release_s: float = 0.1) -> dict:
    """Write the SoundFont (atomic). Returns {file, zones, samples, seconds, stereo}."""
    smpl: list[bytes] = []
    shdr: list[bytes] = []
    igen: list[bytes] = []
    ibag: list[int] = []
    pos = 0
    n_gen = 0
    stereo_any = False
    seconds = 0.0
    rel = int(round(1200 * math.log2(max(release_s, 0.001))))
    for z in sorted(zones, key=lambda z: (z.get("lovel", 0), z["key"])):
        y, sr = _read(z["wav"])
        seconds += len(y) / sr
        chans = [y[:, 0]]
        if y.shape[1] > 1 and float(np.max(np.abs(y[:, 0] - y[:, 1]))) > 1e-3:
            chans = [y[:, 0], y[:, 1]]
            stereo_any = True
        first = len(shdr)
        for c, ch in enumerate(chans):
            pcm = (np.clip(ch, -1.0, 1.0) * 32767.0).astype("<i2")
            smpl.append(pcm.tobytes() + b"\0\0" * PAD)
            a, b = pos, pos + len(pcm)
            loop = z.get("loop")
            ls, le = (a + int(loop[0]), a + int(loop[1]) + 1) if loop else (a, b)
            if len(chans) == 2:
                link, typ = first + 1 - c, (4 if c == 0 else 2)          # leftSample / rightSample, linked to each other
            else:
                link, typ = 0, 1
            shdr.append(_name(f"{name[:12]} k{z['key']}{'LR'[c] if len(chans) == 2 else ''}")
                        + struct.pack("<IIIIIBbHH", a, b, ls, le, sr, int(z["key"]), 0, link, typ))
            ibag.append(n_gen)
            g = [_rng(43, int(z.get("lokey", z["key"])), int(z.get("hikey", z["key"]))),
                 _rng(44, int(z.get("lovel", 0)), int(z.get("hivel", 127)))]
            if len(chans) == 2:
                g.append(_gen(17, -500 if c == 0 else 500))
            # Mode 3 lets a held note exit the loop into its recorded release contour.
            mode = (3 if z.get("loop_until_release") else 1) if z.get("loop") else 0
            release = int(round(1200 * math.log2(z["release_s"]))) if z.get("release_s") else rel
            g += [_gen(38, release), _gen(54, mode), _gen(58, int(z["key"])), _gen(53, first + c)]
            igen += g
            n_gen += len(g)
            pos = b + PAD
    ibag.append(n_gen)
    inam = name.encode("ascii", "replace")[:254] + b"\0"
    inam += b"\0" * (len(inam) % 2)               # FluidSynth refuses an INFO string of odd size (padding does not count)
    info = _list(b"INFO", [_chunk(b"ifil", struct.pack("<HH", 2, 1)), _chunk(b"isng", b"EMU8000\0"),
                           _chunk(b"INAM", inam), _chunk(b"ISFT", b"rea-audio\0")])
    sdta = _list(b"sdta", [_chunk(b"smpl", b"".join(smpl))])
    pdta = _list(b"pdta", [
        _chunk(b"phdr", _name(name) + struct.pack("<HHHIII", 0, 0, 0, 0, 0, 0) + _name("EOP") + struct.pack("<HHHIII", 0, 0, 1, 0, 0, 0)),
        _chunk(b"pbag", struct.pack("<HH", 0, 0) + struct.pack("<HH", 1, 0)),
        _chunk(b"pmod", b"\0" * 10),
        _chunk(b"pgen", _gen(41, 0) + _gen(0, 0)),
        _chunk(b"inst", _name(name) + struct.pack("<H", 0) + _name("EOI") + struct.pack("<H", len(ibag) - 1)),
        _chunk(b"ibag", b"".join(struct.pack("<HH", g, 0) for g in ibag)),
        _chunk(b"imod", b"\0" * 10),
        _chunk(b"igen", b"".join(igen) + _gen(0, 0)),
        _chunk(b"shdr", b"".join(shdr) + _name("EOS") + b"\0" * 26)])
    body = b"sfbk" + info + sdta + pdta
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    os.replace(tmp, path)
    return {"file": path.name, "zones": len(zones), "samples": len(shdr), "seconds": round(seconds, 1), "stereo": stereo_any}


def from_sfz(sfz: Path, path: Path, name: str, release_s: float = 0.1, layer: str | None = "hard") -> dict:
    """The SoundFont of a multisample.sfz written by dsynth.pitched (one region per line). `layer`:
    keep only the files of that velocity layer (their names end _<layer>.wav) over the whole
    velocity range - a SoundFont's level already follows velocity."""
    sfz = Path(sfz)
    root = sfz.parent
    zones = []
    for line in sfz.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("<control>") and "default_path=" in line:
            root = sfz.parent / line.split("default_path=", 1)[1].split()[0]
        if not line.startswith("<region>"):
            continue
        kv = dict(t.split("=", 1) for t in line.split()[1:] if "=" in t)
        f = kv.get("sample", "")
        if layer and not f.endswith(f"_{layer}.wav"):
            continue
        key = int(kv["pitch_keycenter"])
        z = {"key": key, "lokey": int(kv.get("lokey", key)), "hikey": int(kv.get("hikey", key)), "wav": root / f}
        if "loop_start" in kv and "loop_end" in kv:
            z["loop"] = (int(kv["loop_start"]), int(kv["loop_end"]))
        zones.append(z)
    if not zones:
        raise ValueError(f"{sfz}: no regions" + (f" of layer {layer!r}" if layer else ""))
    return write(path, name, zones, release_s)
