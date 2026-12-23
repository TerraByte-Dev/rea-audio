"""End-to-end-ish: pipeline.finalize on a fake out dir, no GPU models.

The decompose pass is replaced by writing what it would have left behind: work/master.wav (a rendered
synthetic song: drums + bass + chords, 120 BPM, A minor, 16 bars), work/stems/*.wav (the synthetic
layers written directly as stems; vocals/guitar/piano silent), work/beats.json (exact beats), no
sheetsage dir, and work/state.json from the real probe/mix functions. finalize then runs every
cheap reader for real, including Basic Pitch on the bass stem (CPU ONNX, installed).
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

import synth
from conftest import needs_basic_pitch, needs_ffmpeg
from rea_audio import config, mix, pipeline, probe
from rea_audio.util import ASR, SR, decode, r, write_json, write_wav

BPM, BARS = 120.0, 16


def _build_out(root):
    s = synth.song(BPM, BARS)
    out = root / "synthetic-song"
    work = out / "work"
    stereo = lambda x: np.stack([x, x], axis=1).astype(np.float32)
    master = write_wav(work / "master.wav", stereo(s["mix"]))
    silent = np.zeros_like(s["mix"])
    for name in pipeline.STEMS6:
        write_wav(work / "stems" / f"{name}.wav", stereo(s["layers"].get(name, silent)))
    write_json(work / "beats.json", {"beats": [r(t, 4) for t in s["beats"]],
                                     "downbeats": [r(t, 4) for t in s["downbeats"]], "model": "synthetic (exact)"})
    y = decode(master)  # what decompose works from: the master as ffmpeg decodes it
    duration = len(y) / SR
    state = {"source": {"path": str(master), "filename": master.name, "url": None, "title": "synthetic song",
                        "uploader": None, "sha256_head": "synthetic-test-" + "0" * 48, "duration": r(duration, 3),
                        "sr": SR, "channels": 2},
             "probe": probe.probe(master, y, SR, None),
             "mix": mix.measure(master, y, SR),
             "decompose_seconds": 0.0}
    state["mix"]["tuning_cents"] = mix.tuning_cents(decode(master, ASR, mono=True), ASR)
    write_json(work / "state.json", state)
    return out, s


@pytest.fixture(scope="module")
def finalized():
    """Built and finalized once for the module (scratch under D:/cache/tmp, removed afterwards)."""
    root = config.SCRATCH / "rea-audio-tests"
    root.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(dir=root))
    try:
        out, s = _build_out(d)
        track = pipeline.finalize(out)
        yield out, s, track
    finally:
        shutil.rmtree(d, ignore_errors=True)


pytestmark = [needs_ffmpeg, needs_basic_pitch]


def test_writes_track_json(finalized):
    out, _, track = finalized
    assert (out / "track.json").exists()
    assert track["schema"] == "rea_audio.track.v1"
    assert track["kind"] == "song"


def test_tempo_and_meter(finalized):
    _, _, t = finalized
    assert abs(t["rhythm"]["bpm"] - BPM) <= 0.5
    assert t["rhythm"]["meter"] == "4/4"
    assert len(t["bars"]) == BARS
    assert t["rhythm"]["pickup_beats"] == 0


def test_key_is_a_minor_or_its_relative(finalized):
    _, _, t = finalized
    k = t["harmony"]["key"]
    assert k["name"] in ("A minor", "C major")
    assert k["decided_by"] == "histogram"      # template reader only: no SheetSage2 here
    assert k["confidence"] < 0.7               # one reader: never shown as settled


def test_chord_roots_per_bar(finalized):
    _, s, t = finalized
    chords = t["harmony"]["chords"]
    assert t["harmony"]["readers"] == ["chroma-template"]
    hit = 0
    for b, want in zip(t["bars"], s["roots"]):
        mid = (b["t0"] + b["t1"]) / 2
        c = next((c for c in chords if c["t0"] - 0.05 <= mid < c["t1"]), None)
        hit += bool(c and c["root_pc"] == want)
    assert hit / BARS >= 0.75, f"{hit}/{BARS} bars have the right chord root"


def test_sections_are_tonal(finalized):
    _, _, t = finalized
    assert all(sec["tonality"]["tonal"] for sec in t["sections"])


def test_bass_notes_sit_on_chord_roots(finalized):
    _, s, t = finalized
    line = t["_notes"]["bass"]
    assert len(line) >= BARS, f"only {len(line)} bass notes for {BARS * 2} played"
    bar_s = s["bar_s"]
    on_root = sum(1 for n in line if n["pitch"] % 12 == s["roots"][min(BARS - 1, int((n["start"] + 0.05) // bar_s))])
    assert on_root / len(line) >= 0.8, f"{on_root}/{len(line)} bass notes on the chord root"
    assert t["notes"]["bass"]["root_agreement"] is not None and t["notes"]["bass"]["root_agreement"] >= 0.75


def test_silent_stems_are_off_and_played_stems_on(finalized):
    _, _, t = finalized
    for sec in t["sections"]:
        for stem in ("vocals", "guitar", "piano"):
            assert sec["stems"][stem]["on"] is False, (sec["id"], stem)
        for stem in ("drums", "bass", "other"):
            assert sec["stems"][stem]["on"] is True, (sec["id"], stem)


def test_drums_found(finalized):
    _, _, t = finalized
    v = t["notes"]["drums"]["voices"]
    assert v["kick"] >= 0.8 * 2 * BARS and v["snare"] >= 0.8 * 2 * BARS, v


def test_mix_is_mono_and_not_lossy(finalized):
    _, _, t = finalized
    assert t["mix"]["stereo"]["mono"] is True
    assert t["probe"]["lowpass"]["cliff"] is False
    assert t["probe"]["codec"] == "pcm_s16le" and t["probe"]["lossy"] is False
