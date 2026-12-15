import io
import json
from pathlib import Path

import mido
import numpy as np
import pytest

from conftest import needs_ffmpeg
from rea_audio import cues
from scripts.pocket_break import write


def test_stream_boundaries_and_stereo():
    x = np.zeros((11 * cues.SR, 2), dtype="<f4")
    x[cues.BLOCK : cues.BLOCK + 120] = [0.6, -0.6]
    n, db, attacks = cues.analyze(io.BytesIO(x.tobytes()))
    assert n == len(x) and len(db) == 1100
    assert len(attacks) == 1 and abs(attacks[0][0] - cues.BLOCK) < 150
    doc = cues.markers(n, db, attacks, 0.3, None)
    assert [(q["start"], q["end"]) for q in doc["quiet"]] == [(0, 10), (10.01, 11)]


@needs_ffmpeg
def test_midi_follows_original_seconds(scratch):
    write(scratch / "break.wav")
    for tempo in (80, 151):
        out = scratch / str(tempo)
        cues.write(scratch / "break.wav", out, bpm=tempo)
        doc = json.loads((out / "Cues.json").read_text())
        assert len(doc["attacks"]) == 28
        assert (out / "Cues.vtt").read_text().startswith("WEBVTT")
        assert len((out / "Labels.txt").read_text().splitlines()) == 28
        elapsed = 0
        times = []
        for msg in mido.MidiFile(out / "Triggers.mid"):
            elapsed += msg.time
            if msg.type == "note_on":
                times.append(elapsed)
        assert times == pytest.approx([a["time"] for a in doc["attacks"]], abs=0.001)
        assert elapsed == pytest.approx(4, abs=0.001)


def test_silence_and_threshold(scratch):
    n, db, attacks = cues.analyze(io.BytesIO(bytes(cues.SR * 8)))
    doc = cues.markers(n, db, attacks, 0.1, None)
    assert not doc["attacks"]
    assert doc["quiet"] == [dict(start=0, end=1, midpoint=0.5)]
    assert cues.stamp(3599.9999) == "01:00:00.000"
    with pytest.raises(ValueError):
        cues.write(Path(__file__), scratch / "bad", threshold=1)


def test_join_gesture_and_keep_attacks(scratch):
    levels = np.array([-60] * 20 + [-25] * 15 + [-60] * 8 + [-25] * 10 + [-60] * 20)
    doc = cues.markers(len(levels) * 480, levels, [(9600, 2.0), (20640, 1.8)], 0.2, -35)
    cues.export(doc, scratch, 120, True)
    assert len(doc["attacks"]) == 2
    assert [(r["start"], r["end"]) for r in doc["regions"]] == [(0.2, 0.53)]
    assert (
        sum(m.type == "note_on" for m in mido.MidiFile(scratch / "Triggers.mid")) == 1
    )
