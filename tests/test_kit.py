"""The universal DAW kit: every file starts at time 0 and lines up."""

import json
from pathlib import Path

import numpy as np
import pytest

from rea_audio.remake import kit, midi

REAL = Path(__file__).resolve().parent.parent / "out" / "crazy-rainbow"


@pytest.mark.skipif(not (REAL / "track.json").exists(), reason="no finished analysis at out/crazy-rainbow")
def test_kit_pads_audio_by_the_clock_offset_and_matches_midi(tmp_path):
    import shutil

    import pretty_midi
    import soundfile as sf
    track = json.loads((REAL / "track.json").read_text(encoding="utf-8"))
    out = tmp_path / "crazy-rainbow"
    (out / "work" / "stems").mkdir(parents=True)
    shutil.copy2(REAL / "work" / "master.wav", out / "work" / "master.wav")
    track["stems"]["files"] = {}                       # keep the test fast: original only
    midi.write_all(track, out)
    res = kit.write(track, out)
    clock = midi.Clock(track)
    assert res["audio_offset_s"] == pytest.approx(clock.shift, abs=1e-4)
    a, sr = sf.read(out / "remake" / "kit" / "00-original.wav")
    o, _ = sf.read(REAL / "work" / "master.wav")
    lead = int(round(clock.shift * sr))
    assert np.abs(a[: max(1, lead - 10)]).max() == 0.0          # the pad is silence
    assert len(a) == pytest.approx(len(o) + lead, abs=sr * 0.01)
    pm = pretty_midi.PrettyMIDI(str(out / "remake" / "kit" / "bass.mid"))
    first = min(n.start for n in pm.instruments[0].notes)
    want = min(n["start"] for n in track["_notes"]["bass"]) + clock.shift
    assert first == pytest.approx(want, abs=0.002)               # MIDI on the same clock as the padded audio
    readme = (out / "remake" / "kit" / "README.txt").read_text(encoding="utf-8")
    assert "crazy-rainbow.mmp" in readme and "BPM" in readme
