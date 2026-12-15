import json
from pathlib import Path
import runpy

import mido
import numpy as np
import pytest
import soundfile as sf

from conftest import needs_ffmpeg
from rea_audio import kit, score


@needs_ffmpeg
def test_pocket_break(scratch):
    example = Path(__file__).resolve().parents[1] / "scripts/pocket_break.py"
    src = scratch / "source.wav"
    runpy.run_path(str(example))["write"](src)
    target = scratch / "pads"
    kit.write(src, target, bpm=128, pads=4)
    d = json.loads((target / "kit.json").read_text())
    assert [row["family"] for row in d["pads"]] == list(kit.NAMES)
    assert len({row["key"] for row in d["pads"]}) == 4
    assert d["pads"][0]["start_sample"] == 0
    assert d["pads"][2]["highpass_hz"] == 1600
    for row in d["pads"]:
        assert sf.info(target / row["file"]).frames == row["end_sample"] - row["start_sample"]
        assert row["file"] in (target/"Kit.sfz").read_text()
    assert "__BANK__" not in (target/"Pads.html").read_text(encoding="utf-8")
    assert sf.info(target/"Groove.wav").duration == pytest.approx(3.75)
    assert mido.MidiFile(target/"Pattern.mid").length == pytest.approx(3.75)
    with pytest.raises(ValueError,match="new output"):
        kit.write(src,target)


def test_kit_rejects_no_hits():
    with pytest.raises(ValueError,match="No clear hits"):
        kit.select(np.zeros((kit.SR,2)),4)


@pytest.mark.parametrize("style", score.STYLES)
def test_score_by_cut(style):
    midi, report = score.compose(style, 51)
    assert abs(midi.length - 16) < .0001
    assert report["clock"] == [0,4,8,12]
    assert midi.tracks == score.compose(style,51)[0].tracks
    assert midi.tracks != score.compose(style,52)[0].tracks
    for tr in midi.tracks:
        playing = set()
        for event in tr:
            if event.type=="note_on":
                assert event.note not in playing
                playing.add(event.note)
            elif event.type=="note_off":
                playing.remove(event.note)
        assert not playing


def test_rise_matches_action_and_landing():
    midi, info = score.compose("pocket",71,16.5,[(8.05,9.42,12)])
    t=0
    attacks=[]
    for e in midi:
        t+=e.time
        if e.type=="note_on" and e.channel==4: attacks.append(t)
    assert attacks[0]==pytest.approx(8.05,abs=.002)
    assert attacks[-1]==pytest.approx(9.42,abs=.002)
    assert info["instruments"][-1]=="Picture accents"
    with pytest.raises(ValueError):
        score.compose("pocket",1,16,[(5,3,12)])


def test_duck_tracks_voice():
    voice=np.zeros((score.SR*3,2))
    voice[score.SR:2*score.SR]=.08
    gain=score.duck(voice)
    assert gain[0] == gain[-1] == 1
    assert .24<gain[72000]<.26


def test_custom_hook_uses_the_midi_and_preserves_timing():
    midi,_=score.compose("garage", 13)
    t=np.arange(24000)/score.SR
    tone=np.sin(2*np.pi*523.25*t)*np.exp(-8*t)
    before=midi.length
    stem=score.custom_lead(midi,np.stack([tone,tone],axis=1),72,16*score.SR)
    assert stem.shape==(16*score.SR,2) and np.isfinite(stem).all()
    assert np.max(abs(stem))>0 and not np.any(stem[-score.SR:])
    assert midi.length==before
    with pytest.raises(ValueError):
        score.custom_lead(midi,np.zeros((48000,2)),72,48000)
