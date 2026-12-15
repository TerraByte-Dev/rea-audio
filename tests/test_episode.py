"""Private song quiz regression tests. Only original or synthetic music."""

import json
import shutil
from pathlib import Path

import mido
import numpy as np
import pyloudnorm as pyln
import pytest
import soundfile as sf

from conftest import needs_ffmpeg
from rea_audio import cli, episode as ep, flip

SOUND = Path(__file__).parents[1] / "examples/one-meow/meow.mp3"


def test_timing_midi_pickup_and_arrangement(scratch):
    m = mido.MidiFile(ticks_per_beat=100)
    tr = m.add_track("Solo")
    tr.append(mido.MetaMessage("set_tempo", tempo=500000))
    for k in [72, 74, 76, 77, 79, 81]:
        tr.append(mido.Message("note_on", note=k, velocity=95))
        tr.append(mido.Message("note_off", note=k, time=100))
    p = scratch / "lead.mid"
    m.save(p)
    notes, bpm = ep.midi_notes(p, 4, 4, None)
    assert bpm == 120 and [e[1] for e in notes] == [-2, -1, 0, 1]
    midi, generated = ep.arrange(notes, bpm, 4)
    assert set(generated) == set(flip.ROLES) - {"lead"}
    events, length = flip.read_score(midi)
    assert length == flip.RATE * 12
    assert events[0]["role"] == "source"
    assert [e["key"] for e in events if e["role"] == "lead"] == [76, 77, 79, 81]
    assert min(e["start"] for e in events if e["role"] == "lead") == 3 * flip.RATE


def test_melody_and_octave():
    # A singing line with a louder second harmonic.
    t = np.arange(ep.SR * 2) / ep.SR
    tones = [69, 71, 72, 74]
    y = np.concatenate(
        [
            np.sin(2 * np.pi * 440 * 2 ** ((k - 69) / 12) * t)
            + 1.25 * np.sin(4 * np.pi * 440 * 2 ** ((k - 69) / 12) * t)
            for k in tones
        ]
    )
    notes = ep.measure(np.column_stack([y, y]), 120, 4)
    assert [n[3] for n in notes if n[0] == "lead"] == tones
    with pytest.raises(ValueError, match="ends before"):
        ep.measure(np.zeros((ep.SR, 2)), 120, 4)
    with pytest.raises(ValueError, match="No clear"):
        ep.measure(np.zeros((8 * ep.SR, 2)), 120, 4)


def test_metadata_and_bounds():
    assert ep._caption("  THE    SONG?  ", 20, "title") == "THE SONG?"
    with pytest.raises(ValueError):
        ep._caption("</script>", 20, "title")
    with pytest.raises(ValueError):
        ep._caption("X" * 25, 24, "title")
    with pytest.raises(ValueError):
        ep.arrange([], 123, 8)
    with pytest.raises(ValueError):
        ep.arrange([("lead", 0, 1, 60, 107)], 70, 16)


def test_loudness_and_expressive_replay():
    t = np.arange(12000) / flip.RATE
    y = 0.75 * np.sin(2 * np.pi * 245 * t)
    doc = flip.analyze(y)
    a = flip.Sampler(y, doc, expressive=True)
    b = flip.Sampler(y, doc)
    assert not np.allclose(a.note("lead", 64, 0.31), b.note("lead", 64, 0.31))
    midi, _ = ep.arrange([("lead", j, 0.45, 66, 120) for j in range(16)], 146, 4)
    _, stems = flip.render(a, midi)
    mix = sum(stems.values())
    assert pyln.Meter(flip.RATE).integrated_loudness(mix) <= -15.99
    assert np.isfinite(mix).all() and abs(mix).max() < 0.87


@needs_ffmpeg
@pytest.mark.skipif(not shutil.which("node"), reason="Node unavailable")
def test_episode_player_from_song(scratch, capsys):
    src = scratch / "music.wav"
    time = np.arange(ep.SR * 9) / ep.SR
    sf.write(src, np.sin(2 * np.pi * 440 * time) * 0.25, ep.SR)
    dest = scratch / "test player"
    args = [
        "episode",
        str(SOUND),
        "--song",
        str(src),
        "--title",
        "Test Song",
        "--artist",
        "Me",
        "--bars",
        "4",
        "--bpm",
        "120",
        "--no-video",
        "-o",
        str(dest),
    ]
    cli.main(args)
    doc = json.loads(capsys.readouterr().out)
    assert doc["method"] == "estimated melody and bass"
    assert doc["reveal_seconds"] == 8 and doc["seconds"] == 12
    assert not (dest / "Show/Quiz.mp4").exists()
    assert (dest / "Show/Kit.zip").is_file()
    html = (dest / doc["player"]).read_text(encoding="utf8")
    assert "I know it" in html and "Make yours" in html
    assert str(src) not in html and 'type="range"' in html
    assert json.loads((dest / "Band/flip.json").read_text())["expressive"]
    with pytest.raises(SystemExit, match="new episode folder"):
        cli.main(args)
