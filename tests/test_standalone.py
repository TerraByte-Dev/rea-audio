"""The portable instrument must work when its original mixer no longer exists."""

import copy
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from rea_audio.dsynth import native, standalone as design
from rea_audio.remake import lmms_instruments as li, native_lmms, playable, standalone as export


def _lead():
    return native.oscillator("Lead", np.array([1, 0.38, 0.22, 0.16, 0.09, 0.1, 0.04]), False)


def test_output_guard_and_missing_source(tmp_path):
    patch = tmp_path / "standalone/presets/Lead.xpf"
    patch.parent.mkdir(parents=True)
    patch.write_text("edits")
    with pytest.raises(ValueError, match="Preserving"):
        export.write(tmp_path)
    assert patch.read_text() == "edits"
    with pytest.raises(ValueError, match="native"):
        export.write(tmp_path, tmp_path / "another")


def test_only_reference_keeps_the_mixer():
    tr = _lead()
    native_lmms._patterns(
        tr,
        [(10, 8, 69, 91, []), (24, 32, 71, 100, [(0, -0.1), (8, 0.2)]), (96, 16, 69, 101, [])],
        dict(clips=[0], labels={}),
    )
    root = export._session(120, [tr])
    tc = root.find(".//trackcontainer")
    native_lmms._automation(tc, "Lead level", 7, [(0, "0"), (48, "1"), (96, "0")], 100)
    target = export._excerpt(root, "Lead", 12, 60)
    lane = target.find(".//track[@type='5']/automationpattern")
    assert [(int(t.get("pos")), float(t.get("value"))) for t in lane.findall("time")] == [
        (0, 0.25),
        (36, 1),
        (60, 0.5),
    ]
    assert lane.find("object").get("id") == "7"
    clean = export._dry(_lead(), target.find(".//track"))
    assert len(clean.findall("pattern/note")) == 1
    assert clean.find(".//note").get("pos") == "12"
    assert clean.find(".//detuning") is not None
    assert len(tr.findall(".//note")) == 3


def test_measure_note_relative_dynamics_and_harmonics():
    tr = _lead()
    export._phrase(tr, [(0, 42, 57), (48, 42, 57), (96, 42, 57)])
    t = np.arange(native.RATE * 3 // 2) / native.RATE
    a = np.sin(2 * np.pi * 440 * t)
    b = np.sin(2 * np.pi * 880 * t)
    wet = (a + 0.2 * b) * np.where(t % 0.5 < 0.22, 1, 0.18)
    dry = a + 0.4 * b
    wet, dry = (np.repeat(x[:, None], 2, axis=1) for x in [wet, dry])
    stats, patches = design.candidates(tr, 120, wet, dry)
    assert 205 <= stats["body_ms"] <= 235
    assert stats["sustain"] == pytest.approx(0.18, abs=0.01)
    assert stats["partial_gain"][0] > stats["partial_gain"][1]
    assert patches["bite"].find(".//watsyn").get("envAmt") != "0"
    assert patches["bite"].find(".//watsyn").get("a1_wave") != tr.find(".//watsyn").get("a1_wave")
    for p in patches.values():
        assert not p.findall(".//automationpattern")
        assert not p.findall(".//fxmixer")
        assert all(e.get("name") in {"waveshaper", "reverbsc"} for e in p.iter("effect"))
    rising = dry * np.maximum(0.02, (t % 0.5) * 2)[:, None]
    assert design.response(tr, 120, rising, dry)["rising"]


def test_batch_start_spike_cannot_turn_down_an_instrument():
    it = _lead().find("instrumenttrack")
    take = np.full((native.RATE, 2), 0.32, dtype="f")
    expected = export._playback_volume(it, 1.17, take)
    take[121, 0] = 0.98
    assert export._playback_volume(it, 1.17, take) == expected
    take[2000, 0] = 0.98
    assert float(export._playback_volume(it, 1.17, take)) < float(expected)


def test_loading_requires_a_portable_patch(tmp_path):
    tr = _lead()
    path = tmp_path / "Lead.xpf"
    playable._preset(path, tr)
    assert export._read(path).find(".//watsyn") is not None
    for attr, val in [("src", "part.wav"), ("userwavefile0", "external.wav")]:
        altered = copy.deepcopy(tr)
        altered.find(".//watsyn").set(attr, val)
        playable._preset(path, altered)
        with pytest.raises(ValueError, match="self-contained"):
            export._read(path)
    ET.SubElement(tr, "pattern")
    playable._preset(path, tr)
    with pytest.raises(ValueError, match="self-contained"):
        export._read(path)


@pytest.mark.skipif(not li.lmms_exe(), reason="LMMS required")
def test_reloaded_preset_changes_pitch_and_tone_without_a_mixer(tmp_path):
    tr = _lead()
    it = tr.find("instrumenttrack")
    design._envelope(it, 12, 105, 80, 0.22, 32, 8900, 0.76, 4700)
    design._voices(it, (142, 82, 75, 51), 19, -46, 65, 18, 80)
    design._effects(it, design._saturation(4, 0.7), design._space(0.14))
    path = tmp_path / "Lead.xpf"
    playable._preset(path, tr)
    notes = export._read(path)
    export._phrase(notes, [(0, 42, 57), (48, 42, 64)])
    edited = copy.deepcopy(notes)
    edited.find(".//eldata").set("fcut", "650")
    edited.find(".//elcut").set("amt", "0")
    edited.find(".//watsyn").set("b2_vol", "14")

    def render(name, track):
        root = export._session(120, [track])
        assert not root.findall(".//automationpattern") and not root.findall(".//fxmixer")
        return export._render(root, tmp_path / name, native.RATE).mean(1)

    x = render("clean", notes)
    y = render("dark", edited)

    def peak(a):
        z = abs(np.fft.rfft(a[1400:5800] * np.hanning(4400), native.RATE))
        return 350 + np.argmax(z[350:755])

    assert peak(x) == pytest.approx(440, abs=6)
    assert peak(x[native.RATE // 2 :]) == pytest.approx(659, abs=8)
    assert 0 < np.max(abs(x)) < 1
    assert np.std(x[2600:5000]) > 2 * np.std(x[12600:15000])
    assert np.std(x - y) > 0.1 * np.std(x)
