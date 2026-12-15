"""End to end tests of the native synthesis path, including oscillator edits."""

import base64
import shutil
import xml.etree.ElementTree as ET

import mido
import numpy as np
import pytest
import soundfile as sf

from rea_audio import rebuild
from rea_audio.dsynth import native, sf2
from rea_audio.remake import native_lmms as nl, lmms_instruments as li, playable
from rea_audio.util import read_json


def assert_native(root):
    assert {it.get("name") for it in root.iter("instrument")} <= {"watsyn", "tripleoscillator"}
    assert root.find(".//instrument") is not None
    assert not root.findall(".//sampletco")
    for e in root.iter():
        assert not any(v for k, v in e.attrib.items() if k == "src" or k.startswith("userwavefile"))
    for w in root.iter("watsyn"):
        for channel in ("a1", "a2", "b1", "b2"):
            y = np.frombuffer(base64.b64decode(w.get(channel + "_wave")), dtype="<f")
            assert len(y) == 220
            assert np.isfinite(y).all() and abs(y).max() == pytest.approx(1.0)


def test_no_phase_or_pcm_in_harmonic_model():
    mag = np.array([1, 0.4, 0.18, 0.04])
    patch = native.oscillator("Lead", mag, False)
    assert_native(patch)
    wave = patch.find(".//watsyn").get("a1_wave")
    spectrum = abs(np.fft.rfft(np.frombuffer(base64.b64decode(wave), dtype="<f")))
    assert np.argmax(spectrum) == 1
    assert max(spectrum[5:]) < 1e-4


def test_sub_pitch_between_bins():
    sr = native.RATE
    x = np.sin(2 * np.pi * np.arange(sr) / sr * 51.91).astype("f")
    spec = native.spectra(x, dict(start=0, bpm=120))
    key = native._pitch(spec, np.full(len(spec), 32), True)
    assert abs(np.median(key[3:-3]) - 32) < 0.1


def test_mastering_pass_must_improve_tone_and_dynamics():
    first = dict(mel_db=3.5, env_r=0.9, onset_f=0.94, clipped=0)
    candidate = dict(first, mel_db=3, env_r=0.92)
    assert nl._improved(first, candidate)
    for change in [dict(clipped=1), dict(env_r=0.85), dict(onset_f=0.90), dict(mel_db=4)]:
        assert not nl._improved(first, dict(candidate, **change))


def test_do_not_overwrite_edits(tmp_path):
    project = tmp_path / "native/native.mmp"
    project.parent.mkdir()
    project.write_bytes(b"Edited")
    with pytest.raises(ValueError, match="Preserving"):
        nl.write({}, tmp_path)
    assert project.read_bytes() == b"Edited"


def test_midi_resets_bend_before_adjacent_notes(tmp_path):
    root, _, tc, _ = playable._session(120, None)
    tr = native.oscillator("Lead", np.array([1.0, 0.4]), False)
    tc.append(tr)
    nl._patterns(tr, [(0, 48, 60, 100, [(0, 3)]), (48, 12, 62, 120, [])], dict(clips=[0], labels={}))
    nl.write_midi(root, tmp_path / "example.mid")
    mt = mido.MidiFile(tmp_path / "example.mid").tracks[1]
    events = [m for m in mt if m.type in ("pitchwheel", "note_on", "note_off")]
    assert [m.type for m in events] == ["pitchwheel", "note_on", "note_off", "pitchwheel", "note_on", "note_off"]
    assert events[0].pitch == 2048 and events[3].pitch == 0
    assert events[2].time == 480 and events[4].note == 62


def test_silence_cannot_introduce_sound():
    silent = np.zeros((64, 130), dtype="f")
    g = native.mix_curves(silent, [silent], [silent], ["Lead"], False)
    assert np.isfinite(g).all() and not np.any(g)
    x = np.zeros((native.RATE, 2), dtype="f")
    centers, widths, gains = native.master_eq(x, x, dict(start=0, bpm=120))
    assert gains.shape[1] == len(centers) == len(widths)
    assert np.isfinite(gains).all()


@pytest.mark.skipif(not li.lmms_exe(), reason="LMMS is required for the native print")
def test_synth_pitch_and_timbre_in_isolation(tmp_path, monkeypatch):
    sr = native.RATE
    phase = np.arange(sr * 2) / sr % 0.5
    freq = np.repeat([440, 523.25, 440, 523.25], sr // 2)
    y = 0.22 * np.sin(2 * np.pi * freq * phase) * np.clip(np.minimum(phase, 0.34 - phase) * 110, 0, 1)
    out = tmp_path / "analysis"
    (out / "work").mkdir(parents=True)
    sf.write(out / "other.wav", y, sr)
    sf.write(out / "work/master.wav", y, sr)
    track = dict(
        kind="song",
        source=dict(duration=2, title="Phrase"),
        stems=dict(files={"other": "other.wav"}),
        rhythm=dict(bpm=120, meter="4/4"),
        bars=[dict(t0=0, t1=2, beats=4)],
        sections=[dict(start=0, end=2, label="chorus")],
    )

    def forbidden(*args, **kwargs):
        pytest.fail("Native export must work without SoundFonts")

    monkeypatch.setattr(sf2, "write", forbidden)
    rebuild.capture(track, out, out / "rebuild")
    nl.write(track, out)
    folder = out / "native"
    assert not (out / "playable").exists()
    assert read_json(folder / "measurements.json")["native"]["clipped"] == 0
    for p in [*folder.glob("*.mmp"), *folder.glob("presets/*.xpf")]:
        assert_native(ET.parse(p).getroot())
    assert not list(folder.rglob("*.sf2"))
    isolated = tmp_path / "standalone"
    isolated.mkdir()
    shutil.copyfile(folder / "native.mmp", isolated / "standalone.mmp")
    shutil.copyfile(folder / "presets/Lead.xpf", isolated / "lead.xpf")
    out.rename(tmp_path / "unavailable")
    root = ET.parse(isolated / "standalone.mmp").getroot()
    pitches = [int(n.get("key")) + 12 for n in root.findall(".//pattern/note")]
    assert pitches == [69, 72, 69, 72]
    # Load the standalone preset into a fresh session. The second pattern
    # contains a new note, the third uses a different oscillator multiplier.
    root, song, tc, bus = playable._session(120, None)
    for i, (key, mult) in enumerate([(69, 8), (74, 8), (74, 16)]):
        tr = ET.parse(isolated / "lead.xpf").find("instrumenttracksettings")
        tr.tag = "track"
        w = tr.find(".//watsyn")
        w.set("a1_mult", str(mult))
        tc.append(tr)
        nl._patterns(tr, [(i * 96, 70, key, 100, [])], dict(clips=[0], labels={}))
    nl.lmms._fx_mixer(song, bus)
    playable._save(isolated / "new.mmp", root)
    p = li.render_mix(isolated / "new.mmp", isolated / "new.wav")
    x, rate = sf.read(p)
    for i, expected in enumerate((440, 587.33, 1174.66)):
        clip = x[i * rate + rate // 12 : i * rate + rate // 2].mean(1)
        assert np.std(clip) > 0.005
        peak = np.argmax(abs(np.fft.rfft(clip * np.hanning(len(clip)), rate)))
        assert peak == pytest.approx(expected, rel=0.025)
