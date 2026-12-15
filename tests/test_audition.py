"""Audio regression tests with known sources, independent of model downloads or a user library."""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from conftest import needs_ffmpeg
from rea_audio import audition, cli
from rea_audio.dsynth import spectral
from rea_audio.remake import lmms_instruments as li

RATE = 44100


def repeated(path, key=69, reps=16, noise=False):
    t = np.arange(RATE // 4) / RATE
    p = 2 * np.pi * 440 * 2**((key-69)/12) * t
    wave = .22*np.sin(p) + .1*np.sin(2*p) + .08*np.sin(3*p) + .075*np.sin(4*p)
    if noise:
        wave = (.23*np.sin(2*np.pi*140*t)+.08*np.random.default_rng(14).normal(size=len(t))) * np.exp(-26*t)
    sf.write(path, np.tile(wave, reps), RATE)
    return [{"start": j/4, "end": (j+1)/4, "pitch": key, "vel": 90} for j in range(reps)]


@pytest.mark.parametrize("key", [69, 34])
def test_pitched_refit_rejects_silence_and_recovers_octave(tmp_path, key):
    path, dest = tmp_path / "line.wav", tmp_path / "fit.sf2"
    notes = repeated(path, key)
    wrong = [dict(n, pitch=key-12) for n in notes]
    result, info = spectral.pitched(path, wrong, dest, bass=key < 50)
    assert info["keys"] == [key] and info["pitch_changes"] == len(notes)
    assert [n["pitch"] for n in result] == [key]*len(notes)
    assert dest.read_bytes()[:4] == b"RIFF"
    sf.write(path, np.zeros(4*RATE), RATE)
    assert spectral.pitched(path, notes, tmp_path / "no.sf2", bass=key < 50) is None
    assert not (tmp_path / "no.sf2").exists()


def test_synthesis_measures_octave_stack_but_discards_original_phase():
    t = np.arange(RATE // 4) / RATE
    wave = .2*np.sin(440*2*np.pi*t) + .10*np.sin(220*2*np.pi*t)
    key, profile, _ = spectral._profile(wave[:, None], RATE, {"start":0, "end":.25, "pitch":69})
    generated = spectral._voice(key, profile, RATE)
    bins = abs(np.fft.rfft(generated[:, 0]))
    assert key == 69 and bins[440] > .15*bins[880] and bins[880] > bins[440]
    assert np.max(abs(generated)) < 1
    assert not np.allclose(generated[:len(t), 0], wave)


def test_drums_need_repeats_and_never_replace_muted_or_frozen_parts(tmp_path):
    folder = tmp_path / "work/stems"
    folder.mkdir(parents=True)
    path = folder / "drums.wav"
    notes = repeated(path, noise=True)
    assert spectral.drum(path, notes[:4], tmp_path / "empty.sf2", "kick") is None
    part = {"key":"test", "part":"x", "stem":"drums", "name":"Kick", "notes":notes, "muted":False}
    plan = [part, dict(part, frozen=True), dict(part, muted=True)]
    tracks, changes = spectral.refit(tmp_path, plan, tmp_path, {"x":"kick"})
    assert changes["test"]["hits"] >= 8
    assert tracks[1:] == plan[1:] and "sound" not in part
    assert tracks[0]["sound"]["sf2"].is_file()
    assert len(tracks[0]["sound"]["kit"]["keys"]) == 3


def test_quiet_intro_and_fade_are_not_played_at_full_strength(tmp_path):
    path = tmp_path / "line.wav"
    notes = repeated(path, 69, 20)
    y, sr = sf.read(path)
    y[:sr] = .03
    y[-sr//4:] *= .08
    sf.write(path, y, sr)
    ns, stats = spectral.pitched(path, notes, tmp_path / "lead.sf2")
    assert stats["silent"] == 4 and ns[0]["start"] == 1
    assert ns[-1]["vel"] < ns[-2]["vel"] * .4


def test_missing_opening_stroke_has_to_match_the_others(tmp_path):
    f = tmp_path / "drums.wav"
    notes = repeated(f, noise=True)
    assert spectral._first_kick(f, notes[1:])
    assert not spectral._first_kick(f, notes)
    y, sr = sf.read(f)
    y[:sr//4] = 0
    sf.write(f, y, sr)
    assert not spectral._first_kick(f, notes[1:])


def test_bright_accents_require_two_measured_groups(tmp_path):
    f = tmp_path / "drums.wav"
    ns = repeated(f, 40)
    assert not spectral._accents(f, ns)
    y, sr = sf.read(f)
    rng = np.random.default_rng(567)
    for note in ns[1::2]:
        i = int(sr * note["start"])
        y[i:i+1500] += rng.normal(0, .25, 1500)
    sf.write(f, y, sr)
    assert spectral._accents(f, ns) == ns[1::2]


def test_remove_only_pickup_and_keep_real_drift(tmp_path):
    f = tmp_path / "delayed.wav"
    y = np.zeros(RATE*2)
    y[round(.5*RATE)+120] = .8
    sf.write(f, y, RATE)
    actual = audition._aligned(f, .5, RATE*2)
    assert actual.shape == (RATE*2, 2) and np.argmax(actual[:,0]) == 120
    assert not actual[-100:].any()
    with pytest.raises(ValueError):
        audition._aligned(f, 1, RATE)


def test_window_keeps_tail_and_exposes_worst_passage():
    t = np.arange(950) * li.HOP / li.MSR
    rows = audition.moments(np.where(t < 5, 1., 9.), 11)
    assert rows == [{"start":0, "end":5, "mel_db":1}, {"start":5, "end":11, "mel_db":9}]


@needs_ffmpeg
def test_audition_renders_aligned_comparison_or_skips_unsupported_refit(tmp_path, monkeypatch, capsys):
    root = tmp_path / "song"
    (root / "work").mkdir(parents=True)
    (root / "track.json").write_text(json.dumps({"kind":"song", "source":{"title":"</script> <test>"}}))
    project = root / "song.mmp"
    project.write_text("<lmms-project/>")
    source = root / "work/master.wav"
    repeated(source)
    def render(path, dest):
        assert ET.parse(path).getroot().tag == "lmms-project"
        dest.write_bytes(source.read_bytes())
        return dest
    monkeypatch.setattr(li, "lmms_exe", lambda: Path("lmms"))
    monkeypatch.setattr(li, "render_mix", render)
    assert cli.main(["audition", str(root)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["versions"]["project"]["mel_db"] == 0 and result["changed"] == []
    assert "alternate" not in result["files"]
    page = Path(result["files"]["player"]).read_text(encoding="utf8")
    assert "</script> <test>" not in page and "{{DATA}}" not in page
    assert sf.info(result["files"]["reel"]).duration == pytest.approx(8.5, abs=.01)
    assert audition.files(root)
    project.write_text("<changed/>")
    assert not audition.files(root)


def test_failed_render_never_scores_a_partial_file(tmp_path, monkeypatch):
    def fail(args, *_):
        Path(args[args.index("-o")+1]).write_bytes(b"partial"*25)
        return 1
    monkeypatch.setattr(li, "run_lmms", fail)
    assert li.render_mix(tmp_path / "test.mmp", tmp_path / "partial.wav") is None


def test_refit_protects_an_edited_alternate(tmp_path, monkeypatch):
    (tmp_path / "work").mkdir()
    (tmp_path / "audition").mkdir()
    (tmp_path / "track.json").write_text('{"kind":"song"}')
    (tmp_path / f"{tmp_path.name}.mmp").write_text("<lmms-project/>")
    repeated(tmp_path / "work/master.wav")
    alternate = tmp_path / "audition/spectral.mmp"
    alternate.write_text("saved changes")
    (tmp_path / "audition/comparison.json").write_text('{"alternate_hash":"old"}')
    monkeypatch.setattr(li, "lmms_exe", lambda: Path("lmms"))
    with pytest.raises(ValueError, match="edited"):
        audition.run(tmp_path)
    assert alternate.read_text() == "saved changes"


def test_non_song_never_attempts_render(tmp_path, capsys):
    (tmp_path / "track.json").write_text('{"kind":"speech"}')
    assert cli.main(["audition", str(tmp_path)]) == 1
    assert "song breakdown" in capsys.readouterr().out
    assert not (tmp_path / "audition").exists()
