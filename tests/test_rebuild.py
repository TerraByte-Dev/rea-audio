"""A new performance must survive losing every recording in the input folder."""

from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import soundfile as sf

from rea_audio import rebuild as r, studio
from rea_audio.util import read_json, write_json


@pytest.fixture
def song(tmp_path):
    n = r.SR * 2 + 1
    t = np.arange(n) / r.SR
    bass = 0.18 * np.sin(2 * np.pi * 110 * t)
    drum = np.random.default_rng(21).standard_normal(n) * 0.08 * np.exp(-28 * (t % 0.5))
    y = np.column_stack((bass + drum, bass + drum * 0.6))
    out = tmp_path / "analysis"
    (out / "work").mkdir(parents=True)
    sf.write(out / "work/master.wav", y, r.SR)
    sf.write(out / "bass.wav", bass, r.SR)
    sf.write(out / "drums.wav", y - bass[:, None], r.SR)
    sf.write(out / "other.wav", np.full(n, 0.005), r.SR)
    track = dict(
        kind="song",
        source=dict(title="Pulse", duration=n / r.SR),
        analysis={},
        stems=dict(files={k: k + ".wav" for k in ("bass", "drums", "other")}, presence={}),
        rhythm=dict(bpm=120),
        harmony=dict(key={}, chords=[]),
        bars=[],
        sections=[dict(start=0, end=2, bar0=1)],
    )
    return out, track


def test_control_only_round_trip(song, tmp_path, monkeypatch):
    out, t = song
    root = out / "rebuild"
    first = r.capture(t, out, root)
    assert first["parts"] == ["bass", "drums"] and r.current(t, out) == first
    bank = tmp_path / "controls"
    shutil.copytree(root / "score", bank)
    assert {p.suffix for p in bank.iterdir()} == {".md", ".json", ".npy", ".npz"}
    with np.load(bank / "drums.npz", allow_pickle=False) as data:
        assert set(data) == {f"{ch}_{c}" for ch in ("mid", "side") for c in ("pitch", "level", "eq")}
        assert all(data[k].dtype.kind == "u" for k in data)
        assert data["mid_pitch"].shape[1] == 48 and data["mid_eq"].shape[1] == 64
    out.rename(tmp_path / "removed")
    take = tmp_path / "new"
    with monkeypatch.context() as m:
        m.setattr(sf, "read", lambda *a, **kw: pytest.fail("reading a recording while rendering"))
        second = r.render(bank, take)
    assert first["mix_sha256"] == second["mix_sha256"]
    mix = r._load(take / "mix.wav")
    parts = [r._load(take / "parts" / (k + ".wav")) for k in second["parts"]]
    assert np.max(abs(sum(parts) - mix)) < 4e-7
    assert len(mix) == r.SR * 2 + 1 and 0.05 < np.max(abs(mix)) < 0.999
    xml = ET.parse(take / "generated.mmp")
    paths = {Path(n.get("src")) for n in xml.findall(".//sampletco")}
    assert paths == set((take / "parts").glob("*.wav"))
    with pytest.raises(ValueError, match="another"):
        r.render(bank, take)


def test_actual_pitch_edits_and_seed(song, tmp_path):
    out, t = song
    bank = out / "rebuild/score"
    r.capture(t, out, bank.parent)
    score = read_json(bank / "score.json")
    bass, drums = score["parts"]
    drums["mute"] = True
    bass["edits"] = [dict(start=1, end=2, semitones=12)]
    write_json(bank / "score.json", score)
    take = tmp_path / "edit"
    assert r.render(bank, take)["parts"] == ["bass"]
    y = r._load(take / "mix.wav").mean(1)
    for i, freq in enumerate([110, 220]):
        a = y[i * r.SR : (i + 1) * r.SR]
        assert np.argmax(abs(np.fft.rfft(a))) == pytest.approx(freq, abs=1)
    bass["seed"] += 3
    write_json(bank / "score.json", score)
    r.render(bank, tmp_path / "other")
    z = r._load(tmp_path / "other/mix.wav").mean(1)
    assert np.std(z - y) > 0.01
    assert r.current(t, out) is None
    with pytest.raises(ValueError, match="edited score"):
        r.write(t, out)
    bass["edits"][0]["end"] = 10
    write_json(bank / "score.json", score)
    with pytest.raises(ValueError, match="inside"):
        r.render(bank, tmp_path / "invalid")


def test_control_and_audio_changes_invalidate_results(song):
    out, t = song
    root = out / "rebuild"
    r.capture(t, out, root)
    for rel in [
        "mix.wav",
        "parts/bass.wav",
        "score/drums.npz",
        "generated.mmp",
        "score/master.npy",
        "score/dynamics.npy",
    ]:
        path = root / rel
        original = path.read_bytes()
        path.write_bytes(b"changed")
        assert r.current(t, out) is None
        path.write_bytes(original)
    assert r.current(t, out)


def test_omit_voice_and_do_not_recover_it_with_eq(song):
    out, t = song
    t["stems"]["files"]["vocals"] = "bass.wav"
    proof = r.capture(t, out, out / "rebuild")
    assert "vocals" in proof["omissions"] and "vocals" not in proof["parts"]
    assert not (out / "rebuild/score/master.npy").exists()
    assert not read_json(out / "rebuild/score/score.json")["master_eq"]


def test_generated_mixer_never_embeds_reference_or_samples(song, monkeypatch):
    from rea_audio import listen

    out, t = song
    r.capture(t, out, out / "rebuild")
    (out / "listen").mkdir()
    for key in ("original", "stem-bass", "stem-drums"):
        (out / "listen" / (key + ".mp3")).write_bytes(b"source")
    monkeypatch.setattr(listen, "_mp3", lambda wav, mp3: mp3.write_bytes(b"printed"))
    monkeypatch.setattr(studio, "_kits", lambda p: [dict(sample="REFERENCE")])
    studio.write(t, out)
    pure = (out / "rebuild/studio.html").read_text(encoding="utf8")
    both = (out / "studio.html").read_text(encoding="utf8")
    src = (out / "source-stems.html").read_text(encoding="utf8")
    assert all(x in both for x in ["c291cmNl", "REFERENCE", "cHJpbnRlZA=="])
    assert "cHJpbnRlZA==" in pure and "c291cmNl" not in pure and "REFERENCE" not in pure
    assert '"modes":[]' in pure and '"sounds":[]' in pure
    assert "cHJpbnRlZA==" not in src and "c291cmNl" in src
