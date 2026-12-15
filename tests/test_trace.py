import numpy as np
import pytest

from rea_audio import trace
from rea_audio.trace import RATE


def tune(keys, step=0.4):
    t = np.arange(round(step * RATE)) / RATE
    return np.concatenate(
        [
            np.sin(2 * np.pi * 440 * 2 ** ((note - 69) / 12) * t) * np.exp(-2 * t)
            for note in keys
        ]
    ).astype("f")


def test_riff_in_different_key_tempo_and_level():
    keys = np.array([55, 65, 63, 54, 56, 68, 60, 61, 59, 72, 68, 63])
    query = tune(keys)
    target = np.r_[tune(keys[::-1]), 0.22 * tune(keys - 4, 0.48), tune(keys[::-1])]
    target += np.random.default_rng(0).normal(0, 0.017, len(target))
    hits = trace.search(query, target)
    assert abs(hits[0]["start"] - 4.8) <= 0.08
    assert hits[0]["semitones"] == -4
    assert abs(hits[0]["duration_ratio"] - 1.2) < 0.02
    assert hits[0]["correlation"] > 0.9
    intervals = sorted((h["start"], h["end"]) for h in hits)
    assert all(b <= c for (_, b), (c, _) in zip(intervals, intervals[1:]))


def test_excludes_own_cue_and_handles_track_end():
    part = tune([55, 66, 58, 62, 55, 59, 61, 58, 57, 69])
    track = np.r_[part, np.zeros(RATE * 2), part]
    hits = trace.search(part, track, exclude=0)
    assert hits[0]["start"] == 6 and hits[0]["semitones"] == 0
    assert all(h["start"] >= 4 for h in hits)
    assert not trace.search(part, track[: 3 * RATE], exclude=0)


def test_silence_and_steady_tones_are_not_motifs():
    y = tune([56, 63, 55, 60, 55, 68, 64])
    assert trace.search(y, np.zeros_like(y)) == []
    for bad in (
        np.zeros_like(y),
        np.sin(2 * np.pi * 222 * np.arange(len(y)) / RATE),
        y[:RATE],
    ):
        with pytest.raises(ValueError):
            trace.search(bad, y)


def test_player_local_files_and_no_overwrite(tmp_path, monkeypatch):
    cue = tune([63, 61, 60, 54, 60, 67, 66, 68])
    inputs = {tmp_path / "demo.wav": cue, tmp_path / "song.wav": np.r_[cue, cue]}
    for f in inputs:
        f.touch()
    monkeypatch.setattr(trace, "decode", lambda p, **kw: inputs[p])
    folder = tmp_path / "result"
    report = trace.write(*inputs, folder)
    assert len(report["matches"]) == 2
    assert (folder / "matches.json").is_file()
    assert "UklG" in (folder / "Trace.html").read_text(encoding="utf8")
    with pytest.raises(ValueError, match="new output"):
        trace.write(*inputs, folder)
    with pytest.raises(ValueError, match="outside"):
        trace.write(*inputs, tmp_path / "outside", start=30)
    assert not (tmp_path / "outside").exists()


def test_publish_retries_a_short_windows_lock_and_preserves_edits(tmp_path, monkeypatch):
    from pathlib import Path
    from rea_audio.util import publish_folder

    staged = tmp_path / "stage"
    dest = tmp_path / "result"
    staged.mkdir()
    rename = Path.rename
    attempts = []

    def blocked_once(path, target):
        attempts.append(target)
        if len(attempts) == 1:
            error = PermissionError("temporary sharing violation")
            error.winerror = 5
            raise error
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", blocked_once)
    publish_folder(staged, dest)
    assert dest.is_dir() and len(attempts) == 2
    staged.mkdir()
    with pytest.raises(FileExistsError):
        publish_folder(staged, dest)
    assert staged.is_dir() and len(attempts) == 2


def test_attack_alignment_refines_a_subframe_offset():
    phrase = tune([55, 68, 65, 54, 60, 65, 62, 66, 59, 56])
    target = np.pad(phrase, (int(RATE * 0.235), RATE))
    hit = trace.search(phrase, target)[0]
    assert abs(hit["start"] - 0.235) < 0.009
    assert hit["attack_correlation"] > 0.85
