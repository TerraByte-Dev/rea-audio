"""qc finds what was planted, says nothing about a clean file, and its suggested commands are ones that exist."""

import argparse
import json
import shlex

import numpy as np
import pytest
import soundfile as sf

from rea_audio import actions, cli, qc

SR = 44100


def _music(seconds=12.0, sr=SR, seed=0):
    """Plucked chords over noise-hit drums: attacks, decays and gaps, at about -20 LUFS."""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    y = np.zeros((n, 2))
    for i, at in enumerate(np.arange(0.2, seconds - 1.2, 0.5)):
        a = int(at * sr)
        t = np.arange(int(1.0 * sr)) / sr
        env = np.exp(-4 * t) * np.minimum(1, t / 0.004)
        for f in np.array([110, 164.8, 220.7, 277.2]) * 2 ** ((i % 4) / 12):
            g = rng.uniform(0.4, 1, 2)
            y[a:a + len(t)] += 0.05 * (np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * env)[:, None] * g
        hit = rng.standard_normal((len(t) // 8, 2)) * np.exp(-40 * t[:len(t) // 8])[:, None]
        y[a:a + len(hit)] += 0.04 * hit * np.minimum(1, t[:len(hit)] / 0.002)[:, None]
    return y + 1e-5 * rng.standard_normal(y.shape)


def _rep(tmp_path, y, sr=SR, subtype="PCM_24", name="x.wav"):
    p = tmp_path / name
    sf.write(p, y, sr, subtype=subtype)
    return qc.analyse(p)


def _says(rep, word):
    return [f for f in rep["findings"] if word in f["what"]]


def test_a_clean_file_has_no_faults(tmp_path):
    rep = _rep(tmp_path, _music())
    assert [f for f in rep["findings"] if f["severity"] != "note"] == []
    assert rep["format"]["rate_hz"] == SR and rep["seconds"] == 12.0


def test_clipping_is_found_at_full_scale_and_below_it_but_not_on_a_round_peak(tmp_path):
    y = _music()
    y /= np.abs(y).max()
    hot = np.clip(1.8 * y, -1, 1)
    at_top = _says(_rep(tmp_path, hot), "Clipped")
    assert at_top and at_top[0]["fix"].startswith("rea-audio declip")
    lower = _says(_rep(tmp_path, 0.5 * hot), "Clipped")
    assert lower and "turned down later" in lower[0]["what"]
    t = np.arange(SR * 4) / SR
    assert not _says(_rep(tmp_path, 0.9 * np.sin(2 * np.pi * 41 * t)), "Clipped")


def test_clicks_and_dropouts_are_placed(tmp_path):
    y = _music()
    y[int(5.37 * SR), :] += 0.5
    y[int(8.11 * SR):int(8.11 * SR) + 90] = 0
    rep = _rep(tmp_path, y)
    click, drop = _says(rep, "click"), _says(rep, "dropout")
    assert click and any(abs(t - 5.37) < 0.01 for t in click[0]["at_s"])
    assert drop and any(abs(t - 8.11) < 0.01 for t in drop[0]["at_s"])
    assert "inpaint" in drop[0]["fix"]


def test_hum_needs_to_sit_on_the_mains(tmp_path):
    t = np.arange(SR * 12) / SR
    mains = sum(0.004 / k * np.sin(2 * np.pi * 60.0 * k * t) for k in (1, 2, 3, 4, 5))
    bass = sum(0.004 / k * np.sin(2 * np.pi * 61.7 * k * t) for k in (1, 2, 3, 4, 5))
    assert _says(_rep(tmp_path, _music() + mains[:, None]), "Mains hum at 60 Hz")
    assert not _says(_rep(tmp_path, _music() + bass[:, None]), "Mains hum")


def test_stereo_faults(tmp_path):
    y = _music()
    m = y.mean(1)
    flipped = _rep(tmp_path, np.stack([m, -m + 0.05 * y[:, 0]], 1))
    assert _says(flipped, "out of polarity")[0]["severity"] == "fault"
    assert _says(_rep(tmp_path, np.stack([m, 0 * m], 1)), "right channel is dead")
    assert _says(_rep(tmp_path, np.stack([m, m], 1)), "identical")
    assert _says(_rep(tmp_path, y + 0.01), "DC offset")


def test_a_float_file_over_full_scale_is_not_called_clipped(tmp_path):
    y = _music()
    rep = _rep(tmp_path, 1.3 * y / np.abs(y).max(), subtype="FLOAT")
    assert not _says(rep, "Clipped") and _says(rep, "Float keeps them")


def test_a_16_bit_recording_in_a_24_bit_file(tmp_path):
    y = np.round(_music() * 32768) / 32768
    assert _says(_rep(tmp_path, y), "holding 16-bit audio")


def test_silence_and_bad_samples(tmp_path):
    assert _says(_rep(tmp_path, np.zeros(SR * 2)), "silent")
    y = _music(4.0)
    y[1000] = np.nan
    assert _says(_rep(tmp_path, y, subtype="FLOAT"), "invalid sample")


def test_every_spec_reads_and_the_fix_order_ends_on_format(tmp_path):
    rep = _rep(tmp_path, _music(), name="mix.wav")
    for s in qc.SPECS:
        d = qc.against(rep, s, "mix.wav")
        assert d["rows"] and d["source"]
    ebu = qc.against(rep, "netflix", "mix.wav")
    assert not ebu["ok"] and {r["what"] for r in ebu["rows"] if not r["ok"]} >= {"Integrated loudness", "Sample rate"}
    assert "master" in ebu["fix"][0] and ebu["fix"][-1].startswith("ffmpeg") and "Master.wav" in ebu["fix"][-1]


def test_suggested_commands_parse(tmp_path):
    y = _music()
    y[int(5.37 * SR), :] += 0.5
    y[int(8.11 * SR):int(8.11 * SR) + 90] = 0
    y += sum(0.004 / k * np.sin(2 * np.pi * 60.0 * k * np.arange(len(y)) / SR) for k in (1, 2, 3))[:, None]
    reps = [_rep(tmp_path, y, name="a b.wav"),
            _rep(tmp_path, np.clip(3 * _music() / np.abs(_music()).max(), -1, 1), name="hot.wav")]
    cmds = [f["fix"] for r in reps for f in r["findings"] if f.get("fix")]
    cmds += [c for r in reps for s in qc.SPECS for c in qc.against(r, s, "x.wav")["fix"]]
    ours = [c.split("   (")[0] for c in cmds if c.startswith("rea-audio")]
    assert len({shlex.split(c)[1] for c in ours}) >= 4
    ap = argparse.ArgumentParser()
    actions.register(ap.add_subparsers(dest="cmd"))
    for c in ours:
        assert ap.parse_args(shlex.split(c)[1:]).cmd in ("declip", "inpaint", "dialogue", "master", "room")


def test_the_command(tmp_path, capsys):
    d = tmp_path / "in"
    d.mkdir()
    for i, (sr, g) in enumerate([(44100, 1.0), (44100, 0.3), (48000, 1.0)]):
        sf.write(d / f"{i}.wav", g * _music(6.0, sr), sr, subtype="PCM_24")
    (d / "notes.txt").write_text("not audio")
    assert cli.main(["qc", str(d), "-o", str(tmp_path / "out")]) in (0, None)
    said = capsys.readouterr().out
    assert "3 files" in said and "2.wav (48 kHz)" in said and "1.wav (" in said
    info = json.loads((tmp_path / "out/qc.json").read_text())
    assert len(info["files"]) == 3 and (tmp_path / "out/QC.md").read_text().startswith("# QC")
    with pytest.raises(SystemExit) as stop:
        cli.main(["qc", str(d / "0.wav"), "--spec", "netflix"])
    assert stop.value.code == 1
    assert "Netflix" in capsys.readouterr().out
    assert cli.main(["qc", str(d / "0.wav"), "--json"]) in (0, None)
    assert json.loads(capsys.readouterr().out)["format"] == "audio-qc/1"
    with pytest.raises(SystemExit):
        cli.main(["qc", str(d / "0.wav"), "--spec", "nope"])
