"""Style tagger: the Essentia preprocessing port (shapes, framing, filterbank) on synthetic input, plus
model checks that skip when the weights are not installed in config.MODELS / essentia."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rea_audio import style

HAVE_MODELS = not style.missing()
needs_models = pytest.mark.skipif(not HAVE_MODELS, reason="Essentia style models not installed")
DRAGONBORN = Path(__file__).resolve().parents[1] / "out" / "dragonborn" / "work" / "master.wav"
HARD_DANCE = {"Hardstyle", "Hardcore", "Jumpstyle", "Gabber", "Hard Trance", "Hard House", "Hard Techno",
              "Happy Hardcore", "Speedcore", "Makina", "Schranz"}


def test_filterbank_is_slaney_unit_tri():
    import librosa
    fb = style.mel_filterbank()
    assert fb.shape == (96, 257)
    ref = librosa.filters.mel(sr=16000, n_fft=512, n_mels=96, fmin=0.0, fmax=8000.0, htk=False, norm="slaney")
    assert np.allclose(fb, ref, atol=1e-7)


def test_melspec_and_patch_shapes():
    y = np.random.default_rng(0).standard_normal(16000 * 10).astype(np.float32) * 0.1
    mel = style.melspec(y)
    assert mel.shape == (int(np.ceil(len(y) / 256)) + 1, 96)
    assert mel.dtype == np.float32 and mel.min() >= 0.0
    x, t = style.patches(mel)
    assert x.shape == ((len(mel) - 128) // 62 + 1, 128, 96)
    assert np.allclose(np.diff(t), 62 * 256 / 16000)
    short, _ = style.patches(style.melspec(y[:8000]))   # under one patch: zero-padded to one
    assert short.shape == (1, 128, 96)


def test_frames_are_zero_centred():
    y = np.zeros(16000, dtype=np.float32)
    y[0] = 1.0   # an impulse at sample 0 sits in the middle of frame 0, off the window's zero edge
    mel = style.melspec(y)
    assert mel[0].sum() > 0 and mel[2:].sum() == 0
    assert style.melspec(np.zeros(16000, dtype=np.float32)).max() == 0.0   # log10(1 + 0) = 0


def test_summarize_parents_and_sections():
    labs = ["Electronic---Hardstyle", "Electronic---Hardcore", "Rock---Punk"]
    act = np.array([[0.9, 0.2, 0.0], [0.7, 0.4, 0.1], [0.1, 0.1, 0.8]])
    times = np.array([1.0, 2.0, 10.0])
    secs = [{"id": "a", "start": 0.0, "end": 5.0, "energy_db": -6.0}, {"id": "b", "start": 5.0, "end": 20.0, "energy_db": -9.0}]
    s = style.summarize(act, times, labs, secs)
    assert s["top"][0]["label"] == "Electronic---Hardstyle"
    assert abs(sum(s["parents"].values()) - 1.0) < 0.01 and list(s["parents"]) == ["Electronic", "Rock"]
    assert [p["id"] for p in s["per_section"]] == ["a", "b"]
    assert s["per_section"][1]["top"][0]["label"] == "Rock---Punk"
    assert s["licence"].startswith("CC BY-NC-SA")


@needs_models
def test_labels_and_head():
    labs = style.labels()
    assert len(labs) == 400 and all("---" in lab for lab in labs)
    w, b = style.load_head(style.model_dir() / style.HEAD_PB)
    assert w.shape == (400, 1280) and b.shape == (400,)


@needs_models
def test_head_matches_effnet_own_output():
    """The head parsed out of the .pb reproduces the ONNX model's own 400-style output: the protobuf
    read is right (measured identical on five real tracks, 2026-12-11)."""
    y = np.random.default_rng(1).standard_normal(16000 * 6).astype(np.float32) * 0.2
    x, _ = style.patches(style.melspec(y))
    sess = style._session()
    names = [o.name for o in sess.get_outputs()]
    outs = sess.run(None, {sess.get_inputs()[0].name: x})
    w, b = style.load_head(style.model_dir() / style.HEAD_PB)
    head = 1.0 / (1.0 + np.exp(-(outs[names.index("embeddings")] @ w.T + b)))
    assert np.allclose(head, outs[names.index("activations")], atol=1e-4)


@needs_models
@pytest.mark.skipif(not DRAGONBORN.is_file(), reason="out/dragonborn not present")
def test_dragonborn_is_hard_dance():
    res = style.analyse(DRAGONBORN)
    top5 = {e["label"].split("---")[1] for e in res["top"][:5]}
    assert top5 & HARD_DANCE, res["top"]
    assert next(iter(res["parents"])) == "Electronic"
