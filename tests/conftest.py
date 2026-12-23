"""Shared test setup. Thread caps first (before numpy/librosa load BLAS), scratch on D: (C: is full),
and a skip for anything that needs ffmpeg when it is not on PATH."""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rea_audio import config  # noqa: E402

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not on PATH")
needs_basic_pitch = pytest.mark.skipif(importlib.util.find_spec("basic_pitch") is None,
                                       reason="Basic Pitch is not installed (rea-audio setup installs it)")
needs_soundfont = pytest.mark.skipif(not Path(config.SOUNDFONT).exists(),
                                     reason="no soundfont (rea-audio setup downloads it)")


@pytest.fixture
def scratch():
    """A fresh folder under D:/cache/tmp (config.SCRATCH), removed afterwards."""
    root = config.SCRATCH / "rea-audio-tests"
    root.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(dir=root))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)
