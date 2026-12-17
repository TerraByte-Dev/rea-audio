"""rea-audio look: synthetic signals whose pitch, tempo, noise and changes are known in advance."""

import json

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from rea_audio import look
from rea_audio.util import SR

D = 12


def _song(rng_seed=0):
    """C major (0-6 s) then A minor (6-12 s), a 120 BPM kick, white noise from 8 to 9 s."""
    rng = np.random.default_rng(rng_seed)
    t = np.arange(D * SR) / SR
    y = np.zeros_like(t)
    for lo, hi, notes in ((0, 6, (261.63, 329.63, 392.0)), (6, D, (220.0, 261.63, 329.63))):
        m = (t >= lo) & (t < hi)
        for f in notes:
            y[m] += 0.12 * np.sin(2 * np.pi * f * t[m])
    n = int(0.08 * SR)
    env = np.exp(-np.arange(n) / SR * 40) * np.sin(2 * np.pi * 60 * np.arange(n) / SR)
    for b in np.arange(0, D, 0.5):
        i = int(b * SR)
        y[i:i + n] += 0.6 * env[:len(y) - i]
        y[i:i + 200] += 0.3 * rng.standard_normal(min(200, len(y) - i))
    noise = (t > 8) & (t < 9)
    y[noise] += 0.1 * rng.standard_normal(noise.sum())
    return t, y.astype(np.float32)


@pytest.fixture(scope="module")
def song():
    return _song()


@pytest.fixture(scope="module")
def seen(song):
    return look.analyse(song[1])


def test_harmony_reads_the_chords(seen):
    n = look.numbers(seen)
    assert {"C", "E"} <= set(n["harmony"]["strongest"]) <= {"C", "E", "G", "A"}
    assert n["harmony"]["key_estimate"]["key"] in ("C major", "A minor")
    t = seen["ft"][:seen["chroma"].shape[1]]
    first, second = seen["chroma"][:, t < 5.5].mean(1), seen["chroma"][:, t > 6.5].mean(1)
    assert first[7] > 2 * first[9]                                   # G, not A, in the C chord
    assert second[9] > 2 * second[7]                                 # A, not G, in A minor


def test_tempo_onsets_and_noise_are_where_they_were_put(seen):
    n = look.numbers(seen)
    assert n["rhythm"]["tempo_bpm"] == pytest.approx(120, abs=1.0)
    assert n["rhythm"]["onsets"] == pytest.approx(D * 2, abs=2)
    assert n["noise"]["noisiest_at_s"] and 8.0 <= n["noise"]["noisiest_at_s"][0] <= 9.0
    assert n["noise"]["flatness_median"] < 0.01                     # mostly tones


def test_reassignment_draws_a_sine_as_a_thin_line():
    t = np.arange(4 * SR) / SR
    a = look.spectrogram((0.3 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32))
    col = a["power"][:, a["power"].shape[1] // 2]
    fc = np.sqrt(a["fedges"][:-1] * a["fedges"][1:])
    assert fc[int(np.argmax(col))] == pytest.approx(1000, rel=0.01)
    top = col.max()
    rows = np.flatnonzero(col > top * 10 ** (-20 / 10))              # rows within 20 dB of the peak
    assert len(rows) <= 3                                            # an STFT smears it over ~5 bins here
    assert a["centroid"].mean() == pytest.approx(1000, rel=0.02)
    assert np.median(a["r50"]) == pytest.approx(1000, rel=0.02)


def test_a_lowpass_cliff_is_named_and_a_natural_rolloff_is_not():
    from scipy.signal import butter, sosfiltfilt
    rng = np.random.default_rng(3)
    x = rng.standard_normal(6 * SR)
    cut = sosfiltfilt(butter(12, 15000, fs=SR, output="sos"), x)
    pink = np.cumsum(x) * 0.002
    pink -= np.convolve(pink, np.ones(4410) / 4410, mode="same")    # brown-ish: dark but no cliff
    cliff = look.top_end(look.spectrogram(cut.astype(np.float32))["ltas"], look.spectrogram(cut[:SR])["fbin"])
    soft = look.spectrogram(pink.astype(np.float32))
    assert cliff["cliff"] and cliff["top_end_hz"] == pytest.approx(15000, rel=0.02)
    assert not look.top_end(soft["ltas"], soft["fbin"])["cliff"]


def test_sheet_writes_png_json_and_words(song, tmp_path):
    sf.write(tmp_path / "song.wav", song[1], SR)
    r = look.write(tmp_path / "song.wav", tmp_path / "look")
    img = Image.open(tmp_path / "look" / "Look.png")
    assert img.width == look.W and 800 < img.height < 1100
    info = json.loads((tmp_path / "look" / "look.json").read_text())
    assert info["format"] == "audio-look/1" and info["rhythm"]["tempo_bpm"] == r["rhythm"]["tempo_bpm"]
    md = (tmp_path / "look" / "LOOK.md").read_text()
    assert "Tempo about 1" in md and "key estimate" in md
    with pytest.raises(FileExistsError):
        look.write(tmp_path / "song.wav", tmp_path / "look")


def test_compare_finds_only_the_added_tone(song, tmp_path):
    t, y = song
    z = y.copy()
    m = (t > 3) & (t < 5)
    z[m] += 0.15 * np.sin(2 * np.pi * 3000 * t[m])
    z = np.concatenate([np.zeros(441, np.float32), z])[:len(z)]     # 10 ms of latency, as a plug-in adds
    sf.write(tmp_path / "a.wav", y, SR)
    sf.write(tmp_path / "b.wav", z, SR)
    r = look.write(tmp_path / "a.wav", tmp_path / "cmp", other=tmp_path / "b.wav")
    assert r["latency_samples"] == 441
    (span,) = r["most_different"]
    assert span["from_s"] == pytest.approx(3.0, abs=0.15) and span["to_s"] == pytest.approx(5.0, abs=0.15)
    assert span["more_in_b_hz"] == pytest.approx(3000, rel=0.03) and span["less_in_b_hz"] is None
    assert -9 < span["change_db"] < -2
    same = look.write(tmp_path / "a.wav", tmp_path / "same", other=tmp_path / "a.wav")
    assert same["most_different"] == []
    assert "Nothing changed" in (tmp_path / "same" / "LOOK.md").read_text()


def test_zoom_and_cli(song, tmp_path):
    from rea_audio.cli import main
    sf.write(tmp_path / "song.wav", song[1], SR)
    assert main(["look", str(tmp_path / "song.wav"), "--start", "7.5", "--length", "2", "-o", str(tmp_path / "z")]) == 0
    info = json.loads((tmp_path / "z" / "look.json").read_text())
    assert info["duration_s"] == pytest.approx(2.0, abs=0.01) and info["start_s"] == 7.5
    assert 8.0 <= info["noise"]["noisiest_at_s"][0] <= 9.0          # times are on the file's clock
    with pytest.raises(ValueError):
        look.write(tmp_path / "song.wav", tmp_path / "late", start=60)


def test_a_real_mp3_encode_shows_its_cutoff(tmp_path):
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    rng = np.random.default_rng(5)
    sf.write(tmp_path / "n.wav", (0.1 * rng.standard_normal((6 * SR, 2))).astype(np.float32), SR)
    enc = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp_path / "n.wav"), "-b:a", "128k",
                          str(tmp_path / "n.mp3")], check=False)
    if enc.returncode:
        pytest.skip("this ffmpeg has no MP3 encoder")
    raw = look.write(tmp_path / "n.wav", tmp_path / "wav")["brightness"]
    mp3 = look.write(tmp_path / "n.mp3", tmp_path / "mp3")["brightness"]
    assert not raw["cliff"]
    assert mp3["cliff"] and 15000 < mp3["top_end_hz"] < 20000
    assert "cliff" in (tmp_path / "mp3" / "LOOK.md").read_text()
