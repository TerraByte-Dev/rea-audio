"""What goes in comes back out: a file's sample rate, channel count, length and timecode survive every command an
engineer drops a session file on. Before this, several quietly returned 44.1 kHz stereo."""

import base64
import io
import json
import re

import numpy as np
import pytest
import soundfile as sf

from rea_audio import align, comp, dialogue, difference, fxmatch, inpaint, master, proof, restore, room
from rea_audio.util import _riff_chunks, decode_native, save_wav

T0 = 172_800_123                      # an hour into the day at 48 kHz, in samples since midnight


def _bext(t: int) -> bytes:
    b = bytearray(602)
    b[:9] = b"SC1 TK2 A"
    b[338:346] = t.to_bytes(8, "little")
    return bytes(b)


def _write(path, y, sr):
    """A 24-bit field recording with a timecode, a take name and nothing else."""
    sf.write(path, y, sr, subtype="PCM_24")
    raw = path.read_bytes()
    extra = b"".join(k + len(v).to_bytes(4, "little") + v + b"\0" * (len(v) & 1)
                     for k, v in ((b"bext", _bext(T0)), (b"iXML", b"<BWFXML><TAKE>2</TAKE></BWFXML>")))
    at = 20 + int.from_bytes(raw[16:20], "little")
    path.write_bytes(raw[:4] + (len(raw) - 8 + len(extra)).to_bytes(4, "little") + raw[8:at] + extra + raw[at:])


def _voice(sr, seconds=4.0, seed=0):
    """Syllables with pauses, some hum and hiss: enough for every command to do its work."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * seconds)) / sr
    f0 = 130 + 15 * np.sin(2 * np.pi * 0.7 * t)
    ph = 2 * np.pi * np.cumsum(f0) / sr
    s = sum(np.sin(k * ph) / k for k in range(1, 30))
    gate = np.clip(4 * np.sin(2 * np.pi * 1.3 * t), 0, 1)
    return 0.12 * s * gate + 0.003 * np.sin(2 * np.pi * 60 * t) + 0.0008 * rng.standard_normal(len(t))


@pytest.fixture(params=[(44100, 1), (48000, 2), (96000, 1)], ids=["44k-mono", "48k-stereo", "96k-mono"])
def take(request, tmp_path):
    sr, ch = request.param
    v = _voice(sr)
    y = v[:, None] if ch == 1 else np.stack([v, 0.7 * v + 0.001 * np.roll(v, 40)], 1)
    p = tmp_path / "take.wav"
    _write(p, y, sr)
    return p, sr, ch, len(y)


def _same_format(f, sr, ch, n, *, timecode=True):
    i = sf.info(f)
    assert (i.samplerate, i.channels, i.frames) == (sr, ch, n), f.name
    if timecode:
        meta = _riff_chunks(f)
        assert int.from_bytes(meta[b"bext"][338:346], "little") == T0, f.name
        assert b"<TAKE>2" in meta[b"iXML"], f.name


def test_every_command_gives_the_session_its_own_format_back(take, tmp_path):
    p, sr, ch, n = take
    y, _ = decode_native(p)
    late = tmp_path / "late.wav"
    _write(late, np.r_[np.zeros((sr // 20, ch)), y[: -(sr // 20)]], sr)

    dialogue.write(p, tmp_path / "d")
    inpaint.write(p, tmp_path / "i", boxes=["1.0-1.2@500-4000"])
    master.write(p, tmp_path / "m", lufs=-18, codecs=False)
    restore.write(p, tmp_path / "r")
    difference.write(p, p, tmp_path / "x")
    proof.write(p, p, tmp_path / "p")
    for f in ("d/Cleaned.wav", "d/Removed-all.wav", "i/Repaired.wav", "i/Removed.wav", "m/Master.wav",
              "r/Restored.wav", "x/Difference.wav", "p/Removed.wav"):
        _same_format(tmp_path / f, sr, ch, n)

    align.write(p, [late], tmp_path / "a")
    comp.write([p, late], tmp_path / "c")
    for f in ("a/Aligned-late.wav", "c/Comp.wav", "c/Aligned-late.wav"):
        _same_format(tmp_path / f, sr, ch, n)

    fxmatch.write(p, late, tmp_path / "f", apply=p)
    assert sf.info(tmp_path / "f/Applied.wav").samplerate == sr
    room.write(p, tmp_path / "rm", tone_s=2)
    assert sf.info(tmp_path / "rm/RoomTone.wav").samplerate == sr


def test_a_repair_touches_nothing_outside_its_box_at_any_rate(take, tmp_path):
    p, sr, _ch, _n = take
    inpaint.write(p, tmp_path / "i", boxes=["1.0-1.2@500-4000"])
    a, _ = decode_native(p)
    b, _ = decode_native(tmp_path / "i/Repaired.wav")
    assert np.array_equal(a[: int(0.8 * sr)], b[: int(0.8 * sr)])
    assert np.array_equal(a[int(1.4 * sr):], b[int(1.4 * sr):])
    assert not np.array_equal(a, b)


def test_the_listening_page_plays_at_the_right_speed(take, tmp_path):
    """The page once read every clip as 44.1 kHz stereo: a mono 48 kHz take played an octave up."""
    p, sr, _ch, n = take
    dialogue.write(p, tmp_path / "d")
    html = (tmp_path / "d/Listen.html").read_text(encoding="utf8")
    data = json.loads(re.search(r'\{"rate".*?"warning": ".*?"\}', html, re.S)[0])
    clip = sf.info(io.BytesIO(base64.b64decode(data["clip"][0])))
    assert (data["rate"], clip.samplerate, clip.channels) == (sr, sr, 2)
    assert clip.frames == n
    page = re.sub(r"const data=.*", "", html)
    assert "44100" not in page and "88200" not in page and "data.rate" in page


def test_timecode_is_rescaled_when_the_rate_changes(tmp_path):
    src = tmp_path / "a.wav"
    _write(src, np.zeros((4800, 1)), 48000)
    save_wav(tmp_path / "b.wav", np.zeros((9600, 1)), 96000, like=src)
    meta = _riff_chunks(tmp_path / "b.wav")
    assert int.from_bytes(meta[b"bext"][338:346], "little") == 2 * T0
    assert sf.read(tmp_path / "b.wav")[0].shape == (9600,)


def test_a_polyphonic_file_is_refused_not_folded_down(tmp_path):
    p = tmp_path / "poly.wav"
    sf.write(p, np.zeros((48000, 6)), 48000)
    with pytest.raises(ValueError, match="6 channels"):
        dialogue.write(p, tmp_path / "d")
