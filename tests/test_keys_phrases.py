"""keys.melody's phrase placement, on short original lines (no song).

A phrase moves as a whole, so its shape survives. Two phrases a step apart stay in one octave,
a phrase detected an octave off is still brought back, and with REA_AUDIO_KEYBOARD a phrase that
runs off a small keyboard moves whole by octaves.
"""

from __future__ import annotations

from rea_audio.remake import keys


class Grid:
    """Seconds as quarter notes at 60 BPM: four 16th steps a second."""
    n = 400

    def step(self, t: float) -> int:
        return int(round(t * keys.BEAT))


def line(*phrases):
    """Vocal notes, one a second; a two-second rest between phrases (a phrase boundary)."""
    notes, t = [], 0.0
    for ph in phrases:
        for p in ph:
            notes.append({"start": t, "end": t + 0.9, "pitch": p, "part": "vocal"})
            t += 1.0
        t += 2.0
    return {"_notes": {"melody": notes}}


def placed(track):
    pitches = [p for _, p, _ in keys.melody(track, Grid())]
    out, i = [], 0
    for ph in track["_ph"]:
        out.append(pitches[i:i + len(ph)])
        i += len(ph)
    return out


def run(*phrases):
    track = line(*phrases)
    track["_ph"] = phrases
    return placed(track)


def shape(ph):
    return [b - a for a, b in zip(ph, ph[1:])]


def test_neighbouring_phrases_a_step_apart_stay_in_one_octave():
    # Medians 64 and 63 sit either side of the old per-phrase rounding line: the second phrase
    # used to jump up an octave, a leap the line never made.
    a, b = run([62, 64, 66], [61, 63, 65])
    assert a == [62, 64, 66]
    assert b == [61, 63, 65]


def test_a_phrase_detected_an_octave_off_is_still_brought_back():
    a, b = run([68, 70, 72], [80, 82, 84])
    assert b == [68, 70, 72]


def test_every_phrase_keeps_its_shape():
    src = ([55, 59, 62, 67], [81, 79, 76, 74], [60, 64, 67, 72, 76])
    for got, want in zip(run(*src), src):
        assert shape(got) == shape(want)


def test_a_phrase_off_a_49_key_board_moves_whole(monkeypatch):
    wide = [60, 72, 79, 88]                                   # tops C6 on a full keyboard, after centring
    (full,) = run(wide)
    assert full == wide
    monkeypatch.setenv("REA_AUDIO_KEYBOARD", "49")
    (small,) = run(wide)
    assert small == [p - 12 for p in wide]                    # the whole phrase, not just the top note
    assert 36 <= min(small) and max(small) <= 84


def test_unknown_keyboard_falls_back_to_88(monkeypatch):
    monkeypatch.setenv("REA_AUDIO_KEYBOARD", "nonsense")
    assert keys.keyboard() == (21, 108)
