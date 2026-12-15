"""Check the sample-free Afterimage score and its editing files."""

from pathlib import Path
import xml.etree.ElementTree as ET
import runpy

import mido
import pytest

from rea_audio.remake import playable, standalone


piece = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/afterimage.py"))


@pytest.fixture(scope="module", params=["original", "club"])
def arrangement(request):
    if request.param == "original":
        return piece["Score"], piece["write"], 25
    with pytest.MonkeyPatch.context() as context:
        context.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import afterimage_club as club
    return club.ClubScore, club.write, 29


@pytest.fixture(scope="module")
def score(arrangement):
    cls, _, count = arrangement
    return cls().compose().tidy().project(gain=0.15 if count == 25 else 0)


def check_bank(root):
    allowed = {"instrumenttracksettings", "song"}
    assert root.get("type") in allowed
    assert {x.get("name") for x in root.iter("instrument")} <= {"watsyn", "tripleoscillator", "kicker"}
    assert {x.get("name") for x in root.iter("effect")} <= {"waveshaper", "reverbsc", "stereomatrix"}
    assert not set(x.tag for x in root.iter()) & {
        "sampletco",
        "sampletrack",
        "sf2player",
        "ladspaeffect",
    }
    for obj in root.iter():
        assert not any(v for k, v in obj.items() if k in ("file", "src") or "userwavefile" in k)


def test_standalone_voices_match_score(score, arrangement, tmp_path):
    check_bank(score)
    cls, _, count = arrangement
    tracks = score.findall(".//track[@type='0']")
    patches = cls.instruments()
    assert len(tracks) == len(patches) == count

    def settings(e):
        return (e.tag, {k: v for k, v in e.items() if k != "fxch"}, [settings(c) for c in e])

    for tr in tracks:
        key = tr.get("name").split()[0]
        path = tmp_path / (key + ".xpf")
        playable._preset(path, patches[key])
        check_bank(ET.parse(path).getroot())
        assert not ET.parse(path).findall(".//automationtrack")
        inst = standalone._read(path).find("instrumenttrack")
        assert settings(tr.find("instrumenttrack")) == settings(inst)


def test_mixer_has_no_eq_and_only_the_synth_group_can_move(score, arrangement):
    club = arrangement[-1] == 29
    master = score.find(".//fxchannel[@num='0']")
    assert [e.get("name") for e in master.iter("effect")] == ["waveshaper"]
    assert not list(master.iter("volume"))
    assert len(list(score.iter("automationtrack"))) == int(club)
    lanes = [tr for tr in score.iter("track") if tr.get("type") != "0"]
    assert len(lanes) == int(club)
    if club:
        (lane,) = lanes
        assert lane.get("type") == "5"
        group = score.find(".//fxchannel[@name='Kick space']")
        assert group.find("send").get("channel") == "0"
        assert {o.get("id") for o in lane.iter("object")} == {group.find("volume").get("id")}
        assert not list(group.iter("effect"))
        for source in ("Impact", "Drive", "Copper", "Undertow", "Knock"):
            assert score.find(f".//fxchannel[@name='{source}']/send").get("channel") == "0"
        for clip in lane.findall("automationpattern"):
            assert int(clip.get("len")) == 4 * 192
            assert all(0 < float(t.get("value")) <= 1 for t in clip.findall("time"))
        for track in score.iter("track"):
            if track.find(".//detuning") is not None:
                spans = sorted(
                    (int(p.get("pos")) + int(n.get("pos")), int(n.get("len")))
                    for p in track.findall("pattern")
                    for n in p.findall("note")
                )
                assert all(t + n <= t2 for (t, n), (t2, _) in zip(spans, spans[1:])), track.get("name")


def test_notes_are_visible_and_midi_matches(score, tmp_path):
    path = tmp_path / "Afterimage.mid"
    piece["midi"](score, path)
    mf = mido.MidiFile(path)
    assert mf.ticks_per_beat == 480
    assert len(mf.tracks) > 16
    assert [m.text for m in mf.tracks[0] if m.type == "marker"] == list(piece["SECTIONS"].values())
    ports = set()
    count = 0
    for tr, mt in zip(score.findall(".//track[@type='0']"), mf.tracks[1:], strict=True):
        assert tr.get("name") == mt.name
        expected = []
        for p in tr.findall("pattern"):
            start = int(p.get("pos"))
            assert start % 768 == 0
            for note in p.findall("note"):
                t = int(note.get("pos"))
                n = int(note.get("len"))
                assert 0 <= t < t + n <= 768
                k = int(note.get("key")) + 12
                expected.extend([(10 * (start + t), k, True), (10 * (start + t + n), k, False)])
        port = next(m.port for m in mt if m.type == "midi_port")
        channels = {m.channel for m in mt if m.type == "note_on"}
        assert len(channels) == 1 and 9 not in channels
        pair = port, channels.pop()
        assert pair not in ports
        ports.add(pair)
        time = 0
        actual = []
        active = set()
        for m in mt:
            time += m.time
            if m.type == "note_on":
                assert m.note not in active
                active.add(m.note)
            if m.type == "note_off":
                active.remove(m.note)
            if m.type in {"note_on", "note_off"}:
                actual.append((time, m.note, m.type == "note_on"))
        assert not active
        assert sorted(expected) == sorted(actual)
        count += len(actual) // 2
    assert count > 4500


def test_preserve_edits(tmp_path, arrangement):
    edited = tmp_path / "Afterimage.mmp"
    edited.write_text("local edits")
    with pytest.raises(ValueError, match="Preserving"):
        arrangement[1](tmp_path)
    assert edited.read_text() == "local edits"
