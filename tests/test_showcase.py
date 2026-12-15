"""Keep the demo player and the public instructions tied to the shipped examples."""
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from rea_audio import picture

ROOT = Path(__file__).resolve().parents[1]
SITE = "https://terrabyte-dev.github.io/rea-audio/"


def test_demo_links():
    for source in ("README.md", "GUIDE.md", "examples/one-meow/README.md",
                   "skills/rea-audio/SKILL.md", "skills/rea-audio/references/picture.md"):
        path = ROOT / source
        for link in re.findall(r"\]\(([^)\s]+)\)", path.read_text(encoding="utf8")):
            if link.startswith(SITE):
                assert (ROOT / "docs" / (urlsplit(link).path.removeprefix("/rea-audio/") or "index.html")).is_file(), link
                continue
            target = urlsplit(link)
            if target.scheme:
                continue
            dest = path.parent / target.path if target.path else path
            assert dest.exists(), link
            assert dest.suffix != ".html", f"Link to the playable demo instead of GitHub source: {link}"
            if target.fragment:
                titles = re.findall(r"^#+ (.*)$", dest.read_text(encoding="utf8"), re.M)
                assert target.fragment in {
                    re.sub(r"[^a-z0-9 -]", "", title.lower()).replace(" ", "-")
                    for title in titles
                }, link


def test_player_uses_the_published_recording():
    docs = ROOT / "docs"
    html = (docs / "Switchback.html").read_text(encoding="utf8")
    assert "Switchback.html" in (docs / "index.html").read_text(encoding="utf8")
    data = json.loads(html.split('<script id="data" type="application/json">')[1].split("</script>")[0])
    assert data["generated"] and data["modes"][0]["name"] == "Original"
    assert [p["name"] for p in data["parts"]] == ["bass", "drums", "other"]


def test_lab_previews():
    import numpy as np
    import soundfile as sf
    from zipfile import ZipFile

    docs = ROOT / "docs"
    waves = json.loads((docs / "wave.json").read_text())
    assert set(waves) == {"mix", "bed", "Difference", "noisy", "Restored", "Removed", "break", "Groove"}
    tracks = {}
    for name, peaks in waves.items():
        audio, sr = sf.read(docs / (name+".wav"))
        assert sr == 24000 and len(audio) == sr * (4 if name in ("break", "Groove") else 8)
        assert .01 < abs(audio).max() < 1
        measured = abs(audio.reshape(480, -1)).max(axis=1)*255
        np.testing.assert_allclose(peaks, measured, atol=.51)
        tracks[name] = audio
    for a, b, delta in [("mix", "bed", "Difference"), ("noisy", "Restored", "Removed")]:
        np.testing.assert_allclose(tracks[a]-tracks[b], tracks[delta], atol=.002)
    import mido
    lead = mido.MidiFile(docs / "Lead.mid")
    assert abs(lead.length - 8) < .001
    assert sum(msg.type == "note_on" for msg in lead) == 18
    with ZipFile(docs / "Pocket.zip") as z:
        kit = json.loads(z.read("kit.json"))
        assert kit["bpm"] == 120 and len(kit["pads"]) == 4
        assert z.read("Pattern.mid").startswith(b"MThd")
        for pad in kit["pads"]:
            assert pad["file"] in z.read("Kit.sfz").decode()
            assert z.read(pad["file"]).startswith(b"RIFF")


def test_agent_recipes(monkeypatch):
    import argparse
    import shlex
    from rea_audio import cli

    class Parsed(Exception):
        pass

    parse = argparse.ArgumentParser.parse_args

    def check(parser, args):
        parse(parser, args)
        raise Parsed

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", check)
    guide = (ROOT / "GUIDE.md").read_text(encoding="utf8")
    anchors = {re.sub(r"[^a-z0-9 -]", "", t.lower()).replace(" ", "-")
               for t in re.findall(r"^#+ (.*)$", guide, re.M)}
    recipes = json.loads((ROOT / "docs/recipes.json").read_text(encoding="utf8"))
    assert len({r[0] for r in recipes}) == len(recipes) >= 12
    for key, label, title, goal, commands, limit, anchor in recipes:
        assert anchor in anchors and all([key, label, title, goal, limit])
        for line in commands.splitlines():
            tool, *args = shlex.split(line)
            if tool == "python":
                assert (ROOT / args[0]).is_file()
            else:
                assert tool == "rea-audio"
                try:
                    cli.main(args)
                except Parsed:
                    continue
                raise AssertionError(line)


def test_published_question_has_a_real_rest():
    doc = (ROOT / "skills/rea-audio/references/picture.md").read_text(encoding="utf8")
    plan = json.loads((ROOT / "examples/question.json").read_text(encoding="utf8"))
    assert json.loads(doc.split("```json")[1].split("```")[0]) == plan
    music, midi = picture.render(plan)
    assert abs(midi.length - 6) < .001
    assert music[:picture.SR].any() and music[4*picture.SR:].any()
    assert not music[round(1.9*picture.SR):4*picture.SR].any()
