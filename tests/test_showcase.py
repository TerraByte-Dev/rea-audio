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
                assert (ROOT / "docs" / (link[len(SITE):] or "index.html")).is_file(), link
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
    index = (docs / "index.html").read_text(encoding="utf8")
    data = json.loads(html.split('<script id="data" type="application/json">')[1].split("</script>")[0])
    assert data["generated"] and data["modes"][0]["name"] == "Original"
    assert [p["name"] for p in data["parts"]] == ["bass", "drums", "other"]
    assert f'max="{data["duration"]}"' in index
    peaks = [[round(255*min(1, v)) for v in p["peaks"]] for p in data["parts"]]
    preview = (docs / "peaks.js").read_text(encoding="utf8").split("const peaks = ")[1]
    assert json.loads(preview.strip().rstrip(";")) == peaks


def test_published_question_has_a_real_rest():
    doc = (ROOT / "skills/rea-audio/references/picture.md").read_text(encoding="utf8")
    plan = json.loads((ROOT / "examples/question.json").read_text(encoding="utf8"))
    assert json.loads(doc.split("```json")[1].split("```")[0]) == plan
    music, midi = picture.render(plan)
    assert abs(midi.length - 6) < .001
    assert music[:picture.SR].any() and music[4*picture.SR:].any()
    assert not music[round(1.9*picture.SR):4*picture.SR].any()
