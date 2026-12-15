"""report.html + explain.yaml: every jargon word is explained, and the page renders for a real track
(out/crazy-rainbow) referencing only files that exist. listen.py is checked for its staleness rule."""

from __future__ import annotations

import copy
import os
import re
import time

import pytest

from rea_audio import config, listen, report
from rea_audio.util import read_json

EXPLAIN = report.load_explain()
OUT = config.ROOT / "out" / "crazy-rainbow"
FIELDS = {"title", "plain", "why_it_sounds_that_way", "tag"}
EMOJI = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF]")


# ---------------------------------------------------------------- explain.yaml

def test_explain_entries_are_complete():
    assert len(EXPLAIN) >= 40
    for key, e in EXPLAIN.items():
        assert set(e) == FIELDS, key
        assert e["tag"] in report.TAGS, key
        for f in ("title", "plain", "why_it_sounds_that_way"):
            assert isinstance(e[f], str) and e[f].strip(), (key, f)
        # 1-3 sentences each
        for f in ("plain", "why_it_sounds_that_way"):
            n = len(re.findall(r"[.!?](\s|$)", e[f].strip()))
            assert 1 <= n <= 3, (key, f, n)


def test_required_finding_types_present():
    need = ["major_key", "minor_key", "relative_key_ambiguity", "chord_progression", "roman_numerals", "I_V_vi_IV",
            "ii_V_I", "borrowed_chord", "diminished_passing", "slash_chord", "tempo_bpm", "half_double_time",
            "meter_4_4", "swing", "groove_ms", "four_on_the_floor", "backbeat", "verse", "pre_chorus", "chorus",
            "drop", "build", "breakdown", "interlude", "pattern_letters", "energy_curve", "stems", "lufs",
            "true_peak", "lra", "crest_factor", "stereo_width", "mono_bass", "spectral_balance", "tuning_offset",
            "lossy_cutoff", "chord_reader_agreement", "tonality_gate", "unconfirmed"]
    missing = [k for k in need if k not in EXPLAIN]
    assert not missing, missing


def test_every_jargon_token_has_an_entry():
    missing = {tok: key for tok, key in report.JARGON.items() if key not in EXPLAIN}
    assert not missing, missing
    for key in report.LABEL_KEY.values():
        assert key in EXPLAIN, key


def test_jargon_matching_rules():
    hits = report.jargon_hits("The chorus at 190 BPM, -8.9 LUFS, G/B is a slash chord, then 4/4 bars.")
    assert {"chorus", "BPM", "LUFS", "slash chord", "4/4", "bar"} <= set(hits)
    assert "verse" not in report.jargon_hits("in reverse")          # word boundary
    assert "dB" not in report.jargon_hits("-0.5 dBTP")              # dBTP is its own token
    assert "Hz" not in report.jargon_hits("8 kHz")


# ---------------------------------------------------------------- helpers

def test_find_loop_and_tail():
    seq = list("XGCBAGCBAGCBA") + ["Z", "Y", "W"]
    lp, reps = report.find_loop(seq)
    assert lp == list("GCBA")
    assert report.loop_tail(seq, lp)[-3:] == ["Z", "Y", "W"]
    assert report.find_loop(list("ABCDEFGH")) is None


def test_core_roman_and_kinds():
    assert report.core_roman("bvii°7") == "bvii"
    assert report.core_roman("ii7") == "ii"
    key = {"mode": "major", "tonic_pc": 7}
    assert "borrowed_chord" in report.chord_kinds({"roman": "iv", "quality": "min", "root_pc": 0, "bass_pc": 0}, key)
    assert "secondary_dominant" in report.chord_kinds({"roman": "III", "quality": "maj", "root_pc": 11, "bass_pc": 11}, key)
    assert "slash_chord" in report.chord_kinds({"roman": "I", "quality": "maj", "root_pc": 7, "bass_pc": 11}, key)
    assert report.chord_kinds({"roman": "IV", "quality": "maj", "root_pc": 0, "bass_pc": 0}, key) == []


# ---------------------------------------------------------------- the real track

@pytest.fixture(scope="module")
def track():
    if not (OUT / "track.json").exists():
        pytest.skip("out/crazy-rainbow/track.json not on disk (D: twin unplugged?)")
    return read_json(OUT / "track.json")


@pytest.fixture(scope="module")
def page(track):
    return report.render_html(track, OUT)


def test_report_renders(page, track):
    assert page.startswith("<!DOCTYPE html>")
    assert "How this was made:" in page
    for sid in ("made", "layers", "listen", "sections", "harmony", "rhythm", "mix", "remake", "words", "machine"):
        assert f'id="{sid}"' in page, sid
    assert page.count('class="sec"') == len(track["sections"])
    assert "<svg" in page


def test_report_is_self_contained(page):
    assert "<script" not in page.lower()
    assert not re.search(r"""(src|href)=["']?(https?:)?//""", page), "external reference"
    assert "@import" not in page and "url(" not in page
    assert not EMOJI.search(page)


def test_report_references_only_existing_files(page):
    refs = re.findall(r'(?:src|href)="([^"#][^"]*)"', page)
    assert refs, "expected links to listen/ and remake/ files"
    missing = [r for r in refs if not (OUT / r).exists()]
    assert not missing, missing


def test_term_links_resolve_to_glossary(page):
    targets = set(re.findall(r'href="#(g-[^"]+)"', page))
    ids = set(re.findall(r'id="(g-[^"]+)"', page))
    assert targets and targets <= ids, targets - ids


def _unexplained(body: str, words: str, track: dict) -> list[str]:
    """Jargon on the page with no entry in Words used here. Off electronic music a dance word in its everyday sense
    ("the full breakdown", "a project to build in") is not the dance-music term and is not defined as one."""
    electronic = report.A.electronic(track)
    return [tok for tok, key in report.jargon_hits(report.visible_text(body)).items()
            if f'id="g-{key}"' not in words
            and (electronic or key not in report.DANCE_KEYS or f'href="#g-{key}"' in body)]


def test_every_jargon_word_on_the_page_is_explained(page, track):
    body = page.split('<section id="words">')[0]  # the glossary and machine data come after
    words = page.split('<section id="words">')[1]
    electronic = report.A.electronic(track)
    for tok, key in report.jargon_hits(report.visible_text(body)).items():
        if not electronic and key in report.DANCE_KEYS and f'href="#g-{key}"' not in body:
            continue   # "the full breakdown", "a project to build in": not the dance-music term, so not defined as one
        assert f'id="g-{key}"' in words, f"{tok!r} is used but {key!r} is not in Words used here"


def test_dance_words_are_not_defined_on_music_that_is_not_electronic(track):
    t = copy.deepcopy(track)
    t["character"] = {"electronic~": False, "evidence": []}
    pg = report.render_html(t, OUT)
    words = pg.split('<section id="words">')[1]
    body = pg.split('<section id="words">')[0]
    for key in report.DANCE_KEYS:
        if f'href="#g-{key}"' not in body:
            assert f'id="g-{key}"' not in words, key
    t["character"] = {"electronic~": True, "evidence": []}
    words = report.render_html(t, OUT).split('<section id="words">')[1]
    assert any(f'id="g-{k}"' in words for k in report.DANCE_KEYS)


def test_inferred_values_are_marked(page, track):
    key = track["harmony"]["key"]["name"]
    assert re.search(r'~</span>\s*<a class="t" href="#g-(major|minor)_key">' + re.escape(key), page)
    assert "not a probability" in page


def test_report_without_audio_or_chords_still_renders(track, tmp_path):
    t = copy.deepcopy(track)
    t["harmony"]["chords"] = []
    for s in t["sections"]:
        s["tonality"]["tonal"] = False
    t["_notes"]["drums"] = []
    page = report.render_html(t, tmp_path)
    assert "rhythm and texture" in page
    assert "No audio rendered yet" in page


# ---------------------------------------------------------------- listen.py

def test_listen_fresh_rule(tmp_path):
    src, dst = tmp_path / "a.wav", tmp_path / "a.mp3"
    src.write_bytes(b"x")
    assert not listen._fresh(dst, src)
    dst.write_bytes(b"y")
    now = time.time()
    os.utime(src, (now - 10, now - 10))
    os.utime(dst, (now, now))
    assert listen._fresh(dst, src)
    os.utime(src, (now + 10, now + 10))
    assert not listen._fresh(dst, src)


def test_listen_outputs_exist_for_crazy_rainbow():
    d = OUT / "listen"
    if not d.exists():
        pytest.skip("listen/ not rendered yet: run `rea-audio outputs out/crazy-rainbow`")
    for name in ("original", "chords", "bass", "melody", "drums"):
        assert (d / f"{name}.mp3").stat().st_size > 10_000, name


# ---------------------------------------------------------------- sound design, key readers, rule names, passes

def test_new_explain_entries_present():
    need = ["kick_tail_note", "kick_pitch_sweep", "kick_distortion", "reverse_bass", "sidechain_pump", "supersaw",
            "saw_wave", "square_wave", "sine_wave", "drop", "energy_split", "pattern_inheritance", "chords_key_reader",
            "key_reader_disagreement", "measured_proxy"]
    assert not [k for k in need if k not in EXPLAIN]


SLUGS = ("crazy-rainbow", "dragonborn", "thumper-triangle")


@pytest.mark.parametrize("slug", SLUGS)
def test_breakdown_pages_render_and_link_only_existing_files(slug):
    out = config.ROOT / "out" / slug
    if not (out / "track.json").exists():
        pytest.skip(f"out/{slug}/track.json not on disk")
    page = report.render_html(read_json(out / "track.json"), out)
    missing = [r for r in re.findall(r'(?:src|href)="([^"#][^"]*)"', page) if not (out / r).exists()]
    assert not missing, missing
    ids = re.findall(r'id="([^"]+)"', page)
    assert len(ids) == len(set(ids)), "duplicate ids"
    body, words = page.split('<section id="words">')
    assert not _unexplained(body, words, read_json(out / "track.json")), slug


@pytest.fixture(scope="module")
def dragon():
    out = config.ROOT / "out" / "dragonborn"
    if not (out / "track.json").exists():
        pytest.skip("out/dragonborn/track.json not on disk")
    t = read_json(out / "track.json")
    return t, out, report.render_html(t, out)


def test_sound_section(dragon):
    t, out, page = dragon
    sec = page.split('<section id="sound">')[1].split("</section>")[0]
    assert '<a href="#sound">' in page
    for key in ("kick_pitch_sweep", "kick_tail_note", "kick_distortion", "reverse_bass", "four_on_the_floor",
                "sidechain_pump", "supersaw"):
        assert f'id="f-{key}"' in sec, key
    assert sec.count("<svg") == 2                                    # pitch sweep + pump profile
    assert sec.count("measured proxy") >= 7
    assert 'id="f-four_on_the_floor"' not in page.split('<section id="rhythm">')[1].split("</section>")[0]
    k = t["sound"]["kick"]
    assert f'{k["start_hz"]:.0f} to {k["tail_hz"]:.0f} Hz' in sec
    if (out / "listen" / "kick.mp3").exists():
        assert 'src="listen/kick.mp3"' in sec


def test_tail_note_is_read_against_the_current_key(dragon):
    t, _, page = dragon
    from rea_audio.sound import tail_vs_key
    rel = tail_vs_key(t["sound"]["kick"]["tail_hz"], t["harmony"]["key"]["tonic_pc"])
    sec = page.split('id="f-kick_tail_note"')[1].split('id="f-kick_distortion"')[0]
    assert ("home note of" in sec) == (rel == "root")


def test_drop_rule_and_model_name_shown(dragon):
    t, _, page = dragon
    s = next(s for s in t["sections"] if (s.get("label_by") or "").startswith("rule:") and s.get("model_label"))
    block = page.split(f'id="{s["id"]}"')[1].split('<div class="sec"')[0]
    assert "by a rule:" in block and f'SheetSage2 called it {s["model_label"]}' in block
    inh = next((s for s in t["sections"] if (s.get("label_by") or "").startswith("same music as")), None)
    if inh:
        assert "g-pattern_inheritance" in page.split(f'id="{inh["id"]}"')[1].split('<div class="sec"')[0]


def test_key_readers_shown_when_they_disagree(dragon):
    t, _, page = dragon
    hk = t["harmony"]["key"]
    assert report.key_readers_disagree(hk)
    harm = page.split('<section id="harmony">')[1]
    for _, name, _ in report.key_readers(hk):
        assert f"<td>{name}</td>" in harm
    assert 'href="#g-key_reader_disagreement"' in page.split("</header>")[0]


def test_open_questions_carry_new_flags(dragon):
    t, _, page = dragon
    head = page.split("</header>")[0]
    for f in t["flags"]:
        assert report.esc(f["why"]) in head, f["what"]
    assert 'href="#g-kick_tail_note">bass</a>' in head


def test_pass_line_says_what_changed():
    x = {"pass": 3, "rung": "bass-4stem", "result": {"sections_swapped": 7},
         "before": {"chord_full": 0.612, "bass_on_root": 0.839, "flags": 2},
         "after": {"chord_full": 0.612, "bass_on_root": 0.858, "flags": 2}}
    assert report.pass_line(x) == "3 bass-4stem: sections swapped 7, bass notes on the chord root 83.9% -> 85.8%"
    assert report.pass_line({"pass": 1, "rung": "consensus", "result": {"relabelled": 0}}) == "1 consensus: no change"
    assert "rejected: song-wide" in report.pass_line({"pass": 2, "rung": "bass-loose",
                                                      "result": {"sections_swapped": 0, "rejected": "song-wide x"}})


def test_passes_line_in_head(track, tmp_path):
    d = tmp_path / "work" / "refine"
    d.mkdir(parents=True)
    (d / "passes.jsonl").write_text('{"pass": 1, "rung": "consensus", "result": {"relabelled": 2}}\nnot json\n',
                                    encoding="utf-8")
    head = report.render_html(track, tmp_path).split("</header>")[0]
    assert "refine passes" in head and "1 consensus: relabelled 2" in head


def test_one_chord_reader_and_sound_error_still_render(track, tmp_path):
    t = copy.deepcopy(track)
    t["harmony"]["agreement"] = {"full": None, "root": None, "no": None, "segments": 3, "note": "one chord reader only"}
    for c in t["harmony"]["chords"]:
        c["agree"] = None
    t["sound"] = {"proxy": True, "error": "no drums stem"}
    page = report.render_html(t, tmp_path)
    assert "one reader only: every chord is unconfirmed" in page
    assert "Not measured: no drums stem" in page
    t.pop("sound")
    assert 'id="sound"' not in report.render_html(t, tmp_path)


def test_kick_window_picks_loudest_drop():
    secs = [{"id": "sec_01", "start": 0.0, "energy": 0.2, "transition_in": {"type": "start"}},
            {"id": "sec_02", "start": 30.0, "energy": 0.9, "label": "drop"},
            {"id": "sec_03", "start": 60.0, "energy": 1.0, "label": "chorus", "stems": {"drums": {"on": True}}},
            {"id": "sec_04", "start": 90.0, "energy": 0.95, "transition_in": {"type": "drop"}}]
    t = {"sections": secs, "sound": {"kick": {"measured_on": "drums + bass stems (the kick's low end was split off)"}}}
    w = listen.kick_window(t)
    assert w["section"] == "sec_04" and w["t0"] == 89.5 and w["drop"] and w["with_bass"]
    assert listen.kick_window({"sections": secs, "sound": {"proxy": True}}) is None
    t2 = {"sections": secs[:1] + secs[2:3], "sound": {"kick": {"measured_on": "drums stem"}}}
    assert listen.kick_window(t2)["section"] == "sec_03" and not listen.kick_window(t2)["drop"]


# ---------------------------------------------------------------- sound effects (kind "sfx")

SFX = config.ROOT / "out" / "gravel-footsteps"
SFX_KEYS = ["attack", "decay", "transient", "spectral_centroid", "noisy_vs_tonal", "rt60", "layered_sound",
            "recipe_match", "event_family", "bandit_split"]


def test_sfx_explain_entries_present():
    assert not [k for k in SFX_KEYS if k not in EXPLAIN]


def _sfx_event(i: int, fam: str, start: float, match: float) -> dict:
    return {"id": f"ev_{i:03d}", "start": start, "end": start + 0.15, "length_ms": 150.0, "peak_db": -12.0 - i,
            "attack_ms": 2.0, "decay_ms": 40.0, "rt60_proxy_s": 0.9 if fam == "B" else None, "centroid_hz": 3000.0,
            "flatness": 0.4, "bands": {"low": 0.05, "mid": 0.6, "high": 0.3, "air": 0.05},
            "transient_centroid_hz": 6000.0, "body_centroid_hz": 2000.0, "f0_hz": None,
            "character": ["noisy / broadband"], "recipe": "noise band-passed around 3.0 kHz; 2 ms attack",
            "recipe_params": {"tone_hz": None, "noise_center_hz": 3000.0, "noise_width_hz": 2400.0, "attack_s": 0.002,
                              "decay_s": 0.04, "length_s": 0.15},
            "recipe_match": match, "family": fam}


def _sfx_track(events: list[dict], split: dict | None = None) -> dict:
    fams: dict = {}
    for e in events:
        fams[e["family"]] = fams.get(e["family"], 0) + 1
    return {"kind": "sfx", "kind_evidence": {"kind": "sfx", "why": "fewer than 8 beats found", "beats": 2, "regularity": 0.2},
            "source": {"title": "test clip", "duration": 2.0}, "probe": {}, "mix": {"lufs": -20.0, "tuning_cents": 30.0},
            "rhythm": {"bpm": None, "meter": None, "beats_per_bar": 4, "beats": [], "downbeats": [], "tempo_map": []},
            "bars": [{"n": 1, "t0": 0.0, "t1": 2.0, "beats": 4}],
            "sections": [{"id": "sec_01", "bar0": 1, "bar1": 1, "start": 0.0, "end": 2.0, "label": "clip", "label_by": "sfx",
                          "pattern": "A", "energy": 1.0, "energy_db": None, "stems": {}, "transition_in": {"type": "start"},
                          "tonality": {"tonal": False}}],
            "harmony": {"key": {"name": "none (sound effect)", "tonic_pc": 0, "mode": "major", "confidence": 0.0,
                                "decided_by": "sfx", "histogram_top": []}, "chords": [], "readers": [],
                        "agreement": {"full": None, "root": None, "segments": 0}},
            "stems": {"model": None, "files": {}, "split": split}, "notes": {"bass": {}, "drums": {}, "melody": {}},
            "_notes": {"bass": [], "drums": [], "melody": []}, "readers": ["tools"],
            "events": {"events": events, "n": len(events), "detected": len(events), "capped": False, "families": fams,
                       "measured_on": "the whole clip"},
            "flags": [{"what": "recipes", "why": "1 of 3 events are not well matched", "priority": "low"}]}


def test_family_reps_pick_best_recipe_match():
    t = _sfx_track([_sfx_event(1, "A", 0.1, 0.5), _sfx_event(2, "A", 0.6, 0.9), _sfx_event(3, "B", 1.2, 0.3)])
    reps = listen.family_reps(t)
    assert reps["A"][0] == 1 and reps["A"][1]["id"] == "ev_002" and reps["B"][1]["id"] == "ev_003"
    t0, sec = listen._family_window(t["events"]["events"][0])
    assert t0 == pytest.approx(0.1 - listen.PAD_BEFORE_S) and sec == pytest.approx(0.15 + listen.PAD_BEFORE_S + listen.PAD_AFTER_S)


def test_sfx_page_renders_without_audio(tmp_path):
    t = _sfx_track([_sfx_event(1, "A", 0.1, 0.5), _sfx_event(2, "A", 0.6, 0.9), _sfx_event(3, "B", 1.2, 0.3)])
    page = report.render_html(t, tmp_path)
    for sid in ("listen", "timeline", "families", "mix", "remake", "words", "machine"):
        assert f'id="{sid}"' in page, sid
    for sid in ("map", "sections", "harmony", "rhythm"):
        assert f'id="{sid}"' not in page, sid
    assert "No audio rendered yet" in page and "1 one-off sound" in page
    assert 'id="fam-A"' in page and 'id="fam-B"' in page
    assert page.split('id="timeline"')[1].split("</section>")[0].count("<rect") == 3
    assert "tuning" not in page.split('<section id="mix">')[1].split("</section>")[0].lower()
    assert "1 of 3 events are not well matched" in page.split("</header>")[0]
    assert "<script" not in page.lower() and not EMOJI.search(page)
    body, words = page.split('<section id="words">')
    for tok, key in report.jargon_hits(report.visible_text(body)).items():
        assert f'id="g-{key}"' in words, tok
    empty = report.render_html(_sfx_track([]), tmp_path)
    assert "No separate sounds found" in empty


def test_sfx_listen_renders_family_pairs(tmp_path):
    import numpy as np
    import soundfile as sf
    sr = 44100
    rng = np.random.default_rng(0)
    y = np.zeros((2 * sr, 2), np.float32)
    for s in (0.1, 0.6, 1.2):
        i = int(s * sr)
        y[i:i + int(0.15 * sr)] = (0.4 * rng.standard_normal((int(0.15 * sr), 1)) *
                                   np.exp(-np.arange(int(0.15 * sr)) / 1500.0)[:, None]).astype(np.float32)
    (tmp_path / "work" / "bandit").mkdir(parents=True)
    sf.write(str(tmp_path / "work" / "master.wav"), y, sr, subtype="PCM_16")
    sf.write(str(tmp_path / "work" / "bandit" / "effects.wav"), y, sr, subtype="PCM_16")
    t = _sfx_track([_sfx_event(1, "A", 0.1, 0.5), _sfx_event(2, "A", 0.6, 0.9), _sfx_event(3, "B", 1.2, 0.3)],
                   split={"speech": {"share": 0.0}, "music": {"share": 0.0}, "effects": {"share": 1.0}})
    res = listen.render(t, tmp_path)
    assert not res.get("errors"), res.get("errors")
    for name in ("original", "split-effects", "family-A-original", "family-A-recipe", "family-B-original", "family-B-recipe"):
        assert (tmp_path / "listen" / f"{name}.mp3").stat().st_size > 500, name
    page = report.render_html(t, tmp_path, res)
    refs = re.findall(r'(?:src|href)="([^"#][^"]*)"', page)
    assert 'listen/family-A-recipe.mp3' in refs and not [r for r in refs if not (tmp_path / r).exists()]


def test_sfx_words_stay_off_song_pages(page):
    # attack / decay now belong on song pages too (every instrument's patch has them); these stay sfx-only
    for key in ("event_family", "bandit_split", "recipe_match"):
        assert f'id="g-{key}"' not in page, key


def test_gravel_footsteps_page():
    if not (SFX / "track.json").exists():
        pytest.skip("out/gravel-footsteps/track.json not on disk")
    t = read_json(SFX / "track.json")
    page = report.render_html(t, SFX)
    refs = re.findall(r'(?:src|href)="([^"#][^"]*)"', page)
    assert not [r for r in refs if not (SFX / r).exists()]
    ids = re.findall(r'id="([^"]+)"', page)
    assert len(ids) == len(set(ids))
    assert page.count('class="fam"') == len(t["events"]["families"])
    body, words = page.split('<section id="words">')
    assert not _unexplained(body, words, t)
    if (SFX / "listen" / "family-A-recipe.mp3").exists():
        assert 'src="listen/family-A-original.mp3"' in page and 'src="listen/family-A-recipe.mp3"' in page


# ---------------------------------------------------------------- what it's made of (instruments first)

INST_KEYS = ["hardstyle", "drum_kit", "instrument_sample", "synth_patch", "rebuild_match", "sfz_kit", "drive",
             "low_pass", "unison_detune", "envelope", "glide", "lead_synth", "screech", "riser", "sub_bass"]
ORDER = ("made", "layers", "sections", "listen", "mix", "rhythm", "harmony", "remake", "words", "machine")


def test_instrument_explain_entries_present():
    assert not [k for k in INST_KEYS if k not in EXPLAIN]


def _verdict(page: str) -> str:
    return report.visible_text(page.split('<p class="verdict">')[1].split("</p>")[0])


@pytest.mark.parametrize("slug", SLUGS)
def test_page_order_leads_with_the_instruments(slug):
    out = config.ROOT / "out" / slug
    if not (out / "track.json").exists():
        pytest.skip(f"out/{slug}/track.json not on disk")
    page = report.render_html(read_json(out / "track.json"), out)
    at = [page.index(f'id="{sid}"') for sid in ORDER]
    assert at == sorted(at), dict(zip(ORDER, at))
    man, _ = listen.instruments_manifest(out)
    if man:
        assert page.count('class="inst"') == len(man["instruments"])
        layers = page.split('<section id="layers">')[1].split("</section>")[0]
        for i in man["instruments"]:
            assert f'id="inst-{i["id"]}"' in page
            assert report.esc(report.inst_name(i)) in layers, i["id"]


def test_dragonborn_reads_as_what_it_is(dragon):
    t, out, page = dragon
    v = _verdict(page)
    assert "hardstyle" in v and "kick" in v and "drop" in v
    assert t["harmony"]["key"]["name"] not in v                      # no key in a hardstyle verdict
    harm = page.split('<section id="harmony">')[1].split("</section>")[0]
    assert "Folded away" in harm and "<details><summary>key and chord readings" in harm
    assert 'class="chip' not in page.split('<section id="sections">')[1].split("</section>")[0]
    assert "questions about notes and chords" in page.split("</header>")[0]
    assert "by what it does" in page                                 # breakdown / build read from the music


def test_band_track_keeps_its_theory(page, track):
    v = _verdict(page)
    assert "hardstyle" not in v and "guitar" in v and track["harmony"]["key"]["name"] in v
    harm = page.split('<section id="harmony">')[1].split("</section>")[0]
    assert "Folded away" not in harm
    assert 'class="chip' in page.split('<section id="sections">')[1].split("</section>")[0]


def test_instrument_cards_link_their_files(dragon):
    _, out, page = dragon
    man, _ = listen.instruments_manifest(out)
    if not man:
        pytest.skip("no instrument manifest for dragonborn")
    for i in man["instruments"]:
        card = page.split(f'id="inst-{i["id"]}"')[1].split('<div class="inst"')[0]
        smp = i["sample"]
        if (out / smp["sample"]).exists():
            assert f'src="{smp["sample"]}"' in card, i["id"]
        if smp.get("recreated") and i["recreation"].get("match") is not None:
            assert f'src="{smp["recreated"]}"' in card and "Built like this:" in card, i["id"]
        if i["recreation"].get("skipped"):
            assert "No synth rebuild" in card and "recreated.wav" not in card, i["id"]
    kick = page.split('id="inst-01-kick"')[1].split('<div class="inst"')[0]
    assert "a sine wave dropping from" in kick


def test_style_reading_needs_every_test():
    kick = {"role": "kick", "recreation": {"patch": {"type": "kick", "drive_db": 30.0}}}
    secs = [{"id": "a", "label": "intro"}, {"id": "b", "label": "drop"}, {"id": "c", "label": "breakdown"},
            {"id": "d", "label": "drop"}, {"id": "e", "label": "drop"}]
    t = {"rhythm": {"bpm": 150.0}, "sections": secs, "sound": {"kick_on_beat_share_in_loud_sections": 0.9}}
    style, ev = report.style_reading(t, [kick])
    assert style == "hardstyle" and "2 drops" in ev
    assert report.style_reading({**t, "rhythm": {"bpm": 128.0}}, [kick])[0] is None
    clean = {"role": "kick", "recreation": {"patch": {"type": "kick", "drive_db": 4.0}}}
    assert report.style_reading(t, [clean])[0] is None
    assert report.style_reading({**t, "sections": secs[:1]}, [kick])[0] is None
    band = [clean, {"role": "snare-clap"}, {"role": "guitar"}]
    assert report.style_reading({**t, "sections": secs[:1]}, band)[0] == "band arrangement"


def test_music_label_reads_builds_and_breakdowns():
    secs = [{"id": "s1", "label": "intro", "energy": 0.1}, {"id": "s2", "label": "drop", "energy": 1.0},
            {"id": "s3", "label": "verse", "energy": 0.1}, {"id": "s4", "label": "interlude", "energy": 0.5},
            {"id": "s5", "label": "drop", "energy": 1.0}, {"id": "s6", "label": "chorus", "energy": 0.8}]
    t = {"sections": secs}
    got = [report.music_label(t, k, set()) for k in range(len(secs))]
    assert got == [("intro", None), ("drop", None), ("breakdown", "verse"), ("build", "interlude"), ("drop", None),
                   ("chorus", None)]
    assert report.music_label(t, 2, {"s3"}) == ("breakdown", "verse")    # next is not a drop
    no_drops = {"sections": [dict(s, label="verse") for s in secs]}
    assert report.music_label(no_drops, 2, set()) == ("verse", None)      # a band track keeps its names


def test_built_words():
    kick = {"type": "kick", "pitch_start_hz": 186.0, "pitch_end_hz": 49.7, "sweep_ms": 35.0, "hold_ms": 10.0,
            "decay_ms": 300.0, "drive_db": 40.0, "lowpass_hz": 12000.0, "click_db": -12.0, "length_ms": 359}
    w = report.built_words(kick)
    assert w.startswith("a sine wave dropping from 186 to 50 Hz (G1) in 35 ms, pushed hard into distortion")
    assert "click on top" in w and "359 ms" in w
    assert report.built_words({**kick, "pitch_start_hz": 50.0, "pitch_end_hz": 117.0}).startswith("a sine wave rising")
    saw = {"type": "tonal", "f0_hz": 220.0, "note": "A3", "wave": 0, "wave_name": "saw", "voices": 7, "detune_cents": 25.0,
           "cutoff_hz": 16000.0, "attack_ms": 2.0, "decay_ms": 300.0, "sustain": 0.8, "release_ms": 50.0,
           "drive_db": 0.0, "glide_st": 0.0, "glide_ms": 30.0}
    w = report.built_words(saw)
    assert w.startswith("seven saw waves slightly out of tune") and "A3" in w and "low-pass" not in w
    snare = {"type": "snare", "body_hz": 200.0, "body_decay_ms": 80.0, "noise_hz": 3000.0, "noise_width_oct": 2.0,
             "noise_decay_ms": 150.0, "body_db": -6.0, "drive_db": 0.0}
    assert "drum tone" in report.built_words(snare) and "drum" not in report.built_words(snare, sfx=True)
    assert report.built_words({"type": "kick"}) == "" and report.built_words({"type": "nope"}) == ""


def test_instrument_window():
    assert listen.instrument_window({"sample": {"best_hit_at_s": 10.0, "length_ms": 359}}) == (9.0, 3.0)
    assert listen.instrument_window({"sample": {"best_hit_at_s": 0.4, "length_ms": 6442}}) == (0.0, 8.442)
    assert listen.instrument_window({"sample": {}, "where": {"first": 5.0}}) == (4.0, 3.0)
    assert listen.instrument_window({"sample": {}}) is None


def test_listen_renders_instrument_clips_and_page_plays_them(tmp_path):
    import json
    import numpy as np
    import soundfile as sf
    sr = 44100
    y = (0.3 * np.sin(2 * np.pi * 55 * np.arange(4 * sr) / sr)).astype(np.float32)
    (tmp_path / "work").mkdir()
    sf.write(str(tmp_path / "work" / "master.wav"), y, sr, subtype="PCM_16")
    d = tmp_path / "remake" / "instruments" / "01-kick"
    d.mkdir(parents=True)
    sf.write(str(d / "sample.wav"), y[:sr // 3], sr, subtype="PCM_16")
    inst = {"id": "01-kick", "role": "kick", "label": "kick~", "stem": "drums", "hits": 8, "why": "test",
            "where": {"sections": [{"id": "sec_01", "label": "intro", "hits": 8}], "first": 0.5, "last": 3.5,
                      "spans": [[0.5, 3.5]], "n_spans": 1},
            "recreation": {"skipped": "test"}, "sample": {"sample": "remake/instruments/01-kick/sample.wav",
                                                          "best_hit_at_s": 1.5, "length_ms": 333.0}}
    (tmp_path / "remake" / "instruments" / "instruments.json").write_text(
        json.dumps({"version": 1, "kind": "song", "instruments": [inst], "dropped": []}), encoding="utf-8")
    res = listen.render({"kind": "song", "sections": []}, tmp_path)
    assert res.get("inst-01-kick") == "listen/inst-01-kick.mp3", res
    assert (tmp_path / "listen" / "inst-01-kick.mp3").stat().st_size > 500
    t = _sfx_track([_sfx_event(1, "A", 0.1, 0.5)])
    page = report.render_html(t, tmp_path, res)
    card = page.split('id="inst-01-kick"')[1]
    assert 'src="listen/inst-01-kick.mp3"' in card and 'src="remake/instruments/01-kick/sample.wav"' in card
    assert not [r for r in re.findall(r'(?:src|href)="([^"#][^"]*)"', page) if not (tmp_path / r).exists()]


def test_page_without_manifest_uses_the_track_summary(track, tmp_path):
    if not (track.get("instruments") or {}).get("list"):
        pytest.skip("crazy-rainbow track.json has no instruments block")
    page = report.render_html(track, tmp_path)
    assert page.count('class="inst"') == len(track["instruments"]["list"])
    assert not [r for r in re.findall(r'(?:src|href)="([^"#][^"]*)"', page) if not (tmp_path / r).exists()]
    t = copy.deepcopy(track)
    t.pop("instruments")
    bare = report.render_html(t, tmp_path)
    assert "None listed" in bare and 'id="layers"' in bare and "stem</text>" in bare
