"""AUDIO.md writer + validator: a written package passes check(), and check() catches each kind of damage."""

from __future__ import annotations

import copy
import json
import shutil
import tempfile
from pathlib import Path

import pytest

from rea_audio import audiomd
from rea_audio.util import read_json

REPO = Path(__file__).resolve().parents[1]
REAL = REPO / "out" / "crazy-rainbow"
TMP_ROOT = Path("D:/cache/tmp")


def _tmpdir(tmp_path_factory) -> Path:
    """Scratch space on D: (C: is full); pytest's own tmp only when D: is not plugged in."""
    if TMP_ROOT.is_dir():
        return Path(tempfile.mkdtemp(prefix="rea-audio-audiomd-", dir=TMP_ROOT))
    return tmp_path_factory.mktemp("audiomd")


def synth_track() -> dict:
    """A 16-second, 120 BPM, 4/4 song: 8 bars, two 4-bar sections, C G Am F twice."""
    bars = [{"n": i + 1, "t0": i * 2.0, "t1": (i + 1) * 2.0, "beats": 4} for i in range(8)]
    labels = [("C", "C:maj", 0, "maj", "I"), ("G", "G:maj", 7, "maj", "V"), ("Am", "A:min", 9, "min", "vi"), ("F", "F:maj", 5, "maj", "IV")]
    chords = []
    for i in range(8):
        lab, harte, pc, q, rom = labels[i % 4]
        chords.append({"t0": i * 2.0, "t1": (i + 1) * 2.0, "bar": i + 1, "label": lab, "harte": harte, "root_pc": pc,
                       "quality": q, "bass_pc": pc, "roman": rom, "by": "sheetsage2",
                       "template_top": [{"label": lab, "cos": 0.9}, {"label": "x", "cos": 0.7}], "agree": "full"})
    stems = {"drums": {"db": -2.0, "on": True}, "bass": {"db": -3.0, "on": True}, "vocals": {"db": -40.0, "on": False}}

    def sec(n, a, b, b0, b1, pat, lab, tr):
        return {"id": f"sec_{n:02d}", "bar0": b0, "bar1": b1, "start": a, "end": b, "label": lab, "label_by": "sheetsage2",
                "pattern": pat, "pattern_sim": None, "energy_db": -10.0 - n, "energy": float(n - 1), "stems": stems,
                "transition_in": tr, "tonality": {"chordness": 0.8, "key_strength": 0.8, "tonal": True},
                "chords": ["C", "G", "Am", "F"], "romans": ["I", "V", "vi", "IV"]}

    return {
        "schema": "rea_audio.track.v1", "kind": "song",
        "source": {"filename": "synth.wav", "title": "synth", "sha256_head": "0" * 64, "duration": 16.0, "sr": 44100, "channels": 2},
        "probe": {"container": "wav", "codec": "pcm_s16le", "lossy": False, "orig_sample_rate": 44100, "orig_channels": 2},
        "mix": {"lufs": -12.0, "lra": 6.0, "true_peak_dbtp": -1.0, "crest_db": 14.0, "stereo": {"corr": 0.8, "width": 0.3, "mono": False},
                "bands": [{"band": "bass", "hz": [60, 250], "level_db": -5.0, "width": 0.2, "corr": 0.9}], "tuning_cents": 0.0},
        "rhythm": {"bpm": 120.0, "meter": "4/4", "beats_per_bar": 4, "pickup_beats": 0, "irregular_bars": [],
                   "tempo_stability": "steady", "tempo_drift": 0.0, "alt_tempo": None,
                   "tempo_map": [{"bar": b["n"], "t": b["t0"], "bpm": 120.0} for b in bars],
                   "beats": [i * 0.5 for i in range(32)], "downbeats": [b["t0"] for b in bars],
                   "feel": {"offbeat_position": 0.5, "feel": "straight", "groove_ms": 5.0, "resolution_ms": 5.8}},
        "bars": bars,
        "sections": [sec(1, 0.0, 8.0, 1, 4, "A", "verse", {"type": "start"}),
                     sec(2, 8.0, 16.0, 5, 8, "A", "chorus", {"type": "lift", "jump_db": 3.0, "drums_in": False, "drums_out": False})],
        "form": "V-C",
        "harmony": {"key": {"tonic": "C", "tonic_pc": 0, "mode": "major", "name": "C major", "confidence": 0.85, "decided_by": "agree",
                            "histogram_top": [{"name": "C major", "score": 0.9}], "sheetsage2": "C major", "relation": "same"},
                    "chords": chords, "agreement": {"full": 1.0, "root": 1.0, "segments": 8}, "tonal_share": 1.0,
                    "readers": ["sheetsage2", "chroma-template"]},
        "stems": {"model": "htdemucs_6s", "files": {k: f"work/stems/{k}.wav" for k in stems},
                  "presence": {"drums": {"share_db": -5.0, "bars_on": 1.0}, "bass": {"share_db": -6.0, "bars_on": 1.0},
                               "vocals": {"share_db": -50.0, "bars_on": 0.0}},
                  "per_bar_db": {"drums": [-2.0] * 8, "bass": [-3.0] * 8, "vocals": [-60.0] * 8}},
        "mix_per_bar_db": [-10.0] * 8,
        "notes": {"bass": {"n": 2, "by": "basic-pitch", "range": [36, 43], "root_agreement": 0.9}},
        "_notes": {"bass": [{"pitch": 36, "start": 0.0, "end": 1.0, "vel": 90}, {"pitch": 43, "start": 8.0, "end": 9.0, "vel": 90}]},
        "readers": ["tools"], "flags": [],
        "sound": {"proxy": True,
                  "kick": {"attack_ms": 2.0, "length_ms": 600.0, "start_hz": 130.0, "tail_hz": 65.4, "tail_note": "C2",
                           "sweep_ms": 50.0, "distortion": 0.2, "character": "heavily distorted", "long_tail": True,
                           "tail_in_key": "fifth", "n_kicks": 32, "measured_on": "drums stem"},
                  "reverse_bass": {"detected": True, "share": 0.8, "rise_db": 6.0}, "kick_on_beat_share": 0.97,
                  "sidechain": {"depth_db": 6.5, "dip_at_beat_fraction": 0.06, "pumping": True,
                                "profile_db": [-1.0, -6.5, -5.0, -3.0, -2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5]},
                  "lead_synth": {"class": "saw-like (all harmonics)", "f0_hz": 261.6, "even_odd_ratio": 1.0,
                                 "harmonic_richness": 2.0, "smear": 0.2, "section": "sec_02"}},
    }


@pytest.fixture
def pkg(tmp_path_factory):
    d = _tmpdir(tmp_path_factory) / "synth-song"
    d.mkdir(parents=True)
    t = synth_track()
    (d / "track.json").write_text(json.dumps(t), encoding="utf-8")
    audiomd.write(t, d)
    yield d
    shutil.rmtree(d.parent if d.parent.parent == TMP_ROOT else d, ignore_errors=True)


def _edit(p: Path, old: str, new: str) -> None:
    text = p.read_text(encoding="utf-8")
    assert old in text, f"{old!r} not in {p.name}"
    p.write_text(text.replace(old, new, 1), encoding="utf-8")


def _has(errs: list[str], *words: str) -> bool:
    return any(all(w in e for w in words) for e in errs)


# ------------------------------------------------------------------ a clean package ----------------------------------

def test_synthetic_package_is_valid(pkg):
    assert audiomd.check(pkg) == []
    got = audiomd.read(pkg)
    assert got["card"]["sections"] == 2 and len(got["form"]) == 2 and set(got["sections"]) == {1, 2}
    assert got["card"]["key~"]["name"] == "C major" and got["card"]["tracks"]["chords"] == "audio/chords.lab"
    assert got["form"][0]["chords~"] == "C G Am F"
    assert got["form"][1]["transition"] == "lift +3.0dB" and got["form"][1]["pattern"] == "A"


def test_card_is_small_and_marks_inference(pkg):
    text = (pkg / "AUDIO.md").read_text(encoding="utf-8")
    card = text[4:].partition("\n---\n")[0]
    from rea_audio.util import tokens
    assert tokens(card) <= audiomd.CARD_MAX_TOKENS
    assert "key~:" in card and "form~:" in card


def test_rewrite_with_fewer_sections_leaves_no_stale_files(pkg):
    t = synth_track()
    t["sections"] = [dict(t["sections"][0], end=16.0, bar1=8)]
    audiomd.write(t, pkg)
    assert not (pkg / "audio" / "sections" / "02.md").exists()
    assert audiomd.check(pkg) == []


def test_compress():
    assert audiomd.compress(["G", "C", "D", "G", "C", "D", "Em"]) == "(G C D)x2 Em"
    assert audiomd.compress(["G", "G", "G"]) == "G x3"
    assert audiomd.compress(["G", "C", "G", "C"], ["I", "IV", "I", "IV"]) == "(I IV)x2"


# ------------------------------------------------------------------ newer track.json fields ---------------------------

def _rewrite(pkg: Path, t: dict) -> None:
    audiomd.write(t, pkg)
    assert audiomd.check(pkg) == []


def test_sound_design_file_is_written_and_mapped(pkg):
    p = pkg / "audio" / "sound-design.md"
    assert p.is_file()
    assert any(e["path"] == "audio/sound-design.md" for e in audiomd.read(pkg)["map"])
    fm, body = audiomd.read_file(p)
    assert fm["part"] == "sound-design"
    assert "proxy" in body and "| attack | 2.0 ms |" in body and "130.0 Hz" in body and "65.4 Hz (C2)" in body
    # the tail is re-placed against the CURRENT key (C major: C2 = root), and the stale stored reading is named
    assert "the home note of C major~" in body and "stored reading said `fifth`" in body
    assert "**Detected**" in body and "Pumping: **yes**" in body and "beat |" in body and "saw-like" in body
    entry = (pkg / "AUDIO.md").read_text(encoding="utf-8")
    assert "**Kick** (measured, proxy): long (600 ms), sweeps 130->65 Hz in 50 ms, tail on C2" in entry
    assert "probably in C major~" in entry


@pytest.mark.parametrize("sound", [None, {"proxy": True, "error": "stems missing"}, {"proxy": True}])
def test_sound_missing_or_failed(pkg, sound):
    t = synth_track()
    if sound is None:
        del t["sound"]
    else:
        t["sound"] = sound
    _rewrite(pkg, t)
    body = audiomd.read_file(pkg / "audio" / "sound-design.md")[1]
    assert "Not measured" in body
    assert ("stems missing" in body) == bool(sound and sound.get("error"))


def test_one_chord_reader_only(pkg):
    t = synth_track()
    t["harmony"]["agreement"] = {"full": None, "root": None, "no": None, "segments": 8, "note": "one chord reader only"}
    for c in t["harmony"]["chords"]:
        c["agree"] = None
    _rewrite(pkg, t)
    assert "one chord reader only" in audiomd.read_file(pkg / "audio" / "harmony.md")[1]
    sec = audiomd.read_file(pkg / "audio" / "sections" / "01.md")[1]
    assert "| sheetsage2 | - |" in sec and "None" not in sec
    assert "only one chord reader ran" in (pkg / "AUDIO.md").read_text(encoding="utf-8")


def test_key_readers_and_label_provenance(pkg):
    t = synth_track()
    t["harmony"]["key"].update({"chords_reader": {"name": "A minor", "home_chord_share": 0.4,
                                                  "tells": {"first": "Am", "last": "C", "most held": "Am"}, "relation": "relative"},
                                "chords_in_key_share": 0.9, "tool_pick_before_chords": "A minor",
                                "decided_by": "chords (home chord + chord tones)"})
    t["sections"][1].update({"label": "drop", "label_by": "rule: loud, bass-led, no vocals, entered by a drop",
                             "model_label": "chorus"})
    t["flags"] = [{"what": "review", "why": "2 review item(s) answered 'unsure'", "priority": "medium"},
                  {"what": "key", "why": "readers disagree", "priority": "high"}]
    _rewrite(pkg, t)
    harmony = audiomd.read_file(pkg / "audio" / "harmony.md")[1]
    assert "| note histogram |" in harmony and "| SheetSage2 |" in harmony and "| chords |" in harmony
    assert "A minor; its home chord holds 40%" in harmony and "the tools first picked A minor" in harmony
    got = audiomd.read(pkg)
    assert got["form"][1]["form~"] == "drop (rule; model said chorus)"
    assert got["card"]["open_questions"] == 2
    sec = audiomd.read_file(pkg / "audio" / "sections" / "02.md")[1]
    assert "Named by rule: loud, bass-led, no vocals, entered by a drop; model said chorus." in sec
    entry = (pkg / "AUDIO.md").read_text(encoding="utf-8")
    assert "readers disagree: histogram C major, SheetSage2 C major, chords A minor" in entry


def test_refine_passes_block(pkg):
    assert "## Passes" not in (pkg / "AUDIO.md").read_text(encoding="utf-8")
    d = pkg / "work" / "refine"
    d.mkdir(parents=True)
    rows = [{"pass": 1, "rung": "consensus", "result": {"relabelled": 2}, "before": {"chord_full": 0.5, "flags": 2},
             "after": {"chord_full": 0.6, "flags": 2}, "remaining": ["bass-loose"]}]
    (d / "passes.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n", encoding="utf-8")
    _rewrite(pkg, synth_track())
    entry = (pkg / "AUDIO.md").read_text(encoding="utf-8")
    assert "- pass 1 `consensus`: relabelled 2 (chords both readers name 50% -> 60%)" in entry
    assert "Still untried: bass-loose." in entry


# ------------------------------------------------------------------ check catches damage -----------------------------

def test_missing_section_file(pkg):
    (pkg / "audio" / "sections" / "02.md").unlink()
    assert _has(audiomd.check(pkg), "sections/02.md missing")


def test_gap_between_sections(pkg):
    _edit(pkg / "audio" / "form.md", "#02 8.00-16.00", "#02 9.00-16.00")
    assert _has(audiomd.check(pkg), "#02", "gap")


def test_overlapping_sections(pkg):
    _edit(pkg / "audio" / "form.md", "#01 0.00-8.00", "#01 0.00-9.00")
    assert _has(audiomd.check(pkg), "#02", "overlap")


def test_last_section_short_of_the_end(pkg):
    _edit(pkg / "audio" / "form.md", "#02 8.00-16.00", "#02 8.00-14.00")
    assert _has(audiomd.check(pkg), "last section ends")


def test_form_line_count_vs_card(pkg):
    p = pkg / "audio" / "form.md"
    text = p.read_text(encoding="utf-8")
    p.write_text("\n".join(ln for ln in text.splitlines() if not ln.startswith("#02 ")) + "\n", encoding="utf-8")
    errs = audiomd.check(pkg)
    assert _has(errs, "says 2 sections", "has 1 lines")
    assert _has(errs, "sections/02.md", "no form line")


def test_section_file_time_differs(pkg):
    _edit(pkg / "audio" / "sections" / "02.md", "- 8.0\n", "- 10.0\n")
    assert _has(audiomd.check(pkg), "sections/02.md", "differs")


def test_chord_outside_the_song(pkg):
    p = pkg / "audio" / "chords.lab"
    p.write_text(p.read_text(encoding="utf-8") + "15.000\t30.000\tC:maj\n", encoding="utf-8")
    assert _has(audiomd.check(pkg), "chords.lab", "outside the song")


def test_bad_sidecar_header(pkg):
    _edit(pkg / "audio" / "beats.csv", "time,bar,beat,downbeat", "t,bar,beat")
    assert _has(audiomd.check(pkg), "beats.csv", "header")


def test_missing_sidecar(pkg):
    (pkg / "audio" / "tempo.csv").unlink()
    errs = audiomd.check(pkg)
    assert _has(errs, "tempo.csv missing")
    assert _has(errs, "tracks.tempo")


def test_unlisted_file_in_audio(pkg):
    (pkg / "audio" / "extra.md").write_text("---\naudiomd: 1\npart: extra\ntokens: 2\n---\n\nhello\n", encoding="utf-8")
    assert _has(audiomd.check(pkg), "map does not list audio/extra.md")


def test_map_lists_a_missing_file(pkg):
    _edit(pkg / "AUDIO.md", "```audiomd-map\n", "```audiomd-map\naudio/ghost.md | 10 | not there\n")
    assert _has(audiomd.check(pkg), "audio/ghost.md", "does not exist")


def test_card_field_missing(pkg):
    p = pkg / "AUDIO.md"
    text = p.read_text(encoding="utf-8")
    p.write_text("\n".join(ln for ln in text.splitlines() if not ln.startswith("form~:")) + "\n", encoding="utf-8")
    assert _has(audiomd.check(pkg), "card field form~ missing")


def test_token_count_missing_or_stale(pkg):
    p = pkg / "audio" / "harmony.md"
    text = p.read_text(encoding="utf-8")
    import re
    p.write_text(re.sub(r"\ntokens: \d+\n", "\n", text, count=1), encoding="utf-8")
    assert _has(audiomd.check(pkg), "harmony.md", "no token count")
    p = pkg / "audio" / "rhythm.md"
    p.write_text(re.sub(r"\ntokens: \d+\n", "\ntokens: 5000\n", p.read_text(encoding="utf-8"), count=1), encoding="utf-8")
    assert _has(audiomd.check(pkg), "rhythm.md", "says 5000 tokens")


# ------------------------------------------------------------------ the real analysis --------------------------------

@pytest.mark.skipif(not (REAL / "track.json").is_file(), reason="out/crazy-rainbow not available (D: unplugged?)")
def test_real_track_package(tmp_path_factory):
    d = _tmpdir(tmp_path_factory) / "crazy-rainbow"
    try:
        d.mkdir(parents=True)
        shutil.copy2(REAL / "track.json", d / "track.json")
        if (REAL / "remake").is_dir():
            shutil.copytree(REAL / "remake", d / "remake")
        t = read_json(d / "track.json")
        res = audiomd.write(copy.deepcopy(t), d)
        assert res["entry"] == "AUDIO.md"
        assert audiomd.check(d) == []
        pkg = audiomd.read(d)
        assert pkg["card"]["sections"] == len(t["sections"]) == len(pkg["form"])
        assert len((d / "audio" / "chords.lab").read_text(encoding="utf-8").splitlines()) == len(t["harmony"]["chords"])
        # corrupt the copy: drop a section line in the middle -> count, gap and orphan-file errors
        p = d / "audio" / "form.md"
        p.write_text("\n".join(ln for ln in p.read_text(encoding="utf-8").splitlines() if not ln.startswith("#05 ")) + "\n",
                     encoding="utf-8")
        errs = audiomd.check(d)
        assert _has(errs, f"has {len(t['sections']) - 1} lines") and _has(errs, "gap") and _has(errs, "sections/05.md", "no form line")
    finally:
        shutil.rmtree(d.parent if d.parent.parent == TMP_ROOT else d, ignore_errors=True)


# ------------------------------------------------------------------ sfx: the events spine -----------------------------

REAL_SFX = REPO / "out" / "gravel-footsteps"


def synth_sfx() -> dict:
    """A 2-second foley clip: three alike clicks (family A) and one darker thump (family B); BandIt split."""
    def ev(i, a, b, fam, cen, match, words):
        return {"id": f"ev_{i:03d}", "start": a, "end": b, "length_ms": round((b - a) * 1000), "peak_db": -10.0 - i,
                "attack_ms": 2.0, "decay_ms": 40.0, "rt60_proxy_s": 0.3, "centroid_hz": cen, "flatness": 0.4,
                "bands": {"low": 0.05, "mid": 0.45, "high": 0.4, "air": 0.1}, "transient_centroid_hz": cen * 1.2,
                "body_centroid_hz": cen * 0.9, "f0_hz": None, "character": words,
                "recipe": f"noise band-passed around {cen / 1000:.1f} kHz; 2 ms attack, 40 ms decay to -20 dB",
                "recipe_params": {"tone_hz": None, "noise_center_hz": cen, "noise_width_hz": cen * 0.8, "attack_s": 0.002,
                                  "decay_s": 0.04, "length_s": b - a},
                "recipe_match": match, "family": fam}

    evs = [ev(1, 0.1, 0.2, "A", 4500.0, 0.85, ["bright", "noisy / broadband"]),
           ev(2, 0.6, 0.7, "A", 4600.0, 0.90, ["bright", "noisy / broadband"]),
           ev(3, 1.0, 1.4, "B", 300.0, 0.60, ["low thump", "mixed tone + noise"]),
           ev(4, 1.5, 1.6, "A", 4400.0, 0.80, ["bright", "noisy / broadband"])]
    return {
        "schema": "rea_audio.track.v1", "kind": "sfx",
        "kind_evidence": {"kind": "sfx", "why": "shorter than 15 s", "beats": 2, "regularity": 0.0},
        "source": {"filename": "steps.wav", "title": "steps", "sha256_head": "0" * 64, "duration": 2.0, "sr": 44100, "channels": 1},
        "probe": {"container": "wav", "codec": "pcm_s16le", "lossy": False, "orig_sample_rate": 44100, "orig_channels": 1},
        "mix": {"lufs": -24.0, "lra": 5.0, "true_peak_dbtp": -3.0, "crest_db": 25.0, "stereo": {"corr": 1.0, "width": 0.0, "mono": True}},
        "rhythm": {"bpm": None, "meter": None, "beats_per_bar": 4, "beats": [], "downbeats": [], "tempo_map": [],
                   "tempo_stability": "none"},
        "bars": [{"n": 1, "t0": 0.0, "t1": 2.0, "beats": 4}],
        "sections": [{"id": "sec_01", "bar0": 1, "bar1": 1, "start": 0.0, "end": 2.0, "label": "clip", "label_by": "sfx",
                      "pattern": "A", "pattern_sim": None, "energy": 1.0, "energy_db": None, "stems": {},
                      "transition_in": {"type": "start"}, "tonality": {"tonal": False}, "chords": [], "romans": []}],
        "form": "clip",
        "harmony": {"key": {"name": "none (sound effect)", "tonic_pc": 0, "mode": "major", "confidence": 0.0},
                    "chords": [], "readers": [], "agreement": {"full": None, "root": None, "no": None, "segments": 0}},
        "stems": {"model": "bandit-v2 (speech/music/effects)", "files": {k: f"work/bandit/{k}.wav" for k in ("speech", "music", "effects")},
                  "presence": {}, "per_bar_db": {}, "split": {"speech": {"share": 0.0}, "music": {"share": 0.1}, "effects": {"share": 0.9}}},
        "mix_per_bar_db": [],
        "events": {"events": evs, "n": 4, "detected": 4, "capped": False, "families": {"A": 3, "B": 1}, "measured_on": "the whole clip"},
        "notes": {"bass": {}, "drums": {}, "melody": {}}, "_notes": {"bass": [], "drums": [], "melody": []},
        "readers": ["tools"],
        "flags": [{"what": "kind", "why": "treated as a sound effect / foley clip: shorter than 15 s", "priority": "low"}],
    }


@pytest.fixture
def sfx(tmp_path_factory):
    d = _tmpdir(tmp_path_factory) / "synth-sfx"
    d.mkdir(parents=True)
    t = synth_sfx()
    (d / "track.json").write_text(json.dumps(t), encoding="utf-8")
    audiomd.write(t, d)
    yield d
    shutil.rmtree(d.parent if d.parent.parent == TMP_ROOT else d, ignore_errors=True)


def test_sfx_package_is_valid(sfx):
    assert audiomd.check(sfx) == []
    got = audiomd.read(sfx)
    card = got["card"]
    assert card["kind"] == "sfx" and card["events"] == 4 and card["families"] == 2
    assert not {"tempo", "key~", "bars", "form~", "sections"} & set(card)
    assert [e["id"] for e in got["events"]] == ["ev_001", "ev_002", "ev_003", "ev_004"]
    assert got["events"][0]["family"] == "A" and got["events"][0]["match"] == "0.85"
    # per-event files only for each family's representative (best recipe match): ev_002 for A, ev_003 for B
    assert sorted(p.name for p in (sfx / "audio" / "events").glob("*.md")) == ["ev_002.md", "ev_003.md"]
    assert got["events"][1]["detail"] == "audio/events/ev_002.md" and "detail" not in got["events"][0]
    # no song parts in an sfx package
    assert not (sfx / "audio" / "form.md").exists() and not (sfx / "audio" / "sections").exists()
    assert not (sfx / "audio" / "chords.lab").exists()


def test_sfx_overview_reads_as_a_sound(sfx):
    entry = (sfx / "AUDIO.md").read_text(encoding="utf-8")
    assert "2 s sound-effect / foley clip: 4 events in 2 families (family A is heard 3 times)" in entry
    assert "speech 0%, music 10%, effects 90% of the clip's energy" in entry
    assert "**Kind**: a sound effect, not a song (measured: shorter than 15 s" in entry
    assert "probably in" not in entry and "BPM" not in entry
    fam = audiomd.read_file(sfx / "audio" / "families.md")[1]
    assert "## Family A: 3 events" in fam and "## Family B: 1 event, heard once" in fam
    assert "**Repeats at**: 0.10, 0.60, 1.50 s" in fam
    ev = audiomd.read_file(sfx / "audio" / "events" / "ev_003.md")[1]
    assert "## Measured" in ev and "## Inferred (~)" in ev and '"noise_center_hz": 300.0' in ev


def test_sfx_rewrite_to_a_song_leaves_no_event_files(sfx):
    audiomd.write(synth_track(), sfx)
    assert not (sfx / "audio" / "events.md").exists() and not (sfx / "audio" / "events").exists()


def _drop_line(p: Path, prefix: str) -> None:
    p.write_text("\n".join(ln for ln in p.read_text(encoding="utf-8").splitlines() if not ln.startswith(prefix)) + "\n",
                 encoding="utf-8")


def test_sfx_events_line_dropped(sfx):
    _drop_line(sfx / "audio" / "events.md", "ev_004 ")
    errs = audiomd.check(sfx)
    assert _has(errs, "says 4 events", "has 3 lines")
    assert _has(errs, "families.md", "differ")


def test_sfx_representative_line_dropped(sfx):
    _drop_line(sfx / "audio" / "events.md", "ev_003 ")
    errs = audiomd.check(sfx)
    assert _has(errs, "events/ev_003.md", "no line")
    assert _has(errs, "says 2 families", "has 1")


@pytest.mark.parametrize("old,new,words", [
    ("ev_002 0.600-0.700", "ev_002 0.600-2.900", ("ev_002", "outside the clip")),
    ("ev_002 0.600-0.700", "ev_002 0.600-0.500", ("ev_002", "ends before it starts")),
    ("ev_004 1.500-1.600", "ev_004 0.050-0.090", ("ev_004", "out of time order")),
    ("ev_004 1.500-1.600", "ev_001 1.500-1.600", ("ev_001", "appears twice")),
    ("detail audio/events/ev_002.md", "detail audio/events/ev_999.md", ("ev_999.md", "does not exist")),
    ("ev_002 0.600-0.700 | length", "ev_002 0.600-0.700 |length", ("not an event line",)),
])
def test_sfx_events_md_damage(sfx, old, new, words):
    _edit(sfx / "audio" / "events.md", old, new)
    assert _has(audiomd.check(sfx), *words)


def test_sfx_event_file_time_differs(sfx):
    _edit(sfx / "audio" / "events" / "ev_003.md", "- 1.4\n", "- 1.9\n")
    assert _has(audiomd.check(sfx), "events/ev_003.md", "differs")


def test_sfx_card_fields(sfx):
    _drop_line(sfx / "AUDIO.md", "families:")
    assert _has(audiomd.check(sfx), "card field families missing")
    _edit(sfx / "AUDIO.md", "events: 4", "events: 5")
    assert _has(audiomd.check(sfx), "says 5 events")


def test_sfx_unlisted_file(sfx):
    (sfx / "audio" / "events" / "ev_001.md").write_text("---\naudiomd: 1\npart: event\ntokens: 2\n---\n\nhi\n", encoding="utf-8")
    errs = audiomd.check(sfx)
    assert not _has(errs, "map does not list")  # the map's audio/events/*.md glob covers it
    assert _has(errs, "events/ev_001.md", "no line")


@pytest.mark.skipif(not (REAL_SFX / "track.json").is_file(), reason="out/gravel-footsteps not available (D: unplugged?)")
def test_real_sfx_package(tmp_path_factory):
    d = _tmpdir(tmp_path_factory) / "gravel-footsteps"
    try:
        d.mkdir(parents=True)
        shutil.copy2(REAL_SFX / "track.json", d / "track.json")
        t = read_json(d / "track.json")
        audiomd.write(copy.deepcopy(t), d)
        assert audiomd.check(d) == []
        pkg = audiomd.read(d)
        assert pkg["card"]["events"] == len(t["events"]["events"]) == len(pkg["events"])
        assert pkg["card"]["families"] == len(t["events"]["families"])
        assert len(list((d / "audio" / "events").glob("*.md"))) == len(t["events"]["families"])
    finally:
        shutil.rmtree(d.parent if d.parent.parent == TMP_ROOT else d, ignore_errors=True)


# ------------------------------------------------------------------ instruments, kit, LMMS: what it is made of -------

def _add_instruments(d: Path, kind: str = "song") -> dict:
    """A tiny instrument lab output (as rea_audio.instruments.write leaves it) + a DAW kit + an LMMS project."""
    inst = d / "remake" / "instruments"

    def one(n, role, label, stem, hits, key, pitch=None, skipped=None):
        iid = f"{n:02d}-{role.replace('/', '-').replace(' ', '-')}"
        base = f"remake/instruments/{iid}"
        (inst / iid).mkdir(parents=True, exist_ok=True)
        for f in ("sample.wav", "best_hit.wav") + (() if skipped else ("recreated.wav",)):
            (inst / iid / f).write_bytes(b"RIFF0000WAVE")
        rc = {"skipped": skipped} if skipped else {
            "patch": {"type": "kick" if role == "kick" else "tonal"}, "match": 0.9 if role == "kick" else 0.5,
            "how_to": "One sine oscillator, pitch falling 300 -> 52 Hz in 45 ms." if role == "kick" else "Saw wave, 7 voices."}
        if not skipped:
            (inst / iid / "patch.json").write_text(json.dumps({"instrument": iid, "type": rc["patch"]["type"], "match": rc["match"],
                                                               "how_to": rc["how_to"]}), encoding="utf-8")
        return {"id": iid, "role": role, "label": label, "stem": stem, "measured_on": f"{stem} stem",
                "why": f"{hits} hits measured on {stem}", "hits": hits,
                "where": {"sections": [{"id": "sec_02", "label": "chorus", "hits": hits - 1}, {"id": "sec_01", "label": "verse", "hits": 1}],
                          "spans": [[0.0, 15.0]], "n_spans": 1, "first": 0.0, "last": 15.0},
                "pitch": {"hz": 52.0, "note": "G#1", "midi": 32} if pitch else None,
                "sample": {"sample": f"{base}/sample.wav", "best_hit": f"{base}/best_hit.wav", "recreated": f"{base}/recreated.wav",
                           "patch": f"{base}/patch.json", "from": "median of 8 aligned hits", "stacked": 8, "length_ms": 220.0, "rms_db": -9.0},
                "recreation": rc, "sfz_key": key}

    insts = [one(1, "kick", "kick~", "drums", 16, 36, pitch=True),
             one(2, "screech", "distorted moving lead (screech)~", "other" if kind == "song" else "clip", 8, 60),
             one(3, "vocal", "vocal~", "vocals" if kind == "song" else "clip", 5, 61, skipped="a voice is not a synth patch: use the sample")]
    man = {"version": 1, "kind": kind, "sources": {}, "stems": sorted({i["stem"] for i in insts}), "n": len(insts),
           "instruments": insts, "dropped": [{"stem": "drums", "role": "tom", "hits": 3, "why": "over the cap"}],
           "seconds": 1.0, "fit_seconds": 0.5, "dir": "remake/instruments"}
    (inst / "instruments.json").write_text(json.dumps(man), encoding="utf-8")
    (inst / "kit.sfz").write_text("<control> default_path=./\n" + "".join(
        f"// {i['id']}\n<region> sample={i['id']}/sample.wav key={i['sfz_key']}\n" for i in insts), encoding="utf-8")
    kit = d / "remake" / "kit"
    kit.mkdir(parents=True, exist_ok=True)
    for f in ("00-original.wav", "full.mid"):
        (kit / f).write_bytes(b"x")
    (kit / "README.txt").write_text("rea-audio remake kit\n\nFiles:\n  00-original.wav\n  full.mid\n\nPer DAW:\n  FL Studio: ...\n",
                                    encoding="utf-8")
    (d / f"{d.name}.mmp").write_text('<?xml version="1.0"?>\n<!DOCTYPE lmms-project>\n<lmms-project version="1.0" type="song">'
                                     '<head bpm="120"/><song><trackcontainer type="song"/></song></lmms-project>\n', encoding="utf-8")
    return man


@pytest.fixture
def inst(pkg):
    _add_instruments(pkg)
    audiomd.write(synth_track(), pkg)
    return pkg


def test_instruments_package_is_valid_and_leads(inst):
    assert audiomd.check(inst) == []
    got = audiomd.read(inst)
    paths = [e["path"] for e in got["map"]]
    assert paths[0] == "audio/instruments.md"
    for p in ("remake/instruments/instruments.json", "remake/instruments/kit.sfz", "remake/instruments/*/sample.wav",
              "remake/instruments/*/patch.json", "remake/kit/", "remake/kit/README.txt", "synth-song.mmp"):
        assert p in paths, p
    assert got["card"]["tracks"]["instruments"] == "remake/instruments/instruments.json"
    assert "3 sounds" in got["card"]["description"]
    entry = (inst / "AUDIO.md").read_text(encoding="utf-8")
    # the inventory comes before structure and theory
    assert entry.index("## What it is made of") < entry.index("## Structure") < entry.index("## Harmony~")
    assert "made of 3 sounds (kick~, distorted moving lead~, vocal~)" in entry
    assert "- **kick~** (drums stem, 16 hits, G#1" in entry and "match 0.90 (close)" in entry
    assert "not rebuilt, use the sample (a voice is not a synth patch)" in entry
    assert "Left out: tom~ on drums (3 hits)" in entry and "1 of 2 rebuilt patches match their sample under 0.6" in entry
    fm, body = audiomd.read_file(inst / "audio" / "instruments.md")
    assert fm["part"] == "instruments" and fm["instruments"] == 3
    assert "## 01-kick: kick~" in body and "## 03-vocal: vocal~" in body
    assert "One sine oscillator, pitch falling 300 -> 52 Hz" in body and "match 0.90: close" in body and "pitch-swept sine + drive (synth model `kick`)" in body
    assert "#02 chorus (15)" in body and "G#1 (52.0 Hz, MIDI 32)" in body and "key 36 in `kit.sfz`" in body
    assert "- **Rebuild**: none - a voice is not a synth patch" in body
    remake = audiomd.read_file(inst / "audio" / "remake.md")[1]
    assert remake.index("## The sounds") < remake.index("## A project to build in") < remake.index("## The parts as MIDI")
    assert "`synth-song.mmp`: LMMS project" in remake and "File > Import > MIDI file" in remake


def test_theory_is_kept_short_when_the_tools_are_unsure(inst):
    t = synth_track()
    t["harmony"]["key"]["confidence"] = 0.4
    t["harmony"]["tonal_share"] = 0.3
    _rewrite(inst, t)
    entry = (inst / "AUDIO.md").read_text(encoding="utf-8")
    assert "## Harmony~ (kept short)" in entry and "## Harmony~ per pattern" not in entry
    assert "only 30% of the sections have chords" in entry and "a kick on 97% of beats" in entry
    assert "chord loop" not in entry and "probably in C major~ (a weak guess, 0.4)" in entry
    assert (inst / "audio" / "harmony.md").is_file()  # the detail is still there


@pytest.mark.parametrize("damage,words", [
    (lambda d: (d / "remake/instruments/01-kick/sample.wav").unlink(), ("01-kick sample", "does not exist")),
    (lambda d: (d / "remake/instruments/02-screech/patch.json").unlink(), ("02-screech patch", "does not exist")),
    (lambda d: _edit(d / "remake/instruments/instruments.json", '"n": 3', '"n": 4'), ("says n=4", "lists 3")),
    (lambda d: _edit(d / "remake/instruments/kit.sfz", "sample=01-kick/", "sample=09-gone/"), ("kit.sfz", "does not exist")),
    (lambda d: _edit(d / "audio/instruments.md", "## 03-vocal: ", "## 03-voice: "), ("instruments.md", "differ")),
    (lambda d: _edit(d / "remake/kit/README.txt", "  full.mid", "  full.mid\n  stem-bass.wav"), ("stem-bass.wav", "not in remake/kit")),
    (lambda d: (d / "synth-song.mmp").write_text("<project/>", encoding="utf-8"), ("synth-song.mmp", "not an LMMS project")),
    (lambda d: (d / "synth-song.mmp").unlink(), ("synth-song.mmp", "does not exist")),
])
def test_instruments_kit_lmms_damage(inst, damage, words):
    damage(inst)
    assert _has(audiomd.check(inst), *words)


def test_skipped_recreation_needs_no_patch(inst):
    for f in ("recreated.wav",):
        assert not (inst / "remake/instruments/03-vocal" / f).exists()
    assert audiomd.check(inst) == []


def test_no_instruments_no_block(pkg):
    entry = (pkg / "AUDIO.md").read_text(encoding="utf-8")
    assert "## What it is made of" not in entry and not (pkg / "audio" / "instruments.md").exists()
    t = synth_track()
    t["instruments"] = {"n": 0, "error": "ValueError: boom"}
    _rewrite(pkg, t)
    assert "No instruments extracted (ValueError: boom)." in (pkg / "AUDIO.md").read_text(encoding="utf-8")


def test_sfx_with_instruments(sfx):
    _add_instruments(sfx, kind="sfx")
    audiomd.write(synth_sfx(), sfx)
    assert audiomd.check(sfx) == []
    entry = (sfx / "AUDIO.md").read_text(encoding="utf-8")
    assert entry.index("## What it is made of") < entry.index("## What is in it (separated)")
    assert "(clip stem, 8 hits, 0.00-15.00 s)" in entry
    assert audiomd.read(sfx)["map"][0]["path"] == "audio/instruments.md"
    remake = audiomd.read_file(sfx / "audio" / "remake.md")[1]
    assert "## The sounds" in remake and "## Rebuild one sound" in remake
