"""rea-audio command line. Agents drive it; `run` is the one command a breakdown needs."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import __version__, config


def _daws() -> set[str]:
    return {x.strip().lower() for x in os.environ.get("REA_AUDIO_DAWS", "lmms,kit").split(",") if x.strip()}


def _out(args) -> Path:
    if getattr(args, "out", None):
        return Path(args.out).absolute()
    return config.OUT


def _check_out_root(root: Path) -> None:
    if root == config.OUT and not config.OUT.exists() and (config.ROOT / "BLIP.md").exists():
        raise SystemExit(f"{config.OUT} is missing. It is a D: twin: run `dtwin check` (D: may be unplugged).")


def cmd_doctor(args) -> int:
    """OK / BAD / WARN per thing rea-audio uses, each failure with the exact command that fixes it."""
    from . import setup
    rows = setup.doctor()
    if args.json:
        print(json.dumps(rows, indent=1, ensure_ascii=False))
        return 1 if any(r["status"] == "BAD" for r in rows) else 0
    return setup.print_doctor(rows)


def cmd_setup(args) -> int:
    """Build rea-audio's own model environments and fetch the weights (see rea_audio/setup.py)."""
    from . import setup
    split = lambda v: [x.strip() for x in (v or "").split(",") if x.strip()]
    if args.licences:
        for row in setup.licences():
            print(" | ".join(str(c) for c in row))
        return 0
    try:
        return setup.run(only=split(args.only), skip=split(args.skip),
                         with_optional=(["bandit"] if args.with_bandit else []) + split(args.with_steps), cpu=args.cpu,
                         backend=args.torch_backend, force=args.force, dry_run=args.dry_run, home=args.home,
                         tmp=args.tmp, do_link_skill=args.link_skill)
    except setup.SetupError as e:
        print(f"BAD  setup: {e}")
        return 1


def cmd_decompose(args) -> int:
    from . import pipeline
    _check_out_root(_out(args))
    out = pipeline.decompose(args.src, _out(args), args.slug, force=args.force)
    print(out)
    return 0


def cmd_finalize(args) -> int:
    from . import pipeline
    t = pipeline.finalize(Path(args.dir).absolute())
    print(json.dumps({"kind": t.get("kind"), "pulse": t["rhythm"].get("pulse"), "form": t["form"],
                      "key": t["harmony"]["key"]["name"], "bpm": t["rhythm"]["bpm"],
                      "medium": _medium_short(t), "flags": len(t["flags"])}, ensure_ascii=False))
    return 0


def cmd_run(args) -> int:
    """The whole breakdown: decompose -> finalize -> remake exports -> AUDIO.md -> report -> check."""
    from . import pipeline
    t0 = time.monotonic()
    quick = getattr(args, "quick", False)
    if quick:
        if pipeline.is_url(args.src):
            raise SystemExit("--quick takes a local music file. Use the full run for a URL.")
        if not args.slug:
            args.slug = pipeline.slugify(Path(args.src).stem) + "-quick"
        if not args.out:
            args.out = str(Path.cwd() / "out")
    root = _out(args)
    _check_out_root(root)
    runs = pipeline.out_dir_for(args.src, root, args.slug) / "work" / "runs.jsonl"
    skip = len(runs.read_text(encoding="utf-8").splitlines()) if runs.is_file() else 0
    try:
        out = pipeline.decompose(args.src, root, args.slug, force=args.force, quick=quick)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(str(e)) from e
    t1 = time.monotonic()
    track = pipeline.finalize(out)
    t2 = time.monotonic()
    build = getattr(args, "rebuild", None)
    playable = getattr(args, "playable", None)
    if playable is None:
        playable = (
            not quick
            and build is not False
            and "lmms" in _daws()
            and track.get("kind") == "song"
            and bool(track.get("bars"))
            and bool(track["rhythm"].get("bpm"))
            and track["rhythm"].get("meter") == "4/4"
        )
    elif playable and build is False:
        raise SystemExit("--playable requires synthesis. Omit --no-rebuild.")
    produced = write_outputs(
        out,
        track,
        audition=getattr(args, "audition", False),
        rebuild=(not quick if build is None else build) or playable,
        playable=playable,
    )
    secs = time.monotonic() - t0
    stages = {"decompose": round(t1 - t0, 1), "finalize": round(t2 - t1, 1), "outputs": round(time.monotonic() - t2, 1),
              "writers": produced.get("seconds"),
              "models": [f"{m['label']}: {m['seconds']} s" for m in pipeline.model_seconds(out, skip)]}
    summary = {"out": str(out), "seconds": round(secs, 1), "stages": stages, "kind": track["kind"],
               "kind_why": (track.get("kind_evidence") or {}).get("why"), "pulse": track["rhythm"].get("pulse"),
               "form": track["form"],
               "bpm": track["rhythm"]["bpm"], "meter": track["rhythm"]["meter"], "key": track["harmony"]["key"]["name"],
               "medium": _medium_short(track),
               "flags": [f"{f['what']}: {f['why']}" for f in track["flags"]], "files": _short(out, produced)}
    if "audition" in produced:
        summary["audition"] = produced["audition"]
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return int("error" in produced.get("audition", {}) or produced.get("check") != "ok" or
               bool(summary["files"]["writer_errors"]))


def cmd_rebuild(args):
    from . import rebuild, studio
    from .util import read_json

    out = Path(args.dir).absolute()
    t = read_json(out / "track.json")
    if not t or t.get("kind") != "song":
        raise SystemExit("Use a song breakdown containing instrumental stems.")
    try:
        rebuild.write(t, out)
        if studio.write(t, out):
            from . import audiomd, report

            if (out / "AUDIO.md").is_file():
                audiomd.write(t, out)
            if (out / "report.html").is_file():
                report.write(t, out, render_audio=False)
    except (ValueError, OSError) as e:
        raise SystemExit(str(e)) from e
    print(json.dumps(rebuild.paths(out), indent=1))
    return 0


def cmd_playable(args):
    from . import audiomd, rebuild, report
    from .remake import playable
    from .util import read_json

    out = Path(args.dir).absolute()
    track = read_json(out / "track.json")
    if not track or track.get("kind") != "song" or not track["rhythm"].get("bpm"):
        raise SystemExit("Use a song breakdown with a measured beat grid.")
    try:
        rebuild.write(track, out)
        result = playable.write(track, out, args.out, args.preview)
        if not args.out:
            if (out / "AUDIO.md").is_file():
                audiomd.write(track, out)
            if (out / "report.html").is_file():
                report.write(track, out, render_audio=False)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(result, indent=1))
    return 0


def cmd_voice(args):
    import subprocess
    from . import voice
    from .pipeline import slugify

    build = args.cmd == "voice-bank"
    src = args.reference[0] if build else args.src
    folder = args.out.absolute() if args.out else config.OUT / (slugify(src.stem) + "-" + args.cmd)
    _check_out_root(folder.parent)
    try:
        report = voice.write(folder, references=args.reference or (), bank=args.bank,
                             performance=None if build else src, strengths=args.strength, curve=args.curve)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
    bank = args.bank.absolute() if args.bank else (folder if build else folder / "Bank")
    print(json.dumps(dict(folder=str(folder), bank=str(bank), **report), indent=1))


def cmd_trace(args):
    import subprocess
    from . import trace
    from .pipeline import slugify

    src = Path(args.src)
    folder = Path(args.out).absolute() if args.out else config.OUT / (slugify(src.stem) + "-trace")
    _check_out_root(folder.parent)
    try:
        result = trace.write(src, Path(args.target or src), folder, start=args.start, length=args.length)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(dict(folder=str(folder), **result), indent=1))
    return 0


def cmd_restore(args):
    from . import restore
    from .pipeline import slugify

    src = Path(args.src)
    folder = Path(args.out).absolute() if args.out else config.OUT / (slugify(src.stem) + "-restored")
    _check_out_root(folder.parent)
    try:
        result = restore.write(src, folder)
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(dict(folder=str(folder), **result), indent=1))
    return 0


def cmd_remix(args):
    import subprocess
    from .pipeline import slugify
    from .remake import remix

    src = Path(args.src)
    folder = Path(args.out).absolute() if args.out else config.OUT / (slugify(src.stem) + "-remix")
    _check_out_root(folder.parent)
    try:
        result = remix.write(src, folder, fast=args.quick, video=not args.no_video)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(dict(folder=str(folder), notes=result["notes"], bpm=result["bpm"],
                          edited=result["edit"]["track"], changes=len(result["edit"]["changes"]),
                          scores=result["reconstructed"]), indent=1))
    return 0


def cmd_native(args):
    from . import audiomd, rebuild, report
    from .remake import native_lmms
    from .util import read_json

    out = Path(args.dir).absolute()
    track = read_json(out / "track.json")
    if not track or track.get("kind") != "song" or not track["rhythm"].get("bpm"):
        raise SystemExit("Use a song breakdown with a measured beat grid.")
    try:
        rebuild.write(track, out)
        result = native_lmms.write(track, out, args.out)
        if not args.out:
            if (out / "AUDIO.md").is_file():
                audiomd.write(track, out)
            if (out / "report.html").is_file():
                report.write(track, out, render_audio=False)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(result, indent=1))
    return 0


def cmd_standalone(args):
    from . import audiomd, report
    from .remake import standalone

    out = Path(args.dir).absolute()
    try:
        result = standalone.write(out, args.out)
        if not args.out and (out / "track.json").is_file():
            from .util import read_json

            track = read_json(out / "track.json")
            if (out / "AUDIO.md").is_file():
                audiomd.write(track, out)
            if (out / "report.html").is_file():
                report.write(track, out, render_audio=False)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(result, indent=1))
    return 0


def cmd_render(args):
    from .rebuild import render

    dest = Path(args.out).absolute()
    try:
        result = render(args.score, dest)
    except (ValueError, OSError) as e:
        raise SystemExit(str(e)) from e
    print(json.dumps({"out": str(dest), **result}, indent=1))
    return 0


def _audition(out):
    from . import audition
    import subprocess
    try:
        return audition.run(out), None
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as e:
        return None, str(e)


def cmd_audition(args) -> int:
    out = Path(args.dir)
    result, error = _audition(out)
    if result:
        from . import studio
        from .util import read_json
        saved = studio.write(read_json(out / "track.json"), out)
        if saved:
            result["files"]["studio"] = str((out / saved).absolute())
    print(json.dumps({"error": error} if error else result, indent=1, ensure_ascii=False))
    return int(bool(error))


def _medium_short(track: dict) -> str | None:
    """`acoustic-era 78~ (fair)`: the inferred carrier reading in a few words, None when not measured."""
    from . import medium_words
    md = track.get("medium") or {}
    s = medium_words.short(md)
    return f"{s} ({(md.get('reading') or {}).get('confidence')})" if s else None


def _short(out: Path, produced: dict) -> dict:
    """The files an agent hands to a person, as absolute paths; the rest is in AUDIO.md's map."""
    p = lambda rel: str(out / rel) if isinstance(rel, str) and rel else None
    keys = produced.get("keys")
    return {"report": p(produced.get("report")), "studio": p(produced.get("studio")),
            "rebuild": produced.get("rebuild"),
            "playable": produced.get("playable"),
            "audio_md": p("AUDIO.md") if produced.get("audiomd") else None,
            "lmms": p(produced.get("lmms")), "daw_kit": p((produced.get("kit") or {}).get("dir")) if isinstance(produced.get("kit"), dict) else None,
            "reaper": p(produced.get("reaper")), "midi_full": p((produced.get("midi") or {}).get("full")),
            "keys_piano": p(keys.get("file") if isinstance(keys, dict) else keys),
            "prompts": p(produced.get("prompts")), "listen": p("listen") if (out / "listen").exists() else None,
            "delivery_script": p("remake/delivery.md") if (out / "remake" / "delivery.md").exists() else None,
            "medium_chain": p("remake/chain.json") if (out / "remake" / "chain.json").exists() else None,
            "check": produced.get("check"),
            "writer_errors": {k: v["error"] for k, v in produced.items() if isinstance(v, dict) and "error" in v} or None}


def write_outputs(out: Path, track: dict, *, audition: bool = False, rebuild: bool = False, playable: bool = False) -> dict:
    """Every output that is derived from track.json. Each writer is optional until it exists, so
    the pipeline stays runnable while phases land."""
    produced = {}
    daws = _daws()
    if track.get("kind") == "speech":
        # a speech is rebuilt as a script a person performs plus the medium chain: no notes, no instruments,
        # no DAW project and no generator prompt (that would be a voice imitation)
        removed = clear_other_kinds(out, "speech")
        if removed:
            produced["removed_stale"] = removed
        writers = [("delivery", "rea_audio.speech", "write")]
        tail = ()
    else:
        writers = [("midi", "rea_audio.remake.midi", "write_all"), ("instruments", "rea_audio.instruments", "write")]
        if "kit" in daws:
            writers.append(("kit", "rea_audio.remake.kit", "write"))
        if "lmms" in daws:
            writers.append(("lmms", "rea_audio.remake.lmms", "write"))
        if "reaper" in daws:  # opt-in: REA_AUDIO_DAWS=lmms,kit,reaper
            writers.append(("reaper", "rea_audio.remake.rpp", "write"))
        tail = (("keys", "rea_audio.remake.keys", "write"), ("prompts", "rea_audio.remake.prompts", "write"))
    # listen/ is rendered before AUDIO.md so the page lists only this run's clips (report.write renders it again:
    # a no-op when everything is fresh)
    if track.get("kind") != "speech" and "reaper" not in daws:   # before AUDIO.md, which lists what is on disk
        gone = clear_stale_rpp(out)
        if gone:
            produced.setdefault("removed_stale", []).extend(gone)
    timings = {}
    if rebuild and track.get("kind") == "song":
        writers.append(("rebuild", "rea_audio.rebuild", "write"))
        if playable:
            writers.append(("playable", "rea_audio.remake.playable", "write"))
    for label, mod, fn in (*writers, *tail, ("listen", "rea_audio.listen", "render"),
                           ("studio", "rea_audio.studio", "write"),
                           ("audiomd", "rea_audio.audiomd", "write"), ("report", "rea_audio.report", "write")):
        if audition and label == "studio":
            started = time.monotonic()
            if track["kind"] != "song":
                produced["audition"] = {"skipped": "songs only"}
            elif not isinstance(produced.get("lmms"), str):
                produced["audition"] = {"error": "LMMS export unavailable"}
            else:
                result, error = _audition(out)
                produced["audition"] = {"error": error} if error else result
            timings["audition"] = round(time.monotonic() - started, 1)
        try:
            m = __import__(mod, fromlist=[fn])
        except ImportError:
            continue
        t0 = time.monotonic()
        try:
            res = getattr(m, fn)(track, out)
        except Exception as e:  # one writer failing never costs the others
            produced[label] = {"error": f"{type(e).__name__}: {e}"}
            continue
        finally:
            timings[label] = round(time.monotonic() - t0, 1)
        if res:
            produced[label] = res if isinstance(res, (str, list, dict)) else str(res)
    produced["seconds"] = timings
    if "rebuild" in produced and isinstance(produced["rebuild"], dict) and "error" not in produced["rebuild"]:
        from .rebuild import paths

        produced["rebuild"] = paths(out)
    write_manifest(out, track, produced)
    try:
        from . import audiomd
        problems = audiomd.check(out)
        produced["check"] = "ok" if not problems else problems
    except ImportError:
        pass
    return produced


MANIFEST = "work/outputs.json"   # what the last `outputs` run wrote, per writer (audiomd.check reads it)


def _sha(p: Path) -> str:
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _files_of(label: str, res) -> list[str]:
    """The paths (relative to out) one writer's return value names."""
    if isinstance(res, str):
        return [res]
    if not isinstance(res, dict) or "error" in res:
        return []
    if label == "listen":
        return [v for k, v in res.items() if isinstance(v, str)]
    if label == "midi":
        return [v for k, v in res.items() if isinstance(v, str) and v.endswith(".mid")] \
            + list((res.get("instruments") or {}).values())
    if label == "audiomd":
        return [res.get("entry")] + list(res.get("files") or []) if res.get("entry") else []
    if label == "keys":
        return [res["file"]] if res.get("file") else []
    if label == "delivery":
        return [v for v in res.values() if isinstance(v, str)]
    return []


def write_manifest(out: Path, track: dict, produced: dict) -> dict:
    """work/outputs.json: the files each of these writers wrote in THIS run (listen/, remake/midi/, the .RPP, the
    Keys file, the prompt plan, AUDIO.md + audio/, report.html), with a sha256 for the .RPP so a project someone
    saved over in REAPER is never deleted as stale. The LMMS, kit and instrument writers are not listed: their
    folders are theirs. audiomd.check fails on any file in these places that the manifest does not list."""
    from .util import read_json, write_json
    out = Path(out)
    by = {}
    for label in ("midi", "reaper", "keys", "prompts", "listen", "audiomd", "report", "delivery"):
        fs = sorted({f for f in _files_of(label, produced.get(label)) if f and (out / f).is_file()})
        if fs:
            by[label] = fs
    rpp = (by.get("reaper") or [None])[0]
    removed = set(produced.get("removed_stale") or [])
    for label in ("midi", "listen"):
        if isinstance(produced.get(label), dict):
            removed |= set(produced[label].get("removed_stale") or [])
    man = {"format": "outputs/1", "kind": track.get("kind"), "written": time.strftime("%Y-%m-%d %H:%M:%S"),
           "files": by, "removed_stale": sorted(removed),
           "rpp_sha256": _sha(out / rpp) if rpp else (read_json(out / MANIFEST) or {}).get("rpp_sha256"),
           "seconds": produced.get("seconds")}
    write_json(out / MANIFEST, man)
    return man


def clear_stale_rpp(out: Path) -> list[str]:
    """A REAPER project from an earlier run that opted in (REA_AUDIO_DAWS=...,reaper) no longer matches this run's MIDI.
    It is removed when it is byte for byte what rea-audio wrote (the sha256 in work/outputs.json) or when no run ever
    recorded it; a project saved over in REAPER since is kept (the map then says it may be out of date)."""
    from .util import read_json
    out = Path(out)
    p = out / f"{out.name}.RPP"
    if not p.is_file():
        return []
    sha = (read_json(out / MANIFEST) or {}).get("rpp_sha256")
    if sha and _sha(p) != sha:
        return []
    p.unlink()
    return [p.name]


SPEECH_STALE = ("remake/instruments", "remake/kit", "remake/midi", "remake/keys", "remake/prompts.md", "work/instruments.json")
SPEECH_STALE_GLOBS = ("*.mmp", "*.RPP", "listen/inst-*.mp3", "listen/family-*.mp3", "listen/split-*.mp3", "listen/kick.mp3")


def clear_other_kinds(out: Path, kind: str) -> list[str]:
    """A breakdown whose kind changed (the router was re-run, or a rule changed) still holds the remake
    files of its old kind: instruments and a DAW project for what is now a speech. They are generated
    files, wrong for the new kind, so they are removed. Only for `speech` today; returns what went."""
    import shutil
    if kind != "speech":
        return []
    out = Path(out)
    gone = []
    for p in [out / rel for rel in SPEECH_STALE] + [q for g in SPEECH_STALE_GLOBS for q in out.glob(g)]:
        if p.resolve().parent != out.resolve() and out.resolve() not in p.resolve().parents:
            continue
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.is_file():
            p.unlink()
        else:
            continue
        gone.append(p.relative_to(out).as_posix())
    return gone


def cmd_files(args) -> int:
    """The person-facing files of an existing breakdown, as absolute paths (for resuming without `run`)."""
    from .util import read_json
    out = Path(args.dir).absolute()
    t = read_json(out / "track.json") or {}
    slug = out.name
    exists = lambda rel: rel if (out / rel).exists() else None
    produced = {"report": exists("report.html"), "studio": exists("studio.html"),
                "audiomd": exists("AUDIO.md"), "reaper": exists(f"{slug}.RPP"),
                "lmms": exists(f"{slug}.mmp"), "kit": {"dir": exists("remake/kit")},
                "midi": {"full": exists("remake/midi/full.mid")}, "keys": exists(f"remake/keys/{slug}-piano.mid"),
                "prompts": exists("remake/prompts.md")}
    s = _short(out, produced)
    if (out / "rebuild/render.json").exists():
        from .rebuild import paths, current

        if current(t, out):
            s["rebuild"] = paths(out)
    if (out / "playable/playable.mmp").exists():
        from .remake import playable

        s["playable"] = playable.paths(out / "playable")
    if (out / "native/native.mmp").exists():
        from .remake import native_lmms

        s["native"] = native_lmms.paths(out / "native")
    if (out / "standalone/measurements.json").exists():
        from .remake import standalone

        s["standalone"] = standalone.paths(out / "standalone")
    if (out / "audition/comparison.json").is_file():
        from . import audition
        s["audition"] = audition.files(out)
    s.pop("check", None)
    mid = read_json(out / "remake" / "midi" / "meta.json") or {}
    s.update({"seconds": (t.get("analysis") or {}).get("decompose_seconds"),
              "pickup_beats": mid.get("pickup_beats"), "song_bar1_is_daw_bar": mid.get("song_bar1_is_daw_bar"),
              "kick_clip": str(out / "listen" / "kick.mp3") if (out / "listen" / "kick.mp3").exists() else None})
    s.update({"kind": t.get("kind"), "pulse": (t.get("rhythm") or {}).get("pulse"), "medium": _medium_short(t),
              "form": t.get("form"), "bpm": (t.get("rhythm") or {}).get("bpm"),
              "key": ((t.get("harmony") or {}).get("key") or {}).get("name"),
              "flags": [f"{f['what']}: {f['why']}" for f in t.get("flags", [])]})
    print(json.dumps(s, indent=1, ensure_ascii=False))
    return 0


def cmd_inspect(args) -> int:
    from .inspect import brief
    try:
        result = brief(args.dir, args.section, args.at, args.kit)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    return 0


def cmd_check(args) -> int:
    from . import audiomd
    problems = audiomd.check(Path(args.dir).absolute())
    for p in problems:
        print("  -", p)
    print("ok" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


def cmd_outputs(args) -> int:
    from .util import read_json
    out = Path(args.dir).absolute()
    print(json.dumps(write_outputs(out, read_json(out / "track.json")), indent=1, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="rea-audio", description="Reverse-engineer any audio. Start with: rea-audio run <file|url>")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="full breakdown of a file or URL (the one command you need)")
    p.add_argument("src")
    p.add_argument("-o", "--out", help="output root (default: rea-audio/out)")
    p.add_argument("--slug")
    p.add_argument("--force", action="store_true", help="redo decoding, separation and models")
    p.add_argument("--audition", action="store_true", help="also render and compare the LMMS remake (songs only)")
    p.add_argument("--quick", action="store_true", help="local steady music, estimated parts and notes, no setup or model weights")
    p.add_argument(
        "--rebuild",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="synthesize a complete instrumental take (default for full song analysis)",
    )
    p.add_argument(
        "--playable",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="make a MIDI-only LMMS project and presets (default for full 4/4 songs)",
    )
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("playable", help="build an editable LMMS arrangement and pitched instruments")
    p.add_argument("dir")
    p.add_argument("-o", "--out", help="new project folder (default: <song>/playable)")
    p.add_argument("--preview", action="store_true", help="render the new project with LMMS and measure the mix")
    p.set_defaults(fn=cmd_playable)

    p = sub.add_parser("voice-bank", help="index reference speech for reuse in local voice conversion")
    p.add_argument("reference", nargs="+", type=Path, help="one or more clean recordings of one voice")
    p.add_argument("-o", "--out", type=Path, help="new voice bank folder")
    p.set_defaults(fn=cmd_voice, bank=None, strength=[1.0], curve=None)

    p = sub.add_parser("voice", help="convert a performance with a local reference voice or reusable voice bank")
    p.add_argument("src", type=Path, help="isolated speech whose words and timing to keep")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--reference", type=Path, nargs="+", help="reference recordings of one voice")
    source.add_argument("--bank", type=Path, help="voice bank folder from a previous run")
    p.add_argument("--strength", type=float, nargs="+", default=[1.0], help="one to five reference weights, 0 to 1")
    p.add_argument("--curve", type=Path, help="JSON array of [second, multiplier] points for reference strength")
    p.add_argument("-o", "--out", type=Path, help="new folder for converted WAVs, player and measurements")
    p.set_defaults(fn=cmd_voice)

    p = sub.add_parser("trace", help="find a musical phrase in the same or another recording")
    p.add_argument("src", help="local recording containing the phrase")
    p.add_argument("--in", dest="target", help="search this file instead of the rest of the source")
    p.add_argument("--start", type=float, default=0, help="start of phrase in seconds")
    p.add_argument("--length", type=float, help="phrase length in seconds (2 to 20, default up to 8)")
    p.add_argument("-o", "--out", help="new destination (default: out/<song>-trace)")
    p.set_defaults(fn=cmd_trace)

    p = sub.add_parser("restore", help="repair short clicks, stable DC bias and steady mains hum in a recording")
    p.add_argument("src", help="local audio file")
    p.add_argument("-o", "--out", help="new destination (default: out/<song>-restored)")
    p.set_defaults(fn=cmd_restore)

    p = sub.add_parser("remix", help="turn a local song into two native LMMS projects and a listening test")
    p.add_argument("src", help="local music file")
    p.add_argument("-o", "--out", help="empty destination (default: out/<song>-remix)")
    p.add_argument("--quick", action="store_true", help="estimate three parts without model weights")
    p.add_argument("--no-video", action="store_true", help="skip the MP4, keep the audio comparison")
    p.set_defaults(fn=cmd_remix)

    p = sub.add_parser("native", help="fit editable LMMS synths and render a sample-free project")
    p.add_argument("dir")
    p.add_argument("-o", "--out", help="empty project folder (default: <song>/native)")
    p.set_defaults(fn=cmd_native)

    p = sub.add_parser("standalone", help="fit portable synth presets to isolated native LMMS prints")
    p.add_argument("dir", help="song breakdown with a native LMMS export")
    p.add_argument("-o", "--out", help="empty export folder (default: <song>/standalone)")
    p.set_defaults(fn=cmd_standalone)

    p = sub.add_parser("rebuild", help="synthesize a complete instrumental take from an existing song analysis")
    p.add_argument("dir")
    p.set_defaults(fn=cmd_rebuild)

    p = sub.add_parser("render", help="generate another take from oscillator controls alone")
    p.add_argument("score")
    p.add_argument("-o", "--out", required=True, help="new take directory")
    p.set_defaults(fn=cmd_render)

    p = sub.add_parser("audition", help="listen to the source, LMMS project and any spectral rebuild side by side")
    p.add_argument("dir")
    p.set_defaults(fn=cmd_audition)

    p = sub.add_parser("decompose", help="(internal) expensive pass: stems, beats, SheetSage2")
    p.add_argument("src"); p.add_argument("-o", "--out"); p.add_argument("--slug"); p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_decompose)

    p = sub.add_parser("finalize", help="(internal) re-derive all decisions from work/ + readers")
    p.add_argument("dir"); p.set_defaults(fn=cmd_finalize)

    p = sub.add_parser("outputs", help="rewrite MIDI/RPP/AUDIO.md/report from track.json")
    p.add_argument("dir"); p.set_defaults(fn=cmd_outputs)

    p = sub.add_parser("check", help="validate an AUDIO.md package")
    p.add_argument("dir"); p.set_defaults(fn=cmd_check)

    p = sub.add_parser("files", help="person-facing files + headline of an existing breakdown (absolute paths)")
    p.add_argument("dir"); p.set_defaults(fn=cmd_files)

    p = sub.add_parser("inspect", help="ask for one passage or a sound kit from stored evidence")
    p.add_argument("dir")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--section", help="section number or first match for a label such as chorus")
    group.add_argument("--at", type=float, help="time in seconds")
    p.add_argument("--kit", action="store_true", help="include sound files and estimated hits")
    p.set_defaults(fn=cmd_inspect)

    p = sub.add_parser("doctor", help="check interpreters, weights, tools and paths; prints the fix for each failure")
    p.add_argument("--json", action="store_true", help="rows as JSON: name, status, detail, fix")
    p.set_defaults(fn=cmd_doctor)

    p = sub.add_parser("setup", help="build the model environments and fetch weights (once per machine; safe to re-run)")
    p.add_argument("--home", help="where envs and weights go (several GB); remembered in ~/.rea-audio/config.json")
    p.add_argument("--tmp", help="scratch folder for model runs; remembered the same way")
    p.add_argument("--cpu", action="store_true", help="CPU wheels even when an NVIDIA GPU is present")
    p.add_argument("--torch-backend", metavar="NAME", help="force uv's torch backend for both envs, e.g. cu128")
    p.add_argument("--only", metavar="STEPS", help="comma list: main,torch,sheetsage,demucs,beats,sheetsage-weights,style,"
                   "soundfont,bandit,bandit-gpu,whisper,speakers")
    p.add_argument("--with", dest="with_steps", metavar="STEPS", help="also run these optional steps (comma list): "
                   "bandit (+ bandit-gpu on a GPU machine: speech / broadcasts / free-time music / foley), whisper (the words of a "
                   "speech), speakers (tell a second voice apart)")
    p.add_argument("--skip", metavar="STEPS", help="comma list of steps to leave out")
    p.add_argument("--with-bandit", action="store_true", help="also fetch BandIt v2 (149 MB) for foley / film audio")
    p.add_argument("--force", action="store_true", help="redo steps that are already done")
    p.add_argument("--dry-run", action="store_true", help="print the plan and sizes, change nothing")
    p.add_argument("--link-skill", action="store_true", help="link skills/rea-audio into ~/.claude/skills")
    p.add_argument("--licences", action="store_true", help="print every model's licence and commercial flag")
    p.set_defaults(fn=cmd_setup)

    try:  # `rea-audio chain show|apply`: put a breakdown's medium (band, hiss, crackle, hum) on your own recording
        from .remake import chain
        chain.add_parser(sub)
    except ImportError:
        pass

    for name, mod in (("review", "review"), ("apply-review", "review"), ("refine", "refine"), ("correct", "memory")):
        try:
            m = __import__(f"rea_audio.{mod}", fromlist=["register"])
            m.register(sub, name)
        except (ImportError, AttributeError):
            pass

    from . import actions
    actions.register(sub)
    args = ap.parse_args(argv)
    try:
        return args.fn(args) or 0
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
