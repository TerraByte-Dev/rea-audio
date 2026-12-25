"""Small local audio actions and a discoverable command index for agents."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

from . import config


def _action(args):
    from . import soundmap
    from .cli import _check_out_root

    try:
        if args.cmd == "motion":
            from . import motion

            _check_out_root(args.out.absolute().parent)
            report = motion.write(args.src, args.out, args.fps)
        elif args.cmd == "cues":
            from . import cues

            _check_out_root(args.out.absolute().parent)
            report = cues.write(args.src, args.out, args.gap, args.threshold, args.bpm, args.regions)
        elif args.cmd == "arrange":
            from . import arrange

            _check_out_root(args.out.absolute().parent)
            report = arrange.write(args)
        elif args.cmd == "isolate":
            from . import isolate

            _check_out_root(args.out.absolute().parent)
            report = isolate.write(args.src, args.out, start=args.start, seconds=args.seconds,
                                   method=args.method, device=args.device)
        elif args.cmd == "diff":
            from . import difference

            _check_out_root(args.out.absolute().parent)
            report = difference.write(args.a, args.b, args.out, match=args.match_level,
                                      offset=args.offset_samples, at=args.at, robust=args.robust,
                                      strength=args.strength, stems=args.stems, stems_a=args.stems_a,
                                      stems_b=args.stems_b, separator=args.separator)
        elif args.cmd == "proof":
            from . import proof

            _check_out_root(args.out.absolute().parent)
            report = proof.write(args.before, args.after, args.out, ref=args.ref, at=args.at)
        elif args.cmd == "dialogue":
            from . import dialogue

            _check_out_root(args.out.absolute().parent)
            skip = tuple(x.strip() for x in (args.skip or "").split(",") if x.strip())
            report = dialogue.write(args.src, args.out, skip=skip, noise_db=args.noise_db, ref=args.ref, at=args.at)
        elif args.cmd == "master":
            from . import master

            _check_out_root(args.out.absolute().parent)
            skip = tuple(x.strip() for x in (args.skip or "").split(",") if x.strip())
            report = master.write(args.src, args.out, ref=args.reference, lufs=args.lufs, ceiling_db=args.ceiling,
                                  max_eq_db=args.max_eq, codecs=not args.no_codecs, skip=skip, at=args.at,
                                  max_limit_db=args.max_limit)
        elif args.cmd == "model":
            from . import instrument_model

            _check_out_root(args.out.absolute().parent)
            try:
                lo, hi = (float(v) for v in args.range.split("-"))
            except ValueError as e:
                raise ValueError("--range is LOW-HIGH in Hz, e.g. 200-2500") from e
            report = instrument_model.write(args.src, args.out, fmin=lo, fmax=hi)
        elif args.cmd == "mics":
            from . import mics

            _check_out_root(args.out.absolute().parent)
            report = mics.write(args.ref, args.other, args.out, repair=args.repair)
        elif args.cmd == "signals":
            from . import signals

            _check_out_root(args.out.absolute().parent)
            report = signals.write(args.src, args.out, reduce_echo=args.reduce_echo)
        elif args.cmd == "room":
            from . import room

            _check_out_root(args.out.absolute().parent)
            if not args.make_sweep and args.src is None:
                raise ValueError("Give a recording, or --make-sweep")
            report = room.write(args.src, args.out, dry=args.dry, tone_s=args.tone_s, make=args.make_sweep)
        elif args.cmd == "align":
            from . import align

            _check_out_root(args.out.absolute().parent)
            report = align.write(args.ref, args.takes, args.out)
        elif args.cmd == "comp":
            from . import comp

            _check_out_root(args.out.absolute().parent)
            report = comp.write(args.takes, args.out, ref=args.ref, pick=args.pick)
        elif args.cmd == "session":
            from . import session

            _check_out_root(args.out.absolute().parent)
            report = session.write(args.src, args.out, match=args.match, balance=args.balance, align=args.align,
                                   copy=args.copy, bpm=args.bpm)
            print((args.out / "SESSION.md").read_text(encoding="utf-8"))
            print(f"Written to {args.out}")
            return
        elif args.cmd == "declip":
            from . import declip

            _check_out_root(args.out.absolute().parent)
            report = declip.write(args.src, args.out, threshold_db=args.threshold, fit=args.fit, at=args.at)
        elif args.cmd == "inpaint":
            from . import inpaint

            _check_out_root(args.out.absolute().parent)
            report = inpaint.write(args.src, args.out, boxes=args.box or (), method=args.method,
                                   strength=args.strength, find_only=args.find)
        elif args.cmd == "fxmatch":
            from . import fxmatch

            _check_out_root(args.out.absolute().parent)
            report = fxmatch.write(args.dry, args.wet, args.out, apply=args.apply)
        elif args.cmd == "look":
            from . import look

            _check_out_root(args.out.absolute().parent)
            report = look.write(args.src, args.out, other=args.other, start=args.start, length=args.length)
        elif args.cmd == "stems":
            from . import separators

            _check_out_root(args.out.absolute().parent)
            report = separators.write(args.src, args.out, model=args.model, ckpt=args.ckpt)
        elif args.cmd == "cats":
            from . import cats

            _check_out_root(args.out.absolute().parent)
            report = cats.write(args)
        elif args.cmd == "episode":
            from . import episode

            _check_out_root(args.out.absolute().parent)
            report = episode.write(args)
        elif args.cmd == "picture":
            from . import picture

            _check_out_root(args.out.absolute().parent)
            report = picture.write(args.sheet, args.out, args.video, args.action, args.replace)
        elif args.cmd == "score":
            from . import score

            _check_out_root(args.out.absolute().parent)
            report = score.write(args.out, args.style, args.take, args.seconds, args.dialogue,
                                 args.hook, args.root_note, args.rise)
        elif args.cmd == "kit":
            from . import kit

            _check_out_root(args.out.absolute().parent)
            report = kit.write(args.src, args.out, bpm=args.bpm, start=args.start,
                               seconds=args.seconds, pads=args.pads)
        elif args.cmd == "flip":
            from . import flip

            _check_out_root(args.out.absolute().parent)
            report = flip.write(
                args.src,
                args.out,
                args.score,
                args.bpm,
                not args.no_player,
                args.expressive,
            )
        elif args.cmd == "map":
            from .pipeline import slugify

            folder = (
                args.out.absolute()
                if args.out
                else config.OUT / (slugify(args.src[0].stem) + "-map")
            )
            _check_out_root(folder.parent)
            report = soundmap.write(args.src, folder, args.window, not args.data_only)
        elif args.cmd == "neighbors":
            report = soundmap.neighbors(
                args.folder,
                like=args.like,
                at=args.at,
                source=args.source,
                limit=args.limit,
                other=args.other,
            )
        else:
            report = soundmap.cut(args.src, args.out, args.start, args.end)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(report, indent=1))


def _qc(args):
    from . import qc
    from .cli import _check_out_root

    try:
        if args.out:
            _check_out_root(args.out.absolute().parent)
            if args.out.exists() or args.out.is_symlink():
                raise FileExistsError(f"Choose a new output folder: {args.out}")
        info = qc.run(args.path, tuple(args.spec or ()))
        if args.out:
            qc.write(info, args.out)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(info, indent=1) if args.json else qc.show(info))
    if args.out and not args.json:
        print(f"\nWritten to {args.out}")
    if args.spec and not info["ok"]:
        raise SystemExit(1)


def _describe(parser):
    # One source of truth. New command flags appear without editing a second schema.
    fields = []
    for action in parser._actions:
        if action.dest == "help":
            continue
        if isinstance(action, argparse._SubParsersAction):
            fields.append(
                dict(commands={k: _describe(p) for k, p in action.choices.items()})
            )
            continue
        fields.append(
            dict(
                name=action.dest,
                flags=action.option_strings,
                required=action.required,
                nargs=1 if action.nargs is None else action.nargs,
                choices=list(action.choices) if action.choices else None,
                help=action.help,
                type=getattr(action.type, "__name__", None),
            )
        )
    groups = [
        dict(one_of=[a.dest for a in group._group_actions], required=group.required)
        for group in parser._mutually_exclusive_groups
    ]
    return dict(usage=parser.format_usage().strip(), arguments=fields, groups=groups)


def register(sub):
    from . import cats

    from .qc import SPECS
    p = sub.add_parser("qc", help="what is wrong with a file or a folder of files, where, and the command that fixes "
                                  "it; --spec checks it against a delivery spec")
    p.add_argument("path", type=Path, nargs="+", help="audio files, or a folder of them")
    p.add_argument("--spec", action="append", choices=list(SPECS), metavar="SPEC",
                   help="pass or fail against a published spec (repeatable): " + ", ".join(SPECS))
    p.add_argument("--json", action="store_true", help="print JSON instead of text")
    p.add_argument("-o", "--out", type=Path, help="also write QC.md and qc.json to this new folder")
    p.set_defaults(fn=_qc)
    p = sub.add_parser("motion", help="extract frame controls, spectral changes and timed hits for animation")
    p.add_argument("src", type=Path, help="local media with sound, up to 120 seconds")
    p.add_argument("--fps", type=int, choices=[24,25,30,48,50,60], default=30)
    p.add_argument("-o", "--out", required=True, type=Path, help="fresh control folder")
    p.set_defaults(fn=_action)

    p = sub.add_parser("cues", help="find quiet edits and turn attacks into labels, WebVTT and MIDI triggers")
    p.add_argument("src", type=Path, help="local audio or video with an audio stream")
    p.add_argument("--regions", action="store_true", help="trigger once per sound region separated by quiet gaps")
    p.add_argument("--gap", type=float, default=.35, help="minimum quiet window in seconds")
    p.add_argument("--threshold", type=float, help="quiet ceiling in dBFS (default adapts to input)")
    p.add_argument("--bpm", type=float, default=120, help="MIDI clock only, preserves elapsed seconds")
    p.add_argument("-o", "--out", type=Path, required=True, help="fresh destination")
    p.set_defaults(fn=_action)

    p = sub.add_parser("arrange", help="preserve a MIDI performance or reduce a melody or breakdown for piano")
    p.add_argument("src", type=Path, help="melody MIDI or folder containing track.json")
    p.add_argument("--track", type=int, help="zero-based MIDI track number")
    p.add_argument("--style", choices=("auto","source","held","answer","both"), default="auto", help="preserve original MIDI or choose a piano accompaniment")
    p.add_argument("--top-line", action="store_true", help="select highest mean track if unspecified, keep highest new attack per onset and trim overlaps")
    p.add_argument("--backing", action="store_true", help="estimate chords from other pitched MIDI tracks")
    p.add_argument("--range", dest="bounds", type=int, nargs=2, metavar=("LOW", "HIGH"),
                   help="inclusive MIDI limits, e.g. 36 84 for C2 to C6")
    p.add_argument("--breaks", type=float, nargs="+", default=[], help="extra phrase breaks in beats from zero")
    p.add_argument("--chords", nargs="+", help="one symbol per bar, e.g. C G/B Am F,G (use ? to infer)")
    p.add_argument("--listen", action="store_true", help="also render piano WAVs using local FluidSynth and GM bank")
    p.add_argument("-o", "--out", type=Path, required=True, help="fresh folder for MIDI and Arrangement.json")
    p.set_defaults(fn=_action)

    p = sub.add_parser("isolate", help="extract dialogue from ONE recording, optionally using its own backing loop")
    p.add_argument("src", type=Path, help="local recording with speech and music or effects")
    p.add_argument("--start", type=float, default=0, help="start of excerpt in seconds")
    p.add_argument("--seconds", type=float, help="excerpt duration in seconds")
    p.add_argument("--method", choices=["auto","dialogue","repeat","faint"], default="auto",
                   help="auto uses a repeating bed when present, dialogue uses BandIt, repeat skips the model, faint searches a short window")
    p.add_argument("--device", choices=["auto","cpu","gpu"], default="auto")
    p.add_argument("-o","--out", type=Path, required=True, help="new folder for voice estimate, remainder, player and evidence")
    p.set_defaults(fn=_action)
    p = sub.add_parser("diff", help="align two versions of a recording and audition only the changes")
    p.add_argument("a", type=Path, help="reference audio")
    p.add_argument("b", type=Path, help="another bounce, encode or edit of the same performance")
    p.add_argument("--match-level", action="store_true", help="compensate a constant gain and polarity change in B")
    p.add_argument("--offset-samples", type=int, help="override alignment in 44100 Hz samples, positive if B starts with extra audio")
    p.add_argument("--at", type=float, help="start the player excerpt here in A, seconds (default near largest change)")
    p.add_argument("--robust", action="store_true", help="the background was played, rendered or encoded again "
                   "(drift, timing, level, EQ, codec): compare spectra on a time map instead of subtracting samples")
    p.add_argument("--strength", type=float, default=1.0, help="with --robust: how hard B covers A, 0.25-4 "
                   "(raise to remove more background, lower to keep more of the added part)")
    p.add_argument("--stems", action="store_true", help="the backgrounds are different music: split both into "
                   "stems (--separator) and compare part by part (only in A / shared / replaced)")
    p.add_argument("--stems-a", type=Path, help="with --stems-b: use these stem folders instead of separating "
                   "(vocals/drums/bass/guitar/piano/other .wav or .flac, e.g. a breakdown's work/stems)")
    p.add_argument("--stems-b", type=Path, help="B's stem folder, with --stems-a")
    p.add_argument("--separator", choices=("htdemucs_6s", "deformer"), default="htdemucs_6s", help="with --stems: "
                   "htdemucs_6s (6 stems, MIT) or deformer (12 stems, CC-BY-NC 4.0 non-commercial, needs a GPU)")
    p.add_argument("-o", "--out", type=Path, required=True, help="new directory for WAV, JSON and offline listening test")
    p.set_defaults(fn=_action)
    p = sub.add_parser("proof", help="measure a before/after change: loudness, true peak, tone, distance and what was removed")
    p.add_argument("before", type=Path, help="the audio before the change")
    p.add_argument("after", type=Path, help="the audio after the change (latency is aligned)")
    p.add_argument("--ref", type=Path, help="a clean reference: adds SI-SDR before and after")
    p.add_argument("--at", type=float, help="start the player excerpt here, seconds")
    p.add_argument("-o", "--out", type=Path, required=True, help="new folder for proof.json, PROOF.md, Removed.wav and Listen.html")
    p.set_defaults(fn=_action)
    p = sub.add_parser("dialogue", help="clean a voice take: hum, clicks, plosives, noise, room tail, sibilance; each stage proven")
    p.add_argument("src", type=Path, help="the voice take")
    p.add_argument("--skip", help="comma-separated stages to leave out: hum,clicks,plosives,noise,reverb,sibilance")
    p.add_argument("--noise-db", type=float, default=12.0, help="deepest noise reduction, dB (3-30, default 12)")
    p.add_argument("--ref", type=Path, help="a clean reference: adds SI-SDR before and after")
    p.add_argument("--at", type=float, help="start the player excerpt here, seconds")
    p.add_argument("-o", "--out", type=Path, required=True, help="new folder for Cleaned.wav, Removed-*.wav, PROOF.md, Listen.html")
    p.set_defaults(fn=_action)
    p = sub.add_parser("master", help="master a mix toward a reference: tone, width, loudness, true-peak limit, delivery report")
    p.add_argument("src", type=Path, help="the mix")
    p.add_argument("--reference", type=Path, help="a finished record to match (tone, width and loudness)")
    p.add_argument("--lufs", type=float, help="integrated loudness target (default: the reference's, else -14)")
    p.add_argument("--ceiling", type=float, default=-1.0, help="true-peak ceiling, dBTP (default -1)")
    p.add_argument("--max-eq", type=float, default=6.0, help="largest EQ move toward the reference, dB (default 6)")
    p.add_argument("--max-limit", type=float, default=6.0, help="deepest limiting allowed, dB (default 6)")
    p.add_argument("--skip", help="comma-separated steps to leave out: tone,width")
    p.add_argument("--no-codecs", action="store_true", help="skip the AAC/MP3 round-trip peak check")
    p.add_argument("--at", type=float, help="start the player excerpt here, seconds")
    p.add_argument("-o", "--out", type=Path, required=True, help="new folder for Master.wav, MASTER.md, master.json, Listen.html")
    p.set_defaults(fn=_action)
    p = sub.add_parser("model", help="learn a monophonic solo's instrument (harmonic + noise tables by register "
                       "and loudness) and its performance (Notes.mid, lanes.csv), re-render it, and prove the fit "
                       "on notes it never saw")
    p.add_argument("src", type=Path, help="a solo: one note at a time (voice, flute, sax, violin, bass line)")
    p.add_argument("--range", default="60-2000", help="pitch range LOW-HIGH in Hz to track (default 60-2000)")
    p.add_argument("-o", "--out", type=Path, required=True, help="new folder for MODEL.md, proof.json, instrument/, "
                   "performance/, render/, residual/")
    p.set_defaults(fn=_action)
    p = sub.add_parser("mics", help="measure clock drift and spill across two mono recordings of one event")
    p.add_argument("ref", type=Path, help="mic A, the reference timeline")
    p.add_argument("other", type=Path, help="mic B, recorded at the same event")
    p.add_argument("--repair", action="store_true", help="export aligned tracks and reduce supported close-mic spill")
    p.add_argument("-o", "--out", type=Path, required=True, help="new folder for mics.json, windows.tsv and edits")
    p.set_defaults(fn=_action)
    p = sub.add_parser("signals", help="locate repeated beeps, persistent tones and possible delayed copies")
    p.add_argument("src", type=Path, help="mono or stereo recording")
    p.add_argument("--reduce-echo", action="store_true", help="try a reversible edit for one fixed delayed copy")
    p.add_argument("-o", "--out", type=Path, required=True, help="new folder for signals.json, Listen.html and WAVs")
    p.set_defaults(fn=_action)
    p = sub.add_parser("room", help="read a recording's room (RT60/EDT per octave, blind), loop its room tone, and "
                       "with --dry or a sweep export its IR with DRR, C50, C80")
    p.add_argument("src", type=Path, nargs="?", help="the recording in the room")
    p.add_argument("--dry", type=Path, help="the same performance before the room (a close mic, a DI) or the sweep "
                   "that was played: exports IR.wav")
    p.add_argument("--tone-s", type=float, default=30.0, help="seconds of RoomTone.wav (default 30, use 0 to skip)")
    p.add_argument("--make-sweep", action="store_true", help="only write Sweep.wav to play in the room")
    p.add_argument("-o", "--out", type=Path, required=True, help="new folder for ROOM.md, room.json, RoomTone.wav, "
                   "IR.wav")
    p.set_defaults(fn=_action)
    p = sub.add_parser("align", help="put takes of the same part on the reference's clock (multi-resolution DTW, "
                       "onset-anchored), pitch unchanged: Aligned-<take>.wav and each time map")
    p.add_argument("ref", type=Path, help="the reference take (its clock is kept)")
    p.add_argument("takes", type=Path, nargs="+", help="takes to align to it")
    p.add_argument("-o", "--out", type=Path, required=True, help="new folder for Aligned-*.wav, align.json, ALIGN.md")
    p.set_defaults(fn=_action)
    p = sub.add_parser("comp", help="build one take from the cleanest phrase of several: align, cut at shared quiet "
                       "points, score clipping/clicks/dropouts/extra sound/disagreement, crossfade")
    p.add_argument("takes", type=Path, nargs="+", help="two or more takes of the same part")
    p.add_argument("--ref", type=Path, help="whose clock the comp keeps (default: the first take)")
    p.add_argument("--pick", help="take number per phrase, comma separated; - keeps the score's choice (e.g. 1,-,3)")
    p.add_argument("-o", "--out", type=Path, required=True, help="new folder for Comp.wav, Aligned-*.wav, comp.json, "
                   "COMP.md")
    p.set_defaults(fn=_action)
    p = sub.add_parser("session", help="a folder of raw tracks in, a prepped mix session out (REAPER and DAWproject)")
    p.add_argument("src", type=Path, help="folder of tracks (subfolders are read too)")
    p.add_argument("--match", type=Path, metavar="ROUGH",
                   help="set faders and pans to rebuild this rough mix (default: a file in the folder named rough, mix or ref)")
    p.add_argument("--balance", action="store_true", help="a plain starting balance by role instead")
    p.add_argument("--align", action="store_true",
                   help="also line up close microphones on one source in time (kick in/out, snare top/bottom, DI and amp)")
    p.add_argument("--copy", action="store_true", help="copy the audio in, so the project folder can be moved or sent")
    p.add_argument("--bpm", type=float, help="the tempo, if you know it")
    p.add_argument("-o", "--out", type=Path, required=True,
                   help="new folder: Session.RPP, Session.dawproject, SESSION.md, session.json, Rough.wav")
    p.set_defaults(fn=_action)
    p = sub.add_parser("declip", help="rebuild clipped peaks (A-SPADE); every intact sample stays as it was")
    p.add_argument("src", type=Path)
    p.add_argument("--threshold", type=float, metavar="DBFS",
                   help="treat everything beyond this level as clipped (default: find the ceiling per channel)")
    p.add_argument("--fit", action="store_true", help="turn the result down to a -1 dBFS peak")
    p.add_argument("--at", type=float, help="where the listening page starts, in seconds")
    p.add_argument("-o", "--out", type=Path, required=True,
                   help="new folder: Declipped.wav, Added.wav, Listen.html, declip.json, DECLIP.md")
    p.set_defaults(fn=_action)
    p = sub.add_parser("inpaint", help="spectral repair in a time/frequency box: take out a cough, squeak, phone or "
                       "siren, or fill a dropout or gap from the sound around it; --find lists candidate boxes")
    p.add_argument("src", type=Path, help="the recording")
    p.add_argument("--box", action="append", help="START-END seconds, optionally @LOW-HIGH Hz (repeatable), "
                   "e.g. 3.2-3.45@500-4000")
    p.add_argument("--method", choices=("auto", "attenuate", "replace", "ar"), default="auto",
                   help="auto: ar for full-band boxes up to 30 ms, else attenuate")
    p.add_argument("--strength", choices=("gentle", "normal", "strong"), default="normal",
                   help="attenuate only: how readily a cell counts as the intruder")
    p.add_argument("--find", action="store_true", help="only list candidate boxes (inpaint.json), change nothing")
    p.add_argument("-o", "--out", type=Path, required=True, help="new folder for Repaired.wav, Removed.wav, "
                   "inpaint.json, INPAINT.md")
    p.set_defaults(fn=_action)
    p = sub.add_parser("fxmatch", help="read what was done to a sound from its dry and processed takes (compressor, "
                       "saturation, EQ, reverb, width), prove the fit, and apply the same chain to new audio")
    p.add_argument("dry", type=Path, help="the unprocessed take")
    p.add_argument("wet", type=Path, help="the same take after the chain (aligned automatically)")
    p.add_argument("--apply", type=Path, help="run this file through the estimated chain (Applied.wav)")
    p.add_argument("-o", "--out", type=Path, required=True, help="new folder for FX.md, fx.json, Model.wav, "
                   "Residual.wav, IR*.wav")
    p.set_defaults(fn=_action)
    p = sub.add_parser("look", help="see a recording as a listener hears it: one PNG sheet (reassigned spectrogram, "
                       "mel, chroma, contrast, noise vs tone, onsets, tempogram) and its numbers; two files: B - A")
    p.add_argument("src", type=Path, help="the recording (A when a second file is given)")
    p.add_argument("other", type=Path, nargs="?", help="optional B: drawn on A's clock with the difference B - A")
    p.add_argument("--start", type=float, default=0.0, help="look from here, seconds")
    p.add_argument("--length", type=float, help="look at this many seconds (short = sharper detail)")
    p.add_argument("-o", "--out", type=Path, required=True, help="new folder for Look.png, LOOK.md, look.json")
    p.set_defaults(fn=_action)
    p = sub.add_parser("stems", help="split a song into 6 (htdemucs_6s) or 12 (DeFormer) stems and check the split")
    p.add_argument("src", type=Path, help="the song")
    p.add_argument("--model", choices=("htdemucs_6s", "deformer"), default="htdemucs_6s", help="separator: htdemucs_6s "
                   "(6 stems, MIT) or deformer (12 stems, CC-BY-NC 4.0 non-commercial, needs a GPU)")
    p.add_argument("--ckpt", type=Path, help="DeFormer checkpoint (default: REA_AUDIO_DEFORMER_CKPT, else models/deformer/)")
    p.add_argument("-o", "--out", type=Path, required=True, help="new folder for the stems, Residual.wav, STEMS.md, stems.json")
    p.set_defaults(fn=_action)
    p = sub.add_parser("picture", help="play a timed cue sheet or Studio motion cues as editable music")
    p.add_argument("sheet", type=Path, help="local JSON with events or motion.cues.v1")
    p.add_argument("-o", "--out", type=Path, required=True, help="new folder for MIDI, stems and evidence")
    p.add_argument("--video", type=Path, help="H.264 picture, keep existing sound by default")
    p.add_argument("--action", type=Path, help="optional aligned action or dialogue track")
    p.add_argument("--replace", action="store_true", help="omit the prior soundtrack in the comparison copy")
    p.set_defaults(fn=_action)
    p = sub.add_parser("score", help="write an editable four-scene score to picture with optional speech ducking")
    p.add_argument("-o", "--out", type=Path, required=True, help="new folder for MIDI, audio and timing")
    p.add_argument("--style", choices=["pocket", "orbit", "garage"], default="pocket")
    p.add_argument("--take", type=int, default=0, help="repeatable arrangement number")
    p.add_argument("--seconds", type=float, default=16, help="cut length (6 to 60 seconds)")
    p.add_argument("--dialogue", type=Path, help="an optional voice track starting at frame zero")
    p.add_argument("--rise", type=float, nargs=3, action="append", default=[],
                   metavar=("START", "END", "HITS"), help="rise with a picture action and accent its landing")
    p.add_argument("--hook", type=Path, help="play a local sound as the melody (first 1.5 seconds)")
    p.add_argument("--root-note", type=int, default=72, help="recorded MIDI note for the hook, default C5")
    p.set_defaults(fn=_action)
    p = sub.add_parser("kit", help="cut a drum recording into playable pads, SFZ and a new groove")
    p.add_argument("src", type=Path, help="local drum loop, stem or percussion recording")
    p.add_argument("-o", "--out", type=Path, required=True, help="new folder for the kit")
    p.add_argument("--bpm", type=float, default=112, help="tempo of the new pattern (50 to 220)")
    p.add_argument("--start", type=float, default=0, help="start of the selected audio in seconds")
    p.add_argument("--seconds", type=float, default=30, help="excerpt length, up to 120 seconds")
    p.add_argument("--pads", type=int, default=8, help="maximum hits to keep (1 to 12)")
    p.set_defaults(fn=_action)
    p = sub.add_parser("cats", help=cats.DESCRIPTION)
    cats.options(p)
    p.set_defaults(fn=_action)
    p = sub.add_parser(
        "episode",
        help="make a private guess-the-song film, player and editable score from one sound",
    )
    p.add_argument("src", type=Path, help="short sound that supplies every instrument")
    inp = p.add_mutually_exclusive_group(required=True)
    inp.add_argument(
        "--score",
        type=Path,
        help="MIDI with a lead track and optional kick, snare, hat, bass and keys",
    )
    inp.add_argument(
        "--song", type=Path, help="local steady-tempo song, with an exposed lead"
    )
    p.add_argument("--title", required=True, help="answer on the reveal frame")
    p.add_argument("--artist", required=True, help="artist credit")
    p.add_argument(
        "--sound-label", default="sound", help="short label, e.g. meow or clap"
    )
    p.add_argument(
        "--bars",
        type=int,
        choices=[4, 8, 12, 16],
        default=8,
        help="length of the hook in bars of 4/4",
    )
    p.add_argument(
        "--start-beat",
        type=float,
        help="first downbeat of the MIDI hook, zero-based quarter notes",
    )
    p.add_argument(
        "--start",
        type=float,
        help="time of the first downbeat of the audio hook, seconds",
    )
    p.add_argument("--bpm", type=float, help="song tempo in BPM or MIDI tempo override")
    p.add_argument(
        "--no-video",
        action="store_true",
        help="make only the score, kit, WAVs and animated player",
    )
    p.add_argument(
        "-o", "--out", type=Path, required=True, help="new private episode folder"
    )
    p.set_defaults(fn=_action)
    p = sub.add_parser(
        "flip",
        help="turn one short sound into six playable instruments and render MIDI",
    )
    p.add_argument("src", type=Path, help="local 0.1 to 12 second recording")
    p.add_argument(
        "--expressive",
        action="store_true",
        help="slide the lead into pitch and bend its release",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--score",
        type=Path,
        help="MIDI tracks named kick, snare, hat, bass, keys, lead or source",
    )
    mode.add_argument(
        "--bpm", type=int, help="demo score tempo from 70 to 180 (default 128)"
    )
    p.add_argument(
        "--no-player", action="store_true", help="skip embedding the audio in Play.html"
    )
    p.add_argument("-o", "--out", type=Path, required=True, help="new output folder")
    p.set_defaults(fn=_action)
    p = sub.add_parser(
        "map",
        help="index short sounds from any local recordings for listening and search",
    )
    p.add_argument(
        "src",
        type=Path,
        nargs="+",
        help="local files in source index order, starting at 0",
    )
    p.add_argument(
        "--window",
        type=float,
        default=0.5,
        help="seconds per region from 0.1 to 10 (default 0.5)",
    )
    p.add_argument(
        "--data-only",
        action="store_true",
        help="omit the audio player and keep just CSV, JSON and NumPy",
    )
    p.add_argument("-o", "--out", type=Path, help="new sound map folder")
    p.set_defaults(fn=_action)
    p = sub.add_parser(
        "neighbors",
        help="retrieve similar sounds by region id or time from a saved map",
    )
    p.add_argument("folder", type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--like", type=int, help="zero-based region id")
    g.add_argument("--at", type=float, help="seconds in the selected source")
    p.add_argument(
        "--source", type=int, default=0, help="zero-based source for --at (default 0)"
    )
    p.add_argument(
        "--other", action="store_true", help="only return matches in different files"
    )
    p.add_argument(
        "--limit",
        type=int,
        default=6,
        help="number of matches from 1 to 100 (default 6)",
    )
    p.set_defaults(fn=_action)
    p = sub.add_parser(
        "cut", help="extract a time range or transcode an audio file with FFmpeg"
    )
    p.add_argument("src", type=Path)
    p.add_argument(
        "--start", type=float, default=0.0, help="seconds from start (default 0)"
    )
    p.add_argument(
        "--end", type=float, help="stop time in seconds (default end of source)"
    )
    p.add_argument(
        "-o",
        "--out",
        type=Path,
        required=True,
        help="new WAV, AIFF, FLAC, MP3, M4A, OGG or Opus file",
    )
    p.set_defaults(fn=_action)

    def tools(args):
        visible = {
            a.dest: a.help
            for a in sub._choices_actions
            if not (a.help or "").startswith("(internal)")
        }
        if args.command:
            if args.command not in visible:
                raise SystemExit("Unknown command. Run rea-audio tools for the list.")
            result = dict(
                command=args.command,
                description=visible[args.command],
                **_describe(sub.choices[args.command]),
            )
        else:
            result = dict(
                schema="rea-audio/tools/1",
                commands=visible,
                detail="rea-audio tools COMMAND",
                examples=[
                    "run song.wav --quick --playable",
                    "motion take.wav --fps 30 -o animation",
                    "cues recording.wav -o markers",
                    "arrange melody.mid --range 36 84 -o piano",
                    "restore old-take.wav -o restored",
                    "diff first.wav second.wav -o changes",
                    "picture examples/question.json -o answer",
                    "cats",
                    "cats song.wav --title Hook -o my-cats",
                    'episode meow.wav --score hook.mid --title "My song" --artist "My band" -o quiz',
                    "flip knock.wav -o band",
                    "kit drums.wav -o pads",
                    "voice performance.wav --reference reference.wav -o take",
                    "map one.wav two.wav -o sounds",
                    "neighbors sounds --at 1.5 --other",
                    "cut two.wav --start 1.5 --end 2.0 -o clip.flac",
                ],
            )
        print(json.dumps(result, indent=1))

    p = sub.add_parser(
        "tools", help="show available commands or a command's arguments as JSON"
    )
    p.add_argument("command", nargs="?")
    p.set_defaults(fn=tools)
