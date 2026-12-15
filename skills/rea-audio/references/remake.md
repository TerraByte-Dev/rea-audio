# Remake: the sounds, LMMS, the FL Studio kit, MIDI, Keys, prompts, REAPER

`rea-audio run` writes the base remake. `apply-review`, `refine` and `correct` rewrite those files,
and `rea-audio outputs out/<slug>` rewrites them from `track.json` by hand (no models re-run; the
instruments come from the cache in `work/instruments.json`). Paths below are relative to
`out/<slug>/`; the exact names are in AUDIO.md's map and the `files` object `run` printed. Hand the
user absolute paths.

What gets written depends on `REA_AUDIO_DAWS` (comma list, default `lmms,kit`):

| Value | Writes |
|---|---|
| `lmms` | `<slug>.mmp` at the top of the breakdown folder |
| `kit` | `remake/kit/`: padded WAVs + MIDI + README for FL Studio, Ableton, Logic, Cakewalk |
| `reaper` | `<slug>.RPP` (opt-in: `REA_AUDIO_DAWS=lmms,kit,reaper` when the user asks for REAPER) |

Speech uses a delivery script and a recording chain. The musical files below apply to songs.

What a remake is and is not: the **samples are the real sounds**, cut from the separated stems.
The **patches** are a synth's best fit to those samples, scored by `match`. The **MIDI** is a sketch
made from measurements, good enough to play along with, learn from and rebuild the track in a DAW;
it is not the original parts. The published ceilings for these kinds of models (not yet measured on
this tool): beats ~86-93% F1, pop chords ~84-90% (~64% on jazz), vocal melody pitch-class ~67-82%;
the drums are a sketch and the bass has no measured number yet. Say that once when handing it over.

## The sounds (`remake/instruments/`)

One folder per instrument the tool found, `NN-role/` (`01-kick/`, `08-screech/`...). Read
`audio/instruments.md` first: one block per sound with where it plays, the evidence for its name, how
the sample was cut, and the patch in plain words.

| File | What it is | Use it for |
|---|---|---|
| `sample.wav` | the sound itself, cut from the track: a median of hits that replay the same recording (drum machines, one-shots) lined up on the attack, else the cleanest single hit | load it in a sampler: this is the closest you get to the original |
| `best_hit.wav` | that one cleanest hit, raw | when the median sounds smeared |
| `recreated.wav` | the fitted synth patch, rendered | A/B it against `sample.wav` before you rebuild it |
| `patch.json` | every knob of the patch with its unit, `how_to` (the patch in plain words) and `match` | rebuilding the sound in a synth |
| `instrument.sfz` | pitched sounds only: the sample mapped across the keyboard | playing a melody with it |
| `../kit.sfz` | every sound on one key: drums on General MIDI keys (kick 36, snare 38, clap 39, closed hat 42, crash 49), the rest from 60 up | playing the whole kit from one keyboard / the drum MIDI |
| `../instruments.json` | the inventory with every measurement | programs |

- **match**: how close `recreated.wav` gets to `sample.wav`, 0-1. 0.85 or more = close; 0.6-0.85 =
  same family, clearly different; under 0.6 = a starting point only: use the sample.
- Voices are extraction only (a voice is not a synth patch). A riser that rises in pitch (not a
  noise sweep) has no patch either: the noise-sweep model can't make it.
- A patch's model name (`kick`, `snare`, `tonal`...) is the recipe it was rebuilt with, not what the
  sound is: a gravel footstep fitted with the noise + body model is still a `noisy burst~`.

**Load a sample:**

- **FL Studio**: drag `sample.wav` from the file browser (or Explorer) onto the Channel Rack; it
  opens in the Sampler. For a pitched sound, set the Sampler's root note to the note in
  `audio/instruments.md` (the **Pitch** line) so the keys play in tune.
- **LMMS**: drag `sample.wav` from LMMS's file browser into the Song Editor (it becomes an
  AudioFileProcessor track), or load it into an existing AudioFileProcessor; for a pitched sound,
  set the track's base note to the note in `audio/instruments.md`.
- **kit.sfz / instrument.sfz** need an SFZ player plugin such as sfizz (free). The `.sfz` points at the
  WAVs next to it, so keep the `remake/instruments/` folder together. Without an SFZ player, load each
  `sample.wav` into its own sampler channel instead.

**Rebuild in a synth**: the `how_to` line works in any subtractive synth: Vital (free), Serum, FL
3xOsc / Sytrus, LMMS TripleOscillator. A kick is a sine with a fast falling pitch envelope into a
distortion / soft clipper (FL: the Kick plugin, or 3xOsc + a pitch envelope + Fruity Soft Clipper).
A tonal patch gives the wave, unison voices + detune, filter cutoff, ADSR, drive and the pitch glide
at the note start. Set the knobs, render, compare with `sample.wav`, adjust by ear.

## LMMS project (`<slug>.mmp`, at the top of the breakdown folder)

LMMS 1.2.2 XML, opened by double-click (or File > Open in LMMS):

- **Melody, bass, chords and drums** use fitted synths or rendered sounds when available.
  General MIDI is a fallback. Read `LISTENING-GUIDE.md` for the track list. Double-click a
  section pattern to open its notes in the Piano Roll.
- **Original (reference)**: the song as a sample track, **muted**: the remake is what plays; unmute or
  solo it to A/B.
- LMMS 1.2 has no timeline markers, so the section list is also in the project notes.
- LMMS takes whole BPM. A steady 190.04 BPM song uses mostly 190 with occasional bars at 191
  to keep the grid aligned. Those small tempo changes are rounding corrections.
- Paths inside the project are absolute. Keep its audio helpers and SoundFonts in place.
- To use the real sounds in it, add an AudioFileProcessor track per `sample.wav` (above) and copy the
  Drums pattern's notes onto it, or swap a part's Sf2 Player for the matching sample.

## Compare a song by ear

Run `rea-audio audition out/<slug>` or add `--audition` when running the breakdown.
LMMS must be installed. The default project stays in place. Audition renders it, then fits
an alternate project from the last analysis when there is enough repeated evidence. Save
personal edits elsewhere. An alternate is a fresh arrangement and won't include manual edits.

- `audition/index.html` switches between loudness-matched renders on one timeline.
- `audition/comparison.wav` plays the source and proposed remake in pairs.
- `audition/comparison.json` gives full-mix errors, windows and changes to the notes and sounds.
- `audition/spectral.mmp` and adjacent SoundFonts appear only for supported fits. The
  alternate can change pitches, velocities and note endings, skip notes on silent stems,
  mute likely duplicate layers and recover a missing opening kick or a coincident accent.

The comparison retains latency and tempo drift after removing the pickup. A smaller band
error can coexist with wrong notes or a less accurate volume curve. Listen before choosing.
After changing the analysis or the saved project, run audition again to refresh the comparison.

## The kit for FL Studio, Ableton, Logic, Cakewalk (`remake/kit/`)

No project format to fight: every file starts at time 0 and lines up.

| File | Holds |
|---|---|
| `00-original.wav` | the song, padded at the start so its downbeats land on bar lines |
| `stem-<name>.wav` | each separated stem, padded the same way (sound effects: the speech / music / effects split) |
| `full.mid melody.mid bass.mid chords.mid drums.mid` | the MIDI parts on the song's tempo map; tick 0 = time 0 of the padded audio |
| `README.txt` | the tempo, the key~, where song bar 1 is, and the steps per DAW |

**FL Studio** (first-class):

1. New empty project. **File > Import > MIDI file**, pick `remake/kit/full.mid`: it sets the tempo
   (and the tempo changes, if the song has any) and makes one channel per part.
2. Drag the WAVs from `remake/kit/` into the Playlist **at bar 1**. They are already padded: don't
   move them.
3. Put the sounds on the parts: drag a `remake/instruments/NN-role/sample.wav` onto the Channel Rack
   and give it the drum or bass notes (Piano roll: copy them from the imported channel).

**Ableton Live**: set the project tempo to the BPM in `README.txt`, drag the WAVs and the `.mid` files
onto separate tracks at 1.1.1, and **turn Warp off** on the WAVs (or they stretch).
**Logic Pro**: File > Import > MIDI File (`full.mid`) imports the tempo; drag the WAVs to bar 1 and
don't let Logic follow the audio's tempo. **Cakewalk**: open `full.mid`, then drag the WAVs to the
start of the timeline. **LMMS**: skip the kit, open `<slug>.mmp`.

## MIDI (`remake/midi/`)

| File | Holds | Source |
|---|---|---|
| `full.mid` | every part below, Type 1, one track each | |
| `melody.mid` | lead line (MIDI channel 1, a GM lead-synth sound) | SheetSage2: the vocal line, the instrumental lead where the voice rests |
| `bass.mid` | bass line (ch 2, GM electric bass) | basic-pitch on the separated bass stem, one note at a time, octave-checked against chord roots |
| `chords.mid` | block chords, close position from E3 (ch 3, GM piano) | the final chord chart (`harmony.md`), voiced by `chord_voicing` |
| `drums.mid` | kick 36 / snare 38 / hat 42 (ch 10) | onset detection per frequency band on the drum stem: a sketch; the same keys as `kit.sfz` |

For a beat-driven or non-tonal track, `chords.mid` follows chords the tools could barely read: the
overview says so (`## Harmony~ (kept short)`). Lean on the drums, bass and the samples instead.

Every file's first track is **Tempo map + sections**: tempo events, time signature, key
signature and one marker per section (`Chorus [E]` = section name~ + pattern letter).

**The tempo map follows the song, not a click.** There is one tempo event per bar, computed so
each MIDI bar line lands on the song's real downbeat. A song that drifts (live band, rubato) still
lines up all the way through. Don't "fix" it to one BPM in the DAW: that breaks the alignment.
If the user wants a fixed grid to produce over, use the summary BPM in a new project and treat the
MIDI as reference, not as an overlay.

**The pickup bar.** Audio before the first downbeat (count-in, pickup notes, silence) becomes its
own bar at the start: n beats long in n/4, with a tempo chosen so it lasts exactly that long.
MIDI tick 0 is therefore the first sample of the audio. Consequence the user must know:

- **DAW bar 2 = song bar 1** (when there is a pickup). Every "bar N" in AUDIO.md and the report is
  song numbering; in the DAW it is bar N+1. `rea-audio files` prints `pickup_beats` and
  `song_bar1_is_daw_bar` (from `remake/midi/meta.json`); the kit README says it too. Read those
  instead of assuming.
- An intro longer than one bar that the beat tracker missed becomes whole bars instead, so the
  offset can be more than one bar; `song_bar1_is_daw_bar` says how many.
- Without the kit: put the original audio at the very start of the project (time 0) and import the
  MIDI at time 0 with "import tempo map" on.

## Keys piano file (`remake/keys/<slug>-piano.mid`)

One two-hand piano MIDI to practise in Keys (`.../02-Projects/06-library/Keys`, which imports MIDI
itself; don't describe Keys menus you have not seen - say "open it in Keys").

- Right hand: the sung line; the instrumental lead fills where the voice rests. Each phrase sits in
  one octave around B-flat 4.
- Left hand: a pattern per section name~ (held root + 5th in intro/verse/outro, moving on
  half-bars in pre-chorus/interlude, octave + 5th on each beat in the chorus), notes that would
  clash with the tune dropped.
- **One constant tempo and time signature** (Keys reads one of each, and a practice click should
  not wander). Above 160 BPM it is written at **half time**: Crazy Rainbow (190 BPM) is written at
  95, so it reads like ordinary sheet music. Same music, counted slower - tell the user.
- Keys has no pickup bars: audio before song bar 1 becomes a lead-in bar of rest.

It is an *arrangement* (what a pianist would play to suggest the song) built from inferred melody,
chords and section names, not a transcription of a piano in the recording. Say so. For a track with
little readable harmony it is a weak arrangement: say that too.

## AI-music prompt plan (`remake/prompts.md`)

Text only. One whole-song style line plus one line per section in the shape music generators take:
style tags, a structure tag (`[Intro]`, `[Verse]`, `[Chorus]`...), BPM, meter, energy, which parts
play. Built from measured facts (tempo, form, energy, stem activity) and inferred ones marked `~`
(key, chords, instruments).

Rules:
- **Never generate.** Using it in a music generator (Suno, Udio, any API) spends credits or money:
  state the cost and get an explicit yes first. By default the user pastes it in themselves.
- Describe the sound; never name the artist or song, and never include the original lyrics.
- Keep inferred values marked (`G major~`): the generator doesn't care, the user does.
- A prompt plan recreates a *style*, not the track. Say so.

## REAPER project (`<slug>.RPP`, opt-in)

Written only when `REA_AUDIO_DAWS` includes `reaper` (`REA_AUDIO_DAWS=lmms,kit,reaper rea-audio
outputs out/<slug>`). An `.RPP` from an earlier run can still sit in the folder; AUDIO.md's map says
"may be out of date" when it is older than the current MIDI. A plain-text REAPER project that opens
with everything lined up on the original audio:

- the **tempo map** (one square tempo point per bar; the pickup bar is the first point);
- **Original mix** (`work/master.wav`), unmuted;
- a folder **Stems (guides)**: one muted track per separated stem;
- **Melody / Bass / Chords / Drums** MIDI tracks referencing `remake/midi/<part>.mid`, at -6 dB, on
  stock ReaSynth. **Drums have no instrument** until the user drops a sampler on that track (load
  `remake/instruments/kit.sfz` in an SFZ player there);
- **regions** per section (`Chorus [E]`) and a **marker per chord change** (inferred; a chord ending
  in `?` is one the two chord readers disagreed on).

Media paths are relative: keep the `out/<slug>/` folder together. Missing media = the D: drive
(where `out/` lives) is unplugged.

## Hear it alone (`listen/`)

Small MP3s for the report's players: `chords`, `bass`, `melody`, `drums` (the remake MIDI played by
FluidSynth on a General MIDI soundfont - plain sounding on purpose: they show the notes),
`stem-<name>` (each separated stem as the separation model heard it) and `original`. Point the user
here, or at the report, when they ask "what does the bass actually do". For "what does the kick
sound like on its own", point at `remake/instruments/01-kick/sample.wav`.
