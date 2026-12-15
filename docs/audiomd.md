# The AUDIO.md package (format 1)

The audio twin of rea-video's VIDEO.md. A breakdown's output directory is the package: `AUDIO.md` plus
`audio/`. Agents read it to answer questions about a song ("what is it made of", "how do I make that kick",
"what chords are in the chorus", "why does the drop hit") without opening `track.json`; programs read its sidecars. Writer and validator:
`rea_audio/audiomd.py` (`write(track, out)`, `check(out)`, `read(out)`); CLI: `rea-audio check <dir>`.

## Read it layer by layer

| Level | Where | Size | Holds |
|---|---|---|---|
| L0 card | `AUDIO.md` front matter | <= 300 tokens | what it is and what it is made of, tempo, key~, form~, confidence, sidecar paths |
| L1 overview | `AUDIO.md` body | 1.5-3k tokens | verdict, **what it is made of** (one line per instrument), one sound-design line, structure (form, key/tempo/feel), arrangement, harmony (compact; one line when the tools are unsure of it), mix, what is unconfirmed, refine passes, the map |
| L2 sounds | `audio/instruments.md` | ~250 tokens an instrument | one block per instrument: role~, hits, where, evidence, sample, the rebuilt patch from `patch.json` + match, files |
| L2 spine | `audio/form.md` | ~60 tokens a section | one line per section in a ```` ```audiomd-form ```` block |
| L2 topics | `audio/harmony.md rhythm.md arrangement.md sound-design.md mix.md remake.md` | 0.3-0.9k each | one topic each |
| L3 | `audio/sections/NN.md`, `audio/stems/<stem>.md` | ~0.5-1k each | one section / one separated part |
| L4 | `audio/chords.lab beats.csv tempo.csv sections.csv`, `track.json`, `remake/` (incl. `remake/instruments/instruments.json`), `work/stems/` | - | data for programs |

A cold reader needs the card and the overview (about 2.5-3k tokens for a 4-minute song with 12 instruments). "How do I make that sound / give me
the kit" opens `audio/instruments.md`; "what happens when" opens `form.md`, then a section file to check one section.

**The track is read for what it is.** The overview leads with the sounds the track is made of (the instrument lab,
`rea_audio/instruments.py`), then its structure, then theory. Harmony is kept to one line, with the reason, when the
key confidence is under 0.6 or under 60% of the sections have readable chords (`harmony.tonal_share`); a hardstyle or
industrial track is not described as a chord progression the tools cannot read. `audio/harmony.md` keeps the detail.

## Measured vs inferred

- A **bare key** is measured by the tools: times, bars, loudness, levels, tempo, pattern letters, transitions.
- A key ending in **`~`** is inferred: `key~`, `form~` (section names), `chords~`, `notes~`; `inst~` and `made~`
  are reserved for instrument and production guesses.
- Section and stem files have a `## Measured` and a `## Inferred (~)` heading; nothing inferred goes under Measured.
- Chord-template scores are **cosine similarities, not probabilities**, and are labelled that way.
- Stem names are the separator's buckets (htdemucs_6s), not confirmed instruments.
- Instrument roles (`kick~`, `pitched kick tail~`, `distorted moving lead (screech)~`, `noisy burst~`) are inferred from
  the measured features in `instruments.json` `evidence`; hits, times, pitch, the sample and the match are measured. A
  patch is described by its recipe (`noise + tone body (synth model snare)`), never by a drum name it does not have.
- `match` (instruments) = how close the fitted synth patch gets to the extracted sample, 0-1 (`rea_audio.synth.score`):
  >= 0.85 close, 0.6-0.85 same family but clearly different, < 0.6 a starting point only (use the sample).
- A **proxy** is a measured number that stands in for a production choice (sound design: "tail at 49 Hz" is
  measured, "the kick was tuned to the key" is inferred from it). `audio/sound-design.md` says so in its title
  and in every heading; the class of the lead synth is marked `~`.
- The verdict sentence names the key as `probably in <key>~`.
- `confidence` (card) = mean of three agreements between independent readers: key confidence, share of chords
  whose root both chord readers agree on, tempo agreement (1.0 same, 0.5 double/half/other, 0.75 one reader).
- `open_questions` = number of entries in `track.json` `flags` (these include `review`: review items answered
  "unsure"); the overview lists them under "Unconfirmed", plus standing caveats (section names are guesses,
  chord-reader disagreements or a single chord reader, sketch transcriptions).

## The card (L0)

```yaml
audiomd: 1
kind: song                # song | sfx | speech
name: crazy-rainbow       # slug: [a-z0-9] and single hyphens
description: ...          # what it is and what it is made of first ("made of 12 sounds: kick, snare, ...")
source: {file, sha256_head, duration, sample_rate, codec, lossy, audible?: [start, end]}   # audible: only when
                          #   leading / trailing silence was trimmed (track.audible); sections end at audible[1]
sections: 17
bars: 172                 # song only (an sfx card has events: and families: instead,
                          #   and no sections, bars, tempo, key~ or form~)
tempo: {bpm, stability, meter, from_to?: [start_bpm, end_bpm]}   # song only; from_to when the tempo speeds up / slows down
key~: {name, confidence, drone?, between?}   # song only; drone = "drone on G#~ ..." (no chords charted),
                                         #   between = [key, key] when the copy sits >30 c off A440
form~: In-V-V-Pre-C-C-...                # song only
lang: en
confidence: 0.87
readers: [tools]          # tools | model | agent | human
open_questions: 0
tracks: {chords: audio/chords.lab, beats: audio/beats.csv, tempo: audio/tempo.csv,
         sections: audio/sections.csv, midi: remake/midi/full.mid, midi_<part>: ...,
         instruments: remake/instruments/instruments.json}    # instruments: when the lab ran
generator: {name: rea-audio, version}
```

## The overview (L1)

Headings in order: verdict (length, `made of N sounds (kick~, ...)`, tempo, `probably in <key>~`; the chord loop and
the chorus chords only when harmony is not kept short), what it is; `## What it is made of` (one line per instrument:
role~, stem, hits, pitch, time span and busiest section, how it was rebuilt + match, its folder; what was left out;
where to load them: `kit.sfz`, `<slug>.mmp`, `remake/kit/`, the `.RPP` if present); `## Sound design` (one line:
kick length, pitch sweep, tail note vs key~, kick-on-beat share, reverse bass and pump when detected, lead synth
class~); `## Structure` (form~ + patterns, key~ with the three key readers' picks when they disagree, tempo, feel);
`## Arrangement`; `## Harmony~ per pattern`, or `## Harmony~ (kept short)` with the reason; `## Mix`;
`## Unconfirmed` (plus the instrument caveat: names inferred, how many patches match under 0.6); `## Passes` (only
when `work/refine/passes.jsonl` exists: one line per `refine` pass, its result and the before -> after numbers that
moved, then what is still untried); `## Map`; `## How to read`. No `## What it is made of` when the lab has not run;
`No instruments extracted (<error>).` when it failed.

## Topic files (L2)

| File | Holds | Read it for |
|---|---|---|
| `audio/harmony.md` | key~ with the three key readers (note histogram, SheetSage2, chords: home-chord share, first/last/most-held chord) in one table, the key the tools picked before the chords switched it, chord time in the key's scale, chord-reader agreement (or "one chord reader only"), progression per pattern, chords outside the key | what chords / what key |
| `audio/rhythm.md` | tempo, meter, tempo per section, feel | how fast / how it grooves |
| `audio/arrangement.md` | section x stem matrix, entrances and exits | what plays when / why it hits |
| `audio/sound-design.md` | from `track.json` `sound`: kick anatomy table (attack, length, start and tail pitch, sweep, distortion; each with a plain line), tail note vs the current key~ (recomputed, the stored reading is named when it was taken against an older key), kick-on-beat share (four-on-the-floor), reverse bass, sidechain pump depth + a 16-step one-beat bar, lead synth class~. "Not measured" when `sound` is missing, empty or `{proxy, error}` | how the sounds are made / why the kick hits |
| `audio/mix.md` | loudness, peaks, stereo, bands, per-bar loudness | how it is mixed |
| `audio/instruments.md` | from `remake/instruments/instruments.json` + each `patch.json`: a how-to-use block (sample.wav in FL Sampler / LMMS AudioFileProcessor, `kit.sfz` in an SFZ player such as sfizz, the patch in a synth, what match means), then one `## NN-role: label~` block per instrument in manifest order: plays (hits, stem, time span, busiest sections), pitch (the sampler root note), why~ (the evidence sentence), sample (how it was cut, length, level), rebuild~ (the patch's plain-words recipe + match) or "none" (vocals, tonal risers), files + kit key; then `## Left out` | what is it made of / how do I make that kick / give me the kit |
| `audio/remake.md` | the sounds (`remake/instruments/`), a project to build in (`<slug>.mmp` for LMMS, `remake/kit/` for FL Studio / Ableton / Logic / Cakewalk, the `.RPP` only if present), the parts as MIDI, Keys | rebuilding the track |

## The map (L1)

A ```` ```audiomd-map ```` block in the `AUDIO.md` body, one line per file: `path | tokens | what - when to read`.
`tokens` is `-` for non-text entries. A path may be a glob (`audio/sections/*.md`, tokens = average per file) or
a directory ending in `/`. `audio/instruments.md` is the first line when it exists. Remake lines, each only when it
exists: `remake/instruments/instruments.json`, `remake/instruments/kit.sfz`, `remake/instruments/*/sample.wav`,
`remake/instruments/*/recreated.wav`, `remake/instruments/*/patch.json`, `<slug>.mmp` (LMMS), `remake/kit/`,
`<slug>.RPP` (REAPER is opt-in: `REA_AUDIO_DAWS=lmms,kit,reaper`; an `.RPP` older than `remake/midi/full.mid` is
labelled possibly out of date), `remake/kit/README.txt`.

## The spine (L2): `audio/form.md`

```
#05 49.52-59.62 | bars 39-46 | pattern E | form~ chorus | chords~ G B Em Fdim C G/B Am7 D | energy 0.93 (-9.2dB) | stems drums bass vocals other guitar | transition continue -1.0dB
```

- Head: `#<n> start-end`, seconds. Then ` | key value` pairs in this order: `bars`, `pattern` (letter; similarity
  0-1 on repeats), `form~`, `chords~` (`(A B)x4` = played 4 times; a chord spanning a boundary counts in the
  section it overlaps most), `energy` (rank 0-1 within this song + average dB), `stems` (parts on, loudest
  first), `transition` (`start | continue | lift | drop | dip | breakdown` + loudness jump, then `drums come in`,
  `drums drop out`, `bass comes in`), `flag`.
- `form~` carries where a name came from when it is not SheetSage2's: `drop (rule; model said chorus)`,
  `drop (same music as #02)`, `section (rule: energy split)`, `chorus (agent; tools said drop)`. The section
  file spells the rule out in full (`Named by rule: loud, bass-led, no vocals, entered by a drop; model said
  chorus.`). Names: intro, verse, pre-chorus, chorus, bridge, interlude, outro, drop, breakdown, `section` (none).
- Values never contain ` | `.

## Every .md part

Front matter with `audiomd: 1`, `part: <name>` and `tokens: <int>` (the body's size). Section files also carry
`section`, `id`, `time: [start, end]`, `bars: [first, last]`, `pattern`, `form~`, `stems_on`; stem files carry
`stem`, `file`, `model`.

## Sidecars (L4)

| File | Format |
|---|---|
| `audio/chords.lab` | MIREX lab, no header: `start<TAB>end<TAB>harte-label` (mir_eval reads it as is) |
| `audio/beats.csv` | `time,bar,beat,downbeat`; pickup beats are bar 0, numbered so the last is the bar's last beat |
| `audio/tempo.csv` | `bar,time,bpm` (one row per bar, from the beat tracker) |
| `audio/sections.csv` | `n,id,start,end,bar0,bar1,pattern,label,label_by,energy,energy_db,transition` |

## Conformance: what `check(out)` enforces

Tolerance `tol` = half a beat at the card's tempo (0.25 s without one).

1. `AUDIO.md` exists with front matter; every required card field is present and typed; `audiomd` is 1;
   the card is at most 300 tokens.
2. The map block exists, every line parses, every listed path exists, and every file under `audio/` is listed.
3. Every `audio/**/*.md` has front matter with `audiomd: 1`, a `part`, and a `tokens` count within
   max(5, 10%) of its body.
4. Every `tracks` path exists.
5. `audio/form.md` has the form block; its line count equals the card's `sections` (and its own front matter);
   lines are numbered 1..n in order; sections tile `[0, end]`: the first starts at 0, each starts where
   the previous ends, the last ends at the end of the sound (`source.audible[1]` when the card has it, else the
   file's duration; all within `tol`), none ends before it starts. Trailing silence is never a section.
6. `audio/sections/NN.md` exists for every line, with the same number, time (within `tol`) and bars; no section
   file without a line.
7. Sidecars exist with the exact header; every chord in `chords.lab` lies inside the song and ends after it
   starts; beat and tempo times rise and lie inside the song; `sections.csv` has one row per form line with
   the same times.
8. No stale outputs. `rea-audio outputs` (and `run`) records in `work/outputs.json` (`format: outputs/1`) the files
   its own writers wrote in that run: `remake/midi/**.mid`, `listen/*.mp3`, `remake/keys/*.mid`, `remake/prompts.md`,
   `remake/delivery.md`, the `.RPP`, `AUDIO.md` + `audio/`, `report.html`. Each of those writers first removes what
   it did not write this time (a `chords.mid` / `listen/chords.mp3` from a run before the drone gate, a `kick.mp3`
   for a kick no longer measured, an `.RPP` from a run that opted in to REAPER). `check()` fails on any file in
   those places that the record does not list, and on any listed file that is missing. An `.RPP` saved over in
   REAPER since rea-audio wrote it (its sha256 differs from the recorded one) is the person's and is never removed
   or flagged. The LMMS project, `remake/kit/` and `remake/instruments/` belong to their own writers and are not
   in the record. A package without the record (a test, an older run) skips this rule.

## Sound effects and foley (kind `sfx`)

A clip with no steady beat (`track.json` `kind: sfx`, decided by `pipeline.kind_of`) has no bars, key, chords or
sections to describe. Its spine is **events**: each onset with its own measured anatomy (`rea_audio/events.py`).
`write()` switches on `kind` and writes a different, smaller package; songs are untouched by it.

| Level | Where | Holds |
|---|---|---|
| L0 card | `AUDIO.md` front matter | `kind: sfx`, `events` (count), `families` (count); no `sections`, `bars`, `tempo`, `key~`, `form~` |
| L1 overview | `AUDIO.md` body | verdict (`17 s sound-effect / foley clip: 32 events in 17 families (family A is heard 10 times), mostly short, bright, mixed tone + noise hits (median 166 ms, centred ~3.6-5.3 kHz), dry (reverb proxy median 0.49 s)`), what it is, kind evidence (why it is not a song: beats found, gap regularity), what it is made of (as for songs), the BandIt speech/music/effects energy split, repeated families, mix numbers, unconfirmed, passes, map, how to read |
| L2 spine | `audio/events.md` | one line per event in a ```` ```audiomd-events ```` block |
| L2 | `audio/families.md` | one block per family: `## Family A: 10 events`, a median + range anatomy table (singletons: one value row, `## Family C: 1 event, heard once (...)`), character~ word counts, the representative's recipe~ + match, members' match range, where it repeats and the time between repeats |
| L2 | `audio/instruments.md` | as for songs, when the lab ran: the clip's sounds (on the BandIt parts holding >= 15% of the energy, else the whole clip) named by what was measured (`noisy burst~`, never a drum name) |
| L2 | `audio/mix.md`, `audio/remake.md` | mix as for songs; remake = the sounds and projects as for songs, then the prompt plan, MIDI timeline (no notes), BandIt WAVs, how to rebuild one sound from its event recipe |
| L3 | `audio/events/<id>.md` | **only** each family's representative (its best recipe match, the event `remake/prompts.md` uses): anatomy table with a plain meaning per number, character~, recipe~, the `recipe_params` JSON for `rea_audio.events.render(recipe_params, sr, seed)`, the rest of its family |

No `form.md`, `sections/`, `stems/`, `harmony/rhythm/arrangement/sound-design.md` or song sidecars. The map
lists `work/bandit/` (the split as WAV) instead of `work/stems/`; `tracks` holds `midi` only when
`remake/midi/full.mid` exists.

Event line:

```
ev_028 14.408-14.600 | length 192ms | peak -6.5dB | centre 2.7kHz | family A | character~ mixed tone + noise | match 0.92 | detail audio/events/ev_028.md
```

- Head: `<id> start-end`, seconds to the millisecond. Then in order: `length`, `peak` (short-window level, dB
  below full scale), `centre` (spectral centroid), `family` (a measured grouping by band shares, flatness and
  length; not a confirmed same source), `character~` (words for the numbers: bright, click, low thump, noisy /
  broadband, mixed tone + noise, tonal, layered, long room/reverb tail; never what made the sound), `match`
  (log-mel cosine between the event and its recipe's render, 1.00 = identical; under 0.80 = a starting point),
  `detail` (only on a family representative).
- Measured vs inferred: times, levels, spectral numbers, families and the match are bare; character words and
  recipes are `~`. The RT60 tail is a **proxy** (60 dB / the tail's decay slope) for room or reverb length.
- `confidence` (card) for an sfx = the mean recipe match over all events, not a probability.

`check()` on an sfx package, after rules 1-4 above (card fields are `CARD_REQUIRED` minus `sections`, plus
`events` and `families` as whole numbers):

8. `audio/events.md` has the events block; every line parses; its line count equals the card's `events` and its
   own front matter; ids are unique; each event ends after it starts, lies inside `[0, duration]` (within `tol`)
   and starts no earlier than the one before.
9. The number of distinct families in `events.md` equals the card's `families`; `audio/families.md` has one
   `## Family X: N events` block per family with the same counts, and its front matter `families` matches.
10. Each `detail` path exists; every family has exactly one; every `audio/events/*.md` is pointed at by a line
    and carries the same `id`, `family` and `time` (within 10 ms).

Rules 5-7 (form, sections, sidecars) apply to songs only. Rule 11 applies to both kinds.

11. Remake files are whole when the map lists them. If any map path starts with `remake/instruments` or
    `audio/instruments.md` exists: `remake/instruments/instruments.json` parses with an `instruments` list and
    `n` equal to its length; every instrument's `sample` path exists, and its `patch` path too unless its recreation
    was skipped; every `sample=` in `kit.sfz` exists next to it; `audio/instruments.md` has one `## NN-role: ` block
    per instrument, in the manifest's order, and its front matter `instruments` equals the block count. If a map path
    starts with `remake/kit`: `remake/kit/README.txt` exists, has a `Files:` list, and every file in it exists. A
    listed `*.mmp` parses as XML with an `<lmms-project>` root holding `song/trackcontainer`.

## The medium layer (every kind)

How the audio was recorded and carried is a layer of every package, whatever its kind (method and limits:
`docs/MEDIUM.md`).

| Level | File | What |
|---|---|---|
| L0 card | `AUDIO.md` front matter | `medium~: {reading, confidence, era}`: the best carrier candidate (inferred), `weak` or `fair`, and the era range of the candidates near it as `"1895-1975"` |
| L1 overview | `AUDIO.md` body | `## How it was recorded`: the reading~, five measured facts (band, hiss, hum, crackle, channels) and the `chain apply` command |
| L2 | `audio/medium.md` | front matter `part: medium`, `reading~`, `steps` (enabled chain steps); body: the reading~ with every candidate's evidence (`+` for, `-` against, `o` neutral), what was done after the carrier~, the delivery, a table of every measured descriptor with a plain-words column and its state (`upper bound`, `not measurable`, `inferred`), and the rebuild chain: steps `[on]` / `[off]`, then the `[left out]` ones with the reason |
| L4 | `remake/chain.json` | the chain (`chain/1`) for `rea-audio chain apply`; `track.json` -> `medium` holds every number (`medium/1`) |

`check()`: `medium~` on the card and `audio/medium.md` are both there or both absent (a package written from a
track with no medium block has neither and still conforms); the card's reading equals the part's `reading~`; a
`remake/chain.json` beside them is a chain with a list of steps, and the part's `steps` equals its enabled steps.

## Free-time songs

A song with no steady pulse (`track.json` `rhythm.pulse: free`: an aria, chant, a loose field recording) is still
`kind: song`, with these differences: the card has `tempo: {pulse: free, bpm: null}` and `bars: 0`; form lines
have no `bars` key and section files no `bars` in their front matter; `audio/rhythm.md` says what the tracker
found and what was measured instead (phrases, note starts per second); chords carry times only; `beats.csv` and
`tempo.csv` hold their header and no rows. The 2-second windows the pipeline uses internally, and the 120 BPM the
MIDI runs on, are a ruler: they are never printed as bars or as a tempo. `check()` rejects a free-time card that
carries a bpm, a meter or a bar count. A steady song's card carries `tempo.pulse: steady`.

## Regenerating

`write()` deletes and rewrites `audio/` (generated: a re-run with fewer sections leaves no stale files) and
rewrites `AUDIO.md`. It runs inside `rea-audio run` / `rea-audio outputs <dir>` after the remake writers (midi,
instruments, kit, lmms, reaper when opted in, keys, prompts), so `audio/instruments.md`, `audio/remake.md` and the map
describe whatever is in `remake/` and the breakdown root at that moment. It never writes into `remake/`.

## Layers added with the expert round (how each is printed)

Every value below comes from `track.json`; the words are made once in `rea_audio/audiomd.py` (the
"measured layers in plain words" helpers) and the report prints the same sentences.

| track.json | AUDIO.md | report.html |
|---|---|---|
| `audible` (`line`, `audible_s`, `end`) | card `source.audible`; "What it is" says the sound's length and the silence line once; sections, bars and the verdict use the audible length | head row "the file"; `trailing_silence` finding |
| `rhythm.tempo_trend`, `tempo_drift`, `tempo_curve`, `grid` | card `tempo.from_to`; verdict "speeds up from ~114 to ~130 BPM over 1:48"; rhythm.md lists drift (before any grid), the trend, tracker level episodes (another way of counting, not a tempo change) and the grid | head tempo row; `tempo_change` finding with the curve |
| `rhythm.tracked_odd_bars` | rhythm.md + Structure: where the tracker heard 3- or 5-beat bars, "check by ear" | in the tempo-map finding |
| `rhythm.feel` | the feel word with the off-beat position, the share of beats measured, the spread with the tracker bias removed, the 16th accents | `swing` finding; prompts.md says "swing" only when the feel starts `light swing` / `long-short` |
| `rhythm.accents.words` | rhythm.md "How the accents group~" and the first three in Structure, section ids as `#10 chorus (2:11)` | `accent_grouping` finding |
| `strains` (when `applies`) | verdict "played as a tune in parts (...)"; Structure lists parts, order, crooked~ parts; form lines say `part A (15 beats, sung)` | head shape; `tune_parts` finding; prompts use [Part A] tags |
| `sections[].pattern_by`, `harmony.loop_share` | form line `pattern D 0.95 by melody`; "One loop~" line naming where the letters came from | `melody_letters` finding |
| `sections[].label` instrumental / audience / talk / silence / part X; `model_label` | form lines and the form legend; the model's word kept as "model said ..." | section names as given |
| `audience.events` | "The room" line; section flags; an instrument whose hits fall >= 50% inside these spans is marked as the audience, not an instrument | `audience` finding |
| `character` | "Production~" line; dance-music words (kick tail vs key, reverse bass, sidechain, lead-synth class, four-on-the-floor) only when `electronic~` is true; otherwise the kick is "the lowest drum" | sound section: same gate, `production_character` |
| `harmony.drone`, `key.drone / functional / centre`, `sections[].drone / pedal`, `chords_over_drone` | card `key~.drone`; "Centre~" instead of "Key~"; harmony.md `## Drone~`; no loop or roman numerals | `drone` finding; verdict "over a drone on ..." |
| `key.chord_fit`, chords' `fit` / `colour`, `key.between` | harmony.md: in / raised / borrowed / outside shares; each outside chord with its colour (e.g. V7 in a minor key); the between-keys note | the key finding's data |
| `tuning` (ref_hz, cents, speed_flag, sounding_key, played_key, pitch_set, degrees, grid) | harmony.md "Tuning and the notes themselves" + a per-degree cents table; overview "Pitch and tuning" | `tuning_offset`, `speed_flag`, `pitch_set` (with the degree table) |
| `voice_ranges`, `tuned_drums` | tuning lines; the kick instrument is marked when the pitch test reads a tuned drum | `voice_range`, `tuned_drum` findings |
| `mix` (measured_on, lufs_s, plr_db, psr_db, overshoot, clipping, checks) | mix.md: true peak on the float decode, overshoot and where it comes from, clipping reading, LUFS-S percentiles, PLR, PSR | `true_peak`, `codec_overshoot`, `short_term_loudness`, `plr_psr` |
| `medium.reading.origin~ / last_generation~ / conflict~`, `medium.speed~`, chain `as_carrier~` | "Generations" and "Speed~" lines; the two chains (`--as carrier`); `listen/medium-carrier.mp3` | Generations paragraph; a third player; the variant line |
| `speech.speakers.turns`, `speech.words` | layers.md "Speaker segments~" table; overview line; `audio/words.srt` + `audio/words.vtt` (listed in the map) | head "voices" row lists each other voice; script section links the captions |

## Derived where printed (round 2)

Three things are re-derived by the writers from the numbers printed beside them, so pages never contradict each
other on a breakdown finalized before a rule changed:

- **How a section starts** (`audiomd.transition`): the kind from the sign and size of `transition_in.jump_db`
  (under 3 dB = `continue`; a `fall` is never a rise; `drop` / `breakdown` only on electronic music and only when
  the sign agrees), and the parts that come in or drop out from the per-section stem levels `arrangement.md`
  prints (on here, off in the section before), for drums and bass that are in the recording at all (stem under
  -40 dB = absent). form.md, sections/NN.md, the overview's "Big changes", report.html and the prompt plan all
  use it.
- **Where an instrument plays** (`audiomd.inst_sections`): per-section hit counts from the hit times
  (`hit_list`) against the sections as they are now. The lab counted per section when it ran, and the strain
  reader, the audible trim and the audience split rebuild sections afterwards with the same ids. Without hit
  times the stored counts show only when every one still names a section with that id and that label.
- **The speed flag** (`audiomd.flags`): the medium speed flag is worded again from `track["medium"]`: the speech
  words (speaking rate, the voice) on a speech, both readings of off-frequency hum (recorded with the programme,
  or a recorder on an off-frequency supply), and any other reference in `medium["speed~"]` that disagrees.
