# The medium layer: how it was recorded, and how to rebuild that sound

Every breakdown (song, speech, sound effect) has it: `audio/medium.md`, the card field `medium~`,
`track.json -> medium` (format `medium/1`) and `remake/chain.json` (format `chain/1`). The full
method, limits and measured accuracy are in the repo's `docs/MEDIUM.md`.

## What to read

`audio/medium.md` has three parts:

1. **The reading~**: up to three carriers the audio is consistent with, each with a share of the
   evidence, an era range, and the evidence `+` for, `-` against and `o` neutral. Then the last
   analogue generation~ when the marks on top point elsewhere (a 1941 newsreel later copied to tape),
   what was done after the carrier~ (restored / denoised, mono made wide, low-passed, a sample-rate
   stage, a loud master the codec overshoots) and the delivery (codec, bitrate: measured). A carrier
   the source's stated date rules out (a 78 for a 1962 speech) is never the reading: the headline
   counts it, the `date check~` line names it.
2. **Measured**: one row per descriptor with a plain-words column: frequency band, hiss, mains hum,
   film perforations, crackle and pops, disc turning, pitch wobble, steady whistle, loud-quiet range,
   clipping, channels, digital traces, delivered as, restoration traces, colour~, speed~, context~,
   room~.
3. **The rebuild chain**: the ordered steps, each `[on]`, `[off]` (in the chain, disabled by
   default) or `[left out]` (nothing measured), and the command.

Carriers it can name: acoustic-era 78 (horn, 1895-1927), electrical 78 (1925-1955), lacquer /
transcription disc (1930-1958), AM broadcast / line chain (1922-1975), film / TV sound (1927-2000),
magnetic tape (1947-2005), vinyl (1948-), early digital (1979-2005), modern digital (1990-).

## How to say it

- The reading is inferred. Say "reads as an acoustic-era 78~ (34% of the evidence, fair), with an
  AM line chain second": never "this is a 78". `weak` means little carrier evidence in the audio:
  say that, and lead with the measured rows instead.
- The era is the carrier's working life, not the date of the recording. A 1937 broadcast copied
  to tape in 1960 and uploaded in 2015 can read as tape. A weak reading has no era: do not invent one.
- "No carrier-specific evidence: modern or unknown~" is an answer. It means nothing but a band and
  a floor point anywhere; a gentle top edge is the source's own sound, never a 78.
- `context~` is what the title and description say. It adds no weight, but a year stated there rules
  out every carrier that had ended by then, and the reading names the first one that can be from then
  ("film / TV sound~ for a 1962 speech; electrical 78 ruled out by the date"). When every carrier is
  ruled out the reading is "modern or unknown~". Say the ruled-out ones only as ruled out. A year that
  only appears in a transcript rules nothing out; when the row says CONFLICT, say both.
- `speed~` lists every speed reference with its assumption. When they disagree, say so and give
  both; never turn one into "this copy plays 2.8% slow". When the tuning row says the key is
  ambiguous (about 50 cents off), the key and chords are a coin flip between neighbours: say that, with
  the row's own pairing ("2.7% slow if they played in Eb, 3.0% fast if in D"); never "the key as read".
- Off-frequency hum has two readings (an off-speed transfer, or a recorder on an off-frequency
  supply). Quote both.
- A state in brackets is part of the value. `(upper bound)` on the hiss means the sound never
  stopped long enough to show its floor: do not call that number "the noise". `(not measurable)`
  carries the analyser's reason: quote it instead of guessing.
- A clean modern master reads `modern digital~`; its chain has no noise, hum, crackle or wobble
  steps. That is the correct answer, not a failure.
- Clipping and true peak are read on the float decode of the source file. Samples over full scale
  there are the lossy codec's overshoot of a loud limited master, not clipping in the master.
- Words for an AI-music prompt come from `medium_words.prompt_words(track)` (the chain's enabled steps:
  no crackle words when the crackle step is off) and `master_words(track)` (never "modern master" on an
  old carrier). Do not build them from the raw rows.
- Crackle is a lower bound (a click quieter than the music around it is not counted). In a sound
  effect made of sharp grains the "clicks" are the sound itself; the row says so.
- Back up listening impressions with evidence. Possible causes of a grainy sound include hiss sitting
  close under the programme, the narrow band and the crackle rate. Name those.

## Rebuilding it on another recording

```bash
rea-audio chain show  out/<target>                      # steps, parameters, where each came from
rea-audio chain apply out/<target> "<clean.wav>"        # writes <clean>.as-<target>.wav + .chain.json
rea-audio chain apply out/<target> "<clean.wav>" --verify --seed 1 --skip crackle --enable room
rea-audio chain apply out/<target> "<clean.wav>" --as carrier   # the carrier, not this restored copy
```

- `apply` solves the band filter against the INPUT, so the result ends at the target's edges
  whatever the source sounds like; the solved corners are in `<out>.chain.json`.
- Two chains. The default rebuilds THIS COPY: a restored 78 comes out as a clean band-pass, because
  the restorer removed the noise. `--as carrier` rebuilds the carrier the reading names and puts back
  surface noise, crackle, a disc's once-a-turn swish and wow at typical values (marked archetype:
  inferred, not measured). When the user says "make it sound like a 1925 record", that is the one;
  say the noise and crackle are typical, not this record's.
- On by default when it applies: `resonance` (the horn's or film track's colour, for disc carriers and
  old speech), `sprocket` (a film's perforation buzz), `mono` for a mono carrier even when the copy
  was widened, `limit` for a loud modern master. Off by default: `room` (a room belongs to the
  performance), `tilt` (it would push the target performer's tone onto the source) and `widen` (the
  remaster's fake stereo). Turn them on only when the user asks for that.
- A sound effect's chain never adds crackle: the clicks were the sound.
- `--verify` measures the result and prints target against rebuilt (band edges in octaves, hiss
  level, click rate, mono, tone colour 250 Hz-4 kHz), then one `MISSED:` line per error outside the
  tolerances. Quote the MISSED lines; do not call a rebuild a match when one is printed. A `NOTE:`
  line is not a miss: a step added below what the meter can see, or a colour difference when the
  chain copies no colour (the input's own tone).
- `compress` changes dynamics only (it gives back the colour it found), and for speech `resonance`
  applies the target's colour minus the input voice's own, so a bright voice is not made thinner twice.
- `listen/medium-clean.mp3` and `listen/medium-rebuilt.mp3` (also on the report page) are one clean
  source and the same source through the chain: a piano, guitar and hi-hat phrase for music and sound
  effects, a voice for a speech (`medium_words.ab_source(kind)` says which).

What it cannot do: tube or overload distortion below clipping (not rebuilt; for speech the speech
layer reads overload), a
horn's colour when only one stem carries the music, the texture of a particular scratch, a noise bed
for a recording whose floor was never exposed (except as `--as carrier` archetype), or anything about
the performance. It is not a time machine and not a "vintage" preset: it copies one measured
recording.
