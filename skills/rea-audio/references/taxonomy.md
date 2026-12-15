# What rea-audio decides, and on what evidence

Every label in AUDIO.md is one of the decisions below. **Measured** = read straight off the signal
or a tracked grid, stated bare. **Inferred** = a model's or a rule's judgement, marked `~`, with
its confidence and who decided it. Thresholds are the current code (`rea_audio/*.py`); if a number
here and the code disagree, the code wins and this file is stale.

## Kind: `song` or `sfx`

| Kind | Rule today | Status |
|---|---|---|
| `sfx` | duration < 15 s | a length rule, not a classifier: a 20 s foley clip is called `song`, a 10 s jingle `sfx`. Say so if it looks wrong |
| `song` | everything else | the spine is sections on a downbeat grid |

SFX/foley events mode (transient / body / tail layers, tagger class) is a later phase. Until it
lands, an sfx gets the mix numbers and the tonality gate; describe it from those.

## Time (measured)

| Field | How | Read as |
|---|---|---|
| beats, downbeats | Beat This!, held to one metrical level (the regularizer fills k-1 points into gaps that are k beats wide and drops points closer than half a beat) | measured; `level_fixes` counts the repairs |
| `bpm` | regression over all beat times, not an autocorrelation peak | measured |
| `tempo_map` | one tempo per bar from that bar's own length | measured |
| `tempo_stability` | median absolute deviation of per-bar tempo: < 1.5% `steady`, < 4% `slight drift`, else `variable` | measured |
| `alt_tempo` | SheetSage2's beat count: `same`, `double`, `half` | double/half = the same music counted two ways, a feel choice, not an error |
| `meter` | most common beats per bar | measured; `irregular_bars` lists the exceptions |
| pickup | beats before the first downbeat | measured |
| `feel` | where the off-beat 8th lands between beats: < 0.56 `straight`, < 0.62 `light swing`, else `swung` (0.67 = triplet swing) | measured |
| `groove_ms` | median distance from onsets to the beat grid | measured. Says how tight, **never** whether a human or a computer played it (quantise + humanise exists) |

## Form

| Decision | Evidence | Measured or inferred |
|---|---|---|
| section boundaries | SheetSage2 structure, snapped to the nearest downbeat; without it, a novelty curve on bar-by-bar chroma + loudness (min 4 bars) | **measured** once snapped |
| section names: `intro`, `verse`, `pre-chorus`, `chorus`, `bridge`, `interlude`, `outro`, `inst`, `solo` | SheetSage2's labels (`label_by`), or an agent/user answer | **inferred** (`form~`). Novelty-only sections have no name, just a pattern letter |
| pattern letters `A`, `B`, `C`... | same letter = the same music comes back: mean bar-wise chroma cosine >= 0.92 over the overlapping bars, lengths within max(2, half) bars. `pattern_sim` is the score | **measured** repetition, independent of the names. Two sections with the same letter and different names are a review task |
| energy | mean loudness per section, ranked 0-1 across the song | measured, relative to this song only |
| stems per section (`on`) | each stem's mean level per section vs its own loudest bar: on if > -18 dB and the stem is ever louder than -50 dB | measured level; *which instrument* a stem is, is the separator's guess (`guitar` may be any mid-range part) |

## Transitions (at each section start)

From mix loudness: mean of the 2 bars after minus the 2 bars before (`jump_db`), plus whether the
drum stem crosses -18 dB re its own peak (`drums_in` / `drums_out`). Words describe numbers.

| Type | Rule | Plain English |
|---|---|---|
| `drop` | jump > 4 dB and (drums come in or jump > 6 dB) | the beat lands: the big arrival |
| `lift` | jump > 2 dB | it steps up a level |
| `breakdown` | jump < -4 dB or drums drop out | it strips back |
| `dip` | jump < -2 dB | it eases off |
| `continue` | otherwise | no loudness event at the seam; the change is in the notes or words |

A `continue` into a chorus is common and honest: many choruses hit through melody and harmony,
not loudness. A riser, fill or sweep before a boundary is not detected yet; don't claim one.

## Tonality gate

Per section: `chordness` = median over its bars of the best triad-template cosine. Flat noise
scores ~0.50; tonal music 0.75-0.95. **Below 0.62 the section is not tonal: no chords are written
there**, and the report says "rhythm and texture". This keeps industrial, Thumper-style noise and
foley from getting a made-up chord chart. `key_strength` is the key-profile correlation for that
section alone. `harmony.tonal_share` = the share of tonal sections.

## Key (inferred)

Two readers: the Krumhansl key-profile ranking of the whole song's chroma (Keys' `infer_key`, all
24 keys) and SheetSage2's key.

| Readers | Decision | Confidence |
|---|---|---|
| same key | that key, `decided_by: agree` | 0.85 |
| relative / parallel / a fifth apart | SheetSage2's tonic (a model that hears cadences beats a histogram on that question) | 0.65 |
| unrelated or one reader | histogram top | 0.50 |
| the histogram's top two keys within 0.02 (`key.histogram_tie`) | the readers' key; `decided_by` names the tie, never `agree` | at most 0.70 (0.60 if the chords reader names another key) |
| a drone whose melody third is not the mode's (`key.third`) | renamed to the centre + drone + the third heard; the readers' name stays in `key.readers_name` | unchanged |

Below 0.8 the key is a review task. Relative major/minor (G major / E minor) share every note: the
home chord decides, not the note count. Spelling (F# vs Gb) and roman numerals come from Keys.

## Chords (inferred)

Two readers per chord span:
- **SheetSage2**: a chord model; gives sevenths, sus, extensions and inversions (slash chords).
- **Chroma template**: cosine of the span's pitch profile (drums and vocals removed, tuning
  corrected) against **triads only** - major, minor, diminished, augmented. Sevenths and sus are
  where chroma readers fail (a held melody note turns Am7 into "Gsus2"), so the template never votes
  on them. Its scores are correlations, labelled `cos`, never probabilities.

| `agree` | Means | Treat as |
|---|---|---|
| `full` | same root and same family (maj/min/dim/aug/sus) | settled; never overridden by an agent |
| `root` | same root, different quality | the root is solid; maj vs min vs 7th is open |
| `no` | different roots | unconfirmed; a review task |

Families: `maj` (incl. 7, maj7, 6, 9), `min` (m7, m6, m9, m(maj7)), `dim` (dim7, m7b5), `aug`,
`sus` (sus2, sus4). Extensions (the 7 in Am7) come only from SheetSage2 and are unconfirmed unless
the review or the user confirms them. `harmony.agreement` gives the share of `full` and of
`full + root` spans for the whole song.

## Notes (inferred)

| Part | Reader | Check |
|---|---|---|
| bass | basic-pitch on the bass stem (30-400 Hz), one note at a time, octave-checked against chord roots | `root_agreement`: share of bass notes on the chord's root or slash bass. < 0.5 = a melodic bass line, or a reader is wrong |
| melody | SheetSage2: the vocal line, the instrumental lead where the voice rests | none yet |
| drums | onsets on the drum stem, voiced by band energy (kick 30-120 Hz, snare 1.5-5 kHz, hat 8-16 kHz) | a sketch |

## Mix (measured)

| Field | Plain English |
|---|---|
| `lufs` | integrated loudness (ITU-R BS.1770). Spotify and YouTube turn louder songs down to about -14, so a -8 master is "loud" but not louder on those platforms |
| `true_peak_dbtp` | the highest peak between samples; above 0 means it can clip on playback |
| `lra` | loudness range: how much quiet vs loud there is across the song (small = squashed) |
| `crest_db` | peak-to-average: low = dense and compressed, high = punchy, dynamic |
| `stereo` / `bands[].width` | how wide each frequency band is; sub-bass near mono (corr ~1) is standard practice |
| `bands[].level_db` | spectral balance: where the energy sits (sub, bass, low-mid, mid, presence, air) |
| `tuning_cents` | how far the song's tuning sits from A=440; chroma and MIDI are corrected by it |

A lossy or platform-downloaded file (`probe.transcoded`, a lowpass "cliff") describes *this copy*:
high end and loudness reflect the encoder, not the original master.

## made~ evidence (never a verdict)

rea-audio lists evidence about how a file was made and **never says "AI-made" or "not AI"**. No
measurement here can tell; quantised, perfectly in tune, loop-locked music is also how most
producers work.

| Evidence | Weight | Means |
|---|---|---|
| metadata names a generator (suno, udio, aiva, boomy, soundraw, mubert, riffusion, lyria, musicgen, stable audio, ace-step, minimax) | strong | the file says so; still only the file's word |
| lossy codec / lowpass cliff | medium | encoded lossy at some point; says nothing about AI |
| downloaded from a platform | strong (for the mix numbers) | high end and loudness are the platform's |
| loop-lock correlation (later phase) | weak | repeats are sample-identical: a DAW loop, a generator, or a copy-paste |

Missing metadata is **not** evidence of "human-made": platforms strip tags. When the user asks "is
this AI?", give the evidence list and say plainly that the tool cannot decide it.

## Not decided at all (don't claim them)

Synth patch or preset names, the effect chain, sample identification, which DAW or plugin was
used, lyrics, the singer's identity, and anything about a riser/fill/sweep until that detector
lands. If the user asks, say it is outside what rea-audio measures, and offer what it does measure.
