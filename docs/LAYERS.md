# The layer language (design, format `layers/1`)

Status: **design, not built.** Written 2026-12-11 against lab cache v3 (`rea_audio/instruments.py`,
`VERSION = 3`). Every number in the examples was measured on the breakdowns in `out/` with the rules
below; every threshold says whether it already exists in the code or is new.

## 0. The rule

A sound in a recording is a **layer**. A layer's identity is what was **measured** about it, said in
a small closed vocabulary. A familiar name ("kick", "clap", "supersaw lead") is a **hint**: an
inference with a confidence and its evidence, stored beside the identity and never used as it.

Why, from the data already on disk:

- `the-sun-will-rise` has a layer named `kick~` (91 hits) and one named `snare~` (145 hits). Measured:
  the first plays in #02 and #05 (44 and 45 hits; on 79% of the beats of #05) and has 1 hit in
  chorus #03 and none in #06; the second plays in the choruses (#03, #06: 72 and 69 hits; on 73% of
  the beats of #03) and has 1 hit in each of #02 and #05. They do the **same rhythmic job in alternating
  sections**. The names "kick" and "snare" say they are different jobs. The descriptors say what is
  true: `every beat` twice, one `low ... B1`, one `low-mid ... tone+noise`.
- `dragonborn` has two layers both named `distorted moving lead (screech)~` (649 hits and 11 hits),
  a `lead~` that is the fallback branch of `name_role()` (no condition fired), and a `piano/keys~`
  whose pitch reading has periodicity 0.48. Four names, none of them an observation.
- `gravel-footsteps` has two layers both named `noisy burst~`. Identical names for different sounds.
- A track from a tradition with no drum kit (gamelan, tabla, a string quartet, a field recording)
  gets `kick / snare / hat / perc` from the `drums` branch whatever is in it.

The vocabulary below has no instrument word, no genre word and no kit word in it.

Conventions (same as the rest of rea-audio and rea-video): a bare value is measured; `~` marks an
inference; `unconfirmed` means the measurement needed is missing or too weak, and is a valid value
of every axis. A descriptor is never guessed to fill a slot.

## 1. Descriptors

Five axes. Each layer gets exactly one word per axis (or `unconfirmed`), plus the numbers behind it.

Inputs are the medians `summarize()` already returns per layer (`dur`, `attack_ms`, `decay_db_s`,
`centroid`, `cen_slope`, `flat`, `low`, `high`, `periodicity`, `pitch_move_st`, `density`,
`peak_pos`, `f0`, `tonal_share`), the layer's `pitch` (from `sample_pitch()` on the cleaned sample),
its `hit_list` (v3: `t`, `end`, `db`, `f0` per hit), `low_end()` rows, and the beat grid
(`track.rhythm.beats / downbeats / beats_per_bar`).

Two rules apply to every axis:

- **Margin.** Each threshold test stores its relative margin `|x - T| / T`. A word whose smallest
  margin is under 0.10 is written with `~` (it would flip on a 10% measurement change). Example:
  dragonborn's 01 has flatness 0.149 against the 0.15 noise threshold: margin 0.007, so `tone+noise~`.
- **Agreement.** The word is decided on the medians, then each hit is classified alone and
  `agreement` = share of hits that land on the same word. Under 0.7 the word is `mixed` and the two
  most common words are listed. (New: needs the per-hit features kept; today only medians and
  `hit_list` survive. Cost: none, the features exist in `analyse()` before `summarize()`.)

### 1.1 REGISTER: where the energy is

Closed vocabulary: `sub` `low` `low-mid` `mid` `high` `air`, optional modifier `full-range`.

| Word | `spec_p50_hz` |
|---|---|
| sub | < 60 |
| low | 60 - 250 |
| low-mid | 250 - 1000 |
| mid | 1000 - 4000 |
| high | 4000 - 8000 |
| air | >= 8000 |

Band edges are `mix.py`'s six bands, so a layer's register and the mix table use one scale. (`mix.py`
calls two of them `bass` and `presence`; rename to `low` and `high` so no band carries an instrument
word.)

- **New measurement** `spec_p10_hz / spec_p50_hz / spec_p90_hz`: the frequencies under which 10 / 50 /
  90% of the power of `sample.wav` lies (20 Hz to Nyquist, one Hann-windowed rFFT of the whole
  sample at 44.1 kHz). About 8 lines of numpy, under 1 ms a layer. Also store the six band shares.
- `full-range` when `log2(p90 / p10) >= 5` octaves. Measured spans: sun-will-rise 07 = 0.1 oct
  (62-67 Hz, one partial), dragonborn 09 = 6.3 oct, dragonborn 12 = 5.3 oct.
- Why not the existing features: `centroid` is a mean and is dragged by a click (sun-will-rise 01:
  centroid 328 Hz, 80% of energy under 150 Hz, p50 = 81 Hz); `low` and `high` are two fixed bands and
  cannot tell `sub` from `low` or `mid` from `low-mid`. Why not `f0`: register is where the energy
  is, pitch is the note. dragonborn 05 plays G1 (49 Hz) but its p50 is 151 Hz: `low`, not `sub`.
- Fallback for a v3 manifest read without re-measuring (`basis: "fallback"`, always `~`):
  `low >= 0.5` -> low; `high >= 0.45` -> high; else the band holding `centroid`.

### 1.2 SHAPE: how the level moves over one event

Closed vocabulary: `click` `hit` `ring` `stab` `sustained` `swell` `sweep` `texture`.

Derived number (no new measurement): `fall_db = decay_db_s * dur` = how far the level falls before
the event ends.

First match wins:

| # | Word | Test | Source |
|---|---|---|---|
| 1 | sweep | `dur >= 1.0` and centroid travels >= 0.5 oct over the event | `risers()` today (rising only); generalise the sign |
| 2 | swell | `peak_pos >= 0.6` and `dur >= 0.12` | existing reverse-bass test |
| 3 | click | `dur < 0.06` | existing `sfx-click` test |
| 4 | hit | `fall_db >= 10` and `dur < 0.5` | new threshold |
| 5 | ring | `fall_db >= 10` and `dur >= 0.5` | new threshold |
| 6 | stab | `fall_db < 10` and `dur < 0.5` (still sounding when it ends) | new threshold |
| 7 | sustained | `fall_db < 10` and `dur >= 0.5` | new threshold |
| - | texture | energy with no onsets | **new measurement**, see 3.1 |

Measured `fall_db`: sun-will-rise 01 = 14.1, 02 = 24.0, 03 = 15.6, 05 = 40.5, 06 = 20.8, 08 = 15.3
(all `hit`); dragonborn 01 = 18.5, 02 = 18.0 (`hit`), 04 = 7.6, 05 = 3.9, 06 = 5.4, 07 = 6.7, 10 = 6.6,
12 = 7.5 (all `stab`); dragonborn 11 = 10.0 (`hit~`, margin 0).

Known limits, stated in the output:

- `detect()` ends an event at the next onset and caps it at 2 s. A `stab` whose median `gate`
  (`dur / time to the next hit`, from `hit_list`) is >= 0.95 was **cut by the next hit**; it may be a
  longer sound retriggered. The descriptor text says "cut by the next hit" in that case.
- `attack_ms` is not used. It is measured from 5 ms before a back-tracked onset, so it reads 17-125 ms
  on everything in these three tracks (sun-will-rise 03, a 150 ms noise hit: 29 ms). **New
  measurement** if attack is wanted as a word: 10-90% rise time on `sample.wav`'s 1 ms envelope
  after the `LEAD_MS` alignment. Until then attack is not in the language.

### 1.3 PITCH: what note, if any

Closed vocabulary: a note (`C2`), a range (`G2-D4`), `glide up|down N st`, `drops N st to <note>`,
`wobble`, `chord`, `inharmonic`, `tone+noise`, `noise`, `unpitched`, `pitch unconfirmed (~<note>)`.

`pitched` := `pitch.hz` is present **and** `tonal_share >= 0.5` **and** `periodicity >= 0.5`.

| Word | Test | Source |
|---|---|---|
| `<note>` | pitched; >= 80% of gated hits within 0.5 st of the median | `hit_list.f0`, **gated per hit (new field `per`)** |
| `<lo>-<hi>` (n notes) | pitched; >= 2 semitone classes each holding >= 10% of gated hits; lo/hi = p10/p90 | same |
| `drops N st to <note>` | pitched; median of `pitch_drops()` >= 3 st | existing function, today called for the bass bin only: call it for every pitched layer |
| `glide up/down N st` | pitched; `glide_st` = median f0 of the last third - first third, `abs >= 1` | **new**, from `Stem.f0` frames already computed |
| `wobble` | pitched; `pitch_move_st >= 0.6` and `abs(glide_st) < 1` | existing threshold |
| `chord` | >= 2 notes sounding together for >= 50% of the sample | **new**: basic-pitch (already installed, ONNX) on `sample.wav`; `unconfirmed` until built |
| `inharmonic` | not pitched, `flat < 0.05`, stable partials whose ratios are not integers | `measure_partials()` + `_harmonic_ratios()` exist; store the result on the layer |
| `pitch unconfirmed (~<note>)` | not pitched, `flat < 0.05`, `pitch.hz` present or `periodicity >= 0.35` | existing features |
| `tone+noise` | not pitched, `0.05 <= flat < 0.15` | existing thresholds (0.05 FX, 0.15 impact) |
| `noise` | not pitched, `flat >= 0.15` | existing threshold |
| `unpitched` | none of the above | - |

- The note is `pitch.hz` (from the cleaned sample), never the evidence `f0`: that one comes from an
  autocorrelation and is wrong when periodicity is low (sun-will-rise 03: `f0` 668 Hz at periodicity
  0.21; dragonborn 01: `f0` 711 Hz while the sample reads 49.7 Hz).
- `hit_list.f0` is not usable ungated: the hits of sun-will-rise 01 span +0.2 to +55.7 st around B1.
  **New field** `per` (periodicity) per hit; only hits with `per >= 0.5` vote on note / range.
- Note names are scientific pitch, A4 = 440 Hz, always with Hz and cents beside them in the JSON. When
  the gated hits sit a median of more than 25 cents off 12-tone equal temperament, the name prints Hz
  (`~147 Hz`) instead of a note: the language must not force a tuning system on music that does not
  use it.

### 1.4 RHYTHM: where in the grid it lands

Closed vocabulary: `every beat` `off-beat` `8ths` `16ths` `triplets` `beats <mask>` `patterned`
`free` `N times` `regular, every X s` `irregular, ~X s apart` `unconfirmed`.

**New measurement** (inputs all exist: `hit_list.t` and the beat grid). Measured per section; the
name uses the section holding most of the layer's hits (the choice `_pump_where()` already makes);
every section's row is kept in `rhythm.by_section`.

1. Phase of each hit inside its beat, `ph = (t - beat[j]) / (beat[j+1] - beat[j])`.
2. `lag` = median signed distance to the nearest 16th, clamped to +-30 ms (onsets are back-tracked,
   so they sit early: measured -26 to +28 ms across these layers). Subtract it.
3. `tol = min(40 ms, 0.3 * one 16th)`. `on_grid` = share of hits within `tol` of a 16th.
4. Active beats = beats within one beat of a hit (rests inside a pattern count, silent sections do not).
5. `occ[s]`, s = beat / e / and / a = share of active beats with an on-grid hit in that 16th slot.
6. `bar_occ[b]` = share of active bars with a hit on beat b.

First match wins:

| Word | Test |
|---|---|
| `N times` | fewer than 3 hits, or under 0.25 hits per bar of the whole recording |
| `free` | `on_grid < 0.6` |
| `every beat` | `occ[beat] >= 0.7` and every other slot `< 0.3`; if `bar_occ` is >= 0.6 on some beats and < 0.25 on the rest, print `beats 2 4` (or `1`, `1 3`...) instead |
| `off-beat` | `occ[and] >= 0.7` and `occ[beat] < 0.25` |
| `8ths` | `occ[beat] >= 0.6` and `occ[and] >= 0.6` and `occ[e], occ[a] < 0.3` |
| `16ths` | all four `>= 0.6` |
| `triplets` | the same test on a 3-per-beat grid: slots 1/3 and 2/3 both `>= 0.3` while `occ[e], occ[a] < 0.15` |
| `patterned` | anything else on the grid; print the slots at or above 0.4 (`mostly beat 65%`) |

- No grid (`kind: sfx`, fewer than 8 beats, or `tempo_stability` not steady enough to trust): from
  the inter-onset intervals only. `regular, every X s` when their coefficient of variation is under
  0.15, else `irregular, ~X s apart` (X = median).
- `beats 2 4` is the mask, not the word "backbeat": the mask is correct in 3/4, 5/4, 7/8 and 12/8,
  the word is a 4/4 habit.
- A `swell` is timed on its **peak** (`t + peak_pos * dur`), not its onset: sun-will-rise 07 starts
  30% on the grid, because a swell starts wherever it has to in order to peak where it means to.
  Until the peak timing is stored its rhythm is `unconfirmed` and is left out of the name.
- The triplet test is untested: none of the five breakdowns in `out/` is in a triplet feel. A naive
  "share of hits near a triplet slot" does not work (it read 0.48-1.0 on all of these straight
  tracks, because slot 0 is shared with the 16th grid).

Measured, section named:

| Layer (old name) | Section | on_grid | occ beat / e / and / a | Word |
|---|---|---|---|---|
| sun-will-rise 01 `kick~` | #05 | 0.96 | 0.79 / 0.12 / 0.24 / 0.12 | every beat |
| sun-will-rise 02 `snare~` | #03 | 0.81 | 0.73 / 0.00 / 0.14 / 0.03 | every beat~ (margin 0.04) |
| sun-will-rise 06 `bass~` | #02 | 0.91 | 0.00 / 0.02 / 0.83 / 0.02 | off-beat |
| sun-will-rise 08 `distorted lead~` | #02 | 0.77 | 0.48 / 0.03 / 0.52 / 0.29 | patterned (beat 48%, and 52%) |
| sun-will-rise 03 `hat~` | #07 | 0.92 | 0.41 / 0.12 / 0.41 / 0.35 | patterned (beat 41%, and 41%) |
| sun-will-rise 07 `reverse / pumping bass~` | #03 | 0.30 | - | unconfirmed (a swell: its onsets are off the grid, its peaks are not timed yet) |
| dragonborn 01 `kick~` | #15 | 0.86 | 0.65 / 0.00 / 0.00 / 0.01 | patterned (beat 65%) |
| dragonborn 04 `pitched kick tail~` | #15 | 0.86 | 0.74 / 0.30 / 0.30 / 0.10 | patterned (beat 74%) |
| dragonborn 07 `screech~` | #13 | 0.58 | - | free~ (margin 0.03) |
| dragonborn 11 `piano/keys~` | #12 | 0.62 | 0.55 / 0.32 / 0.16 / 0.16 | patterned~ (beat 55%; margin 0.03) |

Whole-song numbers are not used: dragonborn 04 reads `on_grid` 0.47 over the song and 0.86 in #15.

### 1.5 CHARACTER: what colours it

Six independent sub-axes. Each is stored always and printed in the name only when it is not the
neutral value.

| Sub-axis | Words | Test | Source |
|---|---|---|---|
| harmonics (pitched only) | `clean` / (rich) / `saturated` / `heavily saturated` | `density` < 0.25 / 0.25-0.6 / 0.6-0.9 / >= 0.9 | existing feature; 0.25 and 0.6 are existing thresholds, 0.9 new |
| tone (pitched only) | `dark` / (neutral) / `bright` | `log2(centroid / pitch.hz)` < 1 / 1-3 / >= 3 octaves above the note | existing features, new thresholds |
| movement | `brightens` / (steady) / `darkens` | `cen_slope * dur` >= +1 / between / <= -1 octave over the event | existing features, new thresholds |
| level vs beat | `ducks N dB on the beat` / (none) / `steady` | `pump_db >= 10` and the dip at <= 0.25 or >= 0.95 of the beat and the peak at >= 0.6 / otherwise / `pump_db < 6` | existing `low_end()` test, today on the `bass` bin only: run the same beat-folded envelope on the bin of any layer |
| stereo | `mono` / `narrow` / (centre-weighted) / `wide` | side/mid RMS < 0.05 / < 0.2 / < 0.5 / >= 0.5 | **new**: `mix.py`'s formula on the layer's isolated hits (the stems on disk are stereo; the lab decodes them to mono today) |
| space | `dry` / `roomy` / `reverberant` | late decay time < 0.2 s / 0.2-0.6 s / >= 0.6 s | **new**: `events.anatomy()`'s `rt60_proxy_s` on `sample.wav`; `unconfirmed` when the next hit arrives before the level is 35 dB down |

- `saturated` describes the spectrum: most harmonics are within 30 dB of the strongest
  (`_harmonic_density`). A raw sawtooth and a soft-clipped sine can measure the same, so the cause
  ("distortion", "a saw") is a hint, backed when it exists by `sample.sanity.flat_top` or the fitted
  patch's `drive_db`.
- `ducks N dB on the beat` is the measured envelope. "Sidechain" is a cause and goes in the hint. The
  dip position guards it: sun-will-rise #02 has `pump_db` 28.3 with the dip at 0.31 of the beat, which
  is the off-beat layer's own rests, and is correctly not called ducking; #03 has 19.6 dB with the dip
  at 0.00 and the peak at 0.88, and is.
- Measured: sun-will-rise 07 tone 0.6 oct (`dark`); 06 density 0.897 and movement -2.04 oct
  (`saturated~`, 0.003 under the 0.9 line, and `darkens`); 08 density 0.947 (`heavily saturated~`,
  margin 0.05); dragonborn 05 tone 3.6 oct (`bright`), density 1.0 (`heavily saturated`).

### 1.6 What needs building (all numpy, all cheap)

| New measurement | From | Unlocks |
|---|---|---|
| `spec_p10/50/90_hz` + six band shares | `sample.wav` | REGISTER |
| per-hit features kept; `per` in `hit_list` | `analyse()`, already computed | agreement, note range |
| grid occupancy per section | `hit_list.t` + beats | RHYTHM |
| peak time per hit | `peak_pos`, `dur` per hit | RHYTHM of swells |
| `pitch_drops()` on every pitched layer; `glide_st` | existing function, `Stem.f0` | PITCH drop / glide |
| harmonic flag stored | `_harmonic_ratios()` | PITCH inharmonic |
| simultaneous notes | basic-pitch on `sample.wav` | PITCH chord |
| beat-folded envelope on any bin | `low_end()` generalised | CHARACTER level |
| side/mid on isolated hits | stereo stems | CHARACTER stereo |
| late decay on the sample | `events.anatomy()` | CHARACTER space |
| unexplained energy per section | stems vs event spans | SHAPE texture, section 3 |

## 2. Name, ID, hint

### 2.1 The name is a function of the descriptors

```
name       = ["full-range "] REGISTER " " SHAPE " " PITCH [" · " RHYTHM] [" · " CHARACTER]... [" · ~" RECIPE]
name_short = ID " " REGISTER " " SHAPE " " PITCH            (DAW track name, <= 28 characters)
```

- RHYTHM is left out only when it is `unconfirmed`.
- CHARACTER: at most two non-neutral words, in this priority: level vs beat, harmonics, movement,
  tone, stereo, space.
- RECIPE is the fitted patch in three words (`7-voice saw`, `noise + tone body`, `wavetable`). It is
  inferred, so it carries `~`, and it is printed only when `match >= 0.6` (the existing "same family"
  line). Under 0.6 the patch is a starting point and does not get to describe the layer.
- `~` on a word is the margin rule of section 1. A word that is `unconfirmed` is printed as that.
- Same descriptors, same name. Two layers with the same full name are told apart by ID only, and
  that is correct: if the measurements cannot separate them, a name must not pretend to.
- The vocabulary is a set of keys. `en` strings are in this file; translations go in an i18n table
  (rea-video keeps one in `i18n/`). Note names are a locale setting (C2 / Do2), Hz is always stored.

### 2.2 ID

`L01`, `L02`... ordered by `spec_p50_hz` ascending (lowest register first, ties by first onset),
assigned once and never renumbered.

- Register, not loudness: a layer's level depends on which bin it was measured on and on dedupe
  merges, and both change between runs; its p50 does not. Loudness is stored as `rank_level` and
  the report may sort by it.
- Stability across reruns: each layer stores a `fingerprint` (quantised descriptors + its first 8
  onset times rounded to 10 ms). A rerun matches new layers to old ones by fingerprint and keeps
  their IDs; an unmatched layer gets the next free number; a vanished one keeps its number retired.
  `rea-audio correct` keys corrections on the ID.
- The folder is written once as `<ID>-<slug of name_short>` and stored in `dir`. Consumers read
  `dir`; nobody composes the path.
- Collision to settle: `AUDIO.md`'s reading depths are also called L0-L4 (`docs/audiomd.md`).
  Recommendation: layers keep `L01` (two digits, always preceded by the word "layer"), the reading
  depths become "depth 0-4" in prose. The other way round costs more files.

### 2.3 Hint

```json
"hint": {"name": "kick-like", "role": "kick", "label": "kick~", "confidence": 0.9,
         "evidence": "the low band (< 150 Hz) jumps 20 dB at each hit; 80% of the energy is below 150 Hz",
         "decided_by": "tools"}
```

- `name` is free text ending in `-like`. `role` and `label` are today's `role` and `label`,
  unchanged, so old consumers and the GM drum map keep working.
- `confidence = 0.5 + 0.4 * min(1, smallest relative margin of the conditions of the name_role()
  branch that fired)`. A branch with no condition (the final `lead`, `bass`, `perc` returns) is 0.3.
  A second reader that agrees (the review agent, the listener's `correct`) sets 1.0 and `decided_by`.
- Shown only at `confidence >= 0.6`, always after the name, in parentheses, with `~`:
  `L03 low hit B1 (~kick-like 0.9)`. Under 0.6 it stays in the JSON.
- Worked: sun-will-rise 01 fired on `low >= 0.3` (0.80) and `low_rise >= 6` (20): margins 1.67 and
  2.3, confidence 0.9, shown. dragonborn 01 fired on `kick_share >= 0.6` (0.69): margin 0.15,
  confidence 0.56, **not shown**. sun-will-rise 04 `percussion~` and dragonborn 06 `lead~` are
  no-condition branches: 0.3, not shown.
- A hint never decides anything downstream except where a familiar convention is the output itself
  (the GM key in `kit.sfz` and the drum MIDI). Tiling, pumping and "never tile" in `patterns.py`
  must read descriptors (`rhythm`, `character.level`, `shape`), not `PUMP_ROLES` / `FREE_ROLES`.

## 3. Finding layers the separator's bins hide

Today a layer can only exist inside one of htdemucs_6s's six bins (or a pair merged by `dedupe()`).
What that misses: two different sounds in one bin that cluster together, a quiet sound under a loud
one with the same onset, anything Demucs smeared into `other`, sustained beds with no onsets, and
layers lost to the cap (`MAX_INSTRUMENTS = 12` dropped 4 found layers on `crazy-rainbow`).

### 3.1 First: measure what is missed (do this before any method)

`explained` = per section and per bin, the share of energy that falls inside the event spans of the
kept layers; `unexplained_db` = the rest, relative to the mix. Numpy, the frame powers are already in
`Stem.pow`, under 1 s a track. It turns "did we find everything" into a number, it is the success
test of every option below, and its remainder is the definition of SHAPE `texture`. No baseline
exists yet; nothing below may claim an improvement without one.

### 3.2 Options

| Option | Finds what the bins miss | Does not find | Cost on CPU | Feasible with numpy / onnxruntime |
|---|---|---|---|---|
| **A. Template peel** (query by example with the layer's own `sample.wav`): cross-correlate the sample against the mix, least-squares gain per occurrence, subtract, re-run the inventory on the residual | hits hidden under louder ones; occurrences the onset detector merged; whatever is left once the known layers are gone | pitch- or velocity-varying playing; live instruments; voices | one FFT correlation per layer: about 0.1-0.5 s each on a 4-minute track | yes, numpy only. Exact only where `same_recording` is true (all 8 rebuilt layers of sun-will-rise; 6 of 10 on dragonborn) |
| **B. Per-layer Wiener mask**: layer model = its median magnitude template placed at its hit times; mask = model^2 / (sum of all models^2 + floor); apply to the mix STFT | a full audio stem per layer (every hit, not only the clean ones) and a residual of what no layer explains | layers whose spectrum changes between hits unless one template is kept per pitch | one STFT + K masks: 2-5 s | yes, numpy only. Soft version of A; use it when A's subtraction leaves artefacts |
| **C. Pool events across bins + the mix** before clustering (cluster once, not per bin) | one sound split over bins without the pairwise `dedupe()`; synths filed under `guitar` / `piano` | anything that was never an event | no new features; clustering 3-5k events needs the existing `max_fit` subsample | yes. Risk: the `drums` and tonal feature matrices differ (`_matrix`), so it needs one common matrix |
| **D. Band-split onsets**: onsets per band (6 bands), group coincident band onsets into events | a high hit under a low hit (the code already notes losing off-beat hits under a loud low one) | no separation: only detection | 6 onset envelopes: about 1 s | yes; `notes.drums` already has a band-onset sketch |
| **E. NMF on the mix or the residual**: mel or constant-Q magnitude, K = 16-32 components, KL updates; convolutive (0.2 s templates) for repeating one-shots | repeating sounds whatever bin they landed in; two different pitched sounds in `other` | non-repeating material, glides, voices; needs one component per pitch unless shift-invariant on a log-frequency axis | plain NMF on 128 mel bands x 9k frames x 24 components x 200 iterations: about 5-15 s; convolutive: 1-3 min | yes, numpy. Components must be grouped into layers afterwards (extra clustering), and K is a guess |
| **F. Stereo tensor factorisation** (frequency x time x channel) | layers that differ only in pan position | nothing on a near-mono master (gravel: width 0.08; sun-will-rise sub band: 0.05) | about 2x option E | yes, numpy |
| **G. Neural target-sound extraction** (a model given the sample as the query) | pitch-varying and live sources A and B cannot follow | - | hundreds of MB to GB of weights, slow on CPU | **unconfirmed**: no ONNX export has been checked; do not plan on it |

### 3.3 Recommended first step

Build 3.1, then **A (template peel)**, because it needs no model, no new dependency, runs in
seconds, and is exact on the material these tracks are mostly made of (sample-identical one-shots).
B is its fallback, D feeds it better onsets, E is for what is still unexplained after the peel.

Success test, in `tests/` on synthetic audio (no separator involved, so it runs on CPU in CI):

- Render 8 known layers with known onset times (`tests/synth.py`), including (a) two different
  pitched patches that the current lab files in one bin, (b) one layer 12 dB under another with the
  same onsets, (c) one sustained bed with no onsets.
- A truth layer is **found** when one discovered layer holds >= 80% of its onsets within 20 ms
  (`COINCIDE_S`) and <= 20% extra hits.
- Record today's recall and precision first. Target after the peel: recall >= 0.9 at precision
  >= 0.9 on (a) and (b), and (c) reported as `texture` instead of vanishing.
- On real audio: `unexplained_db` reported per section, and the peel may not lower any existing
  layer's `match` or hit count by more than 5% (the "refine never makes a result worse" rule).

## 4. How it reads

IDs below are by the measured `spec_p50_hz` of each `sample.wav`. Words that need a measurement that
does not exist yet are written `unconfirmed`, as the tool would.

### 4.1 the-sun-will-rise (170 BPM, 9 layers)

| ID | Was | p50 Hz | Name |
|---|---|---|---|
| L01 | 07 reverse / pumping bass~ | 65 | low swell C2 · ducks 20 dB on the beat · dark · ~7-voice saw |
| L02 | 05 sub bass~ | 75 | low hit, pitch unconfirmed (~C2) · patterned (beat 58%) · darkens |
| L03 | 01 kick~ | 81 | low hit B1 · every beat (~kick-like 0.9) |
| L04 | 04 percussion~ | 86 | low hit, pitch unconfirmed · 6 times |
| L05 | 06 bass~ | 97 | low hit G#1 · off-beat · saturated~, darkens · ~4-voice saw |
| L06 | 08 distorted lead~ | 624 | low-mid hit D#5 · patterned (beat 48%, and 52%) · heavily saturated~ · ~saw |
| L07 | 02 snare~ | 686 | low-mid hit tone+noise · every beat~ · brightens |
| L08 | 09 riser~ | 785 | low-mid sweep up 0.9 oct · 2 times, before section starts |
| L09 | 03 hat~ | 6352 | high hit noise · patterned (beat 41%, and 41%) |

Not shown because not measured yet: whether L05 and L06 are one note or several (needs gated hit
pitches; ungated, L06's hits span 15 semitones), L03's pitch drop (the fitted patch says 467 -> 61 Hz
in 52 ms, at match 0.51, so that is not evidence), stereo and space for all nine.

LMMS / FL track names (`name_short`): `L01 low swell C2`, `L02 low hit ~C2`, `L03 low hit B1`,
`L04 low hit`, `L05 low hit G#1`, `L06 low-mid hit D#5`, `L07 low-mid hit tone+noise`,
`L08 low-mid sweep up`, `L09 high hit noise`. The four note-reader tracks stop being called
`Melody / Bass / Chords / Drums`: `Notes: top line~`, `Notes: low line~`, `Notes: chords~`,
`Notes: hits~`. The reference stays `Original (reference)`.

`AUDIO.md` overview, one line per layer:

```
- **L03 low hit B1** · every beat in #02 and #05 (79% of the beats of #05; 91 hits, 0:12-1:08) · hint: ~kick-like (0.9)
  - rebuilt at match 0.51 (a starting point: use the sample) - `remake/instruments/L03-low-hit-b1/`
- **L07 low-mid hit tone+noise** · every beat~ in #03 and #06 (73% of the beats of #03; 145 hits, 0:24-1:39) · brightens
  - rebuilt at match 0.52 - `remake/instruments/L07-low-mid-hit-tone-noise/`
- L03 and L07 take turns: L03 has 1 hit in #03 and none in #06, L07 has 1 hit in each of #02 and #05.
```

Card description: `a 1:45 recording made of 9 layers (5 low, 3 low-mid, 1 high; 2 land on every
beat, 1 on the off-beat) at 170 BPM 4/4, probably in C minor~`. No instrument list.

Report (plain words, for a non-musician): "**L01: a low sound that swells.** One note, C2 (65 Hz).
It gets quiet by 20 dB on every beat and grows back until just before the next one (measured in the
chorus). It plays 178 times, 0:24 to 1:31. Rebuilt as 7 slightly detuned saw waves; the rebuild scores 0.64 against the real sound (same
family, clearly different), so use the sample.
*People who make music would probably call this a pumping or reverse bass (inferred).*"

### 4.2 dragonborn (150 BPM, 12 layers)

| ID | Was | p50 Hz | Name |
|---|---|---|---|
| L01 | 04 pitched kick tail~ | 48 | sub stab G1 · patterned (beat 74%) · clean, dark |
| L02 | 01 kick~ | 51 | sub hit tone+noise~ · patterned (beat 65%) · brightens~ |
| L03 | 05 bass~ | 151 | low stab G1 · patterned · heavily saturated, bright · ~5-voice saw |
| L04 | 12 vocal~ | 258 | full-range low-mid stab, pitch unconfirmed (~F2) · patterned~ |
| L05 | 06 lead~ | 538 | low-mid stab, pitch unconfirmed (~G2) · patterned |
| L06 | 07 screech~ | 568 | low-mid stab tone+noise · free~ |
| L07 | 11 piano/keys~ | 743 | low-mid hit~, pitch unconfirmed (~F2) · patterned~ (beat 55%) |
| L08 | 09 riser~ | 780 | full-range low-mid sweep up 2.0 oct · 3 times, before section starts |
| L09 | 08 screech~ | 934 | low-mid stab tone+noise · 11 times |
| L10 | 10 FX / texture~ | 1857 | mid stab noise · patterned |
| L11 | 02 snare~ | 5663 | high hit noise · patterned (beat 53%) |
| L12 | 03 hat~ | 9039 | air hit tone+noise~ · 16 times |

What the language says that the old names did not: three of the twelve layers have no confirmed
pitch (periodicity 0.37-0.48), and they are the old `vocal~`, `lead~` and `piano/keys~`: each
asserted an instrument on evidence that cannot even fix a note. The old two `screech~` are now L06 and L09 and differ where
they measure differently (568 vs 934 Hz, 649 vs 11 hits). L01 and L02 are adjacent, both G1, both
on the beat in #15: the hint keeps today's finding ("L01's pitch is L02's tail note: one sound split
over two bins") as a **relation**, not as a name. L02's hint (`~kick-like`) is at 0.56 and is not
shown.

Reply to "how do I make that screech": the skill answers with the layer, then the hint. "There are
two layers you might mean: L06 (low-mid, short, part tone part noise, 649 hits) and L09 (same kind,
934 Hz, 11 hits). Neither has a stable note. Samples: ..." It does not say "the screech".

### 4.3 gravel-footsteps (17.2 s, no grid, 2 layers)

| ID | Was | p50 Hz | Name |
|---|---|---|---|
| L01 | 01 noisy burst~ | 1098 | mid hit tone+noise · 15 times, ~1.2 s apart, no grid |
| L02 | 02 noisy burst~ | 1534 | mid hit noise · 14 times, ~1.2 s apart, no grid |

Both fall 25-26 dB within 163-174 ms (`hit`). L01 is flatness 0.06 with 10% of its power under
511 Hz; L02 is flatness 0.23 with all of it between 807 and 2805 Hz. Whether the spacing is regular
is `unconfirmed` here: this cache is lab v2 and has no `hit_list` (the events reader, on its own
grouping, measures its largest family at a median 1.79 s apart with a variation of 0.48: irregular).
L02's first hit is 0.21 s after L01's and both recur 14-15 times over the same 16.6 s; "two parts of
one footstep" is a hint that needs the per-hit times to test (does L02 follow L01 by a fixed delay in
most hits). Stereo: the whole clip measures width 0.08, so both would read `narrow`.

The same sentence shape describes a hardstyle track and a footstep, which is the point.

## 5. Migration

### 5.1 `instruments.json` (`version` 3 -> 4, add `"schema": "layers/1"`)

The top-level key stays `instruments` and every existing field stays where it is for one version.

| Field (per layer) | Change |
|---|---|
| `layer` | **new** `"L03"`: the identity. `id` (`"01-kick"`) stays as the legacy key until consumers move |
| `name`, `name_short` | **new**, generated from `descriptors` |
| `descriptors` | **new** `{register, shape, pitch, rhythm, character}`; each `{value, tilde, margin, agreement, basis: {feature: number}}`; `register` adds `full_range`; `rhythm` adds `section`, `on_grid`, `occ`, `bar_occ`, `lag_ms`, `by_section`; `character` holds the six sub-axes |
| `hint` | **new** `{name, role, label, confidence, evidence, decided_by}`. `hint.role` = old `role`, `hint.label` = old `label`, `hint.evidence` = old `why` |
| `role`, `label`, `why` | **deprecated mirrors** of `hint.role / hint.label / hint.evidence`, written through version 4, removed in 5. `report.py`, `audiomd.py`, `patterns.py`, `review.py` and the remake writers all read them, so they cannot go in one step |
| `bin` | **new** = old `stem` (the separator's bucket: provenance, never identity). `stem` stays as a mirror through version 4 |
| `evidence` | unchanged, plus `spec_p10_hz`, `spec_p50_hz`, `spec_p90_hz`, `band_shares`, `fall_db`, `glide_st`, `harmonic` |
| `hit_list[]` | add `per` (periodicity) and `peak_t` per hit |
| `fingerprint`, `dir`, `rank_level` | **new** |
| `relations` | **new, optional** `[{"with": "L02", "kind": "same-onsets" / "takes-turns" / "follows", "share": 0.64, "evidence": "..."}]` from the numbers `dedupe()` and `where()` already produce |
| top level `unexplained` | **new**: per section and bin, from 3.1 |

Reading an old manifest: a v3 file has no `descriptors`; `refresh()` computes them from the cached
`evidence`, `hit_list` and `sample.wav` without re-running separation or the inventory (register via
the fallback only if the sample is gone). `ROLE_ORDER` stops ordering output; `SYNTH_FOR` (which
synth model to fit) is keyed on descriptors: pitched -> `tonal`, `drops` -> `kick` model,
`tone+noise` / `noise` hit -> `snare` / `hat` models by register. The synth models keep their code
names; `audiomd.py` already prints them as recipes, not as instrument names.

Order of work that keeps every commit shippable: (1) compute and write `descriptors`, `name`,
`layer`, `hint` beside the old fields; (2) move the readers (`report.py`, `audiomd.py`, LMMS / kit
track names, skill text) to `name` + `hint`; (3) move the deciders (`patterns.py` roles ->
descriptors); (4) drop the mirrors.

### 5.2 Tests that guard it (`tests/test_layers.py`, synthetic audio, CPU)

1. **Closed vocabulary.** Every `descriptors.*.value` is in its axis's set or `unconfirmed`, for
   every layer of every synthetic fixture.
2. **No instrument words.** `name` and `name_short` of every layer match none of a banned list
   (`kick snare clap hat tom perc bass lead pad piano guitar vocal screech riser drum`...), for
   every fixture; the same check on the `AUDIO.md` card `description` and on LMMS track names. A
   hint may contain them, and only inside `hint` or after `hint:` / inside the `(~...)` suffix.
3. **Deterministic.** Same `descriptors` -> same `name`, byte for byte; `name` is rebuilt from the
   JSON alone and compared.
4. **Thresholds.** One synthetic sound per boundary, either side: a 0.05 s and a 0.07 s burst
   (`click` / `hit`); the same tone with a 9 and an 11 dB fall (`stab` / `hit`); sines at 55 and
   65 Hz (`sub` / `low`); noise at flatness under and over 0.15.
5. **Rhythm on a known grid.** Clicks rendered on every beat, on the off-beats, as 8ths, as 16ths,
   as 8th triplets, on beats 2 and 4 of 4/4, on beat 1 of 7/8, and at random times: each reads its
   word; the 7/8 case prints a mask and never "backbeat"; the random case reads `free`.
6. **No grid.** A 10 s clip of 8 evenly spaced hits and one of 8 randomly spaced hits read
   `regular, every X s` and `irregular`; neither has a beat word.
7. **Margin.** A sound placed within 10% of a threshold carries `tilde: true`; moved 30% away it
   does not.
8. **Hint is never identity.** A fixture whose `hint.confidence` is under 0.6 has no hint text
   anywhere in `AUDIO.md`, `report.html` or track names; a no-condition branch yields 0.3.
9. **Back-compat.** In a version-4 manifest `role == hint.role`, `label == hint.label`,
   `stem == bin`; a stored v3 manifest (fixture) loads and gains `descriptors` through `refresh()`
   with its `hit_list`, `sample` and `recreation` unchanged (the existing refresh test's promise).
10. **Stable IDs.** Run the inventory twice, and once more with one layer's level changed by 6 dB:
    every layer keeps its `layer` ID; a new layer added to the mix gets the next number and no
    existing ID moves.
11. **Unpitched stays unpitched.** Extends `test_tonal_without_pitch_is_skipped_not_guessed`: a
    noise burst never gets a note in `name`; a tone 40 cents off 12-TET prints Hz, not a note name.
12. **Discovery** (section 3.3): recall and precision on the 8-layer fixture, recorded before and
    after the peel.

## 6. Open, for the listener

- **Hints on or off by default in the report.** This design shows a hint at confidence >= 0.6. A
  stricter reading of "do not pigeonhole" hides hints unless asked ("what would a producer call
  L03?"). The JSON is the same either way.
- **L-number collision** with AUDIO.md's reading depths (2.2).
- **"Notes: hits~"** and friends replace `Melody / Bass / Chords / Drums` as track names (4.1).
  Those four come from the note readers, not the lab, and FL / Ableton users will look for a
  "Drums" track; the alternative is to keep the four words there and only there.
- **Thresholds marked new** (the 10 dB fall, the tone and movement octaves, 0.9 density, the stereo
  and space cuts) are set from five breakdowns, three of them hard dance music. They need a pass on
  material that is not: an acoustic recording, a non-Western one, speech, a field recording.

## Review

Written 2026-12-11 by Claude (review pass, design only, no code run). Sections 0-6 were read as four
people: (a) an engineer from a non-Western tradition, (b) a beginner producer, (c) a film / game
foley engineer, (d) an ML engineer who distrusts the thresholds. Where this section disagrees with
a section above, this section wins. Nothing here was measured: R1 is arithmetic on the formula in
1.4, the rest are arguments from the text and the two manifests. Each change says what to measure.

The direction holds: measured descriptors first, familiar names as hints. The problems are that
the vocabulary still carries Western and dance-music assumptions, and that several numbers look
more certain than they are.

### R1. `on_grid` cannot tell a grid from chance (bug in 1.4)

`tol = min(40 ms, 0.3 * one 16th)` on each side of every 16th covers `2 * 0.3 = 60%` of all time
whenever a 16th is shorter than 133 ms (any tempo over 112 BPM). Random onsets score `on_grid`
about 0.6, and `free` is `on_grid < 0.6`. Subtracting the median `lag` first raises the chance
score further. Every breakdown in `out/` used above is 150-170 BPM, so dragonborn's 0.58 (`free~`)
and 0.62 (`patterned~`) are both at chance, and the `occ` shares are inflated the same way.

- Replace the tolerance window with the vector strength of the hit phases: `R = |mean(exp(2*pi*i*
  k*ph))|` for `k` slots per beat, with the Rayleigh p-value (about `exp(-n * R^2)`). `free` when no
  `k` reaches p < 0.01. No tolerance to tune, and it accounts for the number of hits.
- Slot occupancy then uses a window of 0.15 of a slot each side (chance 0.3), and every `occ` value
  is stored with its chance level beside it.
- Add to test 5: 200 random onsets at 100, 150 and 175 BPM must read `free` at all three.

### R2. A layer's identity is its events, not its descriptors (0, 2.2)

Section 0 says identity is the five descriptors. Section 2.1 then says two layers with the same
descriptors differ only by ID, and the margin rule says a descriptor can flip on a 10% change. So
descriptors cannot be the identity. Restate the rule in three levels:

- **Identity** = the layer's set of events (`hit_list`) and the sample cut from them. This is the
  part that was observed.
- **Description** = the descriptors. Measured, and allowed to change when the measurement improves.
- **Hint** = a familiar name. Inferred.

Consequences:

- Drop `fingerprint`. Quantised descriptors change when a `~` word flips, and "the first 8 onsets"
  shift when one early hit is missed. Match a rerun's layers to the previous manifest by onset
  overlap: same layer when at least half of the onsets of the smaller list fall within
  `COINCIDE_S` of the other's. One-to-one, best overlap first.
- The ID is opaque. Register order holds only on the first run; after any rerun adds a layer it
  does not. Say so, and sort every display by a stored key, never by the ID.
- The claim in 2.2 that `spec_p50_hz` "does not change between runs" is unsupported: it is measured
  on a separator bin, or on a sum of bins after `dedupe()` (dragonborn 01 is "drums + bass stems").
  Each descriptor stores `measured_on` (which audio, how many hits).
- `MAX_INSTRUMENTS = 12` stays out of the manifest. A format meant for any recording cannot drop
  the 13th layer of an orchestra or a field recording. Cap the display, keep every layer in the
  JSON with its level rank.

### R3. `~` and hint confidence are not calibrated (1, 2.3)

- The relative margin `|x - T| / T` means different things per feature: 10% of 250 Hz is 1.7
  semitones, 10% of a 10 dB fall is 1 dB, and 10% of a threshold near zero is nothing. Replace it
  with the measurement's own spread: bootstrap the median over the layer's hits (the per-hit
  features are already being kept for `agreement`) and write `~` when the 90% interval of the
  median crosses a threshold. A layer with too few hits for an interval is `~` by rule.
- `confidence = 0.5 + 0.4 * min(1, margin)` reads as a probability and is not one. It gave 0.9 to
  sun-will-rise 01 and 0.56 to dragonborn 01, a 438-hit layer that 69% matches the drum reader. Until
  an eval set gives a reliability curve, store it as `margin_score`, print no number, and show hints
  in two grades only: `~` (a branch with conditions fired) and nothing (fallback branch).
- `agreement < 0.7` means the cluster may hold two sounds. Report it as that ("hits disagree: may
  be more than one sound") and feed it to section 3 as a split candidate, before using `mixed` as
  a word. Measure the per-hit agreement on the five breakdowns before fixing 0.7: per-hit features
  are noisier than medians, and the line may put most layers in `mixed`.
- All thresholds move into one table in code (`layers.py: VOCAB`, with `"vocab": "layers/1"`
  written into the manifest). A threshold change bumps the vocab version, so a name is always
  reproducible from the stored numbers and the version.

### R4. SHAPE describes the arrangement, not the sound (1.2)

`fall_db = decay_db_s * dur`, and `dur` ends at the next onset. The same sound played twice as fast
loses half its fall and turns from `hit` into `stab`. Nine of dragonborn's twelve layers read
`stab`, a dense 150 BPM track.

- Measure shape on the layer's most isolated hits (the kit already ranks them by isolation), using
  the longest clear tail available.
- If none of them has room to decay (`gate >= 0.95` on all), SHAPE is `unconfirmed (cut by the next
  event)`. It is not given a word.
- `stab` is a dance-production word for a short chord hit. Rename the measured thing: `short`
  (ends on its own, level still high, silence after it). `detect()`'s 2 s cap is stored as
  `dur_capped: true` and printed as "at least 2 s".

### R5. RHYTHM assumes four equal slots in an even beat (1.4)

`every beat / off-beat / 8ths / 16ths / triplets` describe binary subdivisions of an isochronous
beat. They fail on: swing (the second 8th sits near 0.67 of the beat and reads `free` or
`patterned`), 12/8 and other compound metres (three per beat is the base grid there, and
`triplets` calls it a deviation), additive metres such as 2+2+3 (the beats are not equal), patterns
that span the bar such as 3+3+2 (they read `patterned (beat x%, a y%)` and the pattern is lost),
long cycles (a 16-beat tala), and unmetred playing. `8ths` and `16ths` are also Western notation
names.

- The primary rhythm value is the **cycle pattern**: find the repeat period of the layer's onsets
  in beats (autocorrelation of the onset train over 1 to 32 beats), then store the occupancy of
  each slot over that period. Print it as a drawn row, one cell per slot: `x . . x . . x .`
  (3+3+2 is then visible without a name for it).
- Subdivision is measured: pick `k` in 2, 3, 4, 5, 6 slots per beat by the largest vector strength
  (R1). Words become `1 per beat`, `2 per beat`, `3 per beat`, `4 per beat`, `between beats`.
- Swing is a number: the median position of the middle slot when `k = 2` (0.50 even, 0.67 long-short).
- Unequal beats are allowed: phases are taken inside each tracked beat interval already, so store
  the beat-length pattern per bar and do not require it to be flat.
- `beats 2 4` depends on the downbeat, the least reliable part of the grid. Print a bar mask only
  when the downbeat reading is confident, otherwise `every other beat` with no position.
- "Active beats" (step 4) makes a beat active because a hit is near it, which inflates `occ`. With
  the cycle pattern, occupancy is over all cycles between the layer's first and last hit in a
  section.

### R6. PITCH is three axes, and the tuning is assumed (1.3)

- One slot holds pitchedness, the note and the motion, so `G2-D4` and `wobble` cannot both be said.
  Split: **tone** (`tonal / inharmonic / tone+noise / noise / unconfirmed`), **note** (one, a set, a
  range, or none), **motion** (`steady / glide / drop / wobble`). `unpitched` has no reachable test
  in the table; remove it.
- A4 = 440 Hz is assumed. A recording at 432, 415 or 443 Hz puts every note 14 to 100 cents off and
  trips the 25-cent rule for the wrong reason. Estimate the recording's reference pitch first (the
  offset that minimises the median distance of all gated pitches to a 12-step grid) and store it.
- Then test the fit to 12 equal steps on the residual. If it fits, print note names plus the
  reference when it is not 440. If it does not fit (a maqam, slendro, just intonation, a detuned
  sample), print Hz and cents, and store the measured pitch set as cents above its lowest member so
  the scale itself is data.
- Keep the per-hit pitch contour for `tonal` layers. `glide` and `wobble` are three words for what
  ornamented playing does continuously; the contour is the evidence, the word is the summary.

### R7. Words that name a cause or a genre (1.2, 1.5)

The doc's own rule is that a cause is a hint. Apply it to its own vocabulary:

| Now | Problem | Becomes |
|---|---|---|
| `stab` | dance-production term | `short` (R4) |
| `clean / saturated / heavily saturated` | "saturated" is a process; 1.5 admits a raw saw measures the same | `few / (some) / many / dense harmonics` |
| `dry / roomy / reverberant` | names a room; a synth release and a hall measure the same | `no tail / short tail / long tail` |
| `ducks N dB on the beat` | fine as a measurement | keep; "sidechain" stays a hint |
| `air` | mixing-desk jargon | keep, with the Hz range printed beside it everywhere a person reads it |

Every word ships with a one-sentence plain definition and its numeric test in a generated glossary
(`docs/vocabulary.md`, built from `VOCAB`), linked from the report. The no-instrument-words test
(5.2 test 2) is English only; it stays as a cheap guard, and the closed-vocabulary test is the real one.

### R8. Names people can use (2.1, 4)

- `name_short` collides: in the-sun-will-rise, L02 to L05 are all `low hit ...`, and L04 is just
  `L04 low hit`. A beginner sees four identical tracks. `name_short` adds the first axis, in a fixed
  order (rhythm, note, harmonics, level), whose value differs from every sibling it collides with:
  `L03 low hit B1, 1 per beat` / `L05 low hit G#1, between beats`. It is a function of the
  descriptors and the sibling set; `name` stays a function of the descriptors alone.
- No number that moves between runs goes in a name or a folder: `beat 58%`, `ducks 20 dB` and
  `sweep up 0.9 oct` become `mostly on the beat`, `ducks on the beat`, `sweep up`. The numbers sit
  beside the name. Pitch is the one number a name keeps.
- The slot called `and` reads as a conjunction (`beat 48%, and 52%`). Use the drawn row (R5).
- The hint never sits inside `name`, a track name or a folder name. It is its own field and its own
  line (`hint: ~kick-like`).
- Findability is separate from display. A person will still ask "where is the kick". The skill
  answers from a stored query table (familiar word -> descriptor query, for example kick -> `sub`
  or `low`, falls fast, on the beat, pitch `drop` if measured) and lists every layer that matches,
  ranked, with the numbers. dragonborn's L02 is found this way although its hint is not shown.
  The table is data (`references/familiar-words.md`), and it is where genre and tradition words
  live, one file per language, outside the layer language.

### R9. What a foley or game engineer needs that is missing

- **Level and dynamics.** No axis says how loud a layer is or whether its hits vary. Add
  `level` (median dB under the mix) and `dynamics`: `even` or `varied` from the spread of
  `hit_list.db`.
- **Repeats.** `sample.same_recording` is already measured and is the most tradition-neutral fact
  in the manifest: the hits are one recording replayed, or they are separate performances. Print it
  as `identical repeats` / `varied repeats`, with the count of distinct takes where they cluster.
- **Position.** `mono / narrow / wide` has no left or right. Add the level balance between
  channels (`left / centre / right`). State that the format describes stereo and folds anything
  wider down.
- **Texture is defined by what it is, not by what is left.** 3.1's remainder also holds separator
  smear and missed hits. `texture` = energy at least N dB over the recording's noise floor for at
  least 1 s with no onset, with its own numbers (band, level, how steady, modulation rate).
  `unexplained` stays a separate number. In a field recording the bed is the content.
- **Grain.** Gravel, rain, fire and crackle are one event made of many micro-onsets. Add the
  count of sub-onsets inside an event and the word `grainy` to SHAPE's modifiers. Without it both
  gravel layers and a brushed hit read `mid hit noise`.
- **Composite events.** The two gravel layers start 0.21 s apart and recur together. Test the
  `follows` relation (fixed delay in most hits) before presenting them as two sounds; when it
  holds, the report shows one event with two parts.
- **Space** is measured on a median stack of separated hits, which removes tails that differ and
  that the separator already thinned. Expect `unconfirmed` on most layers and say why.
- No-grid regularity: print the coefficient of variation with the word. Human steps sit around
  0.2-0.3 and will read `irregular` under the 0.15 line; that is correct, and the number lets a
  reader judge.

### R10. Evidence before the thresholds are trusted (5.2, 6)

- The discovery fixture (3.3) is built from sample-identical one-shots, which is the one case the
  template peel solves exactly. Add two layers that vary in pitch and level between hits, and one
  real multitrack with known stems kept locally under `eval/` (results only in `eval/RESULTS.md`).
- Before any threshold marked "new" ships, run the vocabulary on at least: one acoustic ensemble
  recording, one recording in a non-12-step tuning, one in an additive or compound metre, one
  swung, one speech clip, one field recording, one foley clip with composite events. Record, per
  axis, how many layers read `unconfirmed`, `mixed` or `~`. If more than half of a recording's
  layers are `~` on an axis, the threshold on that axis is not separating anything there.
- "First match wins" tables carry a hidden priority. Add one test per adjacent pair of rows that
  both could match (a 0.05 s sound with a late peak: `click` or `swell`).

### R11. The open questions in section 6

- **Hints on or off:** on in the report and `AUDIO.md` as a separate line, never in names, track
  names or folders, no number shown (R3). Always available to a question (R8).
- **L-number collision:** as 2.2 recommends. Layers keep `L01`; the reading depths become
  "depth 0-4".
- **Note-reader track names:** use the neutral names (`Notes: top line~`, `Notes: low line~`,
  `Notes: chords~`, `Notes: hits~`). The General MIDI drum map stays as the file convention it is.
  A user who looks for "drums" is served by R8's query table, not by the track name.
- **User-facing word:** "layer" stays (the recording is already "the track" in `track.json`). The
  report says once that each layer is one track in the DAW project.

### Order of work, revised

1. R1 (the chance-level fix) and R2 (identity, onset matching, no cap in the JSON): both change
   what the examples in section 4 say, so the tables there are re-measured after them.
2. R3's `VOCAB` table and bootstrap interval, then R4, R6, R7 as vocabulary changes in that table.
3. R5 (cycle pattern), with the swing, compound and additive fixtures.
4. R8 and R9 on the readers (`report.py`, `audiomd.py`, track names, the skill).
5. R10's listening pass, then decide which "new" thresholds stay.
