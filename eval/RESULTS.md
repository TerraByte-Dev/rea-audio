# Reconstruction listening tests

## Engineer commands on real recordings

On 2026-12-22 and 23 the engineer commands were run on real recordings: three CC0 multitracks by danja (27 tracks),
speech from [VOiCES](https://arxiv.org/abs/1804.05053) (CC BY 4.0: 40 voices played in 4 real rooms), and librosa's
example recordings (trumpet, orchestra, drums and others). None of the audio is in this repository. The rules in `qc`
and `session` were tuned on these same files, so expect somewhat less on yours.

| Command | Test | Result |
|---|---|---|
| [`qc`](../skills/rea-audio/references/qc.md) | Faults planted in 64 files | Dropouts 89%, clicks 54 to 62%, clipping in 52 of 64 files, hum 30 dB down in 39 of 64, a flipped side in 64 of 64. No click or dropout invented |
| | The same 64 files untouched | 6 report clicks |
| [`declip`](../skills/rea-audio/references/declip.md) | 12 recordings, 0.1 to 5% of samples clipped | Lost samples 5 to 6 dB closer to the truth in the middle, 20 to 30 dB on a trumpet, 0 to 1 dB on snares and noise. `ffmpeg adeclip`: 1.7 dB |
| [`session`](../skills/rea-audio/references/session.md) | Faders read from rough mixes of the 3 multitracks | Exact from a plain rough. 0.3 to 0.7 dB off (median) under a master EQ and limiter. 0.5 to 1.1 dB, worst 4.1, with effects on every track |
| | Mics on one source | None of 7,092 unrelated pairs matched. Half the 15 s clips matched in the driest room, none in the most reverberant |
| [`dialogue`](../skills/rea-audio/references/dialogue.md) | 64 clips in 4 rooms, against the dry voice | Intelligibility (ESTOI) 0.420 to 0.460: better in 51, worse in 5 |
| [`room`](../skills/rea-audio/references/room.md) | 96 clips of 15 s with a dry take | 86 within 20% of the room's median, 2 further off, 8 refused as too noisy |
| [`model`](../skills/rea-audio/references/model.md) | A solo trumpet | Pitch 0.6 cents off (median), 93% of the gap from a sawtooth to a copy closed |

Running them on real files also found faults the synthetic tests had missed, all fixed in the same release:

- `inpaint`, `align`, `comp`, `diff`, `proof`, `room` and `fxmatch` turned 48 and 96 kHz files into 44.1 kHz, and most
  dropped the timecode. A session file's format now comes back out.
- The listening page in `dialogue` played a mono take an octave up.
- `room --dry` timed the noise when the recording was noisy, and could read 0.03 s in a half-second room.
- `inpaint --find` took over 5 minutes on a 3:14 song and now takes 5 seconds. `master` went from about 100 seconds
  to 32.

Not tested: opening `Session.RPP` in REAPER, or the DAWproject in any DAW. The first follows files REAPER has saved, the
second validates against the published schema.

To reproduce on your own recordings: `python scripts/eval_qc.py FILES`, `python scripts/eval_declip.py FILES`.

## When the background is not the same render: real songs

On 2026-12-17 `scripts/background_change_real.py` used the separated stems of four commercial songs from earlier
breakdowns as stand-in multitracks: two anime openings, a pop-rock song and an early 1900s vocal recording. The
audio is not distributed. Each test took 30 seconds. The background is the sum of drums, bass, guitar, piano and
other. A is the background plus the vocals stem, either at its own level or buried 20 dB under the background. B
never has the vocals.

"Gain" is the vocals' energy against what the method leaves of the background (it runs A without the vocals for
that), minus the same ratio in A. It is the median over the four songs, with the worst song in brackets.

| B's background | Exact diff | `--robust` first version | `--robust` now | Vocals kept (now) |
|---|---|---|---|---|
| Same stems summed | perfect null | null | null | −2.4 dB (natural) |
| Another clock (+0.1%) and 128 kbps MP3 | refuses | +45 (34) dB | **+47 (33) dB** | −3.0 dB |
| Remix: drums +3, bass −3, guitar −2, piano +2, other +1.5 dB, brighter master, soft limiter | runs on 7 of 8, keeps every balance change | +40 (34) dB | **+48 (47) dB** | −2.2 dB |
| Tempo wandering ±0.6% (an unquantized take) | refuses | +52 (44) dB | **+53 (44) dB** | −3.1 dB |
| A 0.25 s room on B, 2 dB quieter | refuses | +20 (18) dB | **+38 (33) dB** | −3.4 dB |
| Another song's background | refuses | +2 dB, warns | +2.5 dB, warns | — |
| Another song's background, `--stems` | — | — | **+19 (2) dB** | 0 dB |

Buried 20 dB under the background: device +39 (20), remix +41 (36), rubato +45 (35), room +32 (25) dB, against
+38 (23), +31 (27), +45 (37) and +14 (8) dB for the first version. The buried vocals keep about −10 dB of their
energy: where the background is louder in a cell, that cell goes.

Two changes made the room case work:

- The onset envelope put B 4 to 19 ms late, because reverb moves its energy later, and it reported drift that was
  not there. A whitened cross-correlation (GCC-PHAT) finds the direct sound and locks every window to the sample.
- A linear filter from B to A, fitted from cross-spectra over 1.5 s segments, explains the room with phase. A cell
  counts as only in A when neither the filter nor the spectral match covers it.

`--stems` was scored on all 12 ordered pairs of the four songs, with the songs' own stems as the separation (so it
measures the part-by-part logic, not a separator's leakage). The vocals stem came out "only in A" in all 12. A stem
B lacks came out "only in A" (10 of 10), which is correct: it is new in A. Of 35 instrument stems that B had as a
different part, 33 were "replaced" and 2 were wrongly "shared": two anime openings with close tempos. All 45 background
stems of the room, device and rubato remakes were "shared". Separation leaks in practice, so a real `--stems` run
starts from htdemucs_6s and inherits its bleed. That run was not measured here, because the cloud test machine
cannot download the model.

## When the background is not the same render

On 2026-12-17 `scripts/background_change.py` built a 16-second four-bar band loop (kick, snare, noise hats,
saw bass, pad). A carries a voice-like line (formant syllables, not speech) 21.4 dB under the loop. B has no line,
and in each case B's loop was made differently. "Line vs loop" is the line's energy against the loop's in the
line's 2.6 seconds. Before is the mix. After is the line's share of `--robust`'s output against what the same
method leaves of the loop when A has no line. "Kept" is how much of the line survives.

| B's loop | Exact diff | `--robust`: line vs loop (before → after) | Line kept |
|---|---|---|---|
| Same render | perfect null | −21.4 → no loop left | −7.7 dB |
| Same render, clock 0.15% fast | refuses (weak alignment) | −21.4 → **+26.3 dB** | −11.3 dB |
| Played again: hits ±8 ms, velocity ±2 dB, new noise, brighter, short room, −3 dB | refuses | −21.4 → −9.5 dB | −13.7 dB |
| Played again + 0.1% drift + 128 kbps MP3 | refuses | −21.4 → −12.8 dB | −13.0 dB |
| A different song (control) | refuses | −21.4 → −14.5 dB, warns | — |

Reproduce with `python scripts/background_change.py -o bg-test`. Ablations on the re-played case put most
of the remaining loop in regenerated noise (hats, snare) and per-hit timing. These numbers are from the current
version (room filter and whitened timing added the same day). Real songs are measured in the section above.

## Local voice conversion and sound maps

On 2026-12-15 two Windows synthetic voices read different original texts.
The reference provided 66.19 seconds of isolated speech, producing 3,310
WavLM frames. The first performance contained 100,778 samples at 16 kHz.
Conversion retrieved 751 distinct reference frames. Loading the saved
bank for the same performance gave identical 24-bit WAV samples at
strengths 1.0 and 0.55 on the test GPU.

A second sentence used 799 different frames out of the same bank. Its
strength rose from zero at 1.1 s to one at 4.65 s. The transition was
audible across the sentence, with the mid-sentence pause intact.
Rebuilding the bank from the original reference reproduced that render
sample for sample. Reproducibility describes this machine and these inputs.
It provides no measure of voice identity, naturalness or singing quality.

The acoustic map indexed 241 regions across an original electronic
instrumental and its drop at 440 ms per window. A second map indexed
215 speech regions at 320 ms. Both could retrieve matches in another
file. The test checks indexing and playback. The highest similarity
need not point to the original edit location.

An export check decoded 2-second excerpts of the converted voice.
WAV, AIFF, FLAC, MP3, Ogg Vorbis and Opus returned 32,000 samples
after decoding at 16 kHz. M4A returned 32,768 with encoder padding.

## Phrase search and native guitar checks

On 2026-12-14 a 92-note LMMS guitar phrase was raised four semitones
and rendered at 145 instead of 130 BPM. Searching a 214-second stereo
rock recording with the 6.62-second render returned 0.04–7.32 s first.
Aligning the attacks refined this to 0.000–7.375 s at −4 semitones
and 1.114× duration (expected 0.000–7.385 s and 1.115×). The pitch
correlation was 0.639 and the attack correlation was 0.694. A different
pop song scored 0.321 on pitch.
The full LMMS mix at 59–66 s located the correct passage at 59.00 s.
The isolated guitar there failed, scoring 0.321 at the wrong location
and 0.440 against the unrelated song. Treat these as search suggestions.
The query came from a reconstruction of the same recording.

For the native preset, seven single notes at different pitches and
velocities were rendered in fresh sessions. Energy between the harmonic
bands from 140 to 4600 Hz, measured 300–890 ms into each note, fell
from 26.6% to 18.6% on average. The first 55 ms gained contrast against
that sustain in the 1.6–4.8 kHz band, from 4.6 to 5.8 dB. These are
proxies for the rasp and pick. A separated guitar is an imperfect
listening reference and still contains backing sound.

Both guitar versions used the same 1,714 notes. Against the separated
right guitar, whole-song onset F1 rose from 0.361 to 0.462. Average
absolute level error on active 20 ms frames fell from 2.15 to 2.07 dB.
Over 46 s of held notes it went from 1.71 to 1.72 dB. The solo spectral
error rose from 4.50 to 4.82 dB and the eight seconds around the hook
lost onset accuracy (0.382 to 0.301). The opening eight seconds improved
from 0.478 to 0.702 on onset F1 and 4.93 to 4.66 dB on spectral error.

In two hook passages the rendered vocal synth went from 4.73 to 9.04 LU
below the full mix. Full-mix onset F1 rose from 0.657 to 0.802, spectral
error changed from 4.64 to 4.66 dB and envelope correlation fell from
0.885 to 0.870. This is a development comparison on one recording.

## Separate restoration check

On 2026-12-14 a controlled test added 11 isolated clicks, a DC offset
and stationary 60, 120 and 180 Hz interference to 18 seconds of a stereo
guitar render. `rea-audio restore` had only the damaged WAV. It detected
all 11 clicks and the three steady lines on each channel. Against the
known clean signal, the RMS error fell by 46.47 dB. The cleaned WAV and
the removed signal summed back to the input within float rounding.
The detector left the original decoded rock recording unchanged.

Repeated clean plucks initially triggered a false hum detection. Comparing
phase-stable energy at neighboring frequencies fixed that test. An electronic
drone can still look like mains noise. This check covers specific injected
faults. It does not establish how well the repair works on archival material.

## Pick dynamics and held notes on Guitar II

The follow-up on 2026-12-14 used the same development recording as the
isolated guitar test below. The starting point was the first portable amp
preset. Both projects came from the same MP3. LMMS rendered each solo.
The reference was the right channel of the separated guitar. That channel
contains other sounds and is only an estimate of the original performance.

| Guitar II across 214 seconds | Previous | Revised |
|---|---:|---:|
| Mean absolute level error in active 20 ms frames ↓ | 3.41 dB | 2.15 dB |
| Level error in held portions ↓ | 2.00 dB | 1.59 dB |
| Log-mel error in held portions ↓ | 4.56 dB | 4.21 dB |
| Overall log-mel error ↓ | 4.89 dB | 4.50 dB |
| Overall level correlation ↑ | 0.802 | 0.879 |
| Overall onset F1 ↑ | 0.416 | 0.361 |

The level test uses non-overlapping 20 ms RMS frames, keeping those within
24 dB of the reference's 95th percentile. It subtracts one mean dB level per
signal over the active frames. The held portions use the same times for both
renders. For notes of at least 40 ticks in the previous project, omit the
first 120 ms and last 30 ms and count overlapping strings once. This leaves
26.4 active seconds. The spectral test uses the regular full-song gain.

The note at 64.29 seconds now rings for 1.54 seconds with a brief octave
accent. The previous transcription picked that pitch four times. In the
outro the gaps are less obvious, but the sustained tone still sounds buzzy
and lacks some of the layered movement of the reference. Attack precision
rose from 0.388 to 0.520 while recall fell from 0.450 to 0.276. Some
repeated strokes in the opening are harder to hear.

The mix moved from 4.69 to 4.64 dB, level correlation from 0.871 to 0.885
and onset F1 from 0.659 to 0.657. All 13 synth presets played fresh notes
in a blank project. Replaying all 1,714 Guitar II notes with the exported
preset gave a waveform correlation of 0.99997 with the project solo.
Generalization to an unseen distorted recording remains untested.

## Overdriven guitar, isolated listening test

On 2026-12-14 a second test on the rock recording in the table below
found a problem with Guitar II. High partials were
playing as separate notes. The old part also doubled some energy an octave
up. The new guitar model detects pick attacks separately from pitch, follows
each side of a wide guitar recording and drives a native Waveshaper with
the strings together. The two Dual Filters are in the instrument preset.

The same local input went through the previous and revised versions of
`rea-audio remix`. This recording was used in development. The reference
for Guitar II was the right channel of the separated guitar, which can
contain more than one instrument. The combined comparison included every
guitar layer in each version. LMMS rendered the parts separately.

| Full duration | Log-mel error ↓ | Onset F1 ↑ | Level correlation ↑ |
|---|---:|---:|---:|
| Guitar II | 10.30 → 4.89 dB | 0.268 → 0.416 | 0.823 → 0.802 |
| Combined guitars | 8.57 → 4.49 dB | 0.199 → 0.402 | 0.867 → 0.802 |
| Full arrangement | 4.96 → 4.69 dB | 0.616 → 0.659 | 0.924 → 0.871 |

The muted strokes in the intro were clearer and the high keyboard-like
flurry was gone. Dynamics were flatter. During eight seconds of the hook,
Guitar II onset F1 fell from 0.387 to 0.348 even as its spectral error
fell from 11.41 to 4.41 dB. Some sustained notes still sound synthetic.
The intermediate model scored 4.67 dB for the full mix. The final version
kept a correction for octave mistakes on known fifths despite that small
regression. Three other guitar excerpts retained the original clean path.

The exported Guitar II preset replayed its 1,560 notes in an empty
project with the same waveform apart from the mixer gain. A separate
check used fresh notes and chords in the same preset. These are local
listening checks on a single distorted track.

## Fidelity changes in the native LMMS export

The paired test on 2026-12-14 used the same input files and timestamps
for the previous and revised versions of `rea-audio remix`. Four recordings
were used for development. The fifth was a previously unused instrumental
tested after the pitched-instrument changes. A later percussion adjustment
affected only the three arrangements with drums. Those three were rerun.

The revised version groups similar vocal notes by their harmonic shape,
keeps overlapping chord tones and compares two rounds of native LMMS renders
against the separated parts. It measures drum attacks and decay between
strikes. All settings are derived from the input. The projects contain
editable notes, native synths and fixed faders. The master is empty.

| Recording | Log-mel error ↓ | Onset F1 ↑ | Level correlation ↑ | Windows with less error |
|---|---:|---:|---:|---:|
| TV opening | 4.78 → 4.28 dB | 0.603 → 0.624 | 0.915 → 0.917 | 18/18 |
| Band instrumental | 5.31 → 4.77 dB | 0.565 → 0.571 | 0.946 → 0.951 | 33/37 |
| Pop | 5.86 → 5.62 dB | 0.407 → 0.462 | 0.824 → 0.871 | 43/52 |
| Rock | 5.82 → 4.96 dB | 0.557 → 0.616 | 0.895 → 0.924 | 41/43 |
| New instrumental | 5.72 → 5.18 dB | 0.439 → 0.443 | 0.900 → 0.905 | 46/50 |

The error is the mean absolute difference across 64 mel bands in the mono
mix, with a 60 dB range and one gain match for the whole song. Onsets match
within 30 ms. The window counts use the same gain and every five-second
window, merging a final tail shorter than 2.5 seconds into its neighbour.
The listening test used the original version's selected passage and the
start of its highest-error window, with loudness matched for playback.

Of 200 windows, 181 improved, 16 got worse and 3 tied at the reported
precision. The rock break at 175 seconds rose from 8.01 to 8.12 dB even
though the average improved. The new instrumental's stereo side-to-mid
ratio rose from 0.239 to 0.381 against the recording's 0.436. Its strongest
pitch class matched slightly less often, from 73.3% to 72.9% of active
frames. This check used peaks between 70 and 1500 Hz every 50 ms, folded
into 12 pitch classes. It cannot verify individual notes against a score.

On playback the revised lead followed held vowels more closely, but sung
words were still absent and shouts became short synth notes. The backing
had more moving harmony. Exposed strings still sounded like keys, with
hard attacks and some notes ringing too long.

The local check loaded each of the 69 standalone instrument settings into
a blank session and rendered new notes through LMMS. It also checked that
the alternative projects and MIDI files changed only the intended pitches.
The recordings and comparison audio stay local.

## One-file LMMS export on new music

On 2026-12-14 the same version of `rea-audio remix` processed two previously
unused local recordings. The inputs were MP3s. There were no supplied notes,
stems, tempo, presets or hand-selected passages. Each project used Watsyn,
Kicker and Triple Oscillator, fixed faders and an empty master effects chain.
The project files, MIDI and standalone patches were checked independently.
Both musical examples and their comparison media stay local.

| Recording | Length | Parts | Notes | Selected edit | Whole-song log-mel error ↓ | Onset F1 ↑ | Level correlation ↑ |
|---|---:|---:|---:|---|---:|---:|---:|
| TV opening with vocals | 90 s | 13 | 3,102 | 23 voice pitches | 4.78 dB | 0.603 | 0.915 |
| Band instrumental | 186 s | 13 | 3,123 | 27 guitar pitches | 5.31 dB | 0.565 | 0.946 |

The onset test allows 30 ms either way. The band error uses 64 mel bands
and one overall level match. The correlations measure the broad changes in
loudness. They say little about the quality of individual sounds. The
program chose a four-bar phrase for each comparison before rendering it.
Those phrases scored 4.47 and 4.85 dB. The worst five seconds scored 6.79
and 7.18 dB. A shouted vocal turned into short notes and strummed strings
sounded closer to a keyboard. The Voice instrument carries pitch, without
lyrics.

To reproduce with your own file, run `rea-audio remix song.mp3 -o new-session`
with FFmpeg, LMMS and the analysis models installed. Check `measurements.json`
for whole-song scores, the windows, comparison times and the list of changed
keys. The WAV comparison has a short pause between passes. The ZIP excludes
both source and rendered audio.

### Development reruns

Two other songs went through the first version without prior tuning.
After listening to those results, the revised tracker used the repeating
period of a vocal to distinguish a note from its overtones. It also
changed the attack and body of pitched instruments and set a minimum
cymbal level based on the measured high frequencies in the drum part.
The two songs below therefore count as development material for the
revised version.

| Complete recording | Version | Log-mel error ↓ | Onset F1 ↑ | Level correlation ↑ |
|---|---|---:|---:|---:|
| Rock, 214 s | First | 5.98 dB | 0.570 | 0.909 |
| Rock, 214 s | Revised | 5.82 dB | 0.557 | 0.895 |
| Pop, 258 s | First | 6.05 dB | 0.455 | 0.847 |
| Pop, 258 s | Revised | 5.86 dB | 0.407 | 0.824 |

The revised pop lead stayed in one register through a prominent held
vowel. Both songs improved on the spectral measure and lost ground on
onset F1 and level correlation. The same settings produced the two
fresh examples above. These four recordings cannot establish general
commercial fidelity.

## Earlier development recordings

Measured on 2026-12-13 with Windows, Python 3.11, an RTX 3070 Laptop GPU and LMMS 1.2.2.
Both pieces informed development. These are two case studies. Neither is a held-out accuracy test.

## Generated performance

| Recording | Render | Band error ↓ | Onset F1 ↑ | Level correlation ↑ |
|---|---|---:|---:|---:|
| Switchback | Spectral MIDI in LMMS | 4.05 dB | 0.972 | 0.761 |
| Switchback | Oscillator mix | 1.60 dB | 1.000 | 0.984 |
| Private electronic track | Spectral MIDI in LMMS | 5.71 dB | 0.922 | 0.835 |
| Private electronic track | Oscillator mix | 2.21 dB | 0.920 | 0.976 |

The oscillator rows measure the full 24-bit `rebuild/mix.wav` against the source,
using the same scorer as the MIDI rows. See `rebuild/measurements.json` for each
time window. The synth follows detailed pitch, amplitude and filter envelopes.
It can preserve slides, room tails and effects that the note transcriber misses.
Some attacks sound softer. The onset score fell slightly on the private track.
The MIDI files are still the more flexible choice for changing one note in a chord.

On this machine both generated mixes reproduced byte for byte in fresh folders
with just the numeric controls. The test blocked recording reads during rendering.
The synthesized 24-bit parts summed to the master within 0.00000024 full scale.
To repeat the test, copy the score folder alone and compare the two
`mix_sha256` values in the respective `render.json` files. Different machines
or math libraries may round floating point values differently.

```sh
rea-audio render out/switchback/rebuild/score --out another-take
```

The generated LMMS project plays the resulting audio parts. Its master fader is
lowered because LMMS playback can overshoot the peaks of the exported WAVs.
The listening room streams embedded previews for comparisons. For the lossless
version listen directly to the generated WAV.

## Editable MIDI with learned instruments

Run `rea-audio playable out/switchback --preview` after the analysis below.
These rows measure the LMMS bounce of `playable/playable.mmp` with no sample tracks.
The first downbeat offset is restored for comparison. The reference includes all
of the recording. A smaller band error is better.

| Case | Band error | Onset F1 | Level correlation | Clipped frames |
|---|---:|---:|---:|---:|
| Switchback | 2.08 dB | 0.925 | 0.928 | 0 |
| Private electronic track | 2.10 dB | 0.922 | 0.975 | 0 |

The editable version is close to the oscillator mix on the private track. On Switchback
the oscillator mix remains closer on all three measures. The performance presets use
velocity layers and looped single notes built from generated sound. The separate native
TripleOscillator presets were tested for playback and are outside the scores above.

On the private track the alternate chorus changed 56 lead pitches. Comparing the two
LMMS project trees confirmed identical settings everywhere else. The keyboard test
played MIDI pitches 60 through 89 at the normal pencil volume. All 30 sustained at the
requested pitch. The louder performance layers include slides. These results apply to
the tested arrangement and do not establish arbitrary song transcription accuracy.

## Native synthesis in LMMS

Run `rea-audio native out/switchback` after the analysis below. The full song
is rendered in LMMS. The preview restores the measured first downbeat offset.
The scorer matches overall level to the recording before comparing frequency
bands. TripleOscillator supplies filtered noise and Watsyn plays the pitched
voices, including the kick and rim. The instruments have no audio file inputs.

| Case | Project | Band error ↓ | Onset F1 ↑ | Level correlation ↑ | Clipped frames |
|---|---|---:|---:|---:|---:|
| Private electronic track | Light | 3.13 dB | 0.935 | 0.977 | 0 |
| Private electronic track | Full | 1.84 dB | 0.933 | 0.977 | 0 |
| Switchback | Light | 3.62 dB | 0.946 | 0.948 | 0 |
| Switchback | Full | 2.48 dB | 0.993 | 0.949 | 0 |

The full mix includes 56 automated stereo EQ bands. The lighter file keeps
the notes, oscillator presets, level moves and filtered noise. The exporter
checks the dynamics after mastering and can try an extra pre-limiter level
curve when the loudness correlation drops. Switchback benefited from that
pass. Its multisampled edition still has lower band error. Noise varies with
each render. These scores describe complete projects playing their original
notes. New melodies and standalone presets are separate listening tests.

For the private project, the alternate chorus changed 56 lead pitches.
The third pass kept those same notes while changing oscillator balance,
tuning, filter cutoff and resonance. The solo lead moved from approximately
523 to 784 Hz on the second note and stayed near that pitch on the new patch.

## Portable LMMS instruments

After the native export, run `rea-audio standalone out/switchback`. A target
here is one generated instrument playing through its original mixer. Each
comparison uses the same notes, velocities and bends. Both the old and new
XPF play in a clean session. The exporter fits four bars and measures the
next four separately when available. These solo scores use a different
reference from the full-song results above.

| Case | Instrument | Fit bars, old → new | Following bars, old → new |
|---|---|---:|---:|
| Private electronic track | Lead | 5.79 → 4.15 dB | 6.74 → 4.61 dB |
| Private electronic track | Bass | 2.48 → 1.48 dB | 2.34 → 1.49 dB |
| Private electronic track | Kick | 1.37 → 0.81 dB | 1.29 → 0.62 dB |
| Private electronic track | Rim | 5.03 → 3.19 dB | 4.76 → 3.03 dB |
| Private electronic track | Cymbals | 11.12 → 4.59 dB | 11.01 → 4.63 dB |
| Switchback | Lead | 6.54 → 6.17 dB | 6.68 → 6.49 dB |
| Switchback | Bass | 4.37 → 3.94 dB | 2.11 → 1.90 dB |

The private lead's alternate melody scored 5.87 → 4.40 dB against its
mixed solo. Playing that melody at one velocity with shorter gates on fast
repeats and no bends scored 4.64 dB. The repeats sound more uniform. On
Switchback the original drum patches won the selection. Noise varied
between renders. The cymbal error stayed above 12 dB on the fitting bars.
See `standalone/measurements.json` and listen to `standalone/compare/`.

## Reproduce the original test piece

From the repository root with the virtual environment active, models installed and LMMS available, run

```sh
python scripts/demo_song.py
rea-audio run eval/switchback.wav --slug switchback --audition
rea-audio check out/switchback
```

[Switchback](../scripts/demo_song.py) is generated from oscillators and seeded noise.
It runs for 16 bars at 130.4 BPM. The hook enters after four bars at 7.362 seconds.
The analysis receives only the stereo mix. Read the run's results in
`out/switchback/audition/comparison.json`. Open `index.html` beside it and switch versions
at the same position, or play `comparison.wav` for three short pairs.

The other case uses a private 106-second electronic track with previous fitted patches,
levels and user grades. It is included to document the tuning process. To run the same
procedure on an existing song of your own, use `rea-audio audition out/<slug>`.

## MIDI project renders

| Case | LMMS project | Band error ↓ | Onset F1 ↑ | Level correlation ↑ | Clipped frames ↓ |
|---|---|---:|---:|---:|---:|
| Switchback | Existing | 7.26 dB | 0.833 | 0.611 | 0 |
| Switchback | Spectral | 4.05 dB | 0.972 | 0.761 | 0 |
| Private electronic track | Existing | 7.79 dB | 0.874 | 0.837 | 0 |
| Private electronic track | Spectral | 5.71 dB | 0.922 | 0.835 | 0 |

Each row uses a full LMMS float render. The original and reference tracks were muted.
The scorer removes the DAW pickup, keeps real timing errors, pads short renders with silence
and stops at the recording's end. The player matches integrated loudness for listening.
The measurements use the unnormalized render. LMMS oscillator phases and onset counts can
vary between runs.

- **Band error** averages the absolute difference in 64 mono log-mel bands after global energy matching, with a 60 dB floor.
- **Onset F1** balances missed and extra attacks with a 30 ms matching window. A note in the wrong octave can still score a hit.
- **Level correlation** compares the two volume curves. The private track lost 0.002 here.
- **Clipped frames** counts render frames with a channel at or above 0.999 in absolute value.

## What the numbers miss

On Switchback the measured tempo was 130.31 BPM. The first analyzer counted 15 bars plus a pickup
and labeled the piece an intro. After repairing the opening downbeat and detecting sustained
changes in individual parts, both readers found 16 bars, the hook at 7.36 s, a drum break at
14.72–14.73 s and the return at 18.40–18.41 s. The full run still splits one lead into five
clusters. It also suggested
magnetic tape with weak evidence for a signal generated entirely in software. The alternate
remake dropped 32 melody notes over a silent intro stem, muted four likely doubles and recovered
the opening kick. The synth sounds brighter and the bass softer than the source.

On the private track the added lower octave and longer drum tails were audible around 0:24.
Fast runs still sound more detached and the ending plays discrete notes in place of a smooth echo.

The first Switchback analysis took 459.8 s without an audition during other tests and renders.
SheetSage2 took 196 s. A cached run including both LMMS renders took 116 s.

## Additional recordings

Four pre-existing song breakdowns were held out during the initial spectral fitting work.
Each audition used the original saved project, including its existing instruments and settings.
These numbers compare the two renders to the same source, including vocals. Source stems
are muted in both projects. These are individual cases on one machine.

| Recording | Project → spectral error | Project → spectral onset F1 | Level correlation | Listening notes |
|---|---:|---:|---:|---|
| A · electronic, 283 s | 8.06 → 7.82 dB | .303 → .538 | .711 → .699 | At 22 s the low end is thinner. Clipping fell from 8,725 frames to zero. |
| B · instrumental, 236 s | 5.41 dB | .522 | .861 | No supported replacement. The saved project has a more repetitive snare around 90 s. |
| C · band, 220 s | 9.82 → 8.18 dB | .278 → .333 | .647 → .671 | Better attacks at 110 s. The sung phrase becomes an instrumental line. |
| D · band, 235 s | 6.90 → 6.79 dB | .249 → .406 | .781 → .811 | Around 60 s the bright synthetic lead bears little resemblance to the vocal. |

The optional drum bank works from each isolated hit. It saves two magnitude grids in
integer dB, discards phase and synthesizes three variants from seeded noise. Compare the
patch and each variant against the extracted sample using `synth.score`, padding a short
patch with zeros. On the private electronic track, kick match rose from .691 to
.742–.757 and snare match from .441 to .958–.960. These are reconstruction scores
on the fitting targets. They do not test separation quality or predict full-song quality.
The measurements travel with the kit in `spectral-drums/comparison.json`.

## Model-free installation and timing

A first run on a 240.977 s stereo music file took 307.8 s with the early quick reader.
It read 134.99 BPM against 135 from the full reader and wrote the report, AUDIO.md,
LMMS, kit, REAPER and piano MIDI. The package passed `check`. This timing predates the
listening room, the new drum bank and the faster pitch-based chord reader.

On the updated quick path a clean wheel installation with no model setup took 350.7 s
for Switchback under heavy disk load, including 245.1 s in the first stage. The same
music in an existing development environment with cached audio took 38.7 s before the
listening room landed. Startup, caching and concurrent work matter. Full analysis and
rendering both LMMS projects have separate costs.
