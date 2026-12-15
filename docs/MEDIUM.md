# The medium layer (format `medium/1`, chain `chain/1`)

Status: **wired in (2026-12-12).** `pipeline.finalize` measures the medium for every kind (song,
speech, sfx), caches it in `work/medium.json`, puts it on `track.json["medium"]` and writes
`remake/chain.json`; AUDIO.md gets `audio/medium.md` and the card field `medium~`; report.html gets
"How it was recorded" with an A/B pair (a clean piano, guitar and hi-hat phrase, or for a speech a voice, then the same
source through the chain);
`rea-audio chain show|apply` is registered. The words for all of these come from
`rea_audio/medium_words.py`; the wiring is tested in `tests/test_medium_layer.py`, the analyser and
the chain in `tests/test_medium.py` and `tests/test_chain.py`. Every number below was measured with
the code as it stands on 2026-12-11, except where a section says 2026-12-12.

**Version 2 (2026-12-12), after five expert reviews of the 12-clip corpus.** New: the `sprocket`
descriptor (film perforations, a speed reference), a hum search out to +-6% that only accepts a
steady, persistent series, `colour` (the carrier's tone inside its band) and the `resonance` step
that rebuilds it, `speed~` (every speed reference with its assumption), `context~` (what the title,
description and transcript say, zero weight, conflicts flagged), the split into `origin~` and
`last_generation~`, a disc reading that needs a steep top edge, a `limit` step for loud masters,
`mono` for mono carriers with an opt-in `widen`, and a second chain, `as_carrier~`. The corpus
before/after is in section 6.

**Version 3 (2026-12-12, second review round).** The date the source states (title or description) rules
out every carrier that had ended before it, and the first carrier that can be from then is the
reading everywhere (summary, card, `origin~`, the chain's carrier); clipping and true peak are read on
the float decode of the source file; `speed~` names both keys an off-grid copy sits between; the
`compress` step keeps the colour it found and speech `resonance` is target minus the input voice; a
gentle edge with no band-limiting carrier named is left alone; `medium_words.prompt_words` /
`master_words` give the prompt writer words from the chain's enabled steps; `ab_source` /
`write_clean_voice` give the speech A/B a voice. Numbers in section 6.

## 0. The rule

Every recording carries the sound of how it was captured and carried: a horn and a shellac disc, a
radio line and a transcription lacquer, a tape, a lossy stream. That is a **layer** of the recording,
like an instrument is, and it gets the same treatment:

- **Descriptors are measured.** Each has a method and a unit (section 1, and `medium.METHODS` in the
  output itself). A descriptor that cannot be measured says `measurable: false` and `why`. It is
  never filled in.
- **The reading is inferred.** "Acoustic-era 78~" is a hint with its evidence, a share and an era
  range, next to two other candidates. It is never the identity of the layer (section 2).
- **The rebuild uses only what was measured.** No crackle is added to a recording that has none, no
  wow where none was detected (section 3).

Levels are dBFS RMS against full scale 1.0, so a full-scale sine reads -3.0. Spectra come from a Hann
STFT of the mono sum (8192 points at 44.1 kHz: 5.4 Hz bins, 93 ms hop) summed into third-octave
bands. No model and no GPU: numpy and scipy, 5-25 s for a 4-minute file on 4 threads.

## 1. Descriptors

Each block below is one key of the `medium` object.

### `level`
*Plain words:* how loud the programme is when it is playing.
`programme_rms_dbfs` is the RMS of the frames within 20 dB of the mean frame power, so pauses do not
drag it down. Everything "relative to the programme" below refers to this number.

### `bandwidth`
*Plain words:* where the programme starts and stops in frequency, and how sharply.
The programme spectrum is the mean spectrum of the programme frames minus the noise-floor spectrum
(when a floor was found), in third-octave bands. The reference is the 75th percentile of the band
levels inside the band. `low_20db_hz` / `high_20db_hz` are where the spectrum goes 20 dB under the
reference and stays there for three bands, walking outward from the strongest band; `low_3db_hz` /
`high_3db_hz` are the outermost bands still within 3 dB. `*_slope_db_per_oct` = 17 dB divided by the
octaves between the two edges. `passband_tilt_db_per_oct` is a line fit through the band levels
(third-octave levels: pink noise reads 0).

`top_octave_drop_db` is how far the programme falls over the octave above its -20 dB edge
(`top_into_floor` = it sank under the noise within that octave): a cutter or a horn keeps falling, a
voice that is just quiet up there levels off.

*Limits.* The grid is a third of an octave, so an edge is good to about +-1/3 octave (test: a
Butterworth-4 band-pass 300 Hz-3 kHz comes back inside that on all four edges). **An edge is the
carrier's only when the slope is steep.** A 20 dB/oct stop is a filter; a 7-10 dB/oct fall is what a
fiddle or a voice does by itself. The reading halves the weight of a gentle edge and says so, and
gives a **disc** no band evidence at all unless the edge is at least 15 dB/oct (between the edges or
over the next octave). folk-tuva, a 2017 KEXP studio session, falls 7.6 dB/oct to "6.3 kHz" and then
only 7.7 dB more over the next octave: that is the band's own spectrum, and it used to read as an
electrical 78.
`floor_limited` marks an edge where the programme sank into the noise before it had fallen 20 dB.
`reaches_top` = no -20 dB edge under 20 kHz.

### `floor`
*Plain words:* the hiss that is there when nothing is playing: how loud, and what colour.
Per frequency bin, the 3rd percentile over time of a 0.28 s average of the power, plus 6.6 dB (what
that percentile reads low on steady noise; measured). That is basis `between partials`: it finds the
noise in the gaps between notes even when the music never stops. When whole frames sit at that level
for at least 1% of the time the programme really pauses, and the floor becomes the mean spectrum of
those frames: basis `pauses`, which has no percentile bias.
`level_dbfs` (20 Hz-20 kHz), `snr_db` (programme minus floor), `tilt_db_per_oct` (white 0, pink -3),
`noise_ceiling_hz` (where the hiss itself stops), `third_octave_dbfs` (the shape, used by the rebuild).

`exposed` is the honesty switch. Noise is smooth from one 5.4 Hz bin to the next; the quietest
moments of a programme that never gets out of the way still follow its notes. `roughness_db` is the
median distance of the floor from its own 31-bin median (300-3000 Hz). Measured: white noise 0.33;
the five recordings in the study set with a real floor 0.22-0.48; nine "floors" that were really
quiet music 0.81-1.74. The line is 0.65. Under it the floor is measured; over it `exposed: false`,
`upper_bound: true`, and nothing downstream treats the number as noise.

*Limits.* `pauses` basis +-1.5 dB (tests: white -40 dBFS within 1.5 dB, tilt within 0.5 dB/oct; pink
within 2 dB and 0.7 dB/oct). `between partials` reads up to 4 dB high when gaps are short and rare.
A noisy recording of music that never thins out (a solo fiddle with drones) is reported as not
exposed even though it has a floor: the measurement cannot separate the two.

### `hum`
*Plain words:* mains electricity leaking into the audio, 50 Hz (most of the world) or 60 Hz (the
Americas, parts of Japan), plus its multiples.
Signal decimated to 2205 Hz, 3.7 s spectra (0.27 Hz bins), median over time per bin. A harmonic counts
when it stands 10 dB over its +-3..12 Hz neighbourhood. Present = two harmonics, or the fundamental
alone at 20 dB. `level_dbfs` is the summed line power.

`offset_pct` / `speed_error_pct~`: hum that was recorded *with* the programme moves when the disc or
tape is later played off-speed. Within 1.8% of nominal a series is accepted as before. Disc
transfers are often 2-5% off, so the search goes out to **+-6%**, where bass notes also live; there a
series counts only when its strongest line (`track`) holds its frequency over 10 s windows (std
under 0.2%), stays 6 dB clear in 70% of 1 s windows (`persistence`) and keeps its level within 6 dB
(`level_spread_db`, P90 - P10 of the line's level over 1 s windows, under 20 dB). A recurring bass
note fails the last (test: A1/A#1 alternating at 55 / 58.27 Hz: level spread 33.8 dB, rejected;
radio-hindenburg's real hum under speech: 14.6 dB). An off-nominal series always carries **two readings~**:
the hum came from mains during the recording, so the copy runs that much fast or slow; or the
recorder ran from a supply off frequency (a field generator), so the disc was cut off-speed and the
copy is at true speed. Hum at exactly 50/60 Hz may be the transfer's own and says nothing about the
recording. A series sitting on a detected film frame rate's multiples is left to `sprocket`.

radio-hindenburg (2026-12-12): 57.87 Hz and 115.74 Hz, tracked 57.75-57.92 Hz, std 0.06%,
persistence 1.0: 60 Hz hum 3.55% low. The old +-1.8% window threw it away.

*Limits.* Tests: 50 vs 60 right, level within 2 dB, offset within 0.2%; 57.84 Hz read as -3.6% within
0.15%. Bass that never pauses hides hum (the test uses a programme high-passed at 250 Hz). A drone
held at one pitch near 60 Hz for the whole file, at a steady level, would still read as hum.

### `sprocket`
*Plain words:* the buzz of a film's perforations passing the sound head. 35 mm sound film runs 24
frames a second with 4 perforations a frame, so it buzzes at 96 Hz with a weaker 24 / 48 / 72 Hz
series; 16 mm has one perforation a frame (24 Hz).
The same 0.27 Hz spectra as `hum`: a base rate F in 22-26.5 Hz whose first four multiples include
three standing 6 dB over their +-1.2..6 Hz neighbourhood, the strongest at 15 dB, at least one of
them **odd** (F or 3F: a 50 Hz hum series at 25 x 2 and 25 x 4 has none), the strongest line at F or
4F (the gauge), a rate within 0.5% of a film rate, and that line steady to 0.1% over 10 s windows.
`frame_rate_hz` is read off the tracked line: 24.000 = at speed, 23.976 = run at the NTSC film rate
(0.1% slow), 25 = PAL telecine (4.2% fast, +0.7 semitone). It is a speed reference (`speed~`), film
evidence in the reading (+3 film, -1.5 tape and discs) and a `sprocket` step in the chain.

speech-fdr (2026-12-12): lines at 23.96 / 47.91 / 71.87 / 95.82 Hz (4.4 / 11.8 / 13.0 / 27.6 dB clear),
23.977 fps, 35 mm: the British Pathe newsreel of the 8 Dec 1941 address, transferred at 23.976 fps.
fiddle-stepp has a steady 25.7 Hz series too, but its strongest line is 3F and 25.7 fps is no film
rate, so it is reported as "a mechanical line or a held note" and not counted.

### `rumble`
*Plain words:* very low mechanical noise (a turntable, a building).
10th percentile over time of the same slow spectra, summed 8-40 Hz with mains lines removed.
`rise_db` compares its density with the floor at 200-1000 Hz. *Limit:* a lossy codec and most
transfers high-pass this region; on the study set nothing read as rumble.

### `tones`
*Plain words:* a steady whistle that is not music.
Narrow lines above 4 kHz standing 15 dB over their neighbourhood in the time-median spectrum, at
most three bins wide; sidebands within 150 Hz fold into the strongest. The frequency is
interpolated on the dB peak. Known ones get a `label~` only within **0.03%** (line rates are
crystal-derived): 15625 Hz (625-line video), 15734 / 15750 Hz (525-line video), 19 kHz (FM stereo
pilot), 9 / 10 kHz (AM adjacent carrier). Within 0.3% the tone is `near~` one and says so, and the
reading gives it a third of the weight. speech-jfk's whistle sits at 15612.8 Hz, 0.08% under the PAL
line rate, in a C-SPAN (NTSC) copy of a Houston speech: it used to be labelled PAL and carry the
biggest weight in the reading. *Limit:* under 4 kHz a held note looks the same, so it is not tried.

### `clicks`
*Plain words:* crackle and pops: how many per second and how big.
Mono, high-passed at 1.5 kHz. A click is a sample at least 10x the mean magnitude of **both** the 4 ms
before and the 4 ms after it, no wider than 1 ms, and no more than 40 dB under the programme. A drum
hit fails the "after" test, which is what keeps drums out. In a clipped master the corners of
clipped waves are left out. `peak_dbfs` (p10/p50/p90/max), `over_local_db`, `width_ms_p50`,
`pops_per_s` (clicks more than 6 dB over the programme).

`rate_per_s` is a **lower bound**: a click quieter than the programme around it is not counted.
`detectable_share` is the share of time a median-size click could have been counted, and
`rate_est_per_s~` = rate / share (inferred: assumes clicks fall evenly in time).

`bandwidth_hz`: the highest frequency where the mean spectrum of 2.9 ms around the clicks stands
6 dB over that of the 2.9 ms 9 ms before them. `quiet_vs_loud_rate`: the click rate in the quietest
30% of the active frames over the rate in the rest.

**When clicks count as a carrier's.** A disc's crackle is made at playback, so it can reach past a
cutter's steep edge. With no steep edge there is no band-limited carrier to put it on, and ticks
that reach well past the programme's edge (over 1.5 x) are as likely the performance's own
transients: the reading then does not count them (`clicks_carrier~: false`) and the chain's
`crackle` step is off. folk-tuva's 0.16 clicks/s reach 16.2 kHz over a gentle 6.3 kHz "edge". A sound
effect's clicks never count (gravel-footsteps: they are the sound).

*Limits.* Test: 4 clicks/s injected, counted rate within -40% / +15%, estimate within 35%. Foley
that is itself made of sharp grains (footsteps on gravel) counts as clicks: the analyser cannot know
that the grit is the programme; the kind (`sfx`) tells the reading and the chain.

### `rotation`
*Plain words:* does the surface noise come round once per turn of a disc? 78 rpm = 1.30 Hz,
45 = 0.75 Hz, 33 1/3 = 0.556 Hz.
Two readers: the spectrum of the noise envelope (20 ms medians, in dB, of the band that holds noise
and **no programme**), and the autocorrelation of the click train (needs 40 clicks). A rate counts at
12 dB over the envelope spectrum's median with a swing of at least 0.5 dB, or 8 sigma in the click
lags. `rpm`, `matches~`.

*Limits.* Tests: +-3 dB swing at 1.30 Hz and at 0.556 Hz read to within 2 rpm; none invented. It is
**not tried inside the programme band**: a tempo of 78 BPM is also 1.30 Hz. On the study set no
recording had a noise-only band clean enough, so every real reading here is "cannot be measured" -
the positive path is proven on synthetic audio only.

### `wow_flutter`
*Plain words:* pitch wobble from the mechanism. Wow is slow (an off-centre disc, 0.5-4 Hz); flutter
is fast (tape transport, 4-12 Hz here).
Partials held steady for half a second (150-2500 Hz) are followed with a phase vocoder; the
frame-to-frame pitch step common to all of them is summed into a drift curve. Two numbers per band:

- `rms_pct`: all pitch movement in the band. This **includes the performer** (intonation, vibrato)
  and is an upper bound on the carrier. On twelve real recordings it was 0.16-0.63% in the wow band,
  modern digital ones included.
- `line_depth_pct` at `line_hz`: the zero-to-peak depth of the strongest single rate, corrected for
  the 93 ms analysis window. A mechanism wobbles at one rate; a performer does not. It counts
  (`detected`) at 15 dB over its neighbourhood and 0.1% depth, **unless** the loudness pulses at the
  same rate (`rejected`): bow strokes bend pitch in time with the playing.

`reference_tones`: a hum line or steady tone that stands 25 dB clear is followed directly when
tracking finds at least 20 s of it steady enough (runs of 4 s at half its median level or more).
That reads wow added *after* the tone was recorded. A quiet tone under speech gives none:
speech-jfk's 26.9 dB whistle has no `reference_tones` entry for that reason.

*Limits.* Tests: 0.4% at 1.3 Hz within 30% and 0.1 Hz; 0.25% at 9 Hz within 35%; nothing detected on
clean notes; rhythm-locked wobble rejected. `measurable: false` when under 15 s of tone holds steady
for 3 s (speech, percussion, noise). Solo vibrato and flutter share 4-8 Hz and cannot be told apart
on one voice. Flutter above 12 Hz is averaged away by the window. On the study set nothing was
detected; one field recording had a 0.10% line at twice its beat rate that was rejected as the
bowing by a thin margin (loudness swing 0.61 dB against a 0.5 dB bar).

### `dynamics`
*Plain words:* how much the level moves, and whether something was riding the gain.
`lufs_i` and `lra_lu` (ITU-R BS.1770 K-weighting, EBU gating, computed here), `true_peak_dbtp`
(peak of a 4x oversampled copy of the FLOAT decode of the source file when it is readable, else of the
16-bit master, which stops at 0 dBFS; `true_peak_of` says which), `plr_db` (true peak minus LUFS-I), `crest_db` (peak
minus RMS), `crest_short_db` (median over 0.4 s blocks of block peak minus block RMS).
`gain_riding`: when a band holds noise and no programme, how its level moves over time
(`noise_mod_db`) and against the programme (`noise_vs_programme`). Negative correlation = the noise
comes up when the programme drops: a compressor or AGC after the noise. Strong positive correlation
= the band is not noise-only (`programme_in_band`) or an expander is closing the floor.
*Limit:* needs a noise-only band; otherwise `measurable: false`.

### `clipping`
Read on the float32 decode of the source file (`mix.decode_float`; `decode` says so), because a 16-bit
decode clamps a lossy codec's overshoot into flat tops at full scale. `clipped_samples` (at >= 0.999),
`over_full_scale_samples` (float decode only), `flat_runs` (>= 3 equal samples at the extreme),
`near_peak_share` (share of samples within 1 dB of the peak, or of full scale when the float peak
overshoots it: `near_peak_of`). `reading`: clipped (>= 20 flat runs), limited~ (share over 0.2%),
not clipped. `int16_master` keeps what the 16-bit decode showed. When the source file cannot be read
the 16-bit master is used and flat tops at full scale on a lossy stream are labelled
`clamped_by_decode~`. anime-gurenge: 16-bit "clipped (3314 flat-topped runs)", true peak +1.13 dBTP;
float "limited~", 36951 samples over full scale, sample peak +2.26 dBFS, true peak +2.48 dBTP, PLR
8.5 dB (the same numbers mix.md prints). Test: `test_clipping_and_true_peak_read_on_the_float_decode`.

### `stereo`
`corr`, `side_mid_db`, `balance_db`, `coherence` (magnitude-squared coherence weighted by side
power), `lag_ms`. `reading`: `mono` (side 35 dB under mid; a lossy codec leaves a little on a mono
source), `near-mono`, `stereo`, `one channel only`, and `one source on two channels~`: the channels
differ, but one is close to a fixed filter or delay of the other (coherence >= 0.8). That is a mono
source made wide or a single source on a stereo pair, not a mix of separate sources.

### `digital`
`bits_used` (16 minus the zero low bits shared by every sample), `levels_used`, `bits_effective~`
(when under 5% of the sample values in range are used), `ceiling_hz` and `cliff` (from
`probe.lowpass_cutoff`), `prior_rate_hz~` (a cliff within 10% under the Nyquist of 8, 11.025, 16,
22.05 or 24 kHz). *Limits:* a lossy source erases bit-depth traces (said in `note`); a 15-20 kHz
cliff is an encoder's low-pass, not a sample rate, and is labelled `ceiling_is`.

### `codec`
Codec, bitrate, container and platform come from the stored probe of the **source** file
(`work/state.json`), not from the decoded master. `hole_share`: share of time-frequency cells in the
top two octaves of the programme more than 25 dB under their frame's band median (steady noise 0.3%).

### `denoise`
*Plain words:* traces of a restoration pass.
`gate_drop_db`: floor between the partials minus floor in the pauses. Steady noise gives 0-5 dB;
10 dB or more means the floor is pushed down when the programme stops (a gate, an expander, a
denoiser closing in the gaps). The one "enhanced" upload in the study set reads 15.6 dB.
`swirl_excess_db`: how much more the noise-only band's cells move than steady hiss does (musical
noise). `missing_floor`: a narrow programme band with no measurable hiss around it.
*Limit:* these are symptoms. A clean modern recording has none of them, and neither does a careful
restoration.

### `room`
*Plain words:* how long the sound hangs.
500-2500 Hz energy envelope of the speech or vocal stem (the master when there is none); straight
decays of at least 12 dB clear of the floor, fitted over 150 / 300 / 600 ms; `rt60_s~` = 60 / slope
at the steepest quartile. Always `~` and always an **upper bound**: a decay cannot be faster than the
room, but a note can ring longer. Test: RT60 0.6 s within 35%. Separation artefacts shorten decays.

### `colour`
*Plain words:* the tone every part of the recording shares: a horn's dips and peaks, a newsreel
track's thin lows and presence peak.
Songs: for each Demucs stem holding at least 3% of the stem energy, the sixth-octave long-term
spectrum of its loud frames with the stem's own straight-line tilt removed; `curve` is the median
over the stems (at least two per band), mean removed, 3-point smoothed, inside the programme's -20 dB
edges. A shape the voice and the band share is the carrier's, not a performer's (`attributed~`).
Speech has one source, so `curve` is the speech track's third-octave long-term spectrum minus the
ANSI S3.5-1997 standard speech spectrum (normal effort), mean removed; one talker departs from that
by 3-5 dB per band (`precision_db~`), so only the big features are the carrier's.
Tests: three programmes through one EQ (dip 1.1 kHz, peak 2.2 kHz) give a curve with both, range
12 dB or more; a talker with exactly the LTASS shape reads within 3 dB of flat, and a +8 dB bump at
1.6 kHz is found there. Real (2026-12-12): old-bessie 17.4 dB (dip 1.1-1.4 kHz, peak 2.0-2.5 kHz, the
archivist's horn shape); speech-fdr 12.1 dB (-6 dB under 250 Hz, +5-6 dB at 1.6-3.2 kHz).

### `speed~`
*Plain words:* how fast this copy plays against the original, from every reference it carries.
`references`: the music's tuning offset from A440 (songs only, from `track["tuning"]` when the pitch
layer wrote it, else `mix.tuning_cents`; past +-35 cents it is read both ways round the circle and
`key_ambiguous` is set), off-frequency hum (with its two readings), the film frame rate, the disc
rotation. Each carries its assumption. `agree` is true when they land within 0.6% of each other;
when they disagree the summary says none is a fact and prints them all. On-frequency hum is a
`note`, not a reference. An off-grid copy sits between two keys: at the right speed it is the UPPER
key if the copy runs slow and the LOWER key if it runs fast. The words name both from
`tuning.speed_flag.key_between` (`if_played_in`), never "the key as read": which neighbour a key reader
picks depends on whether it read tuning-corrected chroma. old-bessie (-48 cents, read as D, sounding
about D+52 c) was printed "2.7% slow (key as read) or 3.0% fast (a semitone lower)", which is backwards;
it now reads "if the players tuned to A440 and played in Eb major, this copy runs 2.7% slow; if in D
major, 3.0% fast". Without key names it says "the upper / the lower of the two neighbouring keys".
fiddle-stepp: tuning -10 cents (at speed) against hum +1.4% (fast): they disagree, both printed.

### `context~`
*Plain words:* what the source says about itself.
Years in the title; else in the description next to "recorded / filmed / performed / broadcast /
live / speech / session"; else (speech) the most frequent year in the transcript. Plus uploader and
upload year. **Zero weight**: it never moves a score or a share. But a year stated in the title or the
description **rules out** every candidate (of the three the reading would name) whose era ended
before it: the candidate moves to `reading.ruled_out` with `why`, and the first carrier that can be
from then becomes the reading everywhere (summary, card `medium~`, `origin~`, `last_generation~`, the
chain's carrier and its `as_carrier~`). `conflict~` names the ruled-out carriers ("the source says 1962
(title); ruled out by that date: electrical 78~ (1925-1955), lacquer / transcription disc~
(1930-1958)"); the headline only counts them. When every carrier the audio points to is ruled out the
reading names none ("modern or unknown~", `no_carrier~`). A year from a transcript is too weak to rule
anything out: it only prints a conflict. The sidecar is `<source>.info.json` next to the breakdown's
`work/`, in `out/_corpus/`, or beside the source path.

## 2. The reading

`reading.candidates` holds up to three carriers, each with `for`, `against`, `neutral`, a `share`
and an `era`:

| key | carrier | era |
|---|---|---|
| `acoustic_78` | acoustic-era 78 (horn, no microphone) | 1895-1927 |
| `electrical_78` | electrical 78 (microphone, shellac) | 1925-1955 |
| `transcription_disc` | lacquer / transcription disc | 1930-1958 |
| `am_broadcast` | AM broadcast / line chain | 1922-1975 |
| `film_tv` | film / TV sound (optical track, kinescope, videotape) | 1927-2000 |
| `tape` | magnetic tape (open reel or cassette) | 1947-2005 |
| `vinyl` | vinyl LP / 45 | 1948-2026 |
| `early_digital` | early digital (low rate or bit depth) | 1979-2005 |
| `modern_digital` | modern digital | 1990-2026 |

A candidate exists only where a descriptor can tell it from its neighbours: cassette and open reel
are one row because nothing measured here separates them. Scores are sums of small fixed weights
printed with each line of evidence; `share` is the squared positive score normalised. `confidence`
is `weak` when the best score is under 3.5 ("little carrier evidence in the audio") and never better
than `fair`. `era~` spans the candidates within 60% of the best, and is **null for a weak reading**.

Rules added in version 2:
- **A disc needs a steep top edge** (15 dB/oct, or a 15 dB fall over the next octave). A gentle edge
  still counts, at half weight, for a line, an AM channel or film.
- **No carrier-specific evidence, no old carrier.** `carrier_specific` lists what only a carrier
  leaves: a steep edge under 10 kHz, a floor within 35 dB, crackle that counts, a turning disc, film
  perforations, off-frequency hum, wow, level riding, a named whistle. When the top candidate is an
  old carrier and the list is empty the summary says "no carrier-specific evidence in the audio:
  modern or unknown~", names the nearest old carrier as resting on the band and floor alone, and
  gives no era.
- Wide-band hiss past the programme is tape evidence only when that band does **not** follow the
  programme (`gain_riding.programme_in_band`); a mono, band-limited file whose high band does follow
  it gets weak film evidence (grain or ground-noise modulation of an optical track~).
- "Full bandwidth" counts half when the top is under 12 kHz and falls gently (the voice's own fall).
- AM broadcast loses 0.5 when no level riding is measured.
- A sample-rate cliff far above the programme's edge (programme under 0.8 x the cliff) is a step in
  the copy's history (`processing`), not early-digital carrier evidence (radio-hindenburg's 11.025
  kHz stage, now accepted within +-3% of the Nyquist).
- Digital silence of a second or more before or after the programme is restoration evidence: an
  analogue lead-in groove is never silent.

`origin~` and `last_generation~`: every line of evidence is tagged `origin` (what survives copying:
a steep band edge, a turning disc, crackle, film perforations, off-speed hum, wow), `generation`
(what the last analogue stage lays on top: wide-band hiss past the programme, a video line whistle,
hum at exactly mains frequency) or `both`. The candidates rank all of it; `origin~` ranks origin +
both, and `last_generation~` is printed only when the generation-only evidence points to another
carrier by at least 1 point. `conflict~` is the context check above.

`ruled_out` holds the candidates the stated date excludes (section 1, `context~`), with their scores and
shares unchanged. `no_carrier~` is true when the reading names no carrier (no carrier-specific evidence,
or every candidate ruled out); `medium_words.card` / `short` then say "modern or unknown".

`processing` is what was done **after** the carrier (restored / denoised~, low-passed after
transfer~, mono made wide~, clipped master~), and `delivery` is the measured last hop (codec,
bitrate). A real file is a stack: an acoustic 78, de-clicked, widened, streamed as Opus.

*What it cannot do.* It names the carriers the audio is consistent with. A careful imitation reads
the same as the carrier, and a clean transfer hides it: a 1930s speech dubbed to tape reads as tape.
On the 2026-12-11 study set the 1925 and 1900s discs read `acoustic_78~` first, the 1937 field disc and the
1937 radio report read `transcription_disc~` first, speech-jfk (the 12 Sep 1962 Rice University
"Moon Speech", a C-SPAN copy; not the 1961 inaugural) read `film_tv~` on its 15.6 kHz whistle, and
the three modern masters read `modern_digital~` at 92%. The 2026-12-12 corpus run is in section 6.

## 3. The rebuild chain

`chain.build(medium)` writes ordered steps; `chain.apply(chain, in.wav, out.wav)` runs them. Signal
order:

| op | from | notes |
|---|---|---|
| `mono` | `stereo.reading` | on for a mono target, and for `one source on two channels~` when the carrier read is mono (discs, AM, film); otherwise present and off |
| `room` | `room.rt60_s~` | **off by default**: a room belongs to the performance |
| `bandlimit` | `bandwidth` edges | **adaptive**; an edge at or over 12 kHz gentler than 18 dB/oct (or under 50 Hz and gentle) is the mix's own spectrum and is left out; so is any gentle edge (under 18 dB/oct, and under 18 dB over the next octave) when the reading names no band-limiting carrier (modern digital, or no carrier named) |
| `resonance` | `colour.curve` | the carrier's colour inside its band, zero-phase EQ clipped to +-12 dB; **on for a disc carrier, and for speech on any old carrier**, otherwise off. For speech (`reference: speech_ltass`) it is **adaptive**: target curve minus the input voice's own departure from the standard speech spectrum, read after the band-limit |
| `tilt` | `bandwidth.passband_tilt` | adaptive, **off by default**: it would push the target performer's tone onto your source |
| `compress` | `dynamics.crest_short_db` | adaptive; only ever reduces; then gives the programme back the third-octave colour it had before the step (`colour_restored_db`), so it changes dynamics only |
| `saturate` | `clipping.near_peak_share` | only when the target is clipped |
| `level` | `level.programme_rms_dbfs` | so the absolute levels below give the target's ratios |
| `wow_flutter` | detected lines only | modulated delay, cubic interpolation |
| `hum` | `hum.lines` | at the measured (possibly off-nominal) frequencies |
| `sprocket` | `sprocket.lines` | the film's perforation buzz at the measured lines |
| `noise_bed` | `floor.third_octave_dbfs` | disabled when the floor was not exposed |
| `crackle` | `clicks` | at `rate_est_per_s~`, sizes from p50/p90, only at >= 0.1 clicks/s; **off** for a sound effect (the clicks are the sound) and when the reading says the ticks are the performance's |
| `tones` | `tones` | |
| `widen` | `stereo` | **off by default**: the remaster's pseudo-stereo (mid +- a delayed, high-passed copy at the target's side/mid ratio) |
| `limit` | `dynamics.lufs_i`, `plr_db` | adaptive, for a target at -11 LUFS or louder that is limited: lookahead brickwall to the target's LUFS-I under a -0.1 dBFS ceiling; `true_peak_ceiling_dbtp` optional |
| `ceiling` | `digital.ceiling_hz` | only on a cliff under 18 kHz |
| `resample`, `bitcrush` | `digital` | only when traces were found |
| `guard` | - | scales down only if the result would clip |

**Two chains.** `steps` rebuilds *this copy* as measured: a restored 78 comes out as a clean
band-pass, because that is what the restorer left. `as_carrier~` rebuilds the carrier the reading
names: the measured steps plus what a restorer takes out, at typical values for that carrier
(`ARCHETYPES` in chain.py: shellac surface noise 30-34 dB under the programme swishing once a turn at
1.30 Hz, 2-3 clicks/s, 0.12-0.15% wow; a 35 mm perforation buzz 40 dB down for film; and so on).
Every filled-in step says `archetype: true` and "typical values, not measured on the target". It
exists only for an old carrier read (`available: false` with a reason otherwise).
`rea-audio chain apply out/<slug> my.wav --as carrier` runs it.

**Adaptive** means the step carries the target's measured value and `apply()` solves the filter for
*this* input. A 3 kHz corner that is right for one voice is wrong for a brighter one, so `bandlimit`
solves Butterworth corners (and picks the order) until the input's own -20 dB edges, measured with
`medium.spectrum_edges`, land on the target's. The solve runs on 30 band levels, not on audio. The
solved values are in the apply report (`<out>.chain.json`). Everything left out is listed in
`omitted` with the reason.

### Closed loop

Each target's chain was applied to two clean modern sources (a separated vocal stem and a full
mix) and the result measured again with `medium.analyse`:

| descriptor | result over 13 targets x 2 sources |
|---|---|
| -20 dB edges the chain filtered (29) | median 0.04 octave, worst 0.16 |
| -3 dB edges | usually within 0.4 octave; they follow the source's own spectrum |
| noise floor level (10 with a floor) | median 0.2 dB, worst 0.5 dB |
| floor tilt | within 0.6 dB/oct |
| hum level | within 1.2 dB on 5 of 6; lost under a full mix's bass on one |
| click rate | rebuilt reads 0.3-0.8x the target (both are lower bounds) |
| mono | matches on all 26 |
| invented on modern targets | no floor, hum, wow or rotation; clicks <= 0.043/s |

An edge the chain did **not** filter is marked `source_limited` in `compare()`: a vocal stem has
nothing under 170 Hz, so a target that starts at 85 Hz is missed by an octave and that is the
source's doing. Synthetic test (`test_closed_loop`): edges within 0.35 octave, floor 3 dB, hum 3 dB,
click rate a factor 2.5, mono. `compare()` also returns `shape_error_db`: the RMS difference, mean
removed, of the two third-octave programme spectra over 250 Hz-4 kHz (the tone colour inside the
band). `chain apply --verify` prints it and ends with one `MISSED:` line per error outside these
tolerances (edges 0.35 / 0.5 octave unless source-limited, hiss 3 dB, clicks outside 0.4-2.5x,
hum present on one side only, colour over 4 dB). Rows for a step the chain left off by design are
not misses: crackle disabled as the performance's own transients is not compared, hum that was added
but sits below what the meter can see is a `NOTE:`, and a colour difference when no band, colour or
tilt step ran is a `NOTE:` (the input's own tone). Test: a horn-coloured disc rebuilt with
`resonance` lands within 3 dB of colour, and more than 1 dB closer than without it.

### Limits of the rebuild

- It rebuilds the **carrier**, not the performance: no notes, timing or timbre change beyond what
  the band and the noise do.
- Harmonic distortion below clipping is not measured here, so it is not rebuilt (no tube colour). For a
  speech the speech layer reads level-dependent distortion (Overload~ in AUDIO.md; radio-hindenburg:
  none measured); the chain does not rebuild it.
- Horn resonances are copied as a long-term EQ (`resonance`), estimated from what the stems share;
  on a single stem (Caruso's orchestra is too quiet to count) the colour is not measured and the
  step is left out.
- Clicks are placed at random times (half on a rotation grid when one was measured); the texture of
  real crackle (a scratch that comes round, a worn inner groove) is not modelled.
- A target whose floor was never exposed gets no noise bed, even though it may have had one.
- A clipped target and a level target can conflict: a peaky source clipped to the target's share
  and then raised to its level would exceed full scale, and the guard pulls it back (reported).

## 4. Shapes

```jsonc
// track.json "medium" (medium/1)
{ "format": "medium/1", "version": 2, "duration_s": 195.38, "sr": 44100, "kind?": "song|speech|sfx",
  "level":      { "programme_rms_dbfs", "peak_dbfs", "active_s", "programme_share", "lead_silence_s", "tail_silence_s" },
  "bandwidth":  { "low_20db_hz", "low_3db_hz", "high_3db_hz", "high_20db_hz", "low_slope_db_per_oct",
                  "high_slope_db_per_oct", "passband_tilt_db_per_oct", "floor_limited", "reaches_top",
                  "reaches_bottom", "octaves_20db", "reference_db", "floor_subtracted", "third_octave_db",
                  "top_octave_drop_db", "top_into_floor" },
  "floor":      { "measurable", "exposed", "basis", "level_dbfs", "snr_db", "tilt_db_per_oct",
                  "noise_ceiling_hz", "roughness_db", "spread_db", "pause_s", "between_partials_dbfs",
                  "silent_share", "third_octave_dbfs", "upper_bound?", "note?", "why?" },
  "hum":        { "present", "mains_hz", "harmonics", "level_dbfs", "fundamental_hz", "offset_pct", "searched_pct",
                  "speed_error_pct~?", "readings~?": [2 strings], "note?",
                  "track?": { "hz", "std_pct", "range_hz", "persistence", "level_spread_db", "windows", "clear_share" },
                  "lines": [{ "k", "hz", "dbfs", "prominence_db" }] },
  "sprocket":   { "detected", "frame_rate_hz?", "gauge~?", "matches~?", "speed_vs_24fps_pct~?", "level_dbfs?",
                  "lines?": [{ "k", "hz", "dbfs", "prominence_db" }], "track?", "note?", "why?", "candidate_hz?" },
  "rumble":     { "level_dbfs", "rise_db", "present" },
  "tones":      [{ "hz", "dbfs", "prominence_db", "label~", "near~", "sidebands_hz?" }],
  "clicks":     { "count", "rate_per_s", "rate_est_per_s~", "detectable_share", "peak_dbfs": { "p10", "p50", "p90", "max" },
                  "over_local_db", "width_ms_p50", "pops_per_s", "threshold_x", "bandwidth_hz", "quiet_vs_loud_rate" },
  "rotation":   { "detected", "measurable", "hz", "rpm", "matches~", "from", "envelope", "click_train", "why?" },
  "wow_flutter":{ "measurable", "coverage_s", "wow": { "rms_pct", "line_hz", "line_depth_pct", "line_prominence_db",
                  "detected", "rejected?" }, "flutter": { ... }, "reference_tones?": [ ... ], "why?" },
  "dynamics":   { "lufs_i", "lra_lu", "true_peak_dbtp", "true_peak_of", "plr_db", "crest_db", "crest_short_db",
                  "gain_riding": { "measurable", "noise_mod_db", "noise_vs_programme", "swirl_excess_db", "programme_in_band?" } },
  "clipping":   { "clipped_samples", "flat_runs", "near_peak_share", "near_peak_of", "peak_dbfs", "reading", "decode",
                  "over_full_scale_samples?", "int16_master?": { "flat_runs", "reading" }, "clamped_by_decode~?", "note?" },
  "stereo":     { "reading", "corr", "side_mid_db", "balance_db", "coherence", "lag_ms", "file_channels" },
  "digital":    { "bits_used", "levels_used", "bits_effective~?", "ceiling_hz", "cliff", "prior_rate_hz~?", "ceiling_is?" },
  "codec":      { "codec", "lossy", "bitrate_kbps", "orig_sample_rate", "hole_share" },
  "denoise":    { "gate_drop_db", "gate_depth_db", "swirl_excess_db", "floor_follows_programme", "missing_floor", "silent_share" },
  "room":       { "measurable", "source", "rt60_s~", "rt60_range_s", "n_decays" },
  "colour":     { "measurable", "method", "reference?": "speech_ltass", "curve": [[hz, db], ...], "range_db", "sources", "stem_spread_db?",
                  "precision_db~?", "attributed~", "why?" },
  "speed~":     { "inferred": true, "summary~", "agree?", "notes?",
                  "references": [{ "source": "tuning|hum|sprocket|rotation", "speed_pct~", "alt_speed_pct~?",
                                   "cents?", "hz?", "rpm?", "key_ambiguous?",
                                   "if_played_in?": [{ "key", "speed_pct~" }, { "key", "speed_pct~" }], "reading" }] },
  "context~?":  { "inferred": true, "weight": 0, "title", "uploader", "uploaded?", "stated_year~?",
                  "from?": "title|description|transcript", "years_mentioned?", "note" },
  "reading":    { "inferred": true, "summary~", "confidence", "era~": [lo, hi] | null,
                  "candidates": [{ "key", "medium~", "share", "score", "era", "for", "against", "neutral" }],
                  "ruled_out": [{ ...a candidate..., "why" }], "no_carrier~": bool,
                  "origin~": { "key", "medium~", "score", "era" } | null,
                  "last_generation~": { "key", "medium~", "score", "for" } | null,
                  "carrier_specific": ["a steep top edge", ...], "clicks_carrier~": bool, "conflict~": str | null,
                  "processing": [{ "what~", "evidence", "confidence" }], "delivery": { "codec", "lossy", "bitrate_kbps" } } }

// chain.json (chain/1)
{ "format": "chain/1", "version": 1,
  "target": { "name", "reading~", "duration_s", "medium_format", "carrier~", "kind" },
  "steps":   [{ "op", "enabled", "params": { ... }, "from": "the descriptor it came from", "adaptive?": true, "note?" }],
  "omitted": [{ "op", "why" }],
  "as_carrier~": { "inferred": true, "available", "carrier~?", "label?", "filled?": [ops],
                   "steps?": [{ ..., "archetype?": true }], "why?" } }

// track.json "chain" (written by pipeline.attach_medium via medium_words.chain_summary)
{ "status": "ok", "file": "remake/chain.json", "format", "reading", "variants": ["as-this-copy", "as-carrier~"?],
  "carrier~", "steps", "off", "omitted", "apply", "apply_carrier" }

// <out>.chain.json (chain-report/1): what apply() did
{ "format": "chain-report/1", "seed", "sr", "duration_s", "input", "output", "target",
  "steps": [{ "op", "applied", "why?", ...solved values (hp_hz, lp_hz, orders, gain_db, clicks, threshold_db) }] }
```

## 5. Calls

```python
from rea_audio import medium
from rea_audio.remake import chain

md  = medium.analyse(master_path, stems, sr=44100, probe=state["probe"],   # stems: {"vocals": p} or {"speech": p, ...}
                     context=ctx, tuning_cents=t, kind="song",
                     key_between=["D major", "Eb major"],                   # tuning.speed_flag.key_between, lower first
                     float_source="out/_corpus/<slug>.webm")                # clipping + true peak on its float decode
md  = medium.analyse_breakdown("out/<slug>")       # the same, from cached work/ files (read only), with context~,
                                                   # kind, tuning, key_between and the source file gathered from
                                                   # state.json / track.json / info.json / out/_corpus
ctx = medium.source_context(state["source"], info_json, transcript, kind)
ch  = chain.build(md, name="<slug>", room=False, kind=None)                 # kind defaults to md["kind"]
rep = chain.apply(ch, "clean.wav", "clean.as-<slug>.wav", seed=0, skip=(), enable=())
rep = chain.apply(chain.variant(ch, "carrier"), "clean.wav", "clean.as-<slug>-carrier.wav")
err = chain.compare(md, medium.analyse("clean.as-<slug>.wav"), rep)       # err["shape_error_db"]; chain.missed(err)
```

For the writers (`rea_audio.medium_words`):

```python
medium_words.prompt_words(track)    # "acoustic-era 78 sound, mono, narrow band (213 Hz to 5.0 kHz), ..." or None:
                                    # from the chain's ENABLED steps only (no crackle words when crackle is off)
medium_words.master_words(track)    # "loud modern master (-6.0 LUFS)" only on a modern reading with a `limit` step;
                                    # "level of this transfer (-10.5 LUFS)" on an old carrier; else "master (...)"
medium_words.ab_source(kind)        # {"source": "voice"|"music", "label", "plain"}: a speech's A/B is a voice
medium_words.write_clean_voice(wav) # the system voice (SAPI / say) reading a neutral sentence, 2 s silent tail;
                                    # RuntimeError with the reason when the machine has none
```

CLI, once registered (`chain.add_parser(sub)` adds it; the handler is `chain.chain_cli(args)`):

```
rea-audio chain show  out/<slug>                       # prints the chain, writes out/<slug>/remake/chain.json
rea-audio chain apply out/<slug> my.wav [-o out.wav] [--room] [--skip OP] [--enable OP] [--seed N] [--verify]
rea-audio chain apply out/<slug> my.wav --as carrier   # the carrier the reading names (archetype values, inferred)
rea-audio chain apply some/chain.json my.wav           # a bare chain works too
```

`chain apply` reads `track.json["medium"]`, else `work/medium.json`, else measures `work/master.wav`.

## 6. Corpus, before and after version 2 (2026-12-12)

Reading and `chain apply --verify` on all 12 corpus clips from their cached `work/` files (nothing in
`out/` written). Rebuild source: a clean TTS voice for the three speeches, the clean music phrase for
the rest. "Colour" is the third-octave shape error, mean removed, 250 Hz-4 kHz, target master
against the rebuilt file (the source alone in brackets). The original listening corpus is not included.

| clip | reading before | reading after | colour before -> after (source) |
|---|---|---|---|
| speech-fdr | magnetic tape~ 86%, 1947-2005 | **film / TV~ 99%**, 1927-2000; 35 mm perforations at 23.977 fps (NTSC transfer, 0.1% slow) | 5.2 -> 4.0 (5.2); 2.8 with `--skip compress` |
| radio-hindenburg | transcription disc~ 33%, 1925-1958, "mains hum none found" | transcription disc~ 43%; **hum 57.87 Hz, -3.55%** (two readings); an 11025 Hz stage in the copy's history | 1.9 -> 3.9 (6.5); 2.2 with `--skip compress` |
| speech-jfk | film / TV~ 36% on a "PAL" whistle | electrical 78~ = transcription disc~ 29%, last analogue generation~ film / TV; whistle "near 625-line, -0.08%"; **conflict printed: the source says 1962, a 78 cannot be from then** | 4.3 -> 3.5 (4.3) |
| old-bessie | acoustic 78~ 34%, 1895-1975 | acoustic 78~ 36%, 1895-1927; speed~: -50 cents = 2.8% slow or 2.9% fast | 7.3 -> **4.3** (8.2) |
| old-caruso | acoustic 78~ 47%; mono step off (kept the fake stereo) | acoustic 78~ 51%; **mono on**, `widen` opt-in | 4.9 -> 4.2 (12.6) |
| fiddle-stepp | transcription disc~ 36% | transcription disc~ 38%; speed~: tuning (at speed) and hum (+1.4%) **disagree**, both printed | 8.4 -> 6.5 (8.7) |
| folk-tuva | electrical 78~ 39%, 1925-1958, crackle step on | **"no carrier-specific evidence: modern or unknown~"**, no era; ticks not counted (16 kHz wide, gentle edge); conflict with "Recorded 2017" printed | 3.7 -> 3.7 (3.7) |
| fiddle-jarrell | AM broadcast~ 45%, 1922-2000 | weak: film / TV~ 42% (the source: 1983 location film), no era | 3.7 -> 3.7 (3.8) |
| anime-gurenge | modern digital~, "clipped / hard-limited master" | modern digital~; "loud limited master that overshoots full scale once lossy-coded" (flat tops = the 16-bit decode's clamp); `limit` step on, `bandlimit` left out | 7.0 -> 7.1 (7.1) |
| anime-unravel | as gurenge | as gurenge | 5.4 -> 5.6 (5.5) |
| anthem-mongolia | weak modern digital~, era 1990-2026 | weak modern digital~, no era | 4.1 -> 4.1 (4.1) |
| gravel-footsteps | weak modern digital~, crackle step **on** at 1.31/s | weak modern digital~, crackle step **off** ("the clicks are the sound") | 4.9 -> 4.9 (7.3) |

What the colour column says: `resonance` closes most of the gap on the acoustic discs (Bessie 7.3 ->
4.3) and on FDR, and nothing on modern masters (the gap there is the mix's own EQ, which the chain
does not copy, on purpose). On the speeches the `compress` step now actually reaches the target's
crest (Hindenburg 17.9 -> 13.5 dB against 12.6; it used to stop at the first threshold that did not
help) and costs 1.2-1.7 dB of colour: a 5 ms broadband compressor brightens a voice. `--skip compress`
gives the better colour and the worse crest; neither is hidden. (Version 3 removes that trade: the step
gives back the colour it found. Next table.)

### Version 3 (2026-12-12, second review round)

Same method as above (cached `work/` copies under `D:/cache/tmp/fix2/medium/w/`, nothing in `out/`
written; driver `D:/cache/tmp/fix2/medium/shape.py`, the reviewer's third-octave shape metric, voice =
the reviewer's clean TTS voice).

| clip | before (version 2) | after (version 3) |
|---|---|---|
| speech-jfk | card/front matter `electrical 78`, era 1925-2000, first carrier~ electrical 78, as-carrier chain = electrical 78 archetype (shellac wow) | **film / TV sound~** (24% of the evidence), era 1927-2000, `origin~` film_tv; electrical 78 and transcription disc in `ruled_out` and `conflict~` only |
| fiddle-jarrell | film / TV~ 42%, "or AM broadcast~ (29%)", AM's 1922-1975 era never set against the stated 1983 | film / TV~ 42%; AM broadcast and transcription disc ruled out by 1983 (named in `conflict~`) |
| folk-tuva | card `film / TV sound` (prose: modern or unknown); chain low-pass solved at 1697 Hz on a clean modern clip; verify `MISSED: clicks`; prompt "narrow band (20 Hz to 6.3 kHz), no deep bass or air, light surface crackle" | card **modern or unknown** (every carrier ended before 2017); `bandlimit` left out (gentle 7.6 dB/oct, no carrier); no clicks row; prompt words: none |
| radio-hindenburg voice rebuild | shape error 3.9 dB (2.1 with `--skip compress`); verify `MISSED: hum` after "done hum" | **1.7 dB** with compress on (crest 17.3 -> 13.1 dB against 12.6); hum line is a `NOTE:` |
| speech-fdr / speech-jfk voice rebuild | shape 4.0 / 3.5 dB; rebuild colour range 19.5 / 24.7 dB against targets 12.1 / 12.3 (reviewer) | shape **2.6 / 1.8** dB; colour range **11.3 / 8.9** dB |
| old-caruso / old-bessie voice rebuild | shape 5.4 / 3.5 dB | 3.8 / 3.3 dB |
| old-bessie speed~ | "2.7% slow (key as read) or 3.0% fast (key a semitone lower)": inverted for a key read as D | "played in Eb major, 2.7% slow; if in D major, 3.0% fast" |
| anime-gurenge clipping | clipped (3314 flat-topped runs), true peak +1.13 dBTP, PLR 7.1 (two true peaks in one breakdown) | limited~, 36951 samples over full scale, true peak **+2.48 dBTP**, PLR **8.5** (= mix.md) |
| fiddle-stepp prompt | "loud modern master (-10.5 LUFS)" on a 1937 disc | `master_words`: "level of this transfer (-10.5 LUFS)" |

Not moved: the as-this-copy readings of the discs, FDR and the modern masters (no date rules anything
out there); music rebuild colour (stepp 6.5, bessie 4.3 dB: the horn and the performer still share a
long-term spectrum the stems cannot separate).

## 7. Not done here (owned elsewhere, or not built)

- Using the speech A/B voice: `listen.py` renders the A/B; `medium_words.ab_source(kind)` says which
  source a kind needs and `write_clean_voice(wav)` renders the voice. The `medium_flag` wording in
  pipeline.py (a speech's speed bullet) is the pipeline's.
- Trimming leading / trailing digital silence before form, tempo and pulse coverage: the pipeline's.
  This layer reports it (`lead_silence_s`, `tail_silence_s`) and counts it as restoration evidence.
- Speed-corrected pitch and rate in the speech and harmony layers, and "the key is ambiguous"
  in the key line: theirs, from `speed~` (`references[].speed_pct~`, `key_ambiguous`).
- A spoken A/B phrase for speech in `listen/`: listen.py's.
- Slow pitch drift (fiddle-stepp's +10-17 cents over 1:40) as a speed-drift reference: not measured.
  Level-dependent distortion is the speech layer's (Overload~), for speech only.
- A closed loop that re-solves crackle level until the count matches: `--verify` prints `MISSED:`
  instead.
