# The reply

The reader is not a musician. He makes his own tracks in FL Studio and LMMS, so what he wants first
is **what the track is made of and how to make those sounds himself**, then how it is put together.
Theory (key, chords, roman numerals) comes last, and only when he asks or when AUDIO.md shows it in
full. Write for someone who knows what a track sounds like but not what "ii-V" or "sidechain" means.
Short sentences, one plain explanation per term the first time it appears, numbers only where they
carry the point.

## Rules

- **Read the track for what it is.** Lead with its sounds. A hardstyle or industrial track is a
  kick, a screech, a bass and a vocal, not a chord progression; don't tell its story as verse /
  chorus / chords unless the evidence and the user call for it. When AUDIO.md says
  `## Harmony~ (kept short)`, keep theory to one line or leave it out.
- **Measured is bare, inferred is marked.** Copy the `~` from AUDIO.md and keep the confidence:
  "kick~", "screech~", "G major~ (two readers agree, 0.85)", "chorus~". BPM, LUFS, timings, hit
  counts, pitches, stem levels and match scores are measured and stated plainly.
- **A rebuilt patch is not the original.** Quote its match. Under 0.6: "use the sample; the patch is
  a starting point". The synth model a patch was built with (`snare`, `kick`) is a recipe, not what
  the sound is: a gravel step rebuilt with the noise + body model is still a `noisy burst~`.
- **Unconfirmed is a section, not a footnote.** Everything the tool flagged, every unit the review
  left `unsure`, every reader disagreement goes there, each with what would settle it.
- **Describe how you checked.** When you heard a matched pair, give the timestamp and what
  changed. Otherwise attribute the finding to the measurement. Include the local player and
  alternate project when the `audition` result lists them.
- **Paths are absolute**, built from the `out` folder `rea-audio run` printed plus the relative
  paths in AUDIO.md's map (or `run`'s `files`). Never guess a file name; if a file was not produced,
  leave its line out and say why in one clause.
- Reply in the user's language. Keep musical symbols as they are (G1, Am7, I-IV-V, 4/4).
- Don't paste track.json, tables longer than ~12 rows, or the whole chord chart. Point to the file.
- **Not every track is a dance track or a pop song.** The verdict example below is a hardstyle track;
  a fiddle tune's verdict names the tune's parts and rounds and whether it speeds up ("a lone fiddle
  over a drone on Db~, three parts played A B A B A C twice, speeding up from ~114 to ~130 BPM"),
  a drone piece names its centre and its pitch set in cents, an old record names its speed~ and
  its carrier~. Dance-music words only when AUDIO.md's Production~ line allows them.
- **One page, one story.** Take how a section starts ("continue +0.6dB", "rise +4.0dB, bass drops out"), where a
  sound plays ("most in #12 part C") and the speed flag from AUDIO.md as printed: they are derived from the same
  numbers as `arrangement.md` and the hit times. Use the map and the current `rea-audio files` output
  to check all links, including optional auditions.
- **The verdict's confidence** is the readers' agreement on key, chords and tempo. It says nothing about the
  sound names: never quote it as how sure the instrument list is.

## Shape

**Verdict** (one line): what kind of track, its tempo, and the sounds that define it.

> A 150 BPM hardstyle track~ built on a long, heavily distorted kick~ whose tail is tuned to G1,
> a distorted moving lead~ (the screech) on top, a sub bass~ and a vocal~; the drops are kick +
> screech, the breaks are vocal + piano~.

**What it is made of** (one line per sound, the defining ones first; merge near-duplicates such as
three `lead~` rows into one line). Per sound: what it is~, how often and where it plays (measured),
how to get it, and how close the rebuild is.

> - **Kick~** (510 hits, every drop): a sine falling from ~186 Hz to 50 Hz (G1) in 35 ms, then
>   pushed through heavy distortion. Load `<out>\remake\instruments\01-kick\sample.wav` (cut from
>   the track: 15 hits lined up and averaged). The synth rebuild matches 0.67 - same family, clearly
>   different: start from the sample. Knobs: `...\01-kick\patch.json`.
> - **Pitched kick tail~** (bass stem, 684 hits, G1): the kick's own low end, which the separator
>   split into the bass stem - not a separate bass line.
> - **Screech~** (479 hits, B4): ... `...\08-screech\sample.wav`, rebuild 0.58 - use the sample.

Then one line on the kit: "All of them on one keyboard: `<out>\remake\instruments\kit.sfz` (needs an
SFZ player such as sfizz). In FL Studio, drag any `sample.wav` onto the Channel Rack."

**How it is put together** (short: 3-6 bullets, by section group, not every section): when (m:ss),
which sounds play, what changed from before and why that is felt.

> - **Drops~** (0:21 and every return): kick + screech + pitched kick tail; the mix jumps 5.7 dB
>   and the bass stem comes in (measured).
> - **Breaks~**: the mix falls 5-7 dB and the kick thins out; vocal and piano~ carry it.

**Theory** (only if asked, or AUDIO.md shows harmony in full): key~ and the main chord loop in plain
words, one or two lines. For a song where it matters, say why a chord works (composition), as you
would say why a drop hits (production) or why a groove feels loose (performance).

**Unconfirmed** (bullets): what, the evidence on each side, what would settle it.

> - The screech~ is labelled from its numbers (harmonic density 1.0, pitch wobble 1 semitone); it
>   could be two layered leads.
> - Key~: three readers disagree (G major / G minor / B minor), so no chord story is given.

**Files** (absolute paths, one line each, only the ones that exist):

| What | Path |
|---|---|
| The sounds, one folder each | `<out>\remake\instruments\` |
| Every sound on one keyboard | `<out>\remake\instruments\kit.sfz` |
| LMMS project (open this in LMMS) | `<out>\<slug>.mmp` |
| Kit for FL Studio / Ableton / Logic | `<out>\remake\kit\` (steps in its README.txt) |
| The report | `<out>\report.html` |
| Agent package | `<out>\AUDIO.md` |
| All parts as MIDI | `<out>\remake\midi\full.mid` |
| Piano file for Keys | `<out>\remake\keys\<slug>-piano.mid` |
| AI-music prompt plan (text) | `<out>\remake\prompts.md` |
| REAPER project (only if asked for) | `<out>\<slug>.RPP` |

Add one line on how to start when the user asked for a remake (see `remake.md`): "In FL Studio:
File > Import > MIDI file, pick `remake\kit\full.mid`, then drag the WAVs from `remake\kit\` to bar 1."

**Last line**, always: "Say *refine* for another pass, or tell me anything that sounds wrong."

## When the user asked one question

Answer it first, in 1-3 sentences, with its evidence. Then the verdict line, then only the files
that matter for the question, then the *refine* line. No full walkthrough unless asked.

> **How do I make that kick?** It is a sine that falls from ~186 Hz to 50 Hz (G1) in 35 ms, held
> long and pushed through heavy distortion (40 dB of drive). The rebuild only matches 0.67, so start
> from the real one: `<out>\remake\instruments\01-kick\sample.wav` - drag it onto FL Studio's
> Channel Rack and set the Sampler's root note to G1. The knobs are in `...\01-kick\patch.json`.

> **Why does the drop hit?** At 0:21 the bass stem comes in under the kick and the mix jumps
> 5.7 dB (measured). Nothing harmonic changes; the hit is the kick + kick tail arriving together.

## For sfx / foley (`kind: sfx`)

Verdict = what kind of sound~, length, loudness, and its layers (transient / body / tail).
"What it is made of" = the clip's sounds from `audio/instruments.md` (named by what was measured:
`noisy burst~`, never a drum name) with their samples, then one line per event family. No key or
chords unless the tonality gate passed; say "no pitch centre" otherwise.
