# Arranging for two hands on a real keyboard

`remake/keys.py` writes a two-hand sketch from detected melody and chords. This page is how a
person turns a sketch, or any band or piano MIDI, into a part someone can actually play and
enjoy. Every rule here was found by ear: a first version sounded wrong on a 49-key board (C2–C6,
MIDI 36–84) and the player said what was wrong. The working tool is the Keys arranger
(`tools/arranger` in TerraByte-Dev/Keys). Set `REA_AUDIO_KEYBOARD=49` (or 61, 76) and
`remake/keys.py` moves whole phrases to fit a smaller board.

## 1. Name the core sound first

Before simplifying anything, write down what makes the song recognisable:

- **the tune**, at the octave people know it in;
- **every chord change** (a simplified part may thin a chord, never skip a change);
- **any signature pattern**: a rolling left hand, a walk-down in the bass, a riff, a chord rhythm.

Those stay. Everything below is a preference, and this beats all of it. A signature pattern that
is too hard gets **slower or narrower, not removed**: a rolling left hand becomes root, fifth,
octave once every two beats instead of every 8th, and still rolls. After arranging, compare the
chord changes with the source, change by change.

## 2. The phrase is the unit you move

A phrase ends at a rest of **half a beat or more**, or at a leap of **a fifth or more** in its
outer voice (the top of the right hand, the bottom of the left). Those are the places a player
re-octaves anyway, so a move there is not heard as a mistake.

- **Never fold single notes.** A note pushed down an octave in the middle of a climbing line
  turns the climb into a stumble. If a phrase does not fit, the whole phrase moves an octave.
- **Neighbours stay together.** No phrase drops an octave under the phrases beside it: two
  phrases a step apart must not land an octave apart. If the tune is a note or two too wide for
  the keys, transpose the whole song to a near key instead.
- **Out-of-range notes that only double another note are dropped**, as are out-of-range inner
  chord notes. The outer voice is kept by moving its phrase.

## 3. Protect the melody

- The right hand is the line people sing. In a band file that is the vocal, not the loudest
  instrument. Where the voice rests for a while, a hook from the band can fill the gap.
- **Check the tune is the song.** Files are mislabelled: a "wedding" file that is a TV theme, a
  "Hallelujah" that is Handel, a guitar part with no vocal. Play the first notes and listen.
- Fast notes in the tune stay fast. Only the accompaniment is simplified.
- A wrong note in a source tune is fixed only with evidence, such as the same phrase being right
  elsewhere in the song.

## 4. Make the left hand light, then keep what matters

Start from the bass line plus at most two chord tones, struck only where the chord changes.
Then pick the pattern that keeps the song's feel:

| The song has… | Left hand |
| --- | --- |
| a busy accompaniment, and the player wants it calm | **held**: one chord per change, held, struck again only at the top of a bar |
| a bass that walks inside a chord (F–E–D–C under one chord) | held, with the walking steps kept as single notes |
| a bass bouncing root–fifth (G–D) | read the bounce as **one** chord, not two; the root is the note whose third the band plays |
| quick chord swaps | the **nearest inversion**: Am to D is A-C-E to A-D-F#, a finger move, not a jump |
| a feel that *is* the beat (8th-note piano chords) | strike the chord every half-bar, even when it repeats |
| a rolling, arpeggiated left hand | root, fifth, octave, held, once per chord window |
| jazz | **shell** voicings (root, 3rd, 7th) together, or **stride** (root, then 3rd and 7th a beat later); keep the 7ths, they are the style |
| a bass line that is the song | that line alone, no chord tones |

Two details that matter more than they look:

- **Hammered notes become held notes.** A bass hitting one note in 8ths or 16ths becomes one note
  per beat. The push is the same and a piano can play it.
- **Thirds below about C3 turn to mud.** Low in the left hand, play root and fifth; add the third
  only where the chord sits high enough to stay clear.

## 5. Hands like a pianist's

- A hand plays **at most 4 notes at once, within an octave**. Inner notes go first.
- **The hands never cross**: the left hand stays under the tune. Where the same key is in both
  hands at once, the left hand gives it up.
- **Balance:** the tune leads (MIDI velocity about 92). The left hand sits under it (about 62),
  comes up when it moves while the tune holds still, and leads when the right hand rests.
- **Hand positions that barely move** are easier than "correct" root-position chords. Close
  inversions win.

## 6. Tempo comes from the source

Copy the source's own tempo map. Never add rubato to a song whose file is steady. If a song is
known for slowing down and the file is steady, find a better source file rather than inventing
the slowdown. (`remake/keys.py` writes one steady tempo on purpose, for practice with a
metronome, and says so in the file.)

## 7. Judge it by ear

Measurements find what a player trips over; they cannot say whether it sounds like the song.

1. Render a short clip of both hands and listen, then play along.
2. Compare the chord changes with the source.
3. Rubs (a semitone or major 7th against the tune) are allowed when they are **the song's own
   colour**, such as a major 7th it is known for. Otherwise they are a wrong note or a
   left hand that is too high.
4. Feedback on one song is about that song. Fix the rule or option that caused it there; do not
   turn it into a default for every song.

## A worked example: four original bars

An original four-bar band file (not a song), 90 BPM in 4/4, built so that one naive first pass
shows the problems real songs showed. It is the test example in Keys' `tools/arranger/example.py`.

**Source**

| Bar | Tune | Bass (8ths) | Pads | Drums |
| --- | --- | --- | --- | --- |
| 1 | E5 G5 A5 C6 (quarters) | C2 ×8 | C | every beat |
| 2 | D6 (half) C6 B5 (8th), rest | B1 ×8 | G/B | every beat |
| 3 | A5 G5 E5 G5 | A1 ×8 | Am | every beat |
| 4 | C6 (whole) | F1 ×4, G1 ×4 | F, G | every beat |

**First pass: fold each note into C2–C6 and keep everything.**

- The tune becomes E5 G5 A5 C6 | **D5** C6 B5. The line climbs for five notes, drops an octave
  at its peak and jumps back. That is the first thing anyone hears, and it reads as a wrong
  note even though every pitch class is right.
- The bass folds note by note: C2 stays, B1 becomes B2. The bass leaps up a seventh between bars
  1 and 2, a line the song never had, and still hammers 32 8th notes.
- The drum channel lands on the keys as random low notes.
- Pads plus bass give the left hand four notes on every 8th: too many, too often.

**The feedback that changed it** (each one came from a real song first):

- "The climb is broken" → move phrases, never notes. Here the whole tune moves down an octave.
  Bars 3–4 already fit, but they move too: left alone, they would sit an octave above bars 1–2
  and the line would leap up between bar 2 and bar 3.
- "The left hand is too busy, I just want to hold the chord" → the **held** left hand.
- "The bass is wobbling between two chords that are really one" (a root–fifth bounce) → read
  it as one chord; quick swaps use the nearest inversion.
- "It's a drum part" → channel 10 never reaches the keys.

**Result** (the arranger's actual output with `"lh": "held"`)

| Bar | Right hand (velocity 92) | Left hand |
| --- | --- | --- |
| 1 | E4 G4 A4 C5 | C3+E3+G3, held 4 beats (66) |
| 2 | D5 (half) C5 B4 (8th) | B2+D3+G3, held 4 beats (66) in rea-audio to keep the G root |
| 3 | A4 G4 E4 G4 | A2+C3+E3, held 4 beats (66) |
| 4 | C5 (whole) | F2+C3 for 2 beats (66), then G2+D3 for 2 beats (76) |

Why each voicing:

- F2+C3 drops the A: a close third that low is mud.
- The G chord is louder because it moves while the tune holds C5.
- The bass's 8ths became the chord's held root, and the whole bass moved up an octave into range.
- The hands never cross: the left hand tops out at G3, the tune starts at E4.
- The check reports one on-beat rub, C5 over B2 in bar 2. It is the tune passing through, so it
  stays.

**What to take from it.** Choose phrase boundaries where a player would re-octave anyway. Protect
the tune's shape before its register. Simplify the left hand by holding, not by deleting changes.
Then listen, and change only what the listening found.

## What is safe to reuse

Everything on this page, and the four-bar example, are free to use in docs and tests.
Arrangements of real songs, fan-made source MIDI files and per-song settings are not part of
this, and stay with whoever has the rights.
