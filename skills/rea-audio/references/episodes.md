# Make a song quiz from one sound

## When someone says “catify this”

Use the bundled meow. No setup models or extra recording required. Check for
Node 18+ and FFmpeg with libmp3lame, libx264 and AAC. Use fresh folders.

```sh
rea-audio cats -o demo
rea-audio cats "song.wav" --title "Song" --artist "Artist" -o quiz
rea-audio cats "hook.mid" --start-beat 4 --bars 8 --title "Song" --artist "Artist" -o arranged
```

The first command recreates One Meow. Use it when the user wants the demo
or did not supply a song. For a specific requested song, use their local
file or ask for it. The kit contains no commercial songs. A recording without
`--start` triggers a search over the first four minutes for a repeating phrase
with prominent, changing pitches. Check the reported start against the song.
For weak results try a precise downbeat with `--start` in seconds and `--bpm`,
or compare against a written lead. A filename supplies the default title and
“Cat Band” the default credit. Check both before handing over the result.

Return the film and HTML in `Show/`, plus `Show/Kit.zip`, `Band/Score.mid`,
`Band/Mix.wav` and `Band/Stems/`. Listen to the transition and check the
reveal on a quiz. Be clear about what was estimated and what was written.
The portable kit runs the same command with `uv run --script run.py`
in place of `rea-audio cats`.

## Use a different sound

Give the agent a short recording, the song or MIDI, the hook location and
the title and artist for the reveal. Keep preview cuts local. Confirm the
rights to the recording, composition, arrangement and artwork independently
before distributing an episode. Leave the answer out of file names and
post copy if the audience should guess it.

## Choose the musical source

**For a finished arrangement**, use a MIDI file. A single playing track is
treated as the lead. If more than one track plays, use the names `lead`,
`bass`, `keys`, `kick`, `snare`, `hat`. Use `--start-beat` to set the first
hook downbeat in quarter notes from zero. The renderer keeps up to two
beats of pickup on the lead. It adds written parts for missing roles.

```sh
rea-audio episode meow.wav --score hook.mid --start-beat 4 --bars 8 --title "My Song" --artist "My Band" --sound-label meow -o take-01
```

**For a first transcription**, give a local recording. Identify a strong
downbeat near the start of the hook. Use `--start` in seconds. If you
know the BPM, supply it. Otherwise the CLI tries to measure a steady pulse.

```sh
rea-audio episode glass.wav --song rehearsal.wav --start 32.5 --bpm 120 --title "My Song" --artist "My Band" --sound-label glass --no-video -o rough
```

The reader estimates a prominent melody on sixteenth notes. It looks for
harmonic peaks near the stereo center, penalizes abrupt pitch changes and
uses an odd partial to check suspected octave errors. It estimates one
bass root per bar. The backing uses written rhythm patterns and chord
guesses. This can miss syncopation, rearticulations, chord changes and
octaves. It is most useful on an exposed lead. Sparse, noisy, stereo-wide or
heavily layered passages need auditioning.

The resulting `episode.json` gives the method, tempo, cue position and
units, reveal beat, generated roles and source ranges. The renderer gets
all of its audio from the short sound. The song supplies musical information.
Watch the distinction when explaining a clip. Credit the arranger and
identify any edited notes or timing. Never present the polished MIDI take
as an untouched automatic transcription.

## Edit a rough pass

1. Open `rough/Band/Score.mid`. The main hook starts at beat 8, the third
   bar in a 4/4 editor. Solo the lead beside the reference. Fix the first
   strong note, repeated syllables, octave jumps and rests before the chords.
2. Keep the track names. Save to a new MIDI file. For a clean entrance
   remove all intro events before beat 8 except any desired lead pickup.
3. Use the edited MIDI with `--start-beat 8` and the same bar count. Use a new
   output folder. To render just the existing full MIDI without another
   intro, use `rea-audio flip meow.wav --score edited.mid --expressive -o replay`.

## Production rules

- Use an isolated sound from 0.1 to 12 seconds. The initial audition
  lasts at most three beats. Trim silence and put the identifying sound
  near the beginning. Check `Band/Play.html` for exact source fragments.
- Use 4, 8, 12 or 16 bars in steady 4/4 at 70–190 BPM. The entire cut,
  including the two-bar intro, must fit within 60 seconds. Use an explicit
  BPM to flatten MIDI tempo changes. The title fits 24 characters, the
  artist 27 and the sound label 9. The pixel font supports Latin A–Z,
  numbers, spaces and the punctuation shown in validation errors.
- Install Node 18+ and FFmpeg with libmp3lame, libx264 and AAC. All
  rendering happens locally. `--no-video` skips film encoding and the poster.
  It still produces the animated player and requires Node.
- For a series, keep separate folders for each source, arrangement and
  export. Vary the sound and hook together. Compare against the strongest
  previous cut. The first second must make sense without audio or post copy.
- Check the first attack, drum entrance, pickup, first downbeat, reveal and
  final tail in the encoded file. The lead should remain clear on a phone.
  Check stereo and mono. Open the player and lock in a guess. Check volume,
  restart, a solo and the downloaded kit. Verify that a quiet source has
  not turned into a painfully loud audition.
- Hand over `Show/Quiz.mp4`, `Show/Poster.png`, `Show/Play.html` and
  `Show/Kit.zip`. Keep `Band/` for edits. The interactive file contains
  the source and the answer. The quiz is casual and works offline.
  The Make yours button copies an agent prompt. It sends no analytics and
  does not post or contact anyone.
