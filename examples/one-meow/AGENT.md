# Make a cat band with rea-audio

This kit contains the code, original 128 BPM score (in flip.py), CC0 meow and pixel stage.
Use a local coding agent that can run commands. No account, repo checkout or GPU needed.
Keep input recordings, MIDI and generated files on this machine. Never publish as part of this task.

## Run from the extracted folder

Check the scripts first. Use Node 18+ and FFmpeg with libmp3lame, libx264 and AAC on PATH.
uv will fetch Python 3.11 or 3.12 and the five declared packages if needed. Without uv,
use python run.py in an isolated environment with the versions at the top of run.py.
Do not install tools globally without permission. Choose a new output folder each time.

```sh
uv run --script run.py -o demo
uv run --script run.py scores/folk.mid --title Korobeiniki --artist "Russian folk" --vertical --round 1 -o round-01
uv run --script run.py "song.wav" --title "My song" --artist "My band" -o quiz
uv run --script run.py "music.mid" --start-beat 4 --bars 8 --title "My hook" -o take
```

- If the user asks for a specific round, use its command from README.md. Use --vertical
  for portrait video. Leave it off for a square export.
- With no input or round requested reproduce One Meow. Deliver Show/One Meow.mp4 and Show/One Meow.html.
- With a song, use the local file as a guide. Only the meow supplies sound. Return
  Show/Quiz.mp4 and Show/Play.html. Explain that the hook, melody and bass are estimates.
  Other parts are arranged. Check the revealed title and artist, especially when inferred
  from a filename. Use --title and --artist for short Latin captions.
- Audio works best with a clear lead in steady 4/4. Automatic selection searches the first
  four minutes. If the hook misses, compare the lead with the input and use --start in
  seconds plus --bpm (70 to 190) and --bars 4 or 8. Respect requested timing.
- A written MIDI lead gives more control. Use one playing track or tracks named lead,
  bass, keys, kick, snare and hat. Start at beat zero unless given a pickup.
  To replay an edited Band/Score.mid from a quiz use --start-beat 8 to skip its intro.
- Return Band/Score.mid, Band/Mix.wav, Band/Stems and Show/Kit.zip too. Check the film
  decodes with sound and the offline player opens. Listen if possible, state what
  you checked and flag any uncertainty. For a quick audition --no-video omits only the film
  and artwork. Keep the final cut private.

Code and art by rea-audio, Apache-2.0. The only recording is skymary's
[cat meow short](https://freesound.org/people/skymary/sounds/412017/), CC0 1.0.
See LICENSE and NOTICE. No commercial songs or pretrained models are included.
