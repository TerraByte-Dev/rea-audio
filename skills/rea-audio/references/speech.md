# Speech and broadcasts (kind `speech`)

A speech, an address, a radio report, a recorded talk. Matches `rea_audio/speech.py`; if the two
ever disagree, the code wins and this file is stale.

## The rule

**A speech breakdown explains the chain and delivery.**

- For a separate, explicit voice conversion request, see [local workflows](workflows.md).
  Use an authorized reference and a recorded performance. The ordinary speech
  analysis never sends the transcript or voice to a conversion model.
- Never name a person from how a voice sounds. Who is speaking comes from the user or from the
  source's own title, never from pitch or timbre. The tool counts "voice groups~"; it does not
  identify anyone.
- What a remake of a speech is:
  1. **The delivery**: `remake/delivery.md`, a script a person performs.
  2. **The medium**: `remake/chain.json`, the carrier's sound (band, noise floor, hum, crackle,
     wow) as steps applied to the user's own clean recording (`rea-audio chain apply <dir> <wav>`).

## What the spine is

A song's spine is bars and sections; a sound effect's is events. A speech's spine is **phrases and
pauses**.

| Word | Meaning | Measured or inferred |
|---|---|---|
| phrase | a stretch of voice between pauses of 0.25 s or more | measured |
| pause | silence from the voice, 0.25 s or more; its length | measured |
| syllable nucleus | a peak of loudness on a pitched frame = one syllable | measured (an acoustic count) |
| rate | nuclei per second: "speaking" leaves pauses out, "overall" counts them | measured |
| words per minute | transcript words / time | inferred (needs the transcript~) |
| pitch (f0) | median Hz; range in semitones (5th to 95th percentile) | measured |
| contour~ | falling / rising / rise-fall / flat over one phrase | inferred from a fitted line |
| emphasis peak | a syllable clearly louder and higher than its own phrase | measured |
| layer | voice, music bed, crowd / room / noise (BandIt's three tracks) | shares measured; what it IS inferred |
| crowd event | the effects track rising over its floor for 0.7 s or more | times measured; `kind~` inferred |
| call and response | each crowd event against the pause it sits in | timings measured; the pattern word inferred |
| voice groups~ | phrases grouped by pitch and timbre | inferred; never a name |
| a different voice~ | a short turn (an announcer, a chairman) apart from the rest by a speaker model | times measured; that it is another person inferred; never a name |
| register~ | two voice groups that take turns once: one speaker raised, or two people | inferred |
| overload | voice above the band edge and harmonics-to-noise in the loudest 10% of frames, against the clip's own trend | numbers measured; `distorted~` inferred |

Crowd `kind~` has four values and no more:

- `applause`: noise-like, hardly any pitch, a second or longer. Rain, wind or a machine read the same.
- `crowd voices`: pitched but noisy: cheers, shouts, a murmur, laughter. **Laughter is not told
  apart from cheering**: no rule for it has been checked against a recording. Do not say "the
  audience laughs" from this label; say "crowd voices~" and let the user listen.
- `single voice`: one clear pitch with no noise in it, sitting in the effects track. That is one
  person, usually **the speaker's own voice** (shouted, distorted, off-microphone) which the
  separator moved out of the speech track. It is not the room. When it adds up to 10% or more of
  the speaking time it is added back to the voice before the delivery is measured, and the package
  says so ("measured on the speech track plus the single-voice stretches of the effects track").
- `noise`: none of the above (a bang, a crash, a rumble).

## How to read the package

```
AUDIO.md              card (kind: speech, phrases, pauses, crowd_events, words) + verdict + map
audio/delivery.md     summary numbers, change over time (windows), emphasis, then one line per phrase
audio/layers.md       the three layers, background level, crowd events table, call and response, voices
audio/words.md        the transcript~ by phrase, words per minute, how far to trust it
audio/words.srt|.vtt  the transcript~ as timed captions (one cue per phrase, cut at 7 s / 84 characters);
                      `(?)` = a word under 0.5 probability; `[a different voice~]` starts another voice's cue
audio/mix.md          loudness, peaks, bands
audio/remake.md       the two-part remake and its files
remake/delivery.md    the delivery script
remake/chain.json     the medium chain, when rea_audio.remake.chain built it
listen/               voice.mp3, crowd.mp3, bed.mp3 (only if music is a real layer), pauses.mp3
```

A phrase line (`audiomd-delivery` block):

```
p042 132.61-139.42 | syl 21 | rate 3.1 | f0 201 | contour~ falling | level -14.9 | pause 11.21 | crowd~ applause 8.7 | words~ always will our whole nation remember ...
```

`pause` is the silence after the phrase; `crowd~` is a crowd event in that pause.

Which file answers what:

| Question | Open |
|---|---|
| how fast does he talk / how long are the pauses | `AUDIO.md`, then `audio/delivery.md` summary |
| where does it speed up / when does the voice rise | `audio/delivery.md` "Over time" table |
| where is the applause / does he wait for it | `audio/layers.md` crowd events + call and response |
| what does he say at 2:10 | `audio/words.md` (and warn: transcript~) |
| which words does he stress | `audio/delivery.md` "Emphasis", or the bold words in `remake/delivery.md` |
| how do I deliver it like that | `remake/delivery.md` |
| how do I get that old-radio sound | `remake/chain.json` / the medium part of the breakdown |
| is there more than one speaker | `audio/layers.md` "Voices": a count~, never a name; `track.json` speech.speakers.turns |
| captions for an editor | `audio/words.srt` / `audio/words.vtt` (transcript~) |

## The delivery script

One line per phrase. `/` a short pause (under 0.6 s), `//` a full one, `///` a long one (1.5 s or
more), each followed by its length in seconds. `(fast) (slow) (loud) (soft) (high) (low)` compare
the phrase with **this speaker's own** middle value, not with anyone else. `(rising) (falling)
(rise-fall)` is the pitch shape~. **Bold** words are leaned on. `[applause~ 8.7 s, wait for it]`
is the room answering in that pause; `come back in over it` means the speaker did not wait.

Tell the performer: keep the pause lengths, the pace changes and the stressed words; use your own
voice and your own pitch. "This speaker sits around 189 Hz" is a description, not a target.

## What you must not overclaim

- Ground delivery claims in the package. Distinguish timestamped listening impressions from measurements.
- The transcript~ is a speech model's reading. It writes fluent text over applause, shouting and
  worn discs. On the Hindenburg report it turns the most famous line into nonsense. Quote it with
  "the transcript~ reads", never as what was said, and never "correct" it from memory of a famous
  speech: if the user needs the true text, say the transcript is unverified and point to a
  published source.
- Syllable rate is an acoustic count. `words.md` and `delivery.md` print how many nuclei were
  counted per written syllable (1.00 = they agree). When that is under 0.9, the syllable rates are
  low by about that factor: lead with words per minute.
- Trend words (faster~, higher~) compare the first and last third of the windows. Read the table
  before repeating the word; one loud window can make it.
- Pitch and speed describe **this copy**. Transfers of discs and tapes often run fast or slow, and
  a voice projected to a hall sits well above the same person's talking pitch. Do not call a voice
  "high" or "low" against a norm. A `speed` flag (mains hum off 50 / 60 Hz) gives two readings: the copy
  plays off speed (the speaking rate and every pitch are off by the same factor), or the recorder ran on a
  supply that was itself off frequency and the copy is at speed. Quote both; it never says "tempo".
- The medium A/B (`listen/medium-clean.mp3`, `medium-rebuilt.mp3`) plays a clean voice through the chain:
  the system's own text-to-speech voice reading one neutral sentence (or, on a machine without one, a
  voice-like buzz with no words). It is never the speaker's voice and never the speaker's words.
- Voice groups~ of 2 means "two kinds of voice by pitch and timbre": two speakers, or one speaker
  calm and then shouting, or one voice through two microphones. Say all three, unless `register~`
  reads it: "likely the same speaker, raised voice~" (the speaker model hears one voice, and the later
  group sits higher) or "two different voices~" (the speaker model hears two). Still never a name.
- `a different voice~ 0:13-0:20` (speakers.turns) is a short turn the speaker model puts apart from
  the rest: an announcer, a chairman, a question from the floor. Its phrases are marked `voice: other~`,
  kept in the phrase list and the script (`(a different voice~)`), and left out of every delivery
  number (summary.main_voice says how many). Words that read like an introduction ("presenting") only
  loosen the bar; they never make a turn alone. Who it was comes from the user or the source's title,
  never from the voice. Without the speaker model the check runs on timbre alone (weaker: a change of
  microphone reads the same) and says so in `turn_check.method`.
- `overload`: `distorted~` is true only when the loudest voice has clearly more energy above the band
  edge, or a clearly lower harmonics-to-noise ratio, than the clip's own level trend predicts. It is
  blind to overload made before a band limit and to pure harmonic distortion of one voice, so "no
  level-dependent distortion measured" is not "clean". On the Hindenburg report it reads none (+0.3 dB
  above the 3.2 kHz edge, HNR 3.1 dB better than the trend), so do not claim the shouting is distorted
  from this tool; the register~ line says the voice rose 8 semitones with no rise in level.
- A music bed marked `faint` or `likely crowd residue` is not a music bed. Do not describe music
  that the package does not confirm.

## The words pass (optional)

Transcripts come from faster-whisper (MIT) in rea-audio's own torch env. It is an optional setup
step; without it everything else still works and `words.md` says why there is no text.

```bash
rea-audio setup --only whisper        # or `rea-audio setup --with whisper` with the rest; it installs
                                      # faster-whisper==1.2.1 into <home>/envs/torch and fetches the weights
rea-audio doctor                      # the row "faster-whisper (the words of a speech)" says whether it is there
```

- Model `small`. `REA_AUDIO_WHISPER_DEVICE=auto` (the default): CUDA float16 when there is an NVIDIA
  GPU and the GPU lock (`REA_AUDIO_GPU_LOCK`, default `D:/cache/tmp/rea-gpu.lock`) frees up within
  120 s, else CPU int8 on 3 threads. If CUDA fails the runner transcribes on the CPU and records
  `cuda_error`. Measured on speech-fdr (4:48, a busy machine): CUDA 51 s (99 s on the first, cold
  run), CPU 113 s. `cpu` / `cuda` force one. The weights (about 465 MB) go to
  `<REA_AUDIO_MODELS>/whisper`.
- CUDA needs CUDA-12 cuBLAS next to CTranslate2 (rea-audio's torch is CUDA 13):
  `uv pip install --python <home>/envs/torch/Scripts/python.exe nvidia-cublas-cu12==12.9.2.10`.
- `REA_AUDIO_WHISPER_MODEL=medium` for a harder recording.
- The result is cached in `work/words.json` (a failure too). It is redone only when the audio it
  read changes, or with `finalize_speech(out, state, words=True)`.

## The speaker model (optional)

ECAPA-TDNN from SpeechBrain (`speechbrain/spkrec-ecapa-voxceleb`, code and weights Apache-2.0), one
192-number embedding per phrase, on the CPU (about 30 s for a 5-minute speech on an idle machine, most
of it loading; cached in `work/speakers.json` while the phrases stay the same). It only says how alike
two stretches of voice sound; nothing names anyone.

```bash
uv pip install --python <home>/envs/torch/Scripts/python.exe speechbrain==1.1.2   # weights: <REA_AUDIO_MODELS>/speechbrain
REA_AUDIO_SPEAKER_MODEL=off     # skip it; turns are then checked by timbre only
```

It runs when the clip has a strong boundary (a crowd event in a pause, or a pause of 2.5 s or more)
or pitch and timbre find two voice groups. Calibration on the corpus: FDR's announcer 0.27 against
the rest; the same speaker's stretches 0.65-0.94 (FDR, JFK); the Hindenburg reporter calm against
shouting 0.57. The bar is 0.45 (0.55 where the words read like an introduction).

## Known limits (say them when they matter)

- Laughter is not detected as its own kind.
- A crowd event's kind is two numbers (noisiness, pitch). Nothing confirms it.
- When the speaker's voice breaks into shouting, the separator can move it to the effects track.
  The tool puts it back when it is clearly one voice, with whatever noise sat under it, so rate,
  pitch and level there are rougher than in the calm parts.
- Word timings are good to about 0.2 s. A word at a phrase edge can land on the wrong line.
- Overlapping speakers, a translator over a speaker, and singing are not handled: the numbers
  describe the loudest voice.
- A different voice is found only as a whole turn between strong boundaries (applause, a long pause).
  Someone who cuts in mid-flow, or a turn under 1.5 s of voice, is not checked.
- Without the BandIt split the whole clip is measured as the voice and the breakdown is flagged.
