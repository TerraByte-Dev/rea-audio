# Review: answering the tool's open questions

The audio counterpart of rea-video's "look at the uncertain shots". Each task
is a **text table of evidence the tools measured** plus a short list of **candidates the tools
produced**. You pick one candidate or `unsure`, and say why in one line. Matches
`rea_audio/review.py`; if the two ever disagree, the code wins and this file is stale.

```bash
rea-audio review out/<slug>          # -> out/<slug>/review/tasks.json, review/answers.json (template)
# fill review/answers.json
rea-audio apply-review out/<slug>    # validates, fuses, re-finalizes, rewrites AUDIO.md / MIDI / report
```

`apply-review` prints `accepted`, `rejected` (with the reason per answer) and `check`. Exit code
1 means at least one answer was rejected: fix it and run `apply-review` again.

## What gets asked (and what never is)

At most 25 tasks, highest priority first.

| `what` | Asked when | Candidates |
|---|---|---|
| `chord` | the two chord readers (SheetSage2 and the chroma template) do not fully agree. One task per musical spot: every repeat of the same pattern at the same bar offset is answered at once (`segments`, `repeats`) | the current label + the template's top 3 |
| `key` | key confidence < 0.8 (the readers disagree) | current key, histogram top 3, SheetSage2's key |
| `tempo` | Beat This! and SheetSage2 count double/half of each other | the two BPMs |
| `section_label` | sections with the same pattern letter (the same music) carry different names | the names in use for that pattern |

Never asked: anything measured (BPM grid, LUFS, boundaries, stem levels), chords where the
readers agree fully, a key the readers agree on. Those are not yours to change.

Priority for chords = seconds covered by all its repeats, doubled when the readers agree on
nothing (not even the root). Answer the top of the list first; it fixes the most music.

## The answer file

`review/answers.json` starts as a template with every task id:

```json
{
  "chord_0053": {"choice": "G/B", "evidence": "SheetSage2 G/B; bass B 100%; melody G 57%; all 7 repeats G/B; template has no slash chords"},
  "chord_0051": {"choice": "unsure", "evidence": "template Fm 0.66 / F 0.65 / Fdim 0.65: no separation"},
  "key": {"choice": null, "evidence": ""}
}
```

- `choice`: **exactly one string from that task's `candidates`, or `"unsure"`**. Anything else
  is rejected. `null` (left blank) = not answered, skipped.
- `evidence`: one line, quoting numbers from that task's own `evidence` table.
- Answer from the evidence, **never from memory of the song** ("I know this song is in E minor"
  is not evidence; the agent's memory of a famous song is often a different version or key).

## How to weigh the evidence

Each chord task's `evidence` holds:

| Field | What it is | How much it counts |
|---|---|---|
| `sheetsage2 says` | the chord model's label (has 7ths, sus, inversions) | the stronger reader on quality and extensions |
| `chroma template top` | cosine of the music's pitch profile against **triad** templates (maj/min/dim/aug). A correlation, not a probability | strong on root and major/minor when the top is clear of the second by >= 0.03; it cannot see slash chords or 7ths |
| `readers agree on` | `root only` or `nothing` | `root only` = the argument is about quality (maj/min/7th), not the chord |
| `bass notes under it` | pitch classes of the transcribed bass line, by duration | the lowest note usually names the root, or the slash bass |
| `melody notes over it` | pitch classes of the lead line | weak: melody notes are often passing tones |
| `same spot in other repeats` | what every repetition of this musical moment is labelled | strong: the same music should get the same chord |
| `roman (current)`, `key` | the chord's function in the key | a tiebreak: diatonic chords are more likely, but borrowed chords are real |

Rules of thumb:

1. **Bass + repeats + one reader beats a lone reader.** If the bass note, the repeats and one
   reader point the same way, choose it.
2. **Slash chords:** the template has no slash templates, so G/B (G-B-D over a B bass) reads as
   Bm or B. If SheetSage2 says the slash chord, the bass is the slash note, and the melody sits on
   the chord's root, keep the slash chord.
3. **Quality disputes** (`root only`): prefer SheetSage2 for 7ths and sus; prefer the template for
   plain major vs minor only when its margin is >= 0.03.
4. **Close cosines** (top three within ~0.02) and no other evidence: `unsure`.
5. **Key:** look at the first and last chords and the most common ones. Relative major/minor
   (G major / E minor) share every note; the home chord - where phrases end - decides.
6. **Tempo:** both numbers are the same music. Pick the count a drummer would use: snare on beats
   2 and 4 at the chosen tempo. If you cannot tell from the drum hit counts, `unsure`.
7. **Section labels:** the pattern letter is measured (same music); the name is not. Pick the name
   that fits the energy and which stems are on (vocals on + highest energy usually = chorus).

An impression from listening or an image (spectrogram, chroma plot) can make you answer `unsure`, but never
flips a chord or key that has confidence >= 0.8.

## How answers are fused

Layers, each on top of the last, never erasing it: **tools -> cross-repetition consensus
(`refine`) -> agent answers -> user corrections**. The tool's original value stays on the record
(`tool_label`, `tool_name`) and the new one carries `by: agent` (`decided_by: agent` for the key),
so the package can say who decided. An accepted key answer gets confidence of at least 0.75 (an
agent reading text is not a third ear). `unsure` changes nothing; the unit stays unconfirmed.

User corrections outrank everything, survive re-runs (stored in `~/.rea-audio/corrections.jsonl`,
matched by the audio's hash and time) and become eval labels:

```bash
rea-audio correct out/<slug> --chord 45.2=Bm --key "E minor" --section sec_03=chorus --note "confirmed by ear"
```

## After applying

Re-read the changed parts of AUDIO.md and tell the user what moved: "3 chord spots changed (G/B
kept in all 7 choruses; bar 51 left unconfirmed)". Never report an `unsure` as resolved.
