---
name: multilingual-audio-replacement
description: re-dub video/audio into another language with native voices
version: 2.0.0
author: vokasug, Hermes Agent
license: MIT
platforms: [macos]
metadata:
  hermes:
    tags: [video, audio, dubbing, voice-cloning, tts, source-separation, translation, mlx, qwen3-tts, roformer, ffmpeg]
    related_skills: [translated-video-subtitles, mlx-whisper, yt-dlp]
---

# Multilingual Audio Replacement

End-to-end re-dubbing of a video or audio file into another language: transcribe the
original speech, separate voice from background with a MelBand RoFormer model (music
and ambience stay untouched), translate the lines, synthesize them with NATIVE
target-language voices assigned per speaker (Qwen3-TTS via mlx-audio), and mix the
result back onto the original timeline. Everything runs locally on Apple Silicon;
no cloud services.

Works for video (MP4/MOV, video stream is copied without re-encoding) and for
audio-only files (WAV/MP3/M4A).

## When to Use

- "Переозвучь это видео на русский / английский / ..." keeping the original background
- Replace speech in a clip with native speaker voices (single- or multi-speaker)
- Replace speech with a user-provided voice sample
- Produce a voice-free background track (karaoke-style) from any recording
- Don't use for: burned-in subtitles without audio replacement (use
  `translated-video-subtitles`), or simple transcription only (use `mlx-whisper`).

## Voice policy (hard rule — check before anything else)

**The delivered speech MUST be synthesized from a reference spoken by a NATIVE
speaker of the TARGET language.** Never ship a cross-lingual clone of the source
speaker as the result. Cloning preserves the source speaker's phonetics, not just
timbre: an English speaker cloned into Russian produced heavily accented,
unpleasant speech that native listeners rejected (real production failure from
ignoring this rule). "Keep the original voice" is not a valid default for dubbing.

- **One native voice per source speaker.** Multi-speaker recordings get a distinct
  native voice for each speaker, matched by gender, age, pitch and energy. Using
  one voice for everybody destroys dialogue and is a failure.
- **Exception** — keeping the source speaker's voice across languages is allowed
  only when the user explicitly asks for that after being warned the result will
  carry a foreign accent. It is a labelled exception, never a silent default.
- **Reference sources, in order of preference:** (1) a sample provided by the user
  or the target-language voice library `~/.hermes/tts/*.wav`; (2) public-domain or
  CC-licensed narration (e.g. LibriVox readers in the target language, modern
  non-fiction reads); (3) other licensed material, recording the provenance.
  Prefer professional, expressive narration over phone memos or casual voice
  messages.
- **Reference acceptance gate** (all required): native target-language speaker
  confirmed by provenance (not by guessing); 3–10 s of a single clean voice, no
  music/noise/reverb; `ref_text` = exact target-language transcript verified with
  the RAW STT CLI and word timestamps; stored with its provenance in the workspace
  (`voices/<speaker>.wav`, `voices.json`).
- **Audition before the full run.** Synthesize the first 2–3 lines with every
  candidate voice, transcribe them in the target language (must match), confirm
  each voice sounds natural; only then synthesize the rest.

## Prerequisites (clean Mac setup)

STT is provided by the `mlx-whisper` skill — install it first per its README
(https://github.com/vokasug/hermes-skill-mlx-whisper): the `mlx-whisper` uv tool,
local model folders (ru → `whisper-podlodka-turbo-MLX-q8`, all other languages →
`whisper-large-v3-turbo-8bit`), and the Silero VAD venv. Do NOT pip-install
mlx-whisper into the project venv below — the STT steps call the skill's own
environments.

The rest goes into ONE project venv (Python 3.12). Run installs with the `terminal`
tool; model downloads happen on first use and take several GB — run first-time
commands in the background with `notify=true`.

```bash
# 1. System tools
brew install ffmpeg uv            # if missing

# 2. Project venv (one per task workspace is fine)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
    mlx-audio soundfile \
    audio-separator onnxruntime audioread
# NOTE: audio-separator forgets to declare onnxruntime and audioread — install them
# explicitly or the CLI crashes with ModuleNotFoundError on first run.

# 3. Models
#    STT:  local folders from the mlx-whisper skill install (nothing to download here)
#    SEP:  vocals_mel_band_roformer.ckpt       (audio-separator downloads it itself)
#    TTS:  mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit (auto-download on first use)
```

## Procedure

1. **Probe the input.** `ffprobe` duration, streams, resolution. Extract audio for
   processing:
   `ffmpeg -y -v error -i INPUT -vn -ac 2 -ar 44100 -c:a pcm_s16le full_audio.wav`
   Completion: duration matches the source; wav exists and is non-empty.

2. **Transcribe via the mlx-whisper skill, and never trust language autodetect.**
   Autodetect can confidently hallucinate the wrong language (observed: a Chinese
   clip "detected" as English with garbage text).
   - **Language gate.** Take the language from a nameable source: title/description
     of the content, the user, or metadata. If the source is uninformative, detect
     on the first 30 s with the raw CLI, WITHOUT `--language`, and read `language`
     from the result:
     `~/.local/bin/mlx_whisper --model ~/.local/share/models/whisper-large-v3-turbo-8bit --clip-timestamps "30" --output-format json --output-dir /tmp/stt-det full_audio.wav`
     You must be able to name WHERE the language came from; never default from
     habit ("it's usually Russian"). A wrong language corrupts ref_text and the
     whole clone.
   - **Main pass — the mlx-whisper skill's VAD pipeline**: load that skill
     (`skill_view media/mlx-whisper`) and run the launch command its doc specifies
     for multilingual-audio-replacement (single `--for` flag, section "Запуск под
     скиллы-потребители"; model auto-selected by language) with
     `full_audio.wav --language <code>`. Commands, flags and script paths come from
     that skill's own doc only — this skill never calls foreign scripts directly and
     does not re-specify them here.
     Consume `~/result-mlx-whisper/YYYY-MM-DD_full_audio.segments.json` — one
     `{start, end, text, logprob}` per speech segment (seconds; artifact contract —
     in the mlx-whisper skill's "Выходные артефакты" section). The MD next to it
     is a by-product; ignore it.
   - **When in doubt, cross-check with a second model** (e.g. the fp16 folder via
     `--model`): agreement between two models is the strongest signal; otherwise
     pick the pass with more segments, more plausible text, better avg_logprob.
   - **Songs and non-speech:** the pipeline's Silero VAD is a speech/non-speech
     filter — singing yields 0 segments (measured: 59 s of a song → 0). A
     music-only clip therefore means "nothing to dub": deliver the original, that
     is the correct outcome, not a failure. Very quiet speech can theoretically be
     dropped too — the two-model cross-check covers that case.
   Completion: segment list with start/end for every speech line, language confirmed.

3. **Separate voice from background.**
   `.venv/bin/audio-separator -m vocals_mel_band_roformer.ckpt --output_dir sep --output_format WAV full_audio.wav`
   Produces `full_audio_(vocals)_....wav` and `full_audio_(other)_....wav`.
   The `(other)` stem is the background WITHOUT speech — this is the whole point:
   no ducking, no muted holes in the music. Verify by transcribing `(other)` with
   the SOURCE language: it must come back empty. Use the RAW CLI for this check —
   never vad_transcribe: its VAD silently drops all non-speech, so the emptiness
   check would pass vacuously:
   ```bash
   # raw verification transcription (model folder by language: ru →
   # whisper-podlodka-turbo-MLX-q8, any other → whisper-large-v3-turbo-8bit):
   ~/.local/bin/mlx_whisper --model ~/.local/share/models/whisper-large-v3-turbo-8bit \
     --language <code> --condition-on-previous-text False \
     --output-format json --output-dir /tmp/stt-verify "<wav>"
   ```
   Completion: `(other)` stem transcribes to nothing in the source language.

4. **Identify speakers and build NATIVE voice references.** See the Voice policy:
   the source speaker is never cloned across languages.
   - **Speaker count and turns.** Whisper does not diarize. Derive turns from the
     source: per-sentence voice similarity / pitch (F0) clusters cross-checked
     against transcript turn cues (`Thanks, Sam`, `My name is ...`, handovers,
     direct address) and, when in doubt, by inspecting the `(vocals)` stem.
     Every line gets a speaker id in `speakers.json` (`idx -> speaker`);
     boundaries are verified, never guessed.
   - **One reference per speaker, in the TARGET language.** Pick 3–10 s of clean,
     single-speaker speech from a native target-language source (user sample,
     `~/.hermes/tts/*.wav`, public-domain narration such as LibriVox, or another
     licensed recording), cut it, resample to 24 kHz mono and normalise the
     level. Transcribe the span with the RAW CLI and word timestamps — never
     vad_transcribe: its VAD can silently drop quiet speech in a short sample and
     desync `ref_text` from the audio. `ref_text` is the EXACT transcript of that
     span in the TARGET language.
   - **Match and record.** Same gender, similar age/pitch/energy; DISTINCT voices
     for distinct speakers (host ≠ guest). Store `voices/<speaker>.wav` and
     `voices.json` (`speaker`, `ref`, `ref_text`, `source_url`, `license`).
   ```bash
   # cut a native reference (example: public-domain LibriVox narration):
   ffmpeg -y -v error -ss START -to END -i voices/raw/reader.mp3 \
     -af "volume=2.0" -ac 1 -ar 24000 voices/speaker1.wav
   ```
   - **Audition before the full run.** Synthesize 2–3 representative lines per
     voice with `scripts/clone_tts.py`, transcribe them in the target language
     (must match the script), and confirm natural sound. When the user is
     available, send a short sample for a listen before synthesizing the rest.
   - **Forbidden:** cloning the source speaker's voice into the target language
     (except the explicit opt-in exception in the Voice policy) and using one
     voice for all speakers.
   Completion: `speakers.json` + `voices.json`; every reference passes the
   acceptance gate; every voice auditioned.

5. **Group segments into sentences, then translate.** Whisper segments are
   pause-based FRAGMENTS of sentences; dubbing each fragment as its own TTS line
   leaves audible gaps in the middle of a thought and chops phrase endings (a
   fragment can end on a stressed word). Merge consecutive segments into whole
   sentences (group by ending punctuation `.?!`), then translate each sentence
   as ONE line. `split_into_sentences` from the mlx-whisper skill's
   `vad_transcribe.py` does exactly this grouping (word stream cut at terminal
   punctuation, interpolated sentence starts) — import it with the same
   importlib one-liner the mlx-whisper SKILL.md shows for its preflight instead
   of re-implementing. A sentence's time window runs from its first segment's
   start to the next sentence's start (or clip end) — these windows are large,
   so whole sentences fit without time-stretching. If a line is too long,
   shorten the
   translation rather than overlapping the next line. Keep line count = source
   sentence count.
   Completion: every line's estimated duration fits its window.

6. **Synthesize with the native voice, per speaker.** Use `scripts/clone_tts.py`
   (one process per voice, model loaded once per run; group lines by speaker):
   ```bash
   .venv/bin/python <SKILL_DIR>/scripts/clone_tts.py \
     --model mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit \
     --ref voices/speaker1.wav --ref-text "<exact TARGET-language transcript>" \
     --language Russian \
     --lines '{"line1.wav": "Первая фраза.", "line2.wav": "Вторая фраза."}'
   ```
   `--ref-text` is the transcript of the reference in the TARGET language (it is
   not the source dialogue). `--speed` (default 1.0, max 1.15) is the model's
   native speaking-rate control; its effect is small — never rely on it instead
   of shortening text. `--language` takes the English language name
   ("Russian", "English", ...); Qwen3-TTS supports Chinese, English, Japanese,
   Korean, German, French, Russian, Portuguese, Spanish, Italian. If the installed
   mlx-audio version rejects the kwarg (TypeError), the script retries without it.
   Completion: one wav per line at the model's sample rate (24 kHz), each speaker
   synthesized with its own assigned voice.

7. **Trim TTS edge silence and check fit.** TTS output has lead/tail padding.
   Trim the START hard but the TAIL gently: a symmetric aggressive cut clips the
   natural decay of the last word (vowel tails, breath) and phrases sound chopped
   off. Cut the tail only after 150 ms below -50 dB and add a 60 ms fade-out
   (fade-in between two areverse) so every line ends smoothly:
   ```bash
   ffmpeg -y -v error -i lineN.wav -af \
     "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.05,\
areverse,silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.15,afade=t=in:d=0.06,areverse" \
     lineN_trim.wav
   ```
   `ffprobe` each trimmed file: each line must fit its time window (start of the
   sentence to the next sentence's start), and lines must not overlap. If a line
   overflows, SHORTEN the translation and regenerate; the voice itself may only be
   sped up gently (atempo ≤ 1.12, and never above 1.15 — faster sounds rushed and
   mechanical). Do not let start delays accumulate: bound the drift (delay relative
   to the source start) to ≤ 0.5 s per line (target ≤ 0.3 s) and re-anchor after a
   long line.
   Different voices speak at different speeds: re-run the fit check for EVERY
   voice and shorten per voice.
   Completion: all trimmed durations fit, no overlaps, drift bounded.

8. **Mix background + native-voice lines at the ORIGINAL timestamps.**
   ```bash
   ffmpeg -y -v error -i INPUT -i "sep/full_audio_(other)_vocals_mel_band_roformer.wav" \
     -i line1_trim.wav -i line2_trim.wav -filter_complex "
   [1:a]apad=whole_dur=DUR_PLUS_1[bg];
   [2:a]adelay=START1_MS|START1_MS[d1];
   [3:a]adelay=START2_MS|START2_MS[d2];
   [bg][d1][d2]amix=inputs=3:duration=first:normalize=0,alimiter=limit=0.95,atrim=duration=DUR[aout]" \
     -map 0:v -map "[aout]" -c:v copy -c:a aac -b:a 128k OUT.mp4
   ```
   For audio-only input drop `-map 0:v -c:v copy` and encode to the input's format.
   The `(other)` stem replaces the original audio entirely; lines are delayed to the
   exact millisecond where the source speech started. If the cloned voice is quieter
   than the background, add `volume=1.3` (etc.) to each TTS input, not to the bg.
   Completion: output duration ≈ source duration (±0.1 s).

9. **Verify before delivery** (all via `terminal`):
   - `ffprobe` output: duration ≈ source, expected codecs, video stream identical
     dimensions (`-c:v copy` must have been used for video).
   - Full decode: `ffmpeg -v error -i OUT -f null -` → no output.
   - Transcribe the FINAL output in the TARGET language (raw CLI from step 3,
     target-language model folder): every translated line present, in order.
   - Transcribe the FINAL output in the SOURCE language (raw CLI): no source
     speech left (music may produce stray hallucinations — judge by coherence,
     not emptiness).
   - Deliver via `MEDIA:/absolute/path` (Telegram: H.264+AAC MP4 < 50 MB).

## Pitfalls

- **NEVER deliver a cross-lingual clone of the source speaker.** It keeps the
  source phonetics and ships with a strong foreign accent; users reject it. Use a
  native target-language reference per speaker (Voice policy). Cross-lingual
  cloning only on explicit user opt-in, clearly labelled.
- **NEVER use one voice for a multi-speaker recording.** Identify speakers first
  (pitch/voice clustering + transcript turn cues) and give each a distinct native
  voice of matching gender and age.
- **A phone memo is not a voice actor.** Quiet, noisy or casual samples clone into
  muffled or flat speech. Prefer clean, expressive narration (professional
  public-domain readers), 3–10 s, 24 kHz mono, normalised, exact `ref_text`.
- **Pace is inherited from the reference.** A slow literary reader clones into a
  slow TTS voice (measured spread ~0.064–0.086 s/char across readers); fast
  dialogue then needs ~10–25% shorter translations. Measure trimmed duration
  against each sentence window per voice, assign the fastest voices to the
  tightest speakers, and shorten text instead of stretching past atempo 1.15.
- **The `--speed` kwarg is not a fix for a slow reference** (measured: 1.0→1.3
  changed duration by only ~5%). Re-pick the reference or shorten the text.
- **Bare `apad` creates an infinite stream.** `amix duration=first` with a padded
  first input then encodes forever (a 30 s clip once produced a 33-hour, 64 MB
  file). ALWAYS bound padding with `apad=whole_dur=N` and/or a final `atrim`.
- **Never duck or mute when you have stems.** Volume envelopes around speech punch
  audible holes in the music; the `(other)` stem keeps the background continuous.
- **Language autodetect lies.** Gate the language on a nameable source or a 30 s
  detect, then force `--language`; cross-check with a second model when unsure.
  A wrong language choice corrupts ref_text and the whole clone.
- **Never run verification STT through vad_transcribe.** Its VAD drops singing and
  any non-speech (measured: 59 s of a song → 0 intervals): an `(other)`-stem
  emptiness check would pass vacuously, and a quiet voice sample could lose
  speech and desync ref_text. All verification and ref-sample transcription =
  raw mlx_whisper CLI only. Conversely, 0 segments from the MAIN pass on a
  music-only clip is a correct "nothing to dub", not an error.
- **Reference must match its transcript word-for-word** and be in the TARGET
  language; a wrong or partial `ref_text` silently degrades the clone.
- **Dub sentences, not Whisper segments.** Segments are pause-based fragments;
  one TTS line per fragment produces gaps mid-thought and clipped phrase endings.
  Group segments into sentences before translating (step 5).
- **Above atempo ≈ 1.15 speech is audibly rushed.** Shorten the translation and
  regenerate instead of stretching harder; the old 1.25 ceiling is a defect.
- **Unbounded drift ruins lip-sync.** Re-anchor each sentence to its source start
  and keep the cumulative delay ≤ 0.5 s (target ≤ 0.3 s); never let a long line
  push the whole rest of the timeline.
- **Hard tail trims clip word endings.** `silenceremove` at -45 dB/0.05 s on the
  tail cuts the decay of the final syllable (observed: «...знаете что» lost the
  final «о»). Use the gentle tail threshold + fade-out from step 7.
- **Trim TTS silence before measuring fit**, and place lines by their trimmed start,
  not the raw file start.
- **First run downloads several GB of models** (RoFormer ~0.2 GB,
  Qwen3-TTS-8bit ~2 GB; the whisper models ship with the mlx-whisper skill
  install). Run with `background=true, notify=true`.
- MLX is Apple-Silicon-only; this skill does not work on Intel Macs or Linux/Windows.
- Keep `c:v copy` for video: the task is audio replacement, re-encoding the picture
  is pure loss.

## Verification

- Output duration matches source within 0.1 s; full ffmpeg decode is clean.
- `voices.json` proves every speaker has a distinct NATIVE target-language
  reference with exact `ref_text`; no line was synthesized from a cross-lingual
  clone (unless the user explicitly opted in and the exception is disclosed).
- Target-language transcription of the output contains exactly the translated lines.
- Source-language transcription of the `(other)` stem is empty; of the output — no
  coherent source speech.
- Video stream was copied (ffprobe shows original codec/profile, encode took seconds).
- No line exceeds atempo 1.15; cumulative drift ≤ 0.5 s (target ≤ 0.3 s); lines don't overlap.
