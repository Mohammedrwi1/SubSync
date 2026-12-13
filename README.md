# SubSync: sync subtitles to the first spoken sound

**English** 

SubSync takes a **video and its subtitle file** and retimes every line so it appears **the moment
the actor starts speaking**, not before and not after. It runs offline on your own computer and has
both a simple window and a command line.

> **Not supported: text burned into the video (hardcoded subtitles and on-screen text).**
> SubSync only listens to the audio; it never looks at the picture. It cannot read or extract
> subtitles that are burned into the video, and it cannot time a line to the moment some text appears
> on screen. Lines that translate on-screen text (signs, captions, notes) are only kept in place
> relative to the dialogue around them (see [On-screen text lines](#on-screen-text-lines-signs)).

## How it works

1. **Extracts the audio.** For 5.1 / 7.1 audio it uses only the **dialogue (centre) channel**, so
   music and effects do not get in the way.
2. **Finds speech** with a small neural voice-activity model (Silero VAD) that runs locally with no
   internet connection.
3. **Fixes the overall offset**, and detects and fixes a **frame-rate mismatch**
   (for example 25 ↔ 23.976 fps).
4. **Follows a changing offset (drift).** If the offset itself changes along the film (for example 0 s
   at the start, 19 s in the middle and 4 s later, as with a different cut), it is measured every 10 s
   and each part gets its own correction.
5. **Local correction.** Neighbouring lines "vote" on the remaining local error.
6. **Separates lines with no speaker.** Translations of on-screen text, or sound notes like
   `[door slams]`, are not snapped to speech; they move with the lines around them and keep their length.
7. **Places all dialogue lines together.** The start times are chosen jointly, so they agree with
   each other, with where speech and silence are, and with how much text each line has. Each start is
   then refined to the millisecond on the waveform (the first real sound).
8. **Saves a new file** named `NAME.synced.srt` next to the original. Text, numbering, styling and
   encoding (UTF-8 or Windows-1256 Arabic) are kept byte for byte; only the timestamps change.
   **The original file is never modified.**

Subtitle formats: `.srt`, `.vtt`, `.ass` / `.ssa`. Video: mkv, mp4, avi, mov, ts… or any audio file.

## Installation

### Windows
1. Install **Python 3.10 or newer** from https://www.python.org/downloads/ and tick
   **Add python.exe to PATH** during installation.
2. Put the `SubSync` folder anywhere.
3. Double-click `SubSync-Windows.bat`. The first run downloads the required packages (needs internet
   once), then the window opens.

### macOS / Linux
```bash
python3 -m pip install -r requirements.txt
```
```bash
python3 subsync.py
```

> You do not need to install ffmpeg yourself: the `imageio-ffmpeg` package brings its own copy.

## Usage

### Window
1. **Video**: choose the video.
2. **Subtitle**: choose the subtitle file. If it has the same name as the video, it is picked automatically.
3. Press **Sync**. The new file is saved next to the original.

### Drag and drop (Windows)
Select the video and the subtitle together and drop them on `SubSync-Windows.bat`.

### Command line
```bash
python subsync.py movie.mkv movie.srt
```
A whole folder (each episode with the subtitle that has the same name):
```bash
python subsync.py "D:\Series\Season 1"
```
With options:
```bash
python subsync.py movie.mkv movie.srt --lead 80 --report report.csv
```

## Options

| In the window | On the command line | Meaning |
|---|---|---|
| Show before speech (ms) | `--lead 80` | Show each line this many milliseconds before speech starts. Default **0** = exactly on the first sound. |
| Max move (s) | `--window 1.2` | How far a line start may move to reach speech. Raise it for very messy files. Default 0.8 |
| Audio track | `--track 1` | Audio track number (0 = first). For films with several languages, pick the one that matches the subtitle. |
| Fix offset, frame rate and drift | `--no-global` (turns it off) | Fix the overall offset, frame-rate mismatch and changing offset. |
| — | `--no-drift` | Turn off only the changing-offset tracking (the overall offset is still fixed). |
| Use dialogue (centre) channel | `--full-mix` (turns it off) | Use only the dialogue channel of 5.1 audio. |
| Do not snap on-screen text / lines with no speech | `--snap-all` (turns it off) | Lines with nobody speaking (on-screen text, sound notes) move with their neighbours instead of being snapped to speech. On by default. |
| Move start only | `--keep-end` | Move only the start time and leave the end. Default: move the whole line and keep its length. |
| — | `--report file.csv` | Per-line report: old and new times and how each line was placed. |
| — | `-o out.srt` | Output file name. |
| — | `--export-audio dialogue.m4a` | Save only the dialogue audio as a small file (about 10 MB for a 40-minute episode), to share when reporting a problem. |

All options: `python subsync.py --help`

## On-screen text lines (signs)

Some subtitle files (Arabic ones especially) contain lines that **translate text shown on screen**:
a shop sign, a title, a phone message, "Three days later"… Nobody speaks these lines. Since version 1.4
SubSync detects them and does not snap them to speech:

1. **Markers in the file** (most reliable):
   - a line moved to the top of the screen, `{\an8}`;
   - a line placed at a fixed spot, `{\pos(...)}` or `{\move(...)}`;
   - in `.ass` files, a style named like `Sign`, `Signs`, `TS`, `Title`, `Note`, `لوحات`, `ملاحظة`, `عنوان` or `كتابة`;
   - a line that is only a sound description in brackets, such as `[door slams]` or `(applause)`.
2. **From the audio:** nothing is spoken where the neighbouring lines say the line belongs, and there
   is no nearby speech that no other line accounts for.
3. **From overlaps:** the line is shown **together with** a dialogue line, starts in silence, while the
   other one starts with the speech.

A line found this way:
- is **not snapped to speech**; it gets the same correction as the lines around it, so it still appears
  at the same point of the scene;
- **keeps its length**, and if it overlapped a dialogue line in the original, it still does (in `.srt` too);
- **never pushes dialogue lines around**: it takes no part in placing them;
- is marked `no-speech` in the report, and the log prints how many there are.

A `{\an8}` line that starts exactly with speech after a pause is treated as dialogue, because some files
also move ordinary dialogue to the top when the bottom of the screen has text on it.

## Accuracy (test results)

- **Synthetic 5.1 films** (speech + music + effects) with deliberately broken subtitles (5 s offset,
  random ±0.6 s per line, 25/23.976 fps mismatch): **96–98 % of lines** that follow a pause start within
  **50 ms** of the first real sound; median 5 ms.
- **A correctly timed file** stays practically unchanged.
- **A real 45-minute TV episode** (791 lines, word timings found by aligning the text to the audio):
  71 % of lines within 0.1 s of the first word; 95 % for lines that follow a pause.
- **A 2.5-hour film whose offset keeps changing** (from 0 to 19 s and back; 2327 lines, 452 checked lines):

  | | 1.2 | **1.3.1** |
  |---|---|---|
  | Median error | 3.5 s | **0.042 s** |
  | Lines within 0.1 s of the first word | 14 % | **73 %** |
  | Lines after a pause within 0.1 s | 18 % | **93 %** |
  | Lines more than 1 s off | 366 | **13** |

- **Subtitles with on-screen text lines** (Arabic test file: 163 dialogue lines, 59 sign lines, half of
  them marked `{\an8}`, half unmarked):

  | | 1.3.1 | **1.4** |
  |---|---|---|
  | Sign lines more than 0.3 s from their place | 6 | **0** |
  | Sign lines cut short | 35 of 59 | **0** |
  | Dialogue lines more than 0.3 s off | 11 | **8** |

- **Speed:** for a two-hour film, speech detection and syncing take about 12 s, plus the time to extract the audio.

## Limitations

- **Burned-in text is not supported** (see the note at the top): the picture is never analysed.
- **A line that starts with no pause at all** (the actor continues straight from the previous line):
  there is no speech start to snap to, so it moves with its neighbours. If its original timing was off
  by more than about a third of a second, part of that error remains.
- **Phone voices and whispers** are sometimes missed by the speech detector; such a line moves with its
  neighbours and is marked `no-speech` in the report. The same goes for speech buried under shouting or loud music.
- **An unmarked sign line shown while someone is talking**, and not overlapping any dialogue line, cannot
  be told apart from dialogue by the audio, so it is treated like dialogue. Signs marked with `{\an8}` or a
  sign style are always detected.
- A changing offset is followed up to **±40 s** from the overall offset. Extra or missing scenes longer
  than that can leave the lines around them off.
- **Very fast changes** (the offset jumps several seconds within less than a minute) take a few lines to catch up.
- **Songs (♪)**: singing is detected as speech only sometimes, so song lines are less precise than dialogue.
- Lines after the end of the audio (for example credit songs) only get the last correction.
- If you see **weak match**, check that the subtitle belongs to this video and the right audio track is used (`--track`).
- With stereo-only audio (no centre channel) accuracy stays good but drops a little because of music.

## Version history

- **1.4**: lines with no speaker (on-screen text, sound notes) are detected and only follow their
  neighbours; they keep their length and no longer take the place of the next dialogue line.
  `--snap-all` restores the old behaviour.
- **1.3.1**: song lines (♪) are left out of drift tracking; timestamp gaps in the audio are filled with
  silence the way players do.
- **1.3**: follows an offset that changes during the file.
- **1.2**: tuned on a real episode: all lines placed jointly, line length used, breaths and clicks
  ignored, line ends extended while speech continues.
- **1.1**: no jumping into the middle of a sentence; each line stays close to its neighbours' correction.

## Files

| File | Description |
|---|---|
| `subsync.py` | The tool itself (window + command line) |
| `SubSync-Windows.bat` | Windows launcher (double-click, or drag and drop files on it) |
| `silero_vad.onnx` | Speech detection model (Silero VAD, MIT licence, see `silero_vad_LICENSE.txt`) |
| `requirements.txt` | Required Python packages |