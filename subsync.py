#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SubSync - snap every subtitle line to the moment the actor starts speaking.

How it works
  1. Pulls the audio out of the video with ffmpeg (the centre/dialogue channel
     when the track is 5.1/7.1, so music and effects interfere less).
  2. Finds where speech is, every 10 ms (WebRTC voice-activity detector).
  3. Fixes the overall offset (and a wrong frame rate, e.g. 25 vs 23.976 fps)
     by matching the whole subtitle file against the speech.
  4. Corrects small local drifts, then moves the start of every line to the
     nearest point where speech begins, refined to a few milliseconds.

Usage
  python subsync.py                         # opens the window (GUI)
  python subsync.py MOVIE.mkv MOVIE.srt     # command line
  python subsync.py FOLDER                  # every video+subtitle pair in a folder
  python subsync.py --help                  # all options

Supports .srt, .vtt, .ass/.ssa. Keeps the original text, numbering,
styling, line endings and encoding (UTF-8, Windows-1256 Arabic, ...).
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass

import numpy as np

__version__ = "1.4"

SR = 16000          # analysis sample rate
HOP = 0.01          # VAD frame: 10 ms
HOP_N = int(SR * HOP)

VIDEO_EXT = {".mkv", ".mp4", ".avi", ".m4v", ".mov", ".ts", ".m2ts", ".webm",
             ".wmv", ".flv", ".mpg", ".mpeg", ".vob",
             ".wav", ".mp3", ".aac", ".ac3", ".eac3", ".dts", ".flac", ".m4a",
             ".mka", ".ogg", ".opus"}
SUB_EXT = {".srt", ".vtt", ".ass", ".ssa"}

# Frame-rate mix-ups between releases (subtitle time * ratio = video time)
FPS = {"23.976": 24000 / 1001, "24": 24.0, "25": 25.0, "29.97": 30000 / 1001}
FPS_RATIOS = [("25 -> 23.976", FPS["25"] / FPS["23.976"]),
              ("23.976 -> 25", FPS["23.976"] / FPS["25"]),
              ("24 -> 23.976", FPS["24"] / FPS["23.976"]),
              ("23.976 -> 24", FPS["23.976"] / FPS["24"]),
              ("25 -> 24", FPS["25"] / FPS["24"]),
              ("24 -> 25", FPS["24"] / FPS["25"]),
              ("29.97 -> 23.976", FPS["29.97"] / FPS["23.976"]),
              ("23.976 -> 29.97", FPS["23.976"] / FPS["29.97"])]


class SyncError(Exception):
    pass


@dataclass
class Options:
    lead: float = 0.0          # show the line this many seconds before speech starts
    window: float = 0.8        # how far (s) a start may move to reach a speech onset
    use_global: bool = True    # fix overall offset first
    max_offset: float = 90.0   # largest overall offset searched (s)
    detect_fps: bool = True    # also try frame-rate conversions
    drift: bool = True         # follow an offset that changes during the file
    signs: bool = True         # lines without speech (signs, captions, sound notes) only follow their neighbours
    local_range: float = 3.0   # local correction range (s); 0 = off
    end_mode: str = "shift"    # "shift": keep each line's duration; "keep": keep end
    track: int = 0             # audio track number (0 = first)
    use_center: bool = True    # use the centre (dialogue) channel when available
    engine: str = "auto"       # speech detector: auto | silero | webrtc | energy
    vad_mode: int = 3          # WebRTC VAD aggressiveness 0..3 (fallback detector)
    refine: bool = True        # millisecond refinement of each onset
    min_gap: float = 0.04      # minimum gap kept between consecutive lines (s)


# --------------------------------------------------------------------------
#  Subtitle files
# --------------------------------------------------------------------------

def read_text(path):
    raw = open(path, "rb").read()
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig"), "utf-8-sig"
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16"), "utf-16"
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass
    # Legacy Windows code pages: Arabic (1256) vs Western (1252)
    t1256 = raw.decode("cp1256", errors="replace")
    arabic = sum(1 for ch in t1256 if "؀" <= ch <= "ۿ")
    high = sum(1 for b in raw if b >= 0x80)
    if high and arabic >= 0.5 * high:
        return t1256, "cp1256"
    try:
        return raw.decode("cp1252"), "cp1252"
    except UnicodeDecodeError:
        return raw.decode("latin-1"), "latin-1"


_T = r"(?:(\d{1,3}):)?(\d{1,2}):(\d{1,2})[.,](\d{1,3})"
ARROW_RE = re.compile(r"^(\s*)" + _T + r"(\s*-->\s*)" + _T + r"(.*)$", re.S)
ASS_TIME_RE = re.compile(r"^\s*(\d+):(\d{1,2}):(\d{1,2})[.:](\d{1,3})\s*$")


def _secs(h, m, s, frac):
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(frac) / (10 ** len(frac))


def fmt_srt(t, sep=","):
    ms = int(round(max(t, 0.0) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def fmt_ass(t):
    cs = int(round(max(t, 0.0) * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


_POS_TAG = re.compile(r"\{[^}]*\\an[4-9]", re.I)
_PLACED = re.compile(r"\{[^}]*\\(?:pos|move)\s*\(", re.I)
_SIGN_STYLE = re.compile(r"sign|note|title|caption|screen|typeset|^ts\b|لوح|ملاحظ|عنوان|كتاب", re.I)
_SOUND_NOTE = re.compile(r"^(?:\s*(?:\[[^\]]*\]|\([^)]*\))\s*)+$")


@dataclass
class Cue:
    line: int
    start: float
    end: float
    data: tuple


class SubtitleFile:
    """Reads timings and rewrites only the timestamps; everything else is kept byte for byte."""

    def __init__(self, path):
        self.path = path
        self.text, self.encoding = read_text(path)
        self.lines = self.text.splitlines(keepends=True)
        self.cues: list[Cue] = []
        ext = os.path.splitext(path)[1].lower()
        if ext in (".ass", ".ssa") or "[events]" in self.text[:20000].lower():
            self.kind = "ass"
            self._parse_ass()
        else:
            self.kind = "vtt" if (ext == ".vtt" or self.text.lstrip("﻿").startswith("WEBVTT")) else "srt"
            self._parse_arrows()
        if not self.cues:
            raise SyncError(f"No subtitle lines found in {os.path.basename(path)}")

    def _parse_arrows(self):
        for i, line in enumerate(self.lines):
            m = ARROW_RE.match(line)
            if not m:
                continue
            g = m.groups()
            start = _secs(*g[1:5])
            end = _secs(*g[6:10])
            self.cues.append(Cue(i, start, end, (g[0], g[5], g[10])))

    def _parse_ass(self):
        self._styles = []
        fields = ["layer", "start", "end", "style", "name", "marginl", "marginr", "marginv", "effect", "text"]
        in_events = False
        for i, line in enumerate(self.lines):
            s = line.strip()
            if s.startswith("["):
                in_events = s.lower() == "[events]"
                continue
            if not in_events:
                continue
            low = s.lower()
            if low.startswith("format:"):
                fields = [f.strip().lower() for f in s[7:].split(",")]
                continue
            if not low.startswith("dialogue:"):
                continue
            head, body = line.split(":", 1)
            parts = body.split(",", len(fields) - 1)
            try:
                si, ei = fields.index("start"), fields.index("end")
                ms, me = ASS_TIME_RE.match(parts[si]), ASS_TIME_RE.match(parts[ei])
            except (ValueError, IndexError):
                continue
            if not (ms and me):
                continue
            self.cues.append(Cue(i, _secs(*ms.groups()), _secs(*me.groups()), (head, parts, si, ei)))
            st = fields.index("style") if "style" in fields else -1
            self._styles.append(parts[st].strip() if 0 <= st < len(parts) else "")

    def raw_texts(self):
        """Text of every cue as written in the file (tags included)."""
        out = []
        for cue in self.cues:
            if self.kind == "ass":
                out.append(cue.data[1][-1] if len(cue.data[1]) else "")
                continue
            buf = []
            for ln in self.lines[cue.line + 1:]:
                if not ln.strip() or ARROW_RE.match(ln):
                    break
                buf.append(ln.strip())
            if buf and buf[-1].isdigit():
                buf.pop()
            out.append("\n".join(buf))
        return out

    def texts(self):
        """Plain text of every cue (for speaking-rate estimates)."""
        out = []
        for t in self.raw_texts():
            t = re.sub(r"\{[^}]*\}", "", t).replace("\\N", " ").replace("\\n", " ").replace("\n", " ")
            out.append(re.sub(r"<[^>]*>", "", t).strip())
        return out

    def sign_marks(self):
        """How clearly each line is marked as on-screen text or a sound note:
        2 = placed at an exact spot (\\pos, \\move), an ASS style for signs/notes/
        titles, or only a sound description in brackets; 1 = moved away from the
        usual bottom line ({\\an8} ...), which dialogue sometimes is too; 0 = none."""
        styles = getattr(self, "_styles", None) or [""] * len(self.cues)
        out = []
        for raw, plain, style in zip(self.raw_texts(), self.texts(), styles):
            if (_PLACED.search(raw) or (style and _SIGN_STYLE.search(style))
                    or (plain and _SOUND_NOTE.match(plain))):
                out.append(2)
            elif _POS_TAG.search(raw):
                out.append(1)
            else:
                out.append(0)
        return np.array(out, int)

    def _rebuild(self, cue, s, e):
        if self.kind == "ass":
            head, parts, si, ei = cue.data
            parts = list(parts)
            lead_s = parts[si][: len(parts[si]) - len(parts[si].lstrip())]
            lead_e = parts[ei][: len(parts[ei]) - len(parts[ei].lstrip())]
            parts[si] = lead_s + fmt_ass(s)
            parts[ei] = lead_e + fmt_ass(e)
            return head + ":" + ",".join(parts)
        indent, arrow, rest = cue.data
        sep = "." if self.kind == "vtt" else ","
        return f"{indent}{fmt_srt(s, sep)}{arrow}{fmt_srt(e, sep)}{rest}"

    def save(self, path, times):
        lines = list(self.lines)
        for cue, (s, e) in zip(self.cues, times):
            lines[cue.line] = self._rebuild(cue, s, e)
        with open(path, "w", encoding=self.encoding, newline="") as f:
            f.write("".join(lines))


# --------------------------------------------------------------------------
#  Audio
# --------------------------------------------------------------------------

def _no_window():
    if os.name == "nt":
        return {"creationflags": 0x08000000}  # CREATE_NO_WINDOW
    return {}


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    here = os.path.dirname(os.path.abspath(__file__))
    for name in ("ffmpeg.exe", "ffmpeg"):
        p = os.path.join(here, name)
        if os.path.isfile(p):
            return p
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    raise SyncError("ffmpeg was not found. Run:  pip install imageio-ffmpeg   "
                    "(or install ffmpeg and add it to PATH).")


_STREAM_RE = re.compile(r"Stream #\d+:\d+(?:\[[^\]]*\])?(?:\(([^)]*)\))?.*?: Audio: (.*)")
_CENTER_RE = re.compile(r"\b(3\.0|3\.1|4\.0|4\.1|5\.0|5\.1|6\.0|6\.1|7\.0|7\.1|hexagonal|octagonal)\b")


def list_audio_streams(ffmpeg, path):
    p = subprocess.run([ffmpeg, "-hide_banner", "-nostdin", "-i", path],
                       capture_output=True, text=True, errors="replace", **_no_window())
    out = []
    for line in p.stderr.splitlines():
        m = _STREAM_RE.search(line)
        if m:
            out.append((m.group(1) or "", m.group(2).strip()))
    return out


# keep the audio on the file's own clock: fill gaps in its timestamps with
# silence (and drop overlaps) the way a player does, instead of joining them up
_SYNC_AF = "aresample=async=1:min_hard_comp=0.1:first_pts=0,"


def extract_audio(path, track=0, use_center=True, log=print):
    ffmpeg = find_ffmpeg()
    streams = list_audio_streams(ffmpeg, path)
    if not streams:
        raise SyncError(f"No audio track found in {os.path.basename(path)}")
    if track >= len(streams):
        raise SyncError(f"Audio track {track} does not exist (file has {len(streams)}: 0..{len(streams) - 1})")
    lang, desc = streams[track]
    center = use_center and bool(_CENTER_RE.search(desc))
    info = ", ".join(desc.split(",")[:3])
    log(f"Audio track {track}{' [' + lang + ']' if lang else ''}: {info}"
        + ("  -> using dialogue (centre) channel" if center else ""))

    def run(center):
        af = _SYNC_AF + ("pan=mono|c0=FC," if center else "") + "highpass=f=80"
        cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", path,
               "-map", f"0:a:{track}", "-vn", "-sn", "-dn", "-af", af,
               "-ac", "1", "-ar", str(SR), "-acodec", "pcm_s16le", "-f", "s16le", "-"]
        return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **_no_window())

    p = run(center)
    if center and (p.returncode != 0 or len(p.stdout) < SR * 2):
        log("  centre channel not usable, using the full mix")
        p = run(False)
    if p.returncode != 0 or not p.stdout:
        raise SyncError("ffmpeg could not read the audio:\n" + p.stderr.decode(errors="replace")[-600:])
    return np.frombuffer(p.stdout, dtype=np.int16)


def export_dialogue_audio(path, out, track=0, use_center=True, log=print):
    """Small mono file of the dialogue audio (for sharing / troubleshooting)."""
    ffmpeg = find_ffmpeg()
    streams = list_audio_streams(ffmpeg, path)
    if track >= len(streams):
        raise SyncError(f"Audio track {track} does not exist")
    center = use_center and bool(_CENTER_RE.search(streams[track][1]))
    af = _SYNC_AF + ("pan=mono|c0=FC," if center else "") + "highpass=f=80"
    cmd = [ffmpeg, "-y", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", path, "-map", f"0:a:{track}",
           "-vn", "-sn", "-dn", "-af", af, "-ac", "1", "-ar", str(SR), "-c:a", "aac", "-b:a", "32k", out]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **_no_window())
    if p.returncode != 0:
        raise SyncError("ffmpeg could not export the audio:\n" + p.stderr.decode(errors="replace")[-600:])
    log(f"Saved dialogue audio: {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


# --------------------------------------------------------------------------
#  Speech detection
# --------------------------------------------------------------------------

def runs(mask):
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def mask_from_runs(n, s, e):
    d = np.zeros(n + 1, np.int32)
    np.add.at(d, np.clip(s, 0, n), 1)
    np.add.at(d, np.clip(e, 0, n), -1)
    return np.cumsum(d[:n]) > 0


def vad_webrtc(pcm, mode):
    import webrtcvad
    vad = webrtcvad.Vad(int(mode))
    n = len(pcm) // HOP_N
    mv = memoryview(np.ascontiguousarray(pcm[: n * HOP_N])).cast("B")
    step = HOP_N * 2
    is_speech = vad.is_speech
    out = np.zeros(n, dtype=bool)
    for i in range(n):
        out[i] = is_speech(mv[i * step:(i + 1) * step], SR)
    return out


SILERO_NAME = "silero_vad.onnx"


def silero_model_path():
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.path.join(here, SILERO_NAME), os.path.join(here, "models", SILERO_NAME)):
        if os.path.isfile(p):
            return p
    return None


def vad_silero(pcm, model_path, on=0.5, off=0.35):
    """Neural speech detector (Silero VAD, MIT licence). Returns a 10 ms mask."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])
    W, C = 512, 64                       # 32 ms windows, 4 ms context
    nch = len(pcm) // W
    if nch == 0:
        return np.zeros(len(pcm) // HOP_N, bool)
    B = int(min(64, max(1, nch // 300)))  # independent streams run as one batch
    per = nch // B
    X = pcm[: B * per * W].reshape(B, per, W)
    sr = np.array(SR, dtype=np.int64)
    state = np.zeros((2, B, 128), np.float32)
    ctx = np.zeros((B, C), np.float32)
    probs = np.empty((B, per), np.float32)
    for k in range(per):
        inp = np.concatenate([ctx, X[:, k].astype(np.float32) / 32768.0], axis=1)
        out, state = sess.run(None, {"input": inp, "state": state, "sr": sr})
        probs[:, k] = out[:, 0]
        ctx = inp[:, -C:]
    p = probs.reshape(-1)
    rest = nch - B * per                  # leftover windows continue the last stream
    if rest:
        st, cx = state[:, -1:, :], ctx[-1:]
        extra = []
        base = B * per * W
        for k in range(rest):
            seg = pcm[base + k * W: base + (k + 1) * W].astype(np.float32)[None, :] / 32768.0
            inp = np.concatenate([cx, seg], axis=1)
            out, st = sess.run(None, {"input": inp, "state": st, "sr": sr})
            extra.append(out[0, 0])
            cx = inp[:, -C:]
        p = np.concatenate([p, np.array(extra, np.float32)])
    # hysteresis: start above `on`, continue while above `off`
    hi, lo = p > on, p > off
    s, e = runs(lo)
    c = np.concatenate(([0], np.cumsum(hi)))
    keep = (c[e] - c[s]) > 0
    win_mask = mask_from_runs(len(p), s[keep], e[keep])
    n = len(pcm) // HOP_N
    idx = np.minimum((np.arange(n) * HOP_N) // W, len(win_mask) - 1)
    return win_mask[idx]


def frame_db(pcm, hop_n):
    """Pre-emphasised energy (dB) per hop."""
    x = pcm.astype(np.float32) / 32768.0
    y = np.empty_like(x)
    if len(x):
        y[0] = x[0]
        y[1:] = x[1:] - 0.95 * x[:-1]
    m = len(y) // hop_n
    e = (y[: m * hop_n].reshape(m, hop_n) ** 2).mean(axis=1)
    return 10.0 * np.log10(e + 1e-10)


def vad_energy(pcm):
    """Fallback detector (no webrtcvad): adaptive energy threshold."""
    n = len(pcm) // HOP_N
    db = np.empty(n, np.float32)
    chunk = 6000
    for i in range(0, n, chunk):
        seg = pcm[i * HOP_N:(i + chunk) * HOP_N]
        d = frame_db(seg, HOP_N)
        db[i:i + len(d)] = d
    B = 100
    nb = (n + B - 1) // B
    blocks = np.array([np.percentile(db[k * B:(k + 1) * B], 10) for k in range(nb)])
    pad = np.pad(blocks, 3, mode="edge")
    floor_b = np.lib.stride_tricks.sliding_window_view(pad, 7).min(axis=1)
    floor = np.repeat(floor_b, B)[:n]
    hi = (db > floor + 12) & (db > -60)
    lo = (db > floor + 6) & (db > -65)
    s, e = runs(lo)
    c = np.concatenate(([0], np.cumsum(hi)))
    keep = (c[e] - c[s]) > 0
    return mask_from_runs(n, s[keep], e[keep])


class Speech:
    def __init__(self, pcm, mode=3, log=print, engine="auto"):
        self.pcm = pcm
        raw = None
        if engine in ("auto", "silero"):
            model = silero_model_path()
            try:
                if not model:
                    raise ImportError(f"{SILERO_NAME} not found next to subsync.py")
                raw = vad_silero(pcm, model)
                engine = "Silero neural VAD"
            except ImportError as e:
                log(f"  (Silero VAD unavailable: {e}; pip install onnxruntime for best results)")
        if raw is None and engine in ("auto", "silero", "webrtc"):
            try:
                raw = vad_webrtc(pcm, mode)
                engine = "WebRTC VAD"
            except ImportError:
                log("  (webrtcvad not installed either - using the simple energy detector)")
        if raw is None:
            raw = vad_energy(pcm)
            engine = "energy detector"
        self.n = len(raw)
        s, e = runs(raw)
        keep = (e - s) >= 3                     # drop clicks < 30 ms
        s, e = s[keep], e[keep]
        if len(s):
            gap = s[1:] - e[:-1]
            brk = np.flatnonzero(gap >= 10)     # pauses < 100 ms are not pauses
            s = np.concatenate(([s[0]], s[brk + 1]))
            e = np.concatenate((e[brk], [e[-1]]))
            keep = (e - s) >= 8                 # speech needs >= 80 ms
            s, e = s[keep], e[keep]
        self.seg_s, self.seg_e = s, e
        self.mask = mask_from_runs(self.n, s, e)
        self.sig = np.where(self.mask, 1.0, -1.0)
        self.onsets = s * HOP
        self.offsets = e * HOP
        self.engine = engine

    @property
    def ratio(self):
        return float(self.mask.mean()) if self.n else 0.0

    def refine(self, i):
        """Move onset i to where the first sound really begins (few-ms precision)."""
        t = self.onsets[i]
        prev_end = self.offsets[i - 1] if i > 0 else t - 1.0
        gap_start = max(prev_end + 0.02, t - 0.6)
        if t - gap_start < 0.08:
            return t
        h = SR // 400                           # 2.5 ms
        a = max(int(gap_start * SR), 0)
        b = min(int((t + 0.3) * SR), len(self.pcm))
        if b - a < 0.2 * SR:
            return t
        db = frame_db(self.pcm[a:b], h)
        db = np.convolve(db, np.ones(4) / 4, mode="same")     # 10 ms smoothing
        times = a / SR + np.arange(len(db)) * h / SR
        noise = db[times < t - 0.03]
        after = db[(times >= t) & (times < t + 0.3)]
        if len(noise) < 8 or not len(after):
            return t
        floor = float(np.median(noise))
        peak = float(after.max())
        if peak - floor < 20:
            return t
        thr = floor + max(6.0, 0.2 * (peak - floor))
        above = db > thr
        it = int(np.searchsorted(times, t))
        lo_k = int(np.searchsorted(times, max(t - 0.08, gap_start)))
        hi_k = int(np.searchsorted(times, t + 0.1))
        if it < len(above) and above[it]:
            # already loud at the detected onset: extend back only through
            # sound that is continuous with the speech
            k = it
            while k - 1 >= lo_k and above[k - 1]:
                k -= 1
            return float(times[k])
        # detected a little early: first point that stays loud for >= 20 ms
        for k in range(it, min(hi_k, len(above) - 8)):
            if above[k:k + 8].all():
                return float(times[k])
        return t


# --------------------------------------------------------------------------
#  Alignment
# --------------------------------------------------------------------------

def _pow2(n):
    return 1 << int(np.ceil(np.log2(max(n, 2))))


def global_align(starts, ends, speech, opts):
    """Best (ratio, offset) so that subtitle intervals cover speech."""
    sig = speech.sig
    n = len(sig)
    M = int(opts.max_offset / HOP)
    cands = [("none", 1.0)] + (FPS_RATIOS if opts.detect_fps else [])
    results = []
    for name, r in cands:
        a = np.maximum(np.round(starts * r / HOP).astype(np.int64), 0)
        b = np.maximum(np.round(ends * r / HOP).astype(np.int64), a)
        length = int(max(n, b.max() + 1))
        u = mask_from_runs(length, a, b).astype(np.float64)
        total = u.sum()
        if total <= 0:
            continue
        L = _pow2(length + M + 1)
        c = np.fft.irfft(np.fft.rfft(sig, L) * np.conj(np.fft.rfft(u, L)), L)
        offs = np.arange(-M, M + 1)
        vals = c[offs % L] / total
        k = int(np.argmax(vals))
        results.append((float(vals[k]), r, offs[k] * HOP, name))
    base = results[0]
    best = max(results, key=lambda x: x[0])
    if best is not base and best[0] - base[0] < 0.05:
        best = base
    return best


# --- drift tracking (v1.3) --------------------------------------------------
DRIFT_STEP = 10.0     # s between tracking points
DRIFT_HALF = 45.0     # s: each point compares +-45 s of subtitles with the speech
DRIFT_RANGE = 40.0    # s: how far the local offset may wander from the overall one
DRIFT_MIN_SUB = 3.0   # s of subtitles a window needs to count
DRIFT_RATE = 0.05     # s per s: change of offset that costs nothing
DRIFT_SLOPE = 0.3     # cost per s of faster change
DRIFT_JUMP = 0.5      # extra cost of a sudden jump (a cut or added scene)
DRIFT_PRIOR = 0.002   # cost per s of wandering away from the overall offset
DRIFT_USE = 2.0       # s: smaller wandering than this is left to the per-line stages
FINE_STEP = 5.0       # second, finer pass over what the first one left
FINE_HALF = 25.0
FINE_RANGE = 1.5
FINE_PRIOR = 0.01
DRIFT_MIN_LINES = 20  # ... and so is a larger one that affects fewer lines than this


def track_drift(ts, te, speech, step=None, half=None, rng=None, prior=None, use=None):
    """Offset that changes along the file, on top of the overall correction.

    Every DRIFT_STEP seconds the subtitles around that point are slid over the
    detected speech; a Viterbi pass then picks the smoothest path of local
    offsets that keeps subtitles on speech. Returns (times, offsets), or None
    when the file is too short to track."""
    sig = speech.sig
    n = len(sig)
    a = np.maximum(np.round(ts / HOP).astype(np.int64), 0)
    b = np.maximum(np.round(te / HOP).astype(np.int64), a)
    length = int(max(n, b.max() + 1))
    if use is not None:                              # e.g. leave out song lines
        a, b = a[use], b[use]
    u = mask_from_runs(length, a, b).astype(np.float64)
    step = step or DRIFT_STEP
    M = int((rng or DRIFT_RANGE) / HOP)
    H = int((half or DRIFT_HALF) / HOP)
    q = 10                                           # path resolution 0.1 s
    centers = np.arange(max(float(ts.min()), 0.0), float(ts.max()) + step, step)
    if len(centers) < 6:
        return None
    pad = M + H
    sigp = np.concatenate([np.zeros(pad), sig, np.zeros(pad + max(0, length - n))])
    up = np.concatenate([np.zeros(H), u, np.zeros(H)])
    L = _pow2(2 * H + 2 * M + 1)
    offs = np.arange(-M, M + 1, q)
    S = np.zeros((len(centers), len(offs)))
    for k, c in enumerate(centers):
        i0 = int(round(c / HOP)) - H                 # window start in the audio
        uu = up[i0 + H: i0 + 3 * H]
        tot = uu.sum()
        if tot < DRIFT_MIN_SUB / HOP:
            continue
        seg = sigp[i0 - M + pad: i0 + 2 * H + M + pad]
        cc = np.fft.irfft(np.fft.rfft(seg, L) * np.conj(np.fft.rfft(uu, L)), L)
        S[k] = cc[offs + M] / tot
    oq = offs * HOP
    d = np.abs(oq[:, None] - oq[None, :])
    free = DRIFT_RATE * step
    tc = np.where(d <= free, 0.0, (d - free) * DRIFT_SLOPE) + np.where(d > free + 0.5, DRIFT_JUMP, 0.0)
    prior = (DRIFT_PRIOR if prior is None else prior) * np.abs(oq)
    best = S[0] - prior
    bp = np.zeros((len(centers), len(offs)), np.int32)
    for k in range(1, len(centers)):
        cand = best[None, :] - tc
        bp[k] = cand.argmax(1)
        best = cand[np.arange(len(offs)), bp[k]] + S[k] - prior
    path = np.zeros(len(centers), np.int64)
    path[-1] = int(best.argmax())
    for k in range(len(centers) - 1, 0, -1):
        path[k - 1] = bp[k][path[k]]
    return centers, oq[path]


def match_score(ts, te, speech):
    """Share of subtitle time on speech minus share on silence."""
    cs = np.concatenate(([0.0], np.cumsum(speech.sig)))
    a = np.clip(np.round(ts / HOP).astype(np.int64), 0, speech.n)
    b = np.clip(np.round(te / HOP).astype(np.int64), a, speech.n)
    tot = float(np.maximum(te - ts, 0).sum() / HOP)
    return float((cs[b] - cs[a]).sum() / tot) if tot > 0 else 0.0


def drift_matters(ts, drift):
    """Only a sizeable, lasting drift is worth following; small wandering is
    better handled by the per-line stages."""
    big = np.abs(np.interp(ts, drift[0], drift[1])) >= DRIFT_USE
    return big.sum() >= max(DRIFT_MIN_LINES, 0.03 * len(ts))


CHECK_LATE = 0.12     # s: later candidates beyond this need silence at the expected start
CHECK_EARLY = 0.12    # s: earlier candidates beyond this need speech continuing to it
LATE_FRAC = 0.5       # share of speech between expected start and a later candidate that rejects it


def snap_pass(centers, speech, W, durs=None, min_step=0.2):
    """Nearest speech onset to each (sorted, distinct) expected start, within +-W.

    A candidate is rejected when it contradicts the speech around it:
      * later than expected while someone is already talking at the expected
        start -> it is only a pause inside the sentence, not where it begins;
      * earlier than expected but that speech ends well before the expected
        start -> it belongs to something else (previous line, noise)."""
    onsets, offsets, mask = speech.onsets, speech.offsets, speech.mask
    n = len(mask)
    U = len(centers)
    Wa = np.broadcast_to(np.asarray(W, float), (U,))
    res = np.full(U, np.nan)
    idx = np.full(U, -1)
    prev = -1e18
    for k in range(U):
        c = centers[k]
        nxt = centers[k + 1] if k + 1 < U else np.inf
        lo = max(c - Wa[k], prev + min_step)
        hi = min(c + Wa[k], nxt - 0.1)
        if hi >= lo:
            i0 = int(np.searchsorted(onsets, lo, "left"))
            i1 = int(np.searchsorted(onsets, hi, "right"))
            for m in sorted(range(i0, i1), key=lambda j: abs(onsets[j] - c)):
                o = onsets[m]
                if o > c + CHECK_LATE:
                    a_, b_ = max(int(c / HOP), 0), min(int(o / HOP), n)
                    if b_ > a_ and mask[a_:b_].mean() > LATE_FRAC:
                        continue
                elif o < c - CHECK_EARLY:
                    need = c - 0.1
                    if durs is not None:
                        need = min(need, o + 0.6 * durs[k])
                    if offsets[m] < need:
                        continue
                res[k], idx[k] = o, m
                break
        prev = res[k] if idx[k] >= 0 else max(prev, c)
    return res, idx


def local_consensus(delta, fallback, K=10, W=0.8):
    """Median correction of the neighbouring lines that found their speech
    start, and how much those corrections scatter (robust spread)."""
    U = len(delta)
    cons = np.array(fallback, float).copy()
    spread = np.full(U, W)
    for k in range(U):
        w = delta[max(0, k - K):k + K + 1]
        w = w[~np.isnan(w)]
        if len(w) >= 5:
            m = float(np.median(w))
            cons[k] = m
            spread[k] = 1.4826 * float(np.median(np.abs(w - m)))
    return cons, spread


# --- joint placement (v1.2) ------------------------------------------------
PAUSE_LONG = 0.3      # s of silence before an onset that makes it a "new sentence" start
DP_RANGE = 2.0        # s: how far from the expected start a speech onset may be chosen
W_DIST = 1.0          # cost of distance from the expected start (in neighbour-scatter units)
W_LATE = 4.0          # cost of skipping over speech to reach a later onset
W_EARLY = 6.0         # cost of an earlier onset whose speech stops before the expected start
W_PAUSE = 1.5         # bonus for a long pause before the onset
W_FALL = 1.2          # cost of not using a speech onset at all
W_SIL = 2.0           # cost of a line placed in silence
W_SQ = 1.0            # cost of squeezing a line much shorter than in the original
SIG_SHORT = 0.18      # s: tolerance for onsets after short pauses
GAP_TIGHT = 1.5      # short-pause scatter (vs. long-pause) above which the group shift is ignored
W_BLIP = 2.0          # cost of an onset whose sound is too short to be a spoken word
BLIP = 0.25
BRIDGE = 0.6          # s: tolerance for a later onset reached through silence only
BRIDGE_K = 3.0
BRIDGE_E = 0.6        # s: tolerance for an earlier onset whose speech runs through the expected start
SIL_WIN = 0.25
W_RATE = 8.0          # cost per doubling of speech rate above RATE_MAX
RATE_MAX = 8.5        # syllables per second of detected speech
END_TAIL = 0.15       # s: a line stays this long after the speech it ends in
END_EXT = 1.0         # s: but is never lengthened by more than this
SIGN_ANCHOR = 0.5     # s: a spoken start this close to where the line belongs anchors it as dialogue
SIGN_MIN_DUR = 0.6    # s: shorter lines are never taken for on-screen text by the audio test
SIGN_QUIET = 0.1      # speech share under a line below which it has no speaker
SIGN_OVERLAP = 0.5    # s: lines overlapping by this much run in parallel
SIGN_INSIDE = 0.3     # s: ... when the second one starts at least this far inside the first
SIGN_RELIABLE = 0.3   # share of neighbours on spoken starts needed to trust the audio tests
SIGN_FAR = 2.0        # s: how far around a line its own (unclaimed) speech may be
SIGN_CLAIM = 0.8      # s: speech this far before a line's start, or during it, belongs to it
SIGN_BUSY = 0.3       # files where more lines than this overlap others: overlaps mean nothing
SIGN_KEEP_OVERLAP = 0.3   # s: an original overlap with a no-speech line larger than this is kept


_VOW = re.compile(r"[aeiouy]+")
_SONG = re.compile("[\u266a\u266b#]")


def syllables(text):
    """Rough English syllable count (other languages: vowel groups)."""
    t = re.sub(r"\[[^\]]*\]|\([^)]*\)|♪", " ", text).lower()
    n = 0
    for w in re.findall(r"[^\W\d_]+|\d+", t):
        if w.isdigit():
            n += max(1, int(1.5 * len(w)))
            continue
        c = len(_VOW.findall(w))
        if c == 0:
            n += max(1, len(w) // 3)   # non-Latin script: ~3 letters per syllable
            continue
        if c > 1 and w.endswith("e") and not w.endswith(("le", "ee", "ye")):
            c -= 1
        if c > 1 and w.endswith("ed") and not w.endswith(("ted", "ded")):
            c -= 1
        n += c
    return n


def _huber(x, d=1.5):
    a = np.abs(x)
    return np.where(a <= d, 0.5 * a * a, d * (a - 0.5 * d))


def split_consensus(delta, presil, fallback, K=10, W=0.8):
    """Local corrections measured on lines that start after a long pause, and
    the systematic difference to lines that start without one."""
    ok = ~np.isnan(delta)
    longp = ok & (presil >= PAUSE_LONG)
    shortp = ok & (presil < PAUSE_LONG)
    dL = np.where(longp, delta, np.nan)
    if longp.sum() >= 10:
        cons, spread = local_consensus(dL, fallback, K=K, W=W)
    else:
        cons, spread = local_consensus(delta, fallback, K=K, W=W)
    gap = 0.0
    if longp.sum() >= 12 and shortp.sum() >= 12:
        rl, rs = (delta - cons)[longp], (delta - cons)[shortp]
        mad = lambda x: 1.4826 * float(np.median(np.abs(x - np.median(x))))
        # a real timing habit shifts the short-pause lines as a group; stray
        # matches only widen them, so trust the shift only if they stay tight
        w = float(np.clip((GAP_TIGHT - mad(rs) / max(mad(rl), 0.03)) / 0.3, 0.0, 1.0))
        g = np.median(delta[longp]) - np.median(delta[shortp])
        gap = float(np.clip(g, 0.0, 0.4)) * w
    return cons, spread, gap


def dp_assign(ustarts, cons, spread, gap, speech, udur, usyl=None, min_step=0.2, max_cands=12):
    """Choose every line's start jointly (Viterbi): a speech onset near where the
    neighbours say it should be, or - inside continuous speech - the expected
    position itself."""
    onsets, offsets, mask = speech.onsets, speech.offsets, speech.mask
    n = len(mask)
    cm = np.concatenate(([0], np.cumsum(mask)))

    def frac(a, b):
        i, j = int(np.clip(a / HOP, 0, n)), int(np.clip(b / HOP, 0, n))
        return (cm[j] - cm[i]) / (j - i) if j > i else 0.0

    presil = np.empty(len(onsets))
    if len(onsets):
        presil[0] = min(onsets[0], 2.0)
        presil[1:] = onsets[1:] - offsets[:-1]
    U = len(ustarts)
    cL = ustarts + cons
    cS = cL - gap
    sigL = np.clip(spread, 0.1, 0.5)
    pos, idx, cost = [], [], []
    for k in range(U):
        i0 = int(np.searchsorted(onsets, cL[k] - DP_RANGE, "left"))
        i1 = int(np.searchsorted(onsets, cL[k] + DP_RANGE, "right"))
        cand = list(range(i0, i1))
        if len(cand) > max_cands:
            cand = sorted(sorted(cand, key=lambda j: abs(onsets[j] - cL[k]))[:max_cands])
        P, I, C = [], [], []
        for m in cand:
            o, p = onsets[m], presil[m]
            if p >= PAUSE_LONG:
                c, sg = cL[k], sigL[k]
            else:
                c, sg = cS[k], SIG_SHORT
            d = o - c
            if d > CHECK_LATE:
                fr = frac(min(c, cS[k]), o)
                if p >= PAUSE_LONG:          # only silence between: the line just came early
                    sg = max(sg, BRIDGE * max(0.0, 1.0 - BRIDGE_K * fr))
                cc = W_DIST * float(_huber(d / sg)) + W_LATE * fr
            elif d < -CHECK_EARLY:
                need = min(c - 0.1, o + 0.6 * udur[k])
                if p >= PAUSE_LONG and offsets[m] >= c:   # expected start lies in this speech
                    sg = max(sg, BRIDGE_E)
                cc = W_DIST * float(_huber(d / sg))
                if offsets[m] < need:
                    cc += W_EARLY
            else:
                cc = W_DIST * float(_huber(d / sg))
            cc -= W_PAUSE * min(p, 1.0)
            cc += W_BLIP * min(max((BLIP - (offsets[m] - o)) / 0.1, 0.0), 1.0)   # clicks, breaths
            P.append(o); I.append(m); C.append(cc)
        f = cS[k]
        P.append(f); I.append(-1); C.append(W_FALL + W_SIL * (1.0 - frac(f, f + SIL_WIN)))
        pos.append(np.array(P)); idx.append(np.array(I)); cost.append(np.array(C))
    # Viterbi
    acc = cost[0].copy()
    back = []
    for k in range(1, U):
        a, b = pos[k - 1][:, None], pos[k][None, :]
        go = ustarts[k] - ustarts[k - 1]
        step = min(min_step, 0.8 * go)
        g = b - a
        T = np.where(g < step - 1e-9, np.inf, 0.0)
        sq = np.maximum(0.0, np.log(np.maximum(0.5 * go, 1e-3) / np.maximum(g, 1e-3)))
        T = T + W_SQ * sq
        if usyl is not None and usyl[k - 1] >= 3:
            sp_t = (cm[np.clip((b / HOP).astype(int), 0, n)] - cm[np.clip((a / HOP).astype(int), 0, n)]) * HOP
            rate = usyl[k - 1] / np.maximum(sp_t, 0.05)
            T = T + W_RATE * np.maximum(0.0, np.log(rate / RATE_MAX))
        both = (idx[k - 1][:, None] >= 0) & (idx[k][None, :] >= 0) & (idx[k - 1][:, None] == idx[k][None, :])
        T = np.where(both, np.inf, T)
        tot = acc[:, None] + T
        bk = np.argmin(tot, axis=0)
        acc = tot[bk, np.arange(tot.shape[1])] + cost[k]
        if not np.isfinite(acc).any():           # cannot keep order: fall back to expected spots
            acc = np.where(idx[k] < 0, 0.0, np.inf) + cost[k]
            bk = np.zeros(len(acc), int)
        back.append(bk)
    choice = np.empty(U, int)
    choice[-1] = int(np.argmin(acc))
    for k in range(U - 1, 0, -1):
        choice[k - 1] = back[k - 1][choice[k]]
    res = np.array([pos[k][choice[k]] for k in range(U)])
    ii = np.array([idx[k][choice[k]] for k in range(U)])
    return res, ii, presil


def local_onset_bias(starts, onsets, R=3.0, W=0.8, K=10, step=0.01, kern=0.05):
    """Local timing error of each line, voted by its neighbours.

    Every line puts a vote at each shift that would land it on a speech onset;
    the shift most neighbours agree on is the local correction. Returns the
    correction and a per-line search window (narrow where neighbours agree
    tightly, wider where the original timing is messy)."""
    U = len(starts)
    nb = int(round(2 * R / step)) + 1
    grid = -R + np.arange(nb) * step
    kw = int(round(kern / step))
    tri = (1.0 - np.abs(np.arange(-kw, kw + 1)) / (kw + 1)).astype(np.float32)
    H = np.zeros((U, nb), np.float32)
    near = []
    for k in range(U):
        i0 = int(np.searchsorted(onsets, starts[k] - R, "left"))
        i1 = int(np.searchsorted(onsets, starts[k] + R, "right"))
        d = onsets[i0:i1] - starts[k]
        near.append(d)
        for x in d:
            c = int(round((x + R) / step))
            lo, hi = max(c - kw, 0), min(c + kw + 1, nb)
            H[k, lo:hi] = np.maximum(H[k, lo:hi], tri[lo - (c - kw): hi - (c - kw)])
    cs = np.vstack([np.zeros((1, nb)), np.cumsum(H, axis=0, dtype=np.float64)])
    idx = np.arange(U)
    lo = np.clip(idx - K, 0, U)
    hi = np.clip(idx + K + 1, 0, U)
    S = (cs[hi] - cs[lo]) / (hi - lo)[:, None]        # share of neighbours agreeing
    S -= 0.03 * np.abs(grid)[None, :] / R             # prefer small shifts on ties
    best = np.argmax(S, axis=1)
    bias = grid[best]
    conf = S[idx, best] + 0.03 * np.abs(bias) / R
    good = conf >= 0.25
    if good.any():
        bias = np.where(good, bias, np.interp(idx, idx[good], bias[good]))
    else:
        bias = np.zeros(U)
    # residual of each line's nearest onset around the local correction
    res = np.full(U, np.nan)
    for k in range(U):
        d = near[k] - bias[k]
        if len(d):
            m = d[np.argmin(np.abs(d))]
            if abs(m) <= W:
                res[k] = m
    win = np.full(U, W)
    for k in range(U):
        w = res[lo[k]:hi[k]]
        w = w[~np.isnan(w)]
        if len(w) >= 5:
            spread = 1.4826 * float(np.median(np.abs(w - np.median(w))))
            win[k] = np.clip(3.0 * spread + 0.08, 0.15, W)
    return bias, win


def _speech_frac(speech):
    m = speech.mask
    n = len(m)
    cm = np.concatenate(([0], np.cumsum(m)))

    def frac(a, b):
        i, j = int(np.clip(a / HOP, 0, n)), int(np.clip(b / HOP, 0, n))
        return (cm[j] - cm[i]) / (j - i) if j > i else 0.0
    return frac


def _local_pass(ts, te, speech, opts, texts):
    """Neighbour-voted correction and first candidate speech starts for a set of lines."""
    key = np.round(ts, 3)
    ustarts, inv = np.unique(key, return_inverse=True)
    onsets = speech.onsets
    if opts.local_range > 0:
        bias, win = local_onset_bias(ustarts, onsets, R=max(opts.local_range, opts.window), W=opts.window)
    else:
        bias, win = np.zeros(len(ustarts)), np.full(len(ustarts), opts.window)
    udur = np.zeros(len(ustarts))
    np.maximum.at(udur, inv, np.maximum(te - ts, 0.0))
    # pass 1: find candidate speech starts around the voted correction
    r1, i1 = snap_pass(ustarts + bias, speech, win, udur)
    pres = np.full(len(ustarts), np.nan)
    if len(onsets):
        ps = np.concatenate(([min(onsets[0], 2.0)], onsets[1:] - speech.offsets[:-1]))
        pres[i1 >= 0] = ps[i1[i1 >= 0]]
    cons, spread, gap = split_consensus(r1 - ustarts, np.nan_to_num(pres, nan=0.0), bias, W=opts.window)
    usyl = None
    if texts is not None:
        usyl = np.zeros(len(ustarts))
        np.add.at(usyl, inv, [syllables(t) for t in texts])
    return dict(ustarts=ustarts, inv=inv, bias=bias, udur=udur, r1=r1, i1=i1, pres=pres,
                cons=cons, spread=spread, gap=gap, usyl=usyl)


def find_sign_lines(ts, te, speech, L, cand, mark):
    """Lines with no speaker, among the candidate lines `cand` (L is their local pass):
    - marked lines ({\\an8} ...) unless they start right at a spoken start;
    - lines with no speech at all where their neighbours say they belong;
    - lines that run in parallel with the dialogue: other lines start inside them,
      or they overlap a line that starts at a spoken start while they themselves
      start in silence."""
    frac = _speech_frac(speech)
    J = len(ts)
    out = np.zeros(J, bool)
    ci = np.flatnonzero(cand)
    n = len(ci)
    if n == 0:
        return out
    u = L["inv"]
    # where the neighbours say the line belongs, and where its own nearby lines vote
    # for it to be; a line counts as silent only if it is silent at both
    p = (L["ustarts"] + L["cons"])[u]
    pb = (L["ustarts"] + L["bias"])[u]
    on = speech.onsets
    pre = np.concatenate(([min(on[0], 2.0)], on[1:] - speech.offsets[:-1])) if len(on) else np.zeros(0)
    lo = np.searchsorted(on, np.minimum(p, pb) - SIGN_ANCHOR, "left")
    hi = np.searchsorted(on, np.maximum(p, pb) + SIGN_ANCHOR, "right")
    any_on = hi > lo
    # a spoken start after a pause close to where the neighbours say the line belongs
    lo = np.searchsorted(on, p - SIGN_ANCHOR, "left")
    hi = np.searchsorted(on, p + SIGN_ANCHOR, "right")
    anchored = np.array([bool(np.any(pre[a:b] >= PAUSE_LONG)) for a, b in zip(lo, hi)], bool)
    dur = np.minimum(np.maximum(te[ci] - ts[ci], 0.0), 4.0)
    sp = np.array([max(frac(a, a + d), frac(c, c + d)) for a, c, d in zip(p, pb, dur)])
    spw = np.array([frac(min(a, c) - 0.3, max(a, c) + d + 0.3) for a, c, d in zip(p, pb, dur)])
    sp0 = np.array([max(frac(a, a + min(d, 0.5)), frac(c, c + min(d, 0.5))) for a, c, d in zip(p, pb, dur)])
    # the neighbours' consensus is only trusted where enough of them sit on spoken starts
    srt = np.argsort(ts[ci], kind="stable")
    a_s = anchored[srt].astype(float)
    cs = np.concatenate(([0.0], np.cumsum(a_s)))
    rel = np.empty(n)
    for r in range(n):
        lo, hi = max(0, r - 10), min(n, r + 11)
        rel[srt[r]] = (cs[hi] - cs[lo]) / (hi - lo)
    reliable = rel >= SIGN_RELIABLE
    # speech nearby that no other line accounts for is most likely this line's own
    # (its timing is just poor), so the line is not taken for on-screen text
    cl_a, cl_b = np.sort(p - SIGN_CLAIM), np.sort(p + np.maximum(dur, 0.5))
    a0 = np.searchsorted(on, np.minimum(p, pb) - SIGN_FAR, "left")
    b0 = np.searchsorted(on, np.maximum(p, pb) + SIGN_FAR, "right")
    orphan = np.zeros(n, bool)
    for q in range(n):
        o = on[a0[q]:b0[q]]
        if len(o) == 0:
            continue
        cover = np.searchsorted(cl_a, o, "right") - np.searchsorted(cl_b, o, "left")
        cover = cover - ((o >= p[q] - SIGN_CLAIM) & (o <= p[q] + max(dur[q], 0.5)))
        orphan[q] = bool(np.any(cover <= 0))
    reliable &= ~orphan
    weak = mark[ci] >= 1
    free = ~anchored
    quiet = (reliable & free & ~any_on & (dur >= SIGN_MIN_DUR) & (sp < SIGN_QUIET) & (spw < 2 * SIGN_QUIET))
    pick = (weak & free & ~orphan) | quiet
    # parallel lines (unmarked); not in files where lines overlap all the time
    order = ci[srt]
    inside = {j: 0 for j in ci}
    deg = {j: 0 for j in ci}
    pairs = []
    for a in range(n):
        j = order[a]
        for b in range(a + 1, n):
            k = order[b]
            if ts[k] >= te[j] - SIGN_OVERLAP:
                break
            if ts[k] - ts[j] < SIGN_INSIDE:
                continue
            inside[j] += 1
            deg[j] += 1
            deg[k] += 1
            pairs.append((j, k))
    if sum(1 for j in ci if inside[j]) < SIGN_BUSY * n:
        pos = {j: q for q, j in enumerate(ci)}
        for j in ci:
            q = pos[j]
            if deg[j] >= 2 and free[q] and reliable[q]:
                pick[q] = True
        for j, k in pairs:
            qj, qk = pos[j], pos[k]
            if pick[qj] or pick[qk]:
                continue
            for x, y in ((qj, qk), (qk, qj)):
                if (free[x] and anchored[y] and reliable[x] and not any_on[x] and sp0[x] < 2 * SIGN_QUIET):
                    pick[x] = True
                    break
    out[ci[pick]] = True
    return out


def compute_new_times(starts, ends, speech, opts, log=print, allow_overlap=False, texts=None, marks=None):
    J = len(starts)
    starts = np.asarray(starts, float)
    ends = np.asarray(ends, float)

    if len(speech.onsets) == 0:
        raise SyncError("No speech found in this audio track - try another track (--track) "
                        "or the full mix (--full-mix).")
    if texts is not None and len(texts) != J:
        texts = None
    mark = np.zeros(J, int)
    if opts.signs and marks is not None and len(marks) == J:
        mark = np.asarray(marks, int)
    strong = mark >= 2
    if J - strong.sum() < 10:
        strong[:] = False
        mark[:] = 0

    # 1) overall offset / speed (from the dialogue only)
    ratio, offset, fps_name, score = 1.0, 0.0, "none", 1.0
    if opts.use_global:
        score, ratio, offset, fps_name = global_align(starts[~strong], ends[~strong], speech, opts)
        msg = f"Overall correction: {offset:+.2f} s"
        if fps_name != "none":
            msg += f", frame-rate fix {fps_name} fps (x{ratio:.5f})"
        log(msg + f"   (match score {score:.2f})")
    ts = starts * ratio + offset
    te = ends * ratio + offset
    drift = None
    if opts.use_global and opts.drift and J >= 20:
        # sung lines are a poor guide: the speech detector often ignores singing
        use = ~strong
        if texts is not None:
            use = use & np.array([not _SONG.search(t) for t in texts])
        if use.sum() < 20:
            use = None
        drift = track_drift(ts, te, speech, use=use)
        if drift is not None and drift_matters(ts, drift):
            d = np.interp(ts, drift[0], drift[1])
            ts, te = ts + d, te + d
            fine = track_drift(ts, te, speech, step=FINE_STEP, half=FINE_HALF, rng=FINE_RANGE, prior=FINE_PRIOR,
                               use=use)
            if fine is not None:
                f = np.interp(ts, fine[0], fine[1])
                ts, te = ts + f, te + f
            score = match_score(ts, te, speech)
            log(f"The offset changes during the file: extra correction from {drift[1].min():+.1f} "
                f"to {drift[1].max():+.1f} s, followed line by line   (match score now {score:.2f})")
        else:
            drift = None
    if opts.use_global and score < 0.1:
        log("  WARNING: weak match - check that the subtitle belongs to this video "
            "and the right audio track is used.")

    # 2) local correction voted by neighbouring lines; lines without a speaker
    #    (on-screen text, sound notes) take no part and only follow their neighbours
    sign = strong.copy()
    sub_t = (lambda sel: [texts[j] for j in np.flatnonzero(sel)]) if texts is not None else (lambda sel: None)
    L = _local_pass(ts[~sign], te[~sign], speech, opts, sub_t(~sign))
    for _ in range(3 if opts.signs else 0):
        # once some are found the neighbours' vote gets cleaner, which can reveal more
        more = find_sign_lines(ts, te, speech, L, ~sign, mark)
        if not more.any() or (~(sign | more)).sum() < 10:
            break
        sign |= more
        L = _local_pass(ts[~sign], te[~sign], speech, opts, sub_t(~sign))
    dl = np.flatnonzero(~sign)
    ustarts, inv = L["ustarts"], L["inv"]
    # pass 2: all lines placed jointly around their neighbours' consensus
    r2, i2, _ = dp_assign(ustarts, L["cons"], L["spread"], L["gap"], speech, L["udur"], L["usyl"])
    snapped = i2 >= 0
    new_u = r2.copy()
    for k in np.flatnonzero(snapped):
        on = speech.refine(i2[k]) if opts.refine else r2[k]
        new_u[k] = on - opts.lead
    new_u = np.maximum.accumulate(np.maximum(new_u, 0.0))

    new_s = np.empty(J)
    new_s[dl] = new_u[inv]
    status = np.empty(J, object)
    status[dl] = np.where(snapped, "speech-onset", "shifted")[inv]
    si = np.flatnonzero(sign)
    if len(si):
        # same correction as the dialogue around them; a line that starts together
        # with a dialogue line keeps starting together with it
        sh = np.interp(ts[si], ustarts, L["cons"])
        k = np.clip(np.searchsorted(ustarts, np.round(ts[si], 3)), 0, len(ustarts) - 1)
        same = np.abs(ustarts[k] - np.round(ts[si], 3)) < 1e-6
        sh[same] = (new_u - ustarts)[k[same]]
        new_s[si] = np.maximum(ts[si] + sh, 0.0)
        status[si] = "no-speech"
    shift = new_s - ts
    if opts.end_mode == "shift":
        new_e = te + shift
        # do not take a line off screen while the speech it ends in is still going on
        m = speech.mask
        for j in dl:
            i = int(new_e[j] / HOP)
            if 0 <= i < len(m) and m[i]:
                k = int(np.searchsorted(speech.offsets, new_e[j], "left"))
                if k < len(speech.offsets) and speech.onsets[k] <= new_e[j]:
                    new_e[j] = max(new_e[j], min(speech.offsets[k] + END_TAIL, new_e[j] + END_EXT))
    else:
        new_e = te.copy()

    # 4) tidy ends: no new overlaps, sensible minimum duration
    next_u = np.append(new_u[1:], np.inf)[inv]
    next_orig = np.append(ustarts[1:], np.inf)[inv]
    orig_dur = np.maximum(te - ts, 0.0)
    for q, j in enumerate(dl):
        min_dur = min(0.3, orig_dur[j])
        if not allow_overlap or te[j] <= next_orig[q] + 1e-3:  # SRT/VTT: never overlap
            new_e[j] = min(new_e[j], next_u[q] - opts.min_gap)
            new_e[j] = max(new_e[j], new_s[j] + min_dur)
            new_e[j] = min(new_e[j], next_u[q] - 0.001) if np.isfinite(next_u[q]) else new_e[j]
        else:
            new_e[j] = max(new_e[j], new_s[j] + min_dur)
        new_e[j] = max(new_e[j], new_s[j] + 0.001)
    if len(si):
        # between a no-speech line and the lines next to it: overlap only where the
        # original overlapped
        order = np.argsort(ts, kind="stable")
        rank = np.empty(J, int)
        rank[order] = np.arange(J)
        for j in range(J):
            r = rank[j] + 1
            while r < J:
                k = order[r]
                r += 1
                if ts[k] >= te[j] + 3.0:
                    break
                if not (sign[j] or sign[k]) or abs(ts[k] - ts[j]) < 1e-3:
                    continue
                if te[j] - ts[k] > SIGN_KEEP_OVERLAP:
                    continue
                if new_s[k] - opts.min_gap > new_s[j] + min(0.3, orig_dur[j]):
                    new_e[j] = min(new_e[j], new_s[k] - opts.min_gap)
                break
            new_e[j] = max(new_e[j], new_s[j] + 0.001)

    moved = np.abs(new_u - ustarts)[snapped]
    stats = {
        "lines": J,
        "starts": len(ustarts),
        "snapped": int(snapped.sum()),
        "signs": int(sign.sum()),
        "offset": offset,
        "ratio": ratio,
        "drift": drift,
        "fps": fps_name,
        "median_fine": float(np.median(moved)) if len(moved) else 0.0,
        "status": status,
        "pre": ts,
    }
    return new_s, new_e, stats


# --------------------------------------------------------------------------
#  Driver
# --------------------------------------------------------------------------

def hms(t):
    t = int(round(t))
    return f"{t // 3600:d}:{t % 3600 // 60:02d}:{t % 60:02d}"


def default_output(sub_path):
    root, ext = os.path.splitext(sub_path)
    return f"{root}.synced{ext}"


def sync_file(media, sub_path, out_path=None, opts=None, log=print, report=None, speech=None):
    opts = opts or Options()
    out_path = out_path or default_output(sub_path)
    sub = SubtitleFile(sub_path)
    log(f"Subtitle: {os.path.basename(sub_path)}  ({len(sub.cues)} lines, {sub.encoding})")
    if speech is None:
        log(f"Reading audio from {os.path.basename(media)} ...")
        pcm = extract_audio(media, opts.track, opts.use_center, log)
        log(f"Audio length {hms(len(pcm) / SR)}. Detecting speech ...")
        speech = Speech(pcm, opts.vad_mode, log, opts.engine)
        log(f"  speech in {speech.ratio * 100:.0f}% of the audio, {len(speech.onsets)} speech starts found "
            f"({speech.engine})")
        if speech.ratio < 0.02:
            raise SyncError("Almost no speech found. Try another audio track (--track 1) "
                            "or turn off the centre-channel option.")
    starts = np.array([c.start for c in sub.cues])
    ends = np.array([c.end for c in sub.cues])
    new_s, new_e, st = compute_new_times(starts, ends, speech, opts, log, allow_overlap=(sub.kind == "ass"),
                                         texts=sub.texts(), marks=sub.sign_marks())
    sub.save(out_path, list(zip(new_s, new_e)))
    pct = 100.0 * st["snapped"] / max(st["starts"], 1)
    log(f"Snapped {st['snapped']} of {st['starts']} line starts to the first spoken sound ({pct:.0f}%); "
        f"the rest follow their neighbours.")
    if st["signs"]:
        log(f"{st['signs']} lines have nobody speaking under them (on-screen text, signs, sound notes, "
            f"or speech too quiet to detect): they were not snapped, they move with the lines around them "
            f"(marked 'no-speech' in the report).")
    log(f"Median per-line adjustment after the overall shift: {st['median_fine'] * 1000:.0f} ms")
    if report:
        with open(report, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["line", "old_start", "new_start", "change_s", "old_end", "new_end", "method"])
            for k, c in enumerate(sub.cues):
                w.writerow([k + 1, fmt_srt(c.start), fmt_srt(new_s[k]), f"{new_s[k] - c.start:+.3f}",
                            fmt_srt(c.end), fmt_srt(new_e[k]), st["status"][k]])
        log(f"Report: {report}")
    log(f"Saved: {out_path}")
    return out_path, st


def _sub_pref(name):
    """Prefer .srt, then the shortest name (e.g. Movie.srt before Movie.forced.srt)."""
    return (os.path.splitext(name)[1].lower() != ".srt", len(name), name)


def find_pairs(folder):
    files = sorted(os.listdir(folder))
    subs = [f for f in files if os.path.splitext(f)[1].lower() in SUB_EXT and ".synced." not in f.lower()]
    pairs = []
    for f in files:
        stem, ext = os.path.splitext(f)
        if ext.lower() not in VIDEO_EXT:
            continue
        match = [s for s in subs if s.lower().startswith(stem.lower())]
        if match:
            match.sort(key=_sub_pref)
            pairs.append((os.path.join(folder, f), os.path.join(folder, match[0])))
    return pairs


def find_subtitle_for(video):
    folder = os.path.dirname(os.path.abspath(video))
    stem = os.path.splitext(os.path.basename(video))[0].lower()
    try:
        names = sorted(os.listdir(folder), key=_sub_pref)
    except OSError:
        return ""
    for f in names:
        if (os.path.splitext(f)[1].lower() in SUB_EXT and f.lower().startswith(stem)
                and ".synced." not in f.lower()):
            return os.path.join(folder, f)
    return ""


def build_parser():
    p = argparse.ArgumentParser(
        prog="subsync",
        description="Snap subtitle lines to the moment speech starts. Run with no arguments for the window.")
    p.add_argument("files", nargs="*", help="video (or audio) file and subtitle file, in any order; or a folder")
    p.add_argument("-o", "--output", help="output subtitle (default: NAME.synced.EXT next to the input)")
    p.add_argument("--lead", type=float, default=0, metavar="MS",
                   help="show each line this many milliseconds before speech starts (default 0)")
    p.add_argument("--window", type=float, default=0.8, metavar="SEC",
                   help="max distance a line start may move to reach speech (default 0.8)")
    p.add_argument("--track", type=int, default=0, help="audio track number, 0 = first (default 0)")
    p.add_argument("--no-global", action="store_true", help="do not fix the overall offset")
    p.add_argument("--max-offset", type=float, default=90, metavar="SEC",
                   help="largest overall offset to search (default 90)")
    p.add_argument("--no-fps", action="store_true", help="do not try frame-rate conversions")
    p.add_argument("--no-drift", action="store_true",
                   help="do not follow an offset that changes during the file (different cut / speed)")
    p.add_argument("--snap-all", action="store_true",
                   help="snap every line to speech, also lines with nothing spoken under them "
                        "(on-screen text, signs, sound notes); by default they just move with their neighbours")
    p.add_argument("--local-range", type=float, default=3.0, metavar="SEC",
                   help="local correction range, 0 = off (default 3)")
    p.add_argument("--keep-end", action="store_true",
                   help="only move start times (default: move the whole line, keeping its duration)")
    p.add_argument("--full-mix", action="store_true", help="do not isolate the centre (dialogue) channel")
    p.add_argument("--engine", default="auto", choices=["auto", "silero", "webrtc", "energy"],
                   help="speech detector (default auto: Silero, else WebRTC, else energy)")
    p.add_argument("--vad", type=int, default=3, choices=[0, 1, 2, 3],
                   help="WebRTC detector strictness 0-3 (default 3)")
    p.add_argument("--no-refine", action="store_true", help="skip millisecond refinement")
    p.add_argument("--report", metavar="CSV", help="write a per-line report")
    p.add_argument("--export-audio", metavar="FILE.m4a",
                   help="only save the dialogue audio as a small file (to share for troubleshooting)")
    p.add_argument("--gui", action="store_true", help="open the window")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def options_from_args(a):
    return Options(lead=a.lead / 1000.0, window=a.window, use_global=not a.no_global,
                   max_offset=a.max_offset, detect_fps=not a.no_fps, drift=not a.no_drift,
                   signs=not a.snap_all, local_range=a.local_range,
                   end_mode="keep" if a.keep_end else "shift", track=a.track,
                   use_center=not a.full_mix, vad_mode=a.vad, engine=a.engine, refine=not a.no_refine)


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.gui or not a.files:
        return run_gui()
    opts = options_from_args(a)
    try:
        if a.export_audio:
            media = next((f for f in a.files if os.path.splitext(f)[1].lower() not in SUB_EXT), None)
            if not media or not os.path.isfile(media):
                raise SyncError("Give the video file to export its dialogue audio.")
            export_dialogue_audio(media, a.export_audio, opts.track, opts.use_center)
            return 0
        if len(a.files) == 1 and os.path.isdir(a.files[0]):
            pairs = find_pairs(a.files[0])
            if not pairs:
                raise SyncError("No video + subtitle pairs with matching names in that folder.")
            for i, (v, s) in enumerate(pairs, 1):
                print(f"\n[{i}/{len(pairs)}] {os.path.basename(v)}")
                sync_file(v, s, None, opts)
            return 0
        if len(a.files) == 1:
            v = a.files[0]
            s = find_subtitle_for(v)
            if not s:
                raise SyncError("Give both the video and the subtitle file.")
        elif len(a.files) == 2:
            f1, f2 = a.files
            if os.path.splitext(f1)[1].lower() in SUB_EXT and os.path.splitext(f2)[1].lower() not in SUB_EXT:
                f1, f2 = f2, f1
            v, s = f1, f2
        else:
            raise SyncError("Give one video and one subtitle file (or one folder).")
        for f in (v, s):
            if not os.path.isfile(f):
                raise SyncError(f"File not found: {f}")
        sync_file(v, s, a.output, opts, report=a.report)
        return 0
    except SyncError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


# --------------------------------------------------------------------------
#  Window (GUI)
# --------------------------------------------------------------------------

def run_gui():
    try:
        import tkinter as tk
        from tkinter import ttk, filedialog, messagebox
    except ImportError:
        print("Tkinter is not available; use the command line (python subsync.py --help).")
        return 1
    import queue
    import threading

    root = tk.Tk()
    root.title(f"SubSync {__version__} - sync subtitles to speech")
    root.minsize(640, 460)
    q = queue.Queue()

    video = tk.StringVar()
    sub = tk.StringVar()
    out = tk.StringVar()
    lead = tk.StringVar(value="0")
    window = tk.StringVar(value="0.8")
    track = tk.StringVar(value="0")
    glob = tk.BooleanVar(value=True)
    center = tk.BooleanVar(value=True)
    keep_end = tk.BooleanVar(value=False)
    signs = tk.BooleanVar(value=True)

    frm = ttk.Frame(root, padding=12)
    frm.pack(fill="both", expand=True)
    frm.columnconfigure(1, weight=1)

    vid_types = [("Video / audio", " ".join("*" + e for e in sorted(VIDEO_EXT))), ("All files", "*.*")]
    sub_types = [("Subtitles", "*.srt *.vtt *.ass *.ssa"), ("All files", "*.*")]

    def pick_video():
        p = filedialog.askopenfilename(title="Choose the video", filetypes=vid_types)
        if p:
            video.set(p)
            if not sub.get():
                s = find_subtitle_for(p)
                if s:
                    sub.set(s)
                    out.set(default_output(s))

    def pick_sub():
        p = filedialog.askopenfilename(title="Choose the subtitle", filetypes=sub_types)
        if p:
            sub.set(p)
            out.set(default_output(p))

    def pick_out():
        init = out.get() or (default_output(sub.get()) if sub.get() else "")
        p = filedialog.asksaveasfilename(title="Save synced subtitle as",
                                         initialfile=os.path.basename(init),
                                         initialdir=os.path.dirname(init) or None,
                                         defaultextension=os.path.splitext(init)[1] or ".srt",
                                         filetypes=sub_types)
        if p:
            out.set(p)

    rows = [("Video:", video, pick_video), ("Subtitle:", sub, pick_sub), ("Save as:", out, pick_out)]
    for r, (label, var, cmd) in enumerate(rows):
        ttk.Label(frm, text=label).grid(row=r, column=0, sticky="w", pady=3)
        ttk.Entry(frm, textvariable=var).grid(row=r, column=1, sticky="ew", padx=6)
        ttk.Button(frm, text="Browse...", command=cmd).grid(row=r, column=2)

    opt = ttk.LabelFrame(frm, text="Options", padding=8)
    opt.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(10, 6))
    ttk.Label(opt, text="Show before speech (ms):").grid(row=0, column=0, sticky="w")
    ttk.Spinbox(opt, from_=0, to=1000, increment=10, width=6, textvariable=lead).grid(row=0, column=1, padx=(4, 16))
    ttk.Label(opt, text="Max move (s):").grid(row=0, column=2, sticky="w")
    ttk.Spinbox(opt, from_=0.1, to=5, increment=0.1, width=5, textvariable=window).grid(row=0, column=3, padx=(4, 16))
    ttk.Label(opt, text="Audio track:").grid(row=0, column=4, sticky="w")
    ttk.Spinbox(opt, from_=0, to=20, width=4, textvariable=track).grid(row=0, column=5, padx=4)
    ttk.Checkbutton(opt, text="Fix offset, frame rate and drift", variable=glob).grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))
    ttk.Checkbutton(opt, text="Use dialogue (centre) channel", variable=center).grid(row=1, column=2, columnspan=2, sticky="w", pady=(6, 0))
    ttk.Checkbutton(opt, text="Move start only", variable=keep_end).grid(row=1, column=4, columnspan=2, sticky="w", pady=(6, 0))
    ttk.Checkbutton(opt, text="Do not snap on-screen text / lines with no speech",
                    variable=signs).grid(row=2, column=0, columnspan=6, sticky="w", pady=(6, 0))

    bar = ttk.Frame(frm)
    bar.grid(row=4, column=0, columnspan=3, sticky="ew", pady=4)
    bar.columnconfigure(1, weight=1)
    btn = ttk.Button(bar, text="Sync")
    btn.grid(row=0, column=0)
    pb = ttk.Progressbar(bar, mode="indeterminate")
    pb.grid(row=0, column=1, sticky="ew", padx=8)

    logbox = tk.Text(frm, height=12, wrap="word", state="disabled")
    logbox.grid(row=5, column=0, columnspan=3, sticky="nsew")
    frm.rowconfigure(5, weight=1)

    def write(msg):
        logbox.configure(state="normal")
        logbox.insert("end", msg + "\n")
        logbox.see("end")
        logbox.configure(state="disabled")

    def worker(v, s, o, opts):
        try:
            sync_file(v, s, o, opts, log=lambda m: q.put(("log", m)))
            q.put(("done", o))
        except SyncError as e:
            q.put(("error", str(e)))
        except Exception as e:  # noqa: BLE001
            q.put(("error", f"{type(e).__name__}: {e}"))

    def start():
        v, s, o = video.get().strip(), sub.get().strip(), out.get().strip()
        if not os.path.isfile(v):
            messagebox.showerror("SubSync", "Choose the video file.")
            return
        if not os.path.isfile(s):
            messagebox.showerror("SubSync", "Choose the subtitle file.")
            return
        o = o or default_output(s)
        out.set(o)
        try:
            opts = Options(lead=float(lead.get() or 0) / 1000.0, window=float(window.get() or 0.8),
                           use_global=glob.get(), track=int(track.get() or 0), use_center=center.get(),
                           end_mode="keep" if keep_end.get() else "shift", signs=signs.get())
        except ValueError:
            messagebox.showerror("SubSync", "Options must be numbers.")
            return
        btn.configure(state="disabled")
        pb.start(12)
        write("-" * 60)
        threading.Thread(target=worker, args=(v, s, o, opts), daemon=True).start()

    btn.configure(command=start)

    def poll():
        try:
            while True:
                kind, msg = q.get_nowait()
                if kind == "log":
                    write(msg)
                else:
                    pb.stop()
                    btn.configure(state="normal")
                    if kind == "done":
                        write("Done.")
                        messagebox.showinfo("SubSync", f"Saved:\n{msg}")
                    else:
                        write("ERROR: " + msg)
                        messagebox.showerror("SubSync", msg)
        except queue.Empty:
            pass
        root.after(100, poll)

    write("1) Choose the video  2) Choose the subtitle  3) Press Sync")
    root.after(100, poll)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
