"""Viseme-compositing demo — phoneme-driven (character-level alignment from
ElevenLabs `with-timestamps`).

Upgrade over viseme_demo.py: instead of picking mouth shape by audio loudness,
we pick it from the specific phoneme being spoken at each frame. Closed
phonemes (M/B/P) → closed mouth; open vowels (AA/EE) → wide open; rounded
(OH/OO) → medium; silences/punctuation → closed.

Pipeline:
  1. Call ElevenLabs TTS `with-timestamps` → audio + per-character start/end.
  2. For each character, map → a target "openness index" (0..N_VISEMES-1)
     via a letter→viseme table. Bigrams (th/sh/ch/ng) handled first.
  3. Build a per-frame viseme index array from the timing.
  4. Composite the matching mouth crop onto the idle loop (same compositor).

Output: upstream/results/viseme_phoneme_demo.mp4
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import wave
from pathlib import Path

import cv2
import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).parent))
from viseme_demo import (  # reuse
    build_viseme_bank, IDLE, OUT_DIR, N_VISEMES, FPS,
    _mouth_info, composite_mouth,
)
import mediapipe as mp

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream"

TEXT = ("Hello Grandma. How are you feeling today? "
        "I hope you've been having a wonderful week. "
        "Remember when we used to bake cookies together on Sundays?")

AUDIO_WAV = UPSTREAM / "data" / "audio" / "phoneme_tts.wav"
ALIGN_JSON = UPSTREAM / "data" / "audio" / "phoneme_tts.alignment.json"
OUT_NOAUDIO = OUT_DIR / "viseme_phoneme_demo_noaudio.mp4"
OUT = OUT_DIR / "viseme_phoneme_demo.mp4"


# ─── Letter → viseme "openness index" (0..11) ────────────────────────────────
# Our viseme bank is sorted by mouth openness, so we map each phoneme/letter
# to an approximate openness bucket. Higher = more open mouth.
#   0-1   : fully closed (silence, M/B/P)
#   2-3   : near-closed (F/V lip-on-teeth)
#   4-5   : slightly open (S/Z/TH/SH/CH, K/G)
#   6-7   : medium (N/L/D/T/R, short E/I)
#   8-9   : rounded (O/U/W)
#   10-11 : wide open (A, long E, H in exclamations)
BIGRAM_MAP = {
    "th": 4, "sh": 4, "ch": 4, "ph": 2, "ng": 5,
    "oo": 8, "ee": 10, "ou": 8, "ow": 8, "aw": 9,
}
LETTER_MAP = {
    "a": 10, "e": 9, "i": 7, "o": 8, "u": 8, "y": 7,
    "m": 0, "b": 0, "p": 0,
    "f": 2, "v": 2,
    "w": 8,
    "s": 4, "z": 4,
    "t": 6, "d": 6, "n": 6, "l": 6, "r": 6,
    "k": 5, "g": 5,
    "h": 9, "j": 4, "c": 5, "x": 5, "q": 5,
    " ": 0, ".": 0, ",": 0, "?": 0, "!": 0, "'": 0, '"': 0, ";": 0, ":": 0,
    "\n": 0, "\t": 0, "-": 0,
}


def char_to_viseme(chars: list[str]) -> list[int]:
    """Map each char in the stream to a viseme index, handling bigrams."""
    out = []
    i = 0
    n = len(chars)
    while i < n:
        c = chars[i].lower()
        nxt = chars[i + 1].lower() if i + 1 < n else ""
        bg = c + nxt
        if bg in BIGRAM_MAP:
            v = BIGRAM_MAP[bg]
            out.append(v)
            out.append(v)
            i += 2
            continue
        out.append(LETTER_MAP.get(c, 5))
        i += 1
    return out


def fetch_tts_with_timestamps():
    env = {}
    env_path = ROOT / ".env"
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    api_key = env["ELEVENLABS_API_KEY"]
    voice_id = env["ELEVENLABS_VOICE_ID"]

    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/with-timestamps"
    params = {"output_format": "pcm_16000"}
    headers = {"xi-api-key": api_key, "Content-Type": "application/json"}
    payload = {
        "text": TEXT,
        "model_id": "eleven_multilingual_v2",
        "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
    }
    print("Calling ElevenLabs /with-timestamps...")
    r = requests.post(url, params=params, headers=headers, json=payload, timeout=120)
    r.raise_for_status()
    data = r.json()

    pcm_bytes = base64.b64decode(data["audio_base64"])
    AUDIO_WAV.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(AUDIO_WAV), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm_bytes)

    align = data["alignment"]
    ALIGN_JSON.write_text(json.dumps(align, indent=2))
    print(f"  wrote {AUDIO_WAV.name} ({len(pcm_bytes)/32000:.2f}s), "
          f"{len(align['characters'])} chars")
    return align


def per_frame_viseme(align: dict, fps: int) -> tuple[np.ndarray, float]:
    chars = align["characters"]
    starts = align["character_start_times_seconds"]
    ends = align["character_end_times_seconds"]
    visemes = char_to_viseme(chars)

    duration = max(ends) if ends else 0.0
    n_frames = int(np.ceil(duration * fps)) + 2
    # Default to closed (0) when no character is active.
    arr = np.zeros(n_frames, dtype=np.int32)
    for c_idx, (s, e, v) in enumerate(zip(starts, ends, visemes)):
        f0 = int(np.floor(s * fps))
        f1 = int(np.ceil(e * fps))
        for f in range(max(0, f0), min(n_frames, f1 + 1)):
            # Prefer the MORE OPEN viseme when frames overlap — matches the
            # peak of each phoneme rather than the tail.
            if v > arr[f]:
                arr[f] = v
    return arr, duration


def smooth_visemes(arr: np.ndarray, win: int = 3) -> np.ndarray:
    """Mild median-like smoothing so single-frame spikes don't pop."""
    out = arr.copy()
    for i in range(len(arr)):
        a = max(0, i - win)
        b = min(len(arr), i + win + 1)
        out[i] = int(round(float(np.median(arr[a:b]))))
    return out


def main():
    if not AUDIO_WAV.exists() or not ALIGN_JSON.exists() or os.getenv("REFETCH"):
        align = fetch_tts_with_timestamps()
    else:
        print(f"Reusing cached {AUDIO_WAV.name}")
        align = json.loads(ALIGN_JSON.read_text())

    bank = build_viseme_bank()
    viseme_seq, duration = per_frame_viseme(align, FPS)
    viseme_seq = smooth_visemes(viseme_seq, win=1)
    # Clamp to bank size
    viseme_seq = np.clip(viseme_seq, 0, N_VISEMES - 1)
    print(f"Audio {duration:.2f}s → {len(viseme_seq)} frames at {FPS}fps")
    unique, counts = np.unique(viseme_seq, return_counts=True)
    print(f"  viseme histogram: {dict(zip(unique.tolist(), counts.tolist()))}")

    # Load idle frames + pre-detect mouths
    cap = cv2.VideoCapture(str(IDLE))
    idle_frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        idle_frames.append(f)
    cap.release()
    H, W = idle_frames[0].shape[:2]

    fm = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False, max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5,
    )
    idle_mouths = []
    for f in idle_frames:
        res = fm.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        if res.multi_face_landmarks:
            idle_mouths.append(_mouth_info(res.multi_face_landmarks[0].landmark, W, H))
        else:
            idle_mouths.append(None)
    fm.close()

    writer = cv2.VideoWriter(str(OUT_NOAUDIO), cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (W, H))
    n_out = len(viseme_seq)
    print(f"Rendering {n_out} frames...")
    for i in range(n_out):
        idx_f = i % len(idle_frames)
        frame = idle_frames[idx_f].copy()
        target = idle_mouths[idx_f]
        if target is None:
            writer.write(frame)
            continue
        out = composite_mouth(frame, bank[int(viseme_seq[i])], target)
        writer.write(out)
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{n_out}")
    writer.release()

    subprocess.run([
        "ffmpeg", "-y", "-i", str(OUT_NOAUDIO), "-i", str(AUDIO_WAV),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        "-c:a", "aac", "-b:a", "128k", "-shortest", str(OUT),
    ], check=True, capture_output=True)
    print(f"\n✓ Done: {OUT}")


if __name__ == "__main__":
    main()
