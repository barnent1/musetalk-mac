"""Viseme-compositing demo — polygon-accurate mouth swap.

Uses MediaPipe FaceMesh's full outer-lip contour (20 landmarks) to extract
a tight mouth polygon from a talking-head reference, then warps + blends
just that polygon onto an idle Kling loop driven by audio amplitude.

Output: upstream/results/viseme_demo.mp4
"""
from __future__ import annotations

import subprocess
import sys
import wave
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream"

TALKING = UPSTREAM / "results" / "demo_kling_talking.mp4"
IDLE = UPSTREAM / "data" / "real_idle" / "idle-0.mp4"
AUDIO_WAV = UPSTREAM / "data" / "audio" / "demo_tts.wav"
OUT_DIR = UPSTREAM / "results"
OUT_NOAUDIO = OUT_DIR / "viseme_demo_noaudio.mp4"
OUT = OUT_DIR / "viseme_demo.mp4"

N_VISEMES = 12
FPS = 24

# --- MediaPipe FaceMesh landmark indices -------------------------------------
# Outer-lip contour (20 pts, used for openness measurement).
OUTER_LIP = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
             291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
UPPER_LIP = 13
LOWER_LIP = 14
LEFT_CORNER = 78
RIGHT_CORNER = 308
FACE_LEFT = 234
FACE_RIGHT = 454

# Anatomical anchors that define the mouth REGION (skin + lips).
# These are proportional to the face, so the region auto-scales to any image.
PHILTRUM = 164        # just below nose base — top boundary
BELOW_LOWERLIP = 18   # below lower lip, above chin dimple — bottom boundary
CHIN_TOP = 200        # backup bottom anchor if 18 is unstable
LEFT_CHEEK = 57       # just lateral to left mouth corner
RIGHT_CHEEK = 287     # just lateral to right mouth corner

# How far past the cheek anchors the ellipse extends, as a fraction of the
# cheek-to-cheek distance. Keeps the blend soft at the sides.
SIDE_EXTEND_FRAC = -0.05   # pull IN slightly from the cheeks (don't reach wide smile lines)
# Where to place the ellipse top/bottom between the lip and the anatomical
# anchor (philtrum / below-lower-lip). 0.0 = lip line, 1.0 = anchor.
TOP_LERP = 0.55            # 55% toward philtrum
BOT_LERP = 0.55            # 55% toward below-lower-lip
# Feather radius for the alpha mask, as a fraction of region height.
FEATHER_FRAC = 0.14


def _lm_pts(lms, idxs, w, h):
    return np.array([[lms[i].x * w, lms[i].y * h] for i in idxs], dtype=np.float32)


def _pt(lms, idx, w, h):
    return np.array([lms[idx].x * w, lms[idx].y * h], dtype=np.float32)


def _mouth_info(lms, w, h):
    """Extract everything we need about the mouth region for this face.

    Uses only proportional anatomical landmarks — works for any face
    regardless of pose, size, or proportions.
    """
    outer = _lm_pts(lms, OUTER_LIP, w, h)
    ul = _pt(lms, UPPER_LIP, w, h)
    ll = _pt(lms, LOWER_LIP, w, h)
    lc = _pt(lms, LEFT_CORNER, w, h)
    rc = _pt(lms, RIGHT_CORNER, w, h)
    fl = _pt(lms, FACE_LEFT, w, h)
    fr = _pt(lms, FACE_RIGHT, w, h)
    philtrum = _pt(lms, PHILTRUM, w, h)
    below_lip = _pt(lms, BELOW_LOWERLIP, w, h)
    left_cheek = _pt(lms, LEFT_CHEEK, w, h)
    right_cheek = _pt(lms, RIGHT_CHEEK, w, h)

    face_w = float(np.linalg.norm(fr - fl))
    openness = float(np.linalg.norm(ll - ul) / max(face_w, 1.0))

    # Region center = midpoint of the mouth corners on the face's own axis.
    center = (lc + rc) / 2.0
    # Region horizontal axis along the corner-to-corner line, extended laterally.
    side_dir = right_cheek - left_cheek
    side_len = float(np.linalg.norm(side_dir))
    side_u = side_dir / max(side_len, 1e-6)
    extend = SIDE_EXTEND_FRAC * side_len
    region_left = left_cheek - side_u * extend
    region_right = right_cheek + side_u * extend

    # Region vertical axis perpendicular to the horizontal one, from philtrum
    # down to below lower lip. Project both onto the perpendicular of side_u
    # so the region rotates with head tilt.
    perp = np.array([-side_u[1], side_u[0]], dtype=np.float32)  # 90° CCW
    # Pick perp direction that points downward in image space.
    if perp[1] < 0:
        perp = -perp
    # Project philtrum & below_lip onto the perp axis passing through center.
    phil_proj = float(np.dot(philtrum - center, perp))    # negative (above)
    blip_proj = float(np.dot(below_lip - center, perp))   # positive (below)
    ul_proj = float(np.dot(ul - center, perp))            # upper-lip line
    ll_proj = float(np.dot(ll - center, perp))            # lower-lip line
    # Interpolate between lip line and anatomical anchor.
    top_proj = ul_proj + TOP_LERP * (phil_proj - ul_proj)
    bot_proj = ll_proj + BOT_LERP * (blip_proj - ll_proj)
    region_top = center + perp * top_proj
    region_bot = center + perp * bot_proj

    # Ellipse semi-axes, in face-aligned (side_u, perp) frame.
    a = float(np.linalg.norm(region_right - region_left)) / 2.0   # horizontal
    b = float(np.linalg.norm(region_bot - region_top)) / 2.0      # vertical
    # Ellipse is centered between top and bottom projections, not on lip line,
    # so it covers philtrum → below-lip symmetrically.
    region_center = (region_top + region_bot) / 2.0
    # Angle of the side axis in image coords.
    angle_deg = float(np.degrees(np.arctan2(side_u[1], side_u[0])))

    return {
        "outer": outer,
        "corners": np.stack([lc, rc], axis=0),
        "openness": openness,
        "face_w": face_w,
        "region_center": region_center.astype(np.float32),
        "region_a": a,
        "region_b": b,
        "region_angle_deg": angle_deg,
    }


def build_region_mask(info: dict, w: int, h: int) -> np.ndarray:
    """Soft elliptical alpha mask (uint8) for the mouth region in image coords."""
    mask = np.zeros((h, w), dtype=np.uint8)
    cx, cy = int(info["region_center"][0]), int(info["region_center"][1])
    a, b = max(2, int(info["region_a"])), max(2, int(info["region_b"]))
    cv2.ellipse(mask, (cx, cy), (a, b), info["region_angle_deg"], 0, 360, 255, -1)
    # Feather ~22% of the smaller axis so edges dissolve into surrounding skin.
    k = max(3, int(min(a, b) * FEATHER_FRAC))
    if k % 2 == 0:
        k += 1
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    return mask


def build_viseme_bank():
    """Sample N_VISEMES mouth regions from the talking reference."""
    print(f"Scanning {TALKING.name} for mouth shapes...")
    cap = cv2.VideoCapture(str(TALKING))
    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False, max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5,
    )
    samples = []  # list of dicts
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        res = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks:
            continue
        info = _mouth_info(res.multi_face_landmarks[0].landmark, w, h)

        # Elliptical region mask in full image coords, then tightly crop.
        full_mask = build_region_mask(info, w, h)
        ys, xs = np.where(full_mask > 0)
        if xs.size == 0:
            continue
        x0, y0 = int(xs.min()), int(ys.min())
        x1, y1 = int(xs.max()) + 1, int(ys.max()) + 1
        crop = frame[y0:y1, x0:x1].copy()
        mask = full_mask[y0:y1, x0:x1].copy()
        corners_local = info["corners"] - [x0, y0]
        samples.append({
            "openness": info["openness"],
            "crop": crop,
            "mask": mask,
            "corners": corners_local.astype(np.float32),
            "face_w": info["face_w"],
        })

    cap.release()
    face_mesh.close()
    if not samples:
        sys.exit("No faces detected in talking reference.")

    samples.sort(key=lambda s: s["openness"])
    bank = [samples[min(int((i + 0.5) / N_VISEMES * len(samples)),
                        len(samples) - 1)]
            for i in range(N_VISEMES)]
    print(f"  scanned {len(samples)} frames; kept {len(bank)} visemes")
    print(f"  openness range: {bank[0]['openness']:.3f} → {bank[-1]['openness']:.3f}")
    return bank


def rms_envelope(wav_path: Path, fps: int, n_frames: int) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    if nch > 1:
        pcm = pcm.reshape(-1, nch).mean(axis=1).astype(np.int16)
    pcm = pcm.astype(np.float32) / 32768.0
    hop = sr // fps
    env = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        s = pcm[i * hop : (i + 1) * hop]
        if s.size:
            env[i] = float(np.sqrt(np.mean(s * s)))
    if env.max() > 0:
        env = env / env.max()
    k = 3
    pad = np.pad(env, k, mode="edge")
    return np.convolve(pad, np.ones(2 * k + 1) / (2 * k + 1), mode="valid")


def similarity_from_face_scale(src_corners: np.ndarray, dst_corners: np.ndarray,
                               src_face_w: float, dst_face_w: float) -> np.ndarray:
    """Uniform scale (by face-width ratio) + rotation + translation.

    Scaling by face width (not mouth-corner distance) means a closed smiling
    mouth and a neutral open mouth are placed at the same PHYSICAL SIZE on
    the face — the mouth opening is preserved, not stretched flat.
    """
    scale = dst_face_w / max(src_face_w, 1.0)
    src_vec = src_corners[1] - src_corners[0]
    dst_vec = dst_corners[1] - dst_corners[0]
    src_ang = np.arctan2(src_vec[1], src_vec[0])
    dst_ang = np.arctan2(dst_vec[1], dst_vec[0])
    theta = dst_ang - src_ang
    c, s = np.cos(theta) * scale, np.sin(theta) * scale
    src_mid = src_corners.mean(axis=0)
    dst_mid = dst_corners.mean(axis=0)
    # Build 2x3 affine M so that M @ [x,y,1]^T rotates+scales around src_mid and
    # translates to dst_mid.
    tx = dst_mid[0] - (c * src_mid[0] - s * src_mid[1])
    ty = dst_mid[1] - (s * src_mid[0] + c * src_mid[1])
    return np.array([[c, -s, tx], [s, c, ty]], dtype=np.float32)


def composite_mouth(frame: np.ndarray, viseme: dict, target_info: dict) -> np.ndarray:
    H, W = frame.shape[:2]
    M = similarity_from_face_scale(
        viseme["corners"], target_info["corners"],
        viseme["face_w"], target_info["face_w"],
    )

    warped = cv2.warpAffine(viseme["crop"], M, (W, H),
                            flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REFLECT)
    warped_mask = cv2.warpAffine(viseme["mask"], M, (W, H),
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=0)
    alpha = (warped_mask.astype(np.float32) / 255.0)[..., None]
    out = frame.astype(np.float32) * (1.0 - alpha) + warped.astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    bank = build_viseme_bank()

    # Load all idle frames once (loop is short)
    cap = cv2.VideoCapture(str(IDLE))
    idle_frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        idle_frames.append(f)
    cap.release()
    H, W = idle_frames[0].shape[:2]
    print(f"Idle: {len(idle_frames)} frames at {W}x{H}")

    # Pre-detect mouth landmarks on every idle frame (no runtime detection).
    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False, max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5,
    )
    idle_mouths = []
    for f in idle_frames:
        res = face_mesh.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks:
            idle_mouths.append(None)
            continue
        idle_mouths.append(_mouth_info(res.multi_face_landmarks[0].landmark, W, H))
    face_mesh.close()
    n_ok = sum(1 for m in idle_mouths if m is not None)
    print(f"  detected mouth in {n_ok}/{len(idle_frames)} idle frames")

    with wave.open(str(AUDIO_WAV), "rb") as w:
        audio_secs = w.getnframes() / w.getframerate()
    n_out = int(audio_secs * FPS)
    env = rms_envelope(AUDIO_WAV, FPS, n_out)
    print(f"Rendering {n_out} frames ({audio_secs:.2f}s) at {FPS}fps")

    writer = cv2.VideoWriter(
        str(OUT_NOAUDIO),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS, (W, H),
    )

    prev_idx = 0
    for i in range(n_out):
        idx_f = i % len(idle_frames)
        frame = idle_frames[idx_f].copy()
        target = idle_mouths[idx_f]
        if target is None:
            writer.write(frame)
            continue
        shaped = float(env[i]) ** 0.7
        target_idx = int(round(shaped * (N_VISEMES - 1)))
        if abs(target_idx - prev_idx) == 1 and float(env[i]) < 0.12:
            target_idx = prev_idx
        prev_idx = target_idx
        out = composite_mouth(frame, bank[target_idx], target)
        writer.write(out)
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{n_out}")

    writer.release()

    cmd = [
        "ffmpeg", "-y",
        "-i", str(OUT_NOAUDIO),
        "-i", str(AUDIO_WAV),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        "-c:a", "aac", "-b:a", "128k",
        "-shortest", str(OUT),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    print(f"\n✓ Done: {OUT}")


if __name__ == "__main__":
    main()
