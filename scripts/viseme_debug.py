"""Dump the 12 viseme crops + a few composited frames for inspection."""
from pathlib import Path
import cv2, sys
sys.path.insert(0, str(Path(__file__).parent))
from viseme_demo import build_viseme_bank, IDLE, composite_mouth, _mouth_info
import mediapipe as mp

OUT = Path(__file__).resolve().parents[1] / "upstream" / "results" / "viseme_debug"
OUT.mkdir(exist_ok=True)

bank = build_viseme_bank()
for i, v in enumerate(bank):
    cv2.imwrite(str(OUT / f"viseme_{i:02d}_open{v['openness']:.3f}.png"), v["crop"])
    cv2.imwrite(str(OUT / f"viseme_{i:02d}_mask.png"), v["mask"])

cap = cv2.VideoCapture(str(IDLE))
ok, idle = cap.read()
cap.release()
fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                     refine_landmarks=True, min_detection_confidence=0.5)
H, W = idle.shape[:2]
res = fm.process(cv2.cvtColor(idle, cv2.COLOR_BGR2RGB))
info = _mouth_info(res.multi_face_landmarks[0].landmark, W, H)
cv2.imwrite(str(OUT / "idle_frame.png"), idle)
for i in (0, 4, 8, 11):
    out = composite_mouth(idle.copy(), bank[i], info)
    cv2.imwrite(str(OUT / f"composite_viseme_{i}.png"), out)
print(f"Wrote to {OUT}")
