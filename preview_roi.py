import json
import sys
from pathlib import Path
import cv2
import numpy as np

video_path = Path(sys.argv[1])
profile_name = sys.argv[2] if len(sys.argv) > 2 else "default_audiogram_720"
profile_path = Path(__file__).parent / "profiles.json"
profile = json.loads(profile_path.read_text(encoding="utf-8-sig"))[profile_name]

out_dir = video_path.parent.parent / "Work" / video_path.stem
out_dir.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(str(video_path))
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

hy1, hy2, hx1, hx2 = [int(v) for v in (profile["heading_roi"][0]*h, profile["heading_roi"][1]*h, profile["heading_roi"][2]*w, profile["heading_roi"][3]*w)]
ay1, ay2, ax1, ax2 = [int(v) for v in (profile["anchor_roi"][0]*h, profile["anchor_roi"][1]*h, profile["anchor_roi"][2]*w, profile["anchor_roi"][3]*w)]

samples = []
step = max(1, int(round(fps * 1.0)))  # 1 fps quick scan for first 3 distinct headings
in_heading = False
for idx in range(0, min(total_frames, int(fps * 300)), step):
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    if not ok:
        break
    gray = cv2.cvtColor(frame[hy1:hy2, hx1:hx2], cv2.COLOR_BGR2GRAY)
    bright = int(np.count_nonzero(gray > profile["bright_pixel_thresh"]))
    if bright >= profile["min_bright_pixels"] and not in_heading:
        in_heading = True
        vis = frame.copy()
        cv2.rectangle(vis, (hx1, hy1), (hx2, hy2), (0, 255, 0), 2)
        cv2.rectangle(vis, (ax1, ay1), (ax2, ay2), (255, 255, 0), 2)
        t = idx / fps
        cv2.putText(vis, f"t={int(t//60):02d}:{int(t%60):02d} bright={bright}", (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        samples.append(vis)
        if len(samples) >= 3:
            break
    elif bright < profile["min_bright_pixels"] * 0.5:
        in_heading = False

cap.release()
if not samples:
    print("ERROR: No bright heading frames found in first 5 minutes. Try lowering heading_roi or min_bright_pixels.")
    sys.exit(1)

grid = np.hstack(samples)
out_path = out_dir / "roi_preview.png"
cv2.imwrite(str(out_path), grid)
print(f"SAVED: {out_path} ({len(samples)} frames, {w}x{h})")

