import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from rapidocr import RapidOCR


def fmt_ts(sec: float) -> str:
    m, s = divmod(int(round(sec)), 60)
    return f"{m:02d}:{s:02d}"


def run_ocr(engine, img_bgr) -> tuple[str, float]:
    res = engine(img_bgr)
    # Handle rapidocr v3 RapidOCROutput object or legacy tuple
    if hasattr(res, "txts") and res.txts:
        txts = [t.strip() for t in res.txts if t and t.strip()]
        scores = list(res.scores) if getattr(res, "scores", None) is not None else [1.0] * len(txts)
        if not txts:
            return "", 0.0
        return " ".join(txts), float(sum(scores) / len(scores))
    if isinstance(res, tuple) and res[0]:
        txts = [item[1].strip() for item in res[0] if item[1] and item[1].strip()]
        scores = [float(item[2]) for item in res[0] if item[1] and item[1].strip()]
        if not txts:
            return "", 0.0
        return " ".join(txts), float(sum(scores) / len(scores))
    return "", 0.0


def prep_for_ocr(crop_bgr, upscale: int, pad: int):
    up = cv2.resize(crop_bgr, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    padded = cv2.copyMakeBorder(up, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return padded


def sharpness_score(crop_bgr, thresh: int) -> float:
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    bright = np.count_nonzero(gray > thresh)
    lap = cv2.Laplacian(gray, cv2.CV_64F).var()
    return float(bright) + 0.5 * float(lap)


def extract_audio(video_path: Path, wav_path: Path):
    if wav_path.exists() and wav_path.stat().st_size > 1024:
        print(f"[Stage 0] Cached WAV found: {wav_path.name}")
        return
    print("[Stage 0] Extracting 16kHz mono normalized WAV via FFmpeg...")
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", "16000",
        "-af", "dynaudnorm=f=150:g=15",
        "-c:a", "pcm_s16le", str(wav_path)
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    print(f"[Stage 0] Saved: {wav_path.name} ({wav_path.stat().st_size / (1024*1024):.1f} MB)")


def main():
    video_path = Path(sys.argv[1])
    profile_name = sys.argv[2] if len(sys.argv) > 2 else "default_audiogram_720"
    profile = json.loads((Path(__file__).parent / "profiles.json").read_text(encoding="utf-8-sig"))[profile_name]

    work_dir = video_path.parent.parent / "Work" / video_path.stem
    work_dir.mkdir(parents=True, exist_ok=True)

    # Stage 0: Audio prep
    extract_audio(video_path, work_dir / "audio_16k_norm.wav")

    # Stage 1: Visual heading scan
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    hy1, hy2, hx1, hx2 = [int(v) for v in (profile["heading_roi"][0]*h, profile["heading_roi"][1]*h, profile["heading_roi"][2]*w, profile["heading_roi"][3]*w)]
    ay1, ay2, ax1, ax2 = [int(v) for v in (profile["anchor_roi"][0]*h, profile["anchor_roi"][1]*h, profile["anchor_roi"][2]*w, profile["anchor_roi"][3]*w)]

    step = max(1, int(round(fps / profile["scan_fps"])))
    thresh = profile["bright_pixel_thresh"]
    min_px = profile["min_bright_pixels"]
    diff_thresh = profile["change_diff_thresh"]
    min_dur = profile["min_duration_sec"]

    print(f"[Stage 1] Scanning {total_frames} frames at {fps/step:.1f} fps (step={step})...")
    intervals = []
    active = None
    prev_bin = None

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step == 0:
            t = frame_idx / fps
            h_crop = frame[hy1:hy2, hx1:hx2]
            gray = cv2.cvtColor(h_crop, cv2.COLOR_BGR2GRAY)
            bin_mask = (gray > thresh).astype(np.uint8) * 255
            bright = int(np.count_nonzero(bin_mask))

            if bright >= min_px:
                if active is None:
                    active = {"t_start": t, "t_end": t, "frames": [(frame_idx, t, bright)]}
                else:
                    # Check for back-to-back heading change without black gap
                    diff_mean = float(np.mean(cv2.absdiff(bin_mask, prev_bin))) if prev_bin is not None else 0.0
                    if diff_mean >= diff_thresh and (t - active["t_start"]) >= min_dur:
                        intervals.append(active)
                        active = {"t_start": t, "t_end": t, "frames": [(frame_idx, t, bright)]}
                    else:
                        active["t_end"] = t
                        active["frames"].append((frame_idx, t, bright))
                prev_bin = bin_mask
            else:
                if active is not None:
                    if (active["t_end"] - active["t_start"]) >= min_dur or len(active["frames"]) >= 2:
                        intervals.append(active)
                    active = None
                    prev_bin = None
        frame_idx += 1

    if active is not None and ((active["t_end"] - active["t_start"]) >= min_dur or len(active["frames"]) >= 2):
        intervals.append(active)

    print(f"[Stage 1] Detected {len(intervals)} raw heading intervals. Running 3-frame RapidOCR...")
    ocr = RapidOCR()
    upscale = profile["ocr_upscale"]
    pad = profile["ocr_pad_px"]

    results = []
    sheet_rows = []

    for idx_num, iv in enumerate(intervals, start=1):
        # Pick up to 3 frames with highest bright pixel count (avoids fade-in/out)
        top_candidates = sorted(iv["frames"], key=lambda x: x[2], reverse=True)[:5]
        scored = []
        for f_idx, f_t, _ in top_candidates:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, frm = cap.read()
            if not ok:
                continue
            hc = frm[hy1:hy2, hx1:hx2]
            scored.append((sharpness_score(hc, thresh), f_idx, f_t, hc, frm[ay1:ay2, ax1:ax2]))

        scored.sort(key=lambda x: x[0], reverse=True)
        best3 = scored[:3]
        if not best3:
            continue

        votes = []
        confs = []
        for _, _, _, hc, _ in best3:
            txt, conf = run_ocr(ocr, prep_for_ocr(hc, upscale, pad))
            if txt:
                votes.append(txt)
                confs.append(conf)

        if votes:
            heading_text = Counter(votes).most_common(1)[0][0]
            avg_conf = float(sum(confs) / len(confs))
        else:
            heading_text = ""
            avg_conf = 0.0

        # Anchor OCR at the earliest solid frame of this interval
        start_f_idx = iv["frames"][min(1, len(iv["frames"]) - 1)][0]
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f_idx)
        ok, start_frm = cap.read()
        anchor_text = ""
        if ok:
            ac = start_frm[ay1:ay2, ax1:ax2]
            anchor_text, _ = run_ocr(ocr, prep_for_ocr(ac, 2, 15))

        results.append({
            "index": idx_num,
            "t_start": round(iv["t_start"], 3),
            "t_end": round(iv["t_end"], 3),
            "timestamp": fmt_ts(iv["t_start"]),
            "heading": heading_text,
            "ocr_confidence": round(avg_conf, 4),
            "visual_anchor_text": anchor_text
        })

        # Build visual audit strip
        thumb = cv2.resize(best3[0][3], (420, 90), interpolation=cv2.INTER_AREA)
        label_panel = np.zeros((90, 560, 3), dtype=np.uint8)
        color = (0, 255, 0) if avg_conf >= 0.90 else (0, 165, 255)
        cv2.putText(label_panel, f"#{idx_num:02d} [{fmt_ts(iv['t_start'])}] conf={avg_conf:.2f}", (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        cv2.putText(label_panel, heading_text[:52], (10, 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(label_panel, f"Anchor: {anchor_text[:52]}", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
        row = np.hstack([thumb, label_panel])
        cv2.line(row, (0, 89), (row.shape[1], 89), (60, 60, 60), 1)
        sheet_rows.append(row)

    cap.release()

    out_json = work_dir / "headings_raw.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    if sheet_rows:
        sheet = np.vstack(sheet_rows)
        out_sheet = work_dir / "headings_sheet.png"
        cv2.imwrite(str(out_sheet), sheet)
        print(f"[Stage 1] Saved audit sheet: {out_sheet}")

    low_conf = [r for r in results if r["ocr_confidence"] < 0.90 or not r["heading"]]
    print(f"[Stage 1] DONE: {len(results)} headings extracted | Low-confidence (<0.90): {len(low_conf)}")
    for r in results[:5]:
        print(f"  #{r['index']:02d} [{r['timestamp']}] ({r['ocr_confidence']:.2f}) {r['heading']}  | anchor: {r['visual_anchor_text']}")
    if low_conf:
        print("  --- Low confidence items ---")
        for r in low_conf:
            print(f"  ! #{r['index']:02d} [{r['timestamp']}] ({r['ocr_confidence']:.2f}) {r['heading']}")


if __name__ == "__main__":
    main()
