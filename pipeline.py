import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent


def has_cached_models() -> tuple[bool, bool]:
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    w_ok = any((hub / "models--Systran--faster-whisper-large-v3" / "snapshots").glob("*/model.bin"))
    p_ok = any((hub / "models--istupakov--parakeet-tdt-0.6b-v2-onnx" / "snapshots").glob("*/encoder-model.onnx"))
    return w_ok, p_ok


def run_step(script_name: str, args: list[str], offline: bool = False):
    env = os.environ.copy()
    env["HF_HUB_DISABLE_XET"] = "1"
    env["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
    env["HF_HUB_ETAG_TIMEOUT"] = "30"
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
    cmd = [sys.executable, str(SCRIPT_DIR / script_name)] + args
    subprocess.run(cmd, env=env, check=True)


def sync_downloads_edits(work_dir: Path, video_stem: str):
    dl_edits = Path.home() / "Downloads" / "edits.json"
    local_edits = work_dir / "edits.json"
    if not dl_edits.exists():
        return
    try:
        payload = json.loads(dl_edits.read_text(encoding="utf-8-sig"))
    except Exception:
        return
    if payload.get("video_title") != video_stem:
        return
    if (not local_edits.exists()) or (dl_edits.stat().st_mtime > local_edits.stat().st_mtime):
        shutil.copy2(dl_edits, local_edits)
        print(f"[Pipeline] Auto-imported matching edits.json from Downloads -> {local_edits}")


def main():
    parser = argparse.ArgumentParser(description="Audiogram High-Accuracy Transcription Pipeline")
    parser.add_argument("video", help="Path to input .mp4 file")
    parser.add_argument("--profile", default="default_audiogram_720", help="ROI profile name in profiles.json")
    parser.add_argument("--preview-roi", action="store_true", help="Only generate and open roi_preview.png")
    parser.add_argument("--rebuild", action="store_true", help="Auto-import edits.json and rebuild .docx immediately")
    parser.add_argument("--skip-recheck", action="store_true", help="Skip Parakeet Stage 2.5 cross-check")
    parser.add_argument("--force", action="store_true", help="Re-run all stages even if cached JSON exists")
    parser.add_argument("--compute-type", default="int8_float32", help="Whisper compute_type (default: int8_float32)")
    parser.add_argument("--threads", default="9", help="CPU threads for Whisper (default: 9)")
    args = parser.parse_args()

    video_path = Path(args.video).resolve()
    if not video_path.exists():
        print(f"ERROR: Video not found: {video_path}")
        sys.exit(1)

    work_dir = video_path.parent.parent / "Work" / video_path.stem
    out_docx = video_path.parent.parent / "Output" / f"{video_path.stem}.docx"
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.preview_roi:
        run_step("preview_roi.py", [str(video_path), args.profile])
        preview = work_dir / "roi_preview.png"
        if preview.exists() and sys.platform == "win32":
            os.startfile(str(preview))
        return

    if args.rebuild:
        sync_downloads_edits(work_dir, video_path.stem)
        run_step("stage4_build_docx.py", [str(video_path)])
        if out_docx.exists() and sys.platform == "win32":
            os.startfile(str(out_docx))
        return

    w_cached, p_cached = has_cached_models()

    # Stage 0 + 1: Audio extraction + 5fps visual headings
    if args.force or not (work_dir / "headings_raw.json").exists() or not (work_dir / "audio_16k_norm.wav").exists():
        run_step("stage1_extract.py", [str(video_path), args.profile])
    else:
        print("[Pipeline] Stage 0/1 cached (headings_raw.json + WAV). Skipping.")

    # Stage 2: Full Whisper large-v3
    if args.force or not (work_dir / "transcript_words.json").exists():
        run_step("stage2_whisper.py", [str(video_path), args.compute_type, str(args.threads)], offline=w_cached)
    else:
        print("[Pipeline] Stage 2 cached (transcript_words.json). Skipping.")

    # Stage 2.5 + 2c: Parakeet cross-check + PnC projection
    if not args.skip_recheck:
        if args.force or not (work_dir / "parakeet_recheck.json").exists():
            run_step("stage2b_parakeet.py", [str(video_path)], offline=p_cached)
        else:
            print("[Pipeline] Stage 2.5 cached (parakeet_recheck.json). Skipping.")

        if args.force or not (work_dir / "transcript_words_pnc.json").exists():
            run_step("stage2c_restore_pnc.py", [str(video_path)])
        else:
            print("[Pipeline] Stage 2c cached (transcript_words_pnc.json). Skipping.")

    # Stage 3: Alignment & Review HTML
    run_step("stage3_align_and_audit.py", [str(video_path)])

    # Stage 4: Build DOCX
    sync_downloads_edits(work_dir, video_path.stem)
    run_step("stage4_build_docx.py", [str(video_path)])

    print(f"\n[Pipeline] COMPLETE!")
    print(f"  Review Dashboard : {work_dir / 'review.html'}")
    print(f"  Final Document   : {out_docx}")
    if sys.platform == "win32":
        os.startfile(str(work_dir / "review.html"))
        os.startfile(str(out_docx))


if __name__ == "__main__":
    main()
