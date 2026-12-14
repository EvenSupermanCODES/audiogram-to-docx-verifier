import ctypes
import json
import sys
import time
import wave
from pathlib import Path

from faster_whisper import WhisperModel

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def set_wake_lock(enable: bool):
    if sys.platform != "win32":
        return
    flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
    ctypes.windll.kernel32.SetThreadExecutionState(flags)


def fmt_ts(sec: float) -> str:
    sec = max(0, int(round(sec)))
    m, s = divmod(sec, 60)
    return f"{m:02d}:{s:02d}"


def wav_duration_sec(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def main():
    video_path = Path(sys.argv[1])
    compute_type = sys.argv[2] if len(sys.argv) > 2 else "int8_float32"
    cpu_threads = int(sys.argv[3]) if len(sys.argv) > 3 else 9

    work_dir = video_path.parent.parent / "Work" / video_path.stem
    wav_path = work_dir / "audio_16k_norm.wav"
    out_json = work_dir / "transcript_words.json"
    partial_jsonl = work_dir / "transcript_segments.jsonl"

    if not wav_path.exists():
        print(f"ERROR: Missing {wav_path}. Run stage1_extract.py first.")
        sys.exit(1)

    total_dur = wav_duration_sec(wav_path)
    print(f"[Stage 2] Audio: {wav_path.name} ({fmt_ts(total_dur)} / {total_dur:.1f}s)")
    print(f"[Stage 2] Loading faster-whisper 'large-v3' (compute_type={compute_type}, cpu_threads={cpu_threads})...")

    set_wake_lock(True)
    t_load = time.time()
    try:
        model = WhisperModel(
            "large-v3",
            device="cpu",
            compute_type=compute_type,
            cpu_threads=cpu_threads,
        )
        print(f"[Stage 2] Model loaded in {time.time() - t_load:.1f}s. Starting transcription...")

        t0 = time.time()
        segments_gen, info = model.transcribe(
            str(wav_path),
            language="en",
            task="transcribe",
            initial_prompt="Welcome. Every sentence in this transcript is clearly capitalized and punctuated with periods, commas, and question marks.",
            beam_size=5,
            best_of=5,
            patience=2.0,
            temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            condition_on_previous_text=False,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={
                "min_silence_duration_ms": 350,
                "speech_pad_ms": 400,
            },
            hallucination_silence_threshold=2.0,
        )

        segments_out = []
        total_words = 0
        low_conf_words = 0

        with partial_jsonl.open("w", encoding="utf-8") as pf:
            for seg_idx, seg in enumerate(segments_gen, start=1):
                words_list = []
                if seg.words:
                    for w in seg.words:
                        prob = float(w.probability)
                        if prob < 0.55:
                            low_conf_words += 1
                        words_list.append({
                            "word": w.word,
                            "start": round(float(w.start), 3),
                            "end": round(float(w.end), 3),
                            "prob": round(prob, 4),
                        })
                total_words += len(words_list)

                rec = {
                    "id": seg_idx,
                    "start": round(float(seg.start), 3),
                    "end": round(float(seg.end), 3),
                    "text": seg.text.strip(),
                    "avg_logprob": round(float(seg.avg_logprob), 4),
                    "no_speech_prob": round(float(seg.no_speech_prob), 4),
                    "compression_ratio": round(float(seg.compression_ratio), 4),
                    "words": words_list,
                }
                segments_out.append(rec)
                pf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                pf.flush()

                if seg_idx % 10 == 0:
                    elapsed = time.time() - t0
                    pct = min(100.0, (seg.end / total_dur) * 100.0) if total_dur > 0 else 0.0
                    eta = (elapsed / (pct / 100.0) - elapsed) if pct > 0.5 else 0.0
                    print(
                        f"  [{fmt_ts(seg.end)} / {fmt_ts(total_dur)}] {pct:5.1f}% | "
                        f"segs={seg_idx} words={total_words} | "
                        f"elapsed={fmt_ts(elapsed)} ETA~{fmt_ts(eta)}",
                        flush=True,
                    )

        payload = {
            "model": "large-v3",
            "compute_type": compute_type,
            "duration_sec": round(total_dur, 3),
            "language": info.language,
            "language_probability": round(float(info.language_probability), 4),
            "segment_count": len(segments_out),
            "word_count": total_words,
            "low_conf_word_count": low_conf_words,
            "segments": segments_out,
        }
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        total_elapsed = time.time() - t0
        print(f"[Stage 2] DONE in {fmt_ts(total_elapsed)}!")
        print(f"[Stage 2] Saved: {out_json}")
        print(f"[Stage 2] Segments: {len(segments_out)} | Words: {total_words} | Low-conf (<0.55): {low_conf_words}")
    finally:
        set_wake_lock(False)


if __name__ == "__main__":
    main()
