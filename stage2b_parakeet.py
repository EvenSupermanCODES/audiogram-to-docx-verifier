import ctypes
import difflib
import json
import re
import sys
import time
import wave
from pathlib import Path

import numpy as np
import onnx_asr

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001

FILLERS = {"uh", "um", "uhh", "umm", "hm", "hmm", "mm", "mhm", "ah", "oh"}
NORMALIZE_MAP = {
    "gonna": "going to", "wanna": "want to", "gotta": "got to",
    "kinda": "kind of", "sorta": "sort of", "outta": "out of",
    "tryna": "trying to", "cause": "because", "cuz": "because",
    "ya": "you", "yea": "yeah", "yep": "yeah", "ok": "okay",
    "dont": "do not", "doesnt": "does not", "didnt": "did not",
    "cant": "can not", "cannot": "can not", "wont": "will not",
    "isnt": "is not", "arent": "are not", "wasnt": "was not",
    "werent": "were not", "havent": "have not", "hasnt": "has not",
    "hadnt": "had not", "wouldnt": "would not", "couldnt": "could not",
    "shouldnt": "should not", "im": "i am", "ive": "i have",
    "id": "i would", "ill": "i will", "youre": "you are",
    "youve": "you have", "youll": "you will", "shes": "she is",
    "hes": "he is", "its": "it is", "thats": "that is",
    "theres": "there is", "theyre": "they are", "weve": "we have",
    "were": "we are", "whats": "what is", "whos": "who is",
    "lets": "let us",
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
    "10": "ten", "11": "eleven", "12": "twelve", "13": "thirteen",
    "14": "fourteen", "15": "fifteen", "16": "sixteen", "17": "seventeen",
    "18": "eighteen", "19": "nineteen", "20": "twenty", "50": "fifty",
}


def set_wake_lock(enable: bool):
    if sys.platform != "win32":
        return
    flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
    ctypes.windll.kernel32.SetThreadExecutionState(flags)


def fmt_ts(sec: float) -> str:
    sec = max(0, int(round(sec)))
    m, s = divmod(sec, 60)
    return f"{m:02d}:{s:02d}"


def find_local_parakeet_snapshot() -> str | None:
    snap_root = Path.home() / ".cache" / "huggingface" / "hub" / "models--istupakov--parakeet-tdt-0.6b-v2-onnx" / "snapshots"
    if not snap_root.exists():
        return None
    snaps = sorted([p for p in snap_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True)
    for s in snaps:
        if (s / "encoder-model.onnx").exists():
            return str(s)
    return None


def load_wav_float32(wav_path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return audio, sr


def norm_tokens(text: str) -> list[str]:
    cleaned = text.lower().replace("\u2019", "'").replace("'", "")
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", cleaned)
    out = []
    for tok in cleaned.split():
        if tok in FILLERS:
            continue
        out.extend(NORMALIZE_MAP.get(tok, tok).split())
    return out


def compute_diffs(whisper_text: str, parakeet_text: str) -> list[dict]:
    w_toks = norm_tokens(whisper_text)
    p_toks = norm_tokens(parakeet_text)
    sm = difflib.SequenceMatcher(None, w_toks, p_toks)
    diffs = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        w_span = " ".join(w_toks[i1:i2])
        p_span = " ".join(p_toks[j1:j2])
        if w_span or p_span:
            diffs.append({"op": tag, "whisper": w_span, "parakeet": p_span})
    return diffs


def split_long_segment(seg: dict, max_sec: float = 22.0) -> list[tuple[float, float]]:
    if (seg["end"] - seg["start"]) <= max_sec or not seg.get("words"):
        return [(seg["start"], seg["end"])]
    chunks = []
    chunk_start = seg["start"]
    last_end = seg["start"]
    for w in seg["words"]:
        if (w["end"] - chunk_start) > max_sec and last_end > chunk_start:
            chunks.append((chunk_start, last_end))
            chunk_start = w["start"]
        last_end = w["end"]
    if seg["end"] > chunk_start:
        chunks.append((chunk_start, seg["end"]))
    return chunks or [(seg["start"], seg["end"])]


def main():
    video_path = Path(sys.argv[1])
    work_dir = video_path.parent.parent / "Work" / video_path.stem
    wav_path = work_dir / "audio_16k_norm.wav"
    whisper_json = work_dir / "transcript_words.json"
    out_json = work_dir / "parakeet_recheck.json"
    partial_jsonl = work_dir / "parakeet_recheck.jsonl"

    if not wav_path.exists() or not whisper_json.exists():
        print("ERROR: Missing audio_16k_norm.wav or transcript_words.json.")
        sys.exit(1)

    print("[Stage 2.5] Loading audio WAV and Whisper segments...")
    audio, sr = load_wav_float32(wav_path)
    total_samples = len(audio)
    segments = json.loads(whisper_json.read_text(encoding="utf-8-sig"))["segments"]

    local_snap = find_local_parakeet_snapshot()
    print(f"[Stage 2.5] Loading 'nemo-parakeet-tdt-0.6b-v2' (FP32) from: {local_snap or 'HF cache'}...")

    set_wake_lock(True)
    t_load = time.time()
    try:
        if local_snap:
            model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v2", path=local_snap)
        else:
            model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v2")
        print(f"[Stage 2.5] Model loaded in {time.time() - t_load:.1f}s. Rechecking {len(segments)} segments...")

        t0 = time.time()
        recheck_rows = []
        flagged_segments = 0
        total_diff_ops = 0

        with partial_jsonl.open("w", encoding="utf-8") as pf:
            for idx, seg in enumerate(segments):
                prev_end = segments[idx - 1]["end"] if idx > 0 else 0.0
                next_start = segments[idx + 1]["start"] if idx + 1 < len(segments) else (total_samples / sr)

                p_parts = []
                for s_t, e_t in split_long_segment(seg, max_sec=22.0):
                    pad_start = max(prev_end, s_t - 0.05) if s_t == seg["start"] else s_t
                    pad_end = min(next_start, e_t + 0.05) if e_t == seg["end"] else e_t
                    s_idx = max(0, int(round(pad_start * sr)))
                    e_idx = min(total_samples, int(round(pad_end * sr)))
                    chunk = audio[s_idx:e_idx]
                    if len(chunk) < int(0.15 * sr):
                        chunk = np.pad(chunk, (0, int(0.2 * sr) - len(chunk)))
                    res = model.recognize(chunk, sample_rate=sr)
                    txt = res if isinstance(res, str) else " ".join(str(x) for x in res)
                    if txt.strip():
                        p_parts.append(txt.strip())

                p_text = " ".join(p_parts).strip()
                diffs = compute_diffs(seg["text"], p_text)
                if diffs:
                    flagged_segments += 1
                    total_diff_ops += len(diffs)

                rec = {
                    "id": seg["id"],
                    "start": seg["start"],
                    "end": seg["end"],
                    "timestamp": fmt_ts(seg["start"]),
                    "whisper_text": seg["text"],
                    "parakeet_text": p_text,
                    "has_diff": bool(diffs),
                    "diffs": diffs,
                }
                recheck_rows.append(rec)
                pf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                pf.flush()

                done = idx + 1
                if done % 25 == 0 or done == len(segments):
                    elapsed = time.time() - t0
                    pct = (done / len(segments)) * 100.0
                    eta = (elapsed / (done / len(segments)) - elapsed) if done > 0 else 0.0
                    print(
                        f"  [{done:3d} / {len(segments)}] {pct:5.1f}% | "
                        f"flagged_segs={flagged_segments} diff_ops={total_diff_ops} | "
                        f"elapsed={fmt_ts(elapsed)} ETA~{fmt_ts(eta)}",
                        flush=True,
                    )

        payload = {
            "recheck_model": "nemo-parakeet-tdt-0.6b-v2",
            "quantization": "fp32",
            "segment_count": len(recheck_rows),
            "flagged_segment_count": flagged_segments,
            "total_diff_ops": total_diff_ops,
            "segments": recheck_rows,
        }
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        total_elapsed = time.time() - t0
        print(f"[Stage 2.5] DONE in {fmt_ts(total_elapsed)}!")
        print(f"[Stage 2.5] Saved: {out_json}")
        print(f"[Stage 2.5] Flagged segments: {flagged_segments}/{len(recheck_rows)} | Total diff spans: {total_diff_ops}")
    finally:
        set_wake_lock(False)


if __name__ == "__main__":
    main()
