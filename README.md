# Audiogram-to-DOCX Verifier

An offline, multi-stage Python pipeline that converts chaptered audiograms and videos into structured `.docx` documents -- combining **dual-model ASR cross-checking** (`faster-whisper` + `parakeet-tdt-0.6b-v2` on ONNX Runtime), **OpenCV/RapidOCR visual heading alignment**, and a **local audio-diff review dashboard** to catch silent transcription errors before publishing.

---

## 1. Problem, Purpose & Measured Result

Single-model local speech-to-text (such as Whisper alone) produces fluent transcripts that quietly hide high-impact mistakes: dropped negations (*"do not cache"* -> *"cache"*), misheard technical terms, and broken sentence boundaries. Manually re-listening to a 50-minute video to verify every word defeats the purpose of automation.

This pipeline reframes transcription as a **verification workflow**: extract on-screen chapters via computer vision, run two independent ASR architectures over normalized audio, filter out harmless formatting noise, and surface only high-risk disagreements alongside sliced audio clips for rapid human sign-off.

### Measured Benchmark (50-Minute 720p Chaptered Video | Ryzen 5 CPU | 12 GB RAM)

| Metric | Measured Result |
|---|---|
| Input Video | 50:04 (720x720, 30 fps) -> 91.7 MB 16 kHz mono normalized WAV |
| Visual Chapters Extracted (Stage 1) | 50 headings detected & audited via `headings_sheet.png` |
| Primary ASR Output (Stage 2) | 592 segments / 10,409 words in 52:09 (`faster-whisper large-v3`, `int8_float32`) |
| Dual-ASR Diff Triage (Stage 2.5 + 3) | 482 raw diffs -> 213 Priority A diffs -> **59 high-risk items** (**~88% reduction from raw diffs**) |
| Final Output (Stage 4) | 50 chaptered sections, 163 formatted paragraphs in `.docx` |

![Local Audio-Diff Review Dashboard](docs/review_dashboard.png)

---

## 2. System Architecture

```text
Input Video (Inbox/<video>.mp4)
  |
  +--> [Stage 0] FFmpeg Audio Prep --> 16 kHz mono normalized WAV (dynaudnorm)
  |
  +--> [Stage 1] Visual Heading Extraction (OpenCV + RapidOCR)
  |      - 5 fps brightness ROI scan + absdiff back-to-back cut detection
  |      - Laplacian sharpness ranking -> top-3 frame majority-vote OCR
  |      - Outputs: headings_raw.json + headings_sheet.png audit strip
  |
  +--> [Stage 2] Primary ASR (faster-whisper large-v3 | CPU int8_float32)
  |      - Silero VAD + hallucination silence threshold + word timestamps
  |      - Streaming JSONL logs + Windows sleep wake-lock
  |
  +--> [Stage 2.5] Independent Cross-Check (Parakeet TDT 0.6B v2 | ONNX Runtime)
  |      - Word-boundary 22s chunking with 50ms context padding
  |      - Token normalization + SequenceMatcher diff extraction
  |
  +--> [Stage 2c] Punctuation & Casing (PnC) Projection
  |      - Projects Parakeet interior punctuation & acronyms onto Whisper words
  |      - Acoustic-pause guards (>=0.35s / >=0.85s) prevent clipped periods
  |
  +--> [Stage 3] Multi-Signal Alignment & Audit UI
  |      - Aligns visual heading cuts to spoken words (pause + punctuation + OCR anchor)
  |      - Triages diffs into Priority A (negation flips, low-conf spans) vs. filtered noise
  |      - Slices WAV review clips + generates standalone review.html
  |
  +--> [Stage 4] Structured DOCX Assembly (python-docx)
         - Re-maps chapter split offsets across human-edited segments via difflib
         - Pause-aware paragraph grouping + lock-safe fallback save -> Output/<video>.docx
```

---

## 3. Quick Start

### Prerequisites
* Python 3.10+ (tested on Python 3.12.8)
* [FFmpeg](https://ffmpeg.org/) installed and available on `PATH`

### Install
```bash
git clone https://github.com/EvenSupermanCODES/audiogram-to-docx-verifier.git
cd audiogram-to-docx-verifier
pip install -r requirements.txt
```

### Usage
Place an input `.mp4` inside an `Inbox/` directory at the repository root:

```bash
# 1. Verify heading/anchor bounding boxes (2-second check -> Work/<video>/roi_preview.png)
python pipeline.py Inbox/sample.mp4 --preview-roi

# 2. Run the full verification pipeline (automatically skips cached stages)
python pipeline.py Inbox/sample.mp4

# 3. After reviewing Work/<video>/review.html and clicking "Download edits.json", rebuild .docx
python pipeline.py Inbox/sample.mp4 --rebuild
```

Useful CLI flags: `--profile <name>` (custom ROI profile in `profiles.json`), `--skip-recheck` (Whisper-only fast mode), `--threads <N>`, `--compute-type <type>`, `--force` (ignore cache).

---

## 4. Core Engineering Techniques

* **Anti-Blur Multi-Frame OCR Voting (`stage1_extract.py`):** Rather than running OCR on a single frame per heading cut, the scanner detects back-to-back transitions via `cv2.absdiff`, ranks candidate frames by `bright_pixels + 0.5 * Laplacian_variance` to skip fade-ins, upscales 3x with border padding, and takes a 3-frame majority vote while reading a second `anchor_roi` caption box.
* **Cross-Model PnC Projection (`stage2c_restore_pnc.py`):** Disabling `condition_on_previous_text` in Whisper stops long-audio hallucination loops but weakens punctuation. Stage 2c aligns Parakeet's high-precision interior punctuation and acronyms onto Whisper's word-level timestamps using `difflib.SequenceMatcher`, guarding right-edge periods with a `>= 0.35s` acoustic-pause check.
* **Multi-Signal Heading Alignment (`stage3_align_and_audit.py`):** Maps each visual heading timestamp onto the exact spoken word inside a `[-4.0s, +5.5s]` search window by weighting acoustic pause length, segment boundaries, terminal punctuation, OCR anchor text similarity, and timestamp drift.
* **Risk-Tiered Diff Triage (`stage3_align_and_audit.py`):** Normalizes contractions, fillers, number words, stutters, and 1-3 token slice-edge bleeds so reviewers see only substantive errors (`negation_flip`, `low_conf_match` below 0.55 probability, and meaningful interior edits).
* **Edit-Resilient Split Remapping (`stage4_build_docx.py`):** When a chapter boundary lands inside a human-edited segment, `map_cut_in_edited_segment()` uses `difflib` opcodes to map the original word offset cleanly into the edited text before grouping paragraphs by word budget (`60-110`) and pause length (`>= 1.25s`).

---

## 5. Bottlenecks & How They Were Navigated

* **12 GB Shared-RAM Ceiling on CPU:** Loading OpenCV/RapidOCR, Whisper `large-v3`, and ONNX Parakeet in one Python process creates heavy memory pressure. **Navigation:** `pipeline.py` orchestrates each stage via isolated `subprocess.run()` calls so the OS reclaims model memory between stages, paired with JSON stage caching so reruns skip completed work.
* **81% Raw Dual-ASR False-Positive Rate:** Naively diffing Whisper against Parakeet flagged 482 of 592 segments (mostly *"gonna"* vs *"going to"*, filler words, and boundary clipping). **Navigation:** A domain-agnostic token normalizer and edge-bleed filter narrowed review volume to 59 high-risk diffs without hiding negation flips.
* **Hugging Face Xet Download Stalls & Network Flakiness:** Large model pulls (~1.7 GB Whisper weights) stalled mid-transfer under default hub settings. **Navigation:** Disabled Xet (`HF_HUB_DISABLE_XET=1`), extended timeouts, and added automatic local snapshot inspection that forces `HF_HUB_OFFLINE=1` once weights are cached.
* **Long-Run OS Interruptions & Windows File Locks:** A 50-minute CPU transcription can pause on laptop sleep, and rebuilding a `.docx` while open in Word crashes Stage 4. **Navigation:** Added Win32 `SetThreadExecutionState` wake-locks in Stages 2/2.5, streaming `flush()` JSONL logging, `utf-8-sig` decoding for BOM-prefixed JSONs, and a `PermissionError` timestamped fallback save in Stage 4.

---

## 6. Tools & Exact Tested Environment

| Component | Exact Tested Version | Role in Pipeline |
|---|---|---|
| OS & Hardware | Windows 11 / AMD Ryzen 5 5600H / 12 GB RAM (CPU-only) | Local offline execution target |
| Python | 3.12.8 (Miniconda) | Core pipeline orchestration & processing |
| FFmpeg | 9.0.2 | 16 kHz mono extraction & `dynaudnorm` audio normalization |
| `faster-whisper` | 1.2.1 | Primary ASR (`large-v3`, `int8_float32`, Silero VAD) |
| `onnx-asr` / `onnxruntime` | 0.12.0 / 1.31.1 | Independent cross-check (`parakeet-tdt-0.6b-v2` FP32 ONNX) |
| `opencv-python-headless` | 5.1.0.95 | ROI brightness scanning, `absdiff` transitions, Laplacian sharpness |
| `rapidocr` | 3.10.0 | Lightweight ONNX OCR for chapter headings & anchor text |
| `python-docx` | 1.1.2 | Styled `.docx` document assembly |
| `numpy` | 2.5.4 | Frame masking & float32 PCM audio slicing |

---

## 7. Intentional Tradeoffs & Known Limitations

* **CPU-First Latency vs. Zero Cloud Cost:** Running `large-v3` on CPU runs roughly ~1x real-time (~52 min for a 50-min video), traded intentionally for zero API fees, full offline privacy, and zero GPU hardware dependency.
* **Filesystem Convention over Database State:** Stage outputs (`Work/<video>/`) and deliverables (`Output/<video>.docx`) resolve relative to `Inbox/<video>.mp4`. Easy to inspect as plain JSON/JSONL, but assumes input files live inside a parent directory alongside `Work/` and `Output/`.
* **Static ROI Profiles over Layout Detection:** Bounding boxes are configured via normalized coordinates in `profiles.json` -- predictable and fast for consistent formats, while new video layouts require updating `profiles.json` and checking via `--preview-roi`.
* **Zero-Server HTML Export Loop:** To avoid running a background web server just for review, `review.html` persists edits in `localStorage` and exports `edits.json` to `~/Downloads`, which `--rebuild` auto-imports. *(Note: `review.html` is intended for local single-user use and does not sanitize untrusted transcript strings for multi-user web hosting.)*
* **No Mid-Stage Resume Yet:** `transcript_segments.jsonl` streams progress to disk for crash visibility, but re-running Stage 2 currently restarts from segment 1 rather than resuming from the last written line.

---

## 8. Future Plans & Next Explorations

* **Automated Unit Tests (`pytest`):** Add deterministic test coverage for `classify_segment_diffs()`, Stage 2c PnC pause guards, and `map_cut_in_edited_segment()` without requiring model downloads.
* **Shared Text-Normalization Module:** Consolidate duplicated `NORMALIZE_MAP` and `FILLERS` constants from Stages 2b and 3 into a shared utility module.
* **Optional FastAPI + Docker Wrapper:** Serve `review.html` over a lightweight FastAPI backend so human edits persist directly to `Work/<video>/edits.json` and trigger `--rebuild` in one click.
* **Explicit CLI Paths & GPU Providers:** Replace the `Inbox/` relative path convention with `--work-dir` / `--output-dir` flags and add optional CUDA / DirectML execution providers for ONNX Runtime and `faster-whisper`.

---

## Contributing & License

Released under the [MIT License](LICENSE). Feel free to fork it, adapt `profiles.json` for your own video layouts, or open an issue/PR if you spot a cleaner way to handle an edge case. If you build something cool with it, keeping the credit line is always appreciated -- or better yet, tinker around and share what you come up with.

Code on.
