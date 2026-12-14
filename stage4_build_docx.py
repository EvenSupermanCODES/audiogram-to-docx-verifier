import difflib
from datetime import datetime
import json
import re
import sys
from pathlib import Path

from docx import Document
from docx.shared import Pt

ABBREV_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|Ph\.D|U\.S|U\.K)\.$", re.IGNORECASE)


def cap_first_alpha(tok: str) -> str:
    for idx, ch in enumerate(tok):
        if ch.isalpha():
            return tok[:idx] + ch.upper() + tok[idx + 1 :]
    return tok


def split_into_sentences(tokens: list[dict]) -> list[dict]:
    sentences = []
    buf = []
    lead_gap = 0.0
    for tok in tokens:
        w = tok["text"].strip()
        if not w:
            continue
        if not buf:
            lead_gap = tok["gap"]
            w = cap_first_alpha(w)
        buf.append(w)
        if w.endswith((".", "?", "!")) and not ABBREV_RE.search(w):
            sentences.append({"text": " ".join(buf), "lead_gap": lead_gap, "word_count": len(buf)})
            buf = []
    if buf:
        sentences.append({"text": " ".join(buf), "lead_gap": lead_gap, "word_count": len(buf)})
    return sentences


def group_paragraphs(sentences: list[dict], target_min_words: int = 60, target_max_words: int = 110, pause_break: float = 1.25) -> list[str]:
    paragraphs = []
    cur_sents = []
    cur_words = 0

    for sent in sentences:
        if cur_sents and sent["lead_gap"] >= pause_break and cur_words >= 20:
            paragraphs.append(" ".join(cur_sents))
            cur_sents = []
            cur_words = 0

        cur_sents.append(sent["text"])
        cur_words += sent["word_count"]

        if (len(cur_sents) >= 4 and cur_words >= target_min_words) or cur_words >= target_max_words or len(cur_sents) >= 5:
            paragraphs.append(" ".join(cur_sents))
            cur_sents = []
            cur_words = 0

    if cur_sents:
        if paragraphs and cur_words < 18 and len(paragraphs[-1].split()) < 90:
            paragraphs[-1] = paragraphs[-1] + " " + " ".join(cur_sents)
        else:
            paragraphs.append(" ".join(cur_sents))
    return paragraphs


def map_cut_in_edited_segment(orig_words: list[str], edited_words: list[str], orig_cut: int) -> int:
    if orig_cut <= 0:
        return 0
    if orig_cut >= len(orig_words):
        return len(edited_words)
    sm = difflib.SequenceMatcher(None, [w.lower() for w in orig_words], [w.lower() for w in edited_words])
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if i1 <= orig_cut <= i2:
            if tag == "equal":
                return j1 + (orig_cut - i1)
            ratio = (orig_cut - i1) / max(1, (i2 - i1))
            return int(round(j1 + ratio * (j2 - j1)))
    return min(len(edited_words), orig_cut)


def main():
    video_path = Path(sys.argv[1])
    work_dir = video_path.parent.parent / "Work" / video_path.stem
    out_dir = video_path.parent.parent / "Output"
    out_dir.mkdir(parents=True, exist_ok=True)

    pnc_path = work_dir / "transcript_words_pnc.json"
    src_transcript = pnc_path if pnc_path.exists() else (work_dir / "transcript_words.json")
    w_data = json.loads(src_transcript.read_text(encoding="utf-8-sig"))
    manifest = json.loads((work_dir / "manifest.json").read_text(encoding="utf-8-sig"))

    edits_path = work_dir / "edits.json"
    edits = json.loads(edits_path.read_text(encoding="utf-8-sig")) if edits_path.exists() else {}
    heading_edits = edits.get("heading_edits", {})
    segment_edits = edits.get("segment_edits", {})

    seg_word_lists = {}
    flat_words = []
    prev_end = 0.0
    for seg in w_data["segments"]:
        s_words = [w["word"].strip() for w in seg.get("words", []) if w["word"].strip()]
        seg_word_lists[seg["id"]] = s_words
        for local_i, w in enumerate(seg.get("words", [])):
            txt = w["word"].strip()
            if not txt:
                continue
            gap = max(0.0, float(w["start"]) - prev_end) if flat_words else 0.0
            flat_words.append({
                "seg_id": seg["id"],
                "local_idx": local_i,
                "text": txt,
                "gap": gap,
            })
            prev_end = float(w["end"])

    n_words = len(flat_words)

    resolved_headings = []
    for h in manifest["headings"]:
        ed = heading_edits.get(str(h["index"]), {})
        title = ed.get("heading", h["heading"])
        split_idx = int(h["split_word_idx"]) + int(ed.get("word_offset", 0))
        split_idx = max(0, min(n_words - 1, split_idx))
        resolved_headings.append({"index": h["index"], "heading": title, "split_idx": split_idx})

    for i in range(1, len(resolved_headings)):
        if resolved_headings[i]["split_idx"] <= resolved_headings[i - 1]["split_idx"]:
            resolved_headings[i]["split_idx"] = min(n_words - 1, resolved_headings[i - 1]["split_idx"] + 1)

    doc = Document()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)

    doc.add_heading(manifest["video_title"], level=1)

    total_paras = 0

    for sec_i, h in enumerate(resolved_headings):
        w_start = h["split_idx"]
        w_end = resolved_headings[sec_i + 1]["split_idx"] if sec_i + 1 < len(resolved_headings) else n_words

        sec_tokens = []
        i = w_start
        while i < w_end:
            seg_id = flat_words[i]["seg_id"]
            j = i
            while j < w_end and flat_words[j]["seg_id"] == seg_id:
                j += 1

            seg_key = str(seg_id)
            if seg_key in segment_edits:
                orig_seg = seg_word_lists[seg_id]
                edited_seg = segment_edits[seg_key].split()
                orig_local_start = flat_words[i]["local_idx"]
                orig_local_end = flat_words[j - 1]["local_idx"] + 1
                if orig_local_start == 0 and orig_local_end >= len(orig_seg):
                    chosen = edited_seg
                else:
                    c1 = map_cut_in_edited_segment(orig_seg, edited_seg, orig_local_start)
                    c2 = map_cut_in_edited_segment(orig_seg, edited_seg, orig_local_end)
                    chosen = edited_seg[c1:c2]
                for k, tok_txt in enumerate(chosen):
                    sec_tokens.append({"text": tok_txt, "gap": flat_words[i]["gap"] if k == 0 else 0.0})
            else:
                for k in range(i, j):
                    sec_tokens.append({"text": flat_words[k]["text"], "gap": flat_words[k]["gap"]})
            i = j

        if sec_tokens:
            sec_tokens[0]["text"] = cap_first_alpha(sec_tokens[0]["text"])

        h_para = doc.add_heading(h["heading"], level=2)
        h_para.paragraph_format.space_before = Pt(14)
        h_para.paragraph_format.space_after = Pt(4)

        sentences = split_into_sentences(sec_tokens)
        paragraphs = group_paragraphs(sentences)
        for p_txt in paragraphs:
            p = doc.add_paragraph(p_txt)
            p.paragraph_format.space_after = Pt(6)
            total_paras += 1

    out_docx = out_dir / f"{manifest['video_title']}.docx"
    try:
        doc.save(str(out_docx))
    except PermissionError:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        fallback = out_dir / f"{manifest['video_title']}_{stamp}.docx"
        doc.save(str(fallback))
        print(f"[Stage 4] WARNING: '{out_docx.name}' is locked (likely open in Word). Saved fallback instead: {fallback.name}")
        out_docx = fallback
    edits_note = f" (applied {len(heading_edits)} heading edits, {len(segment_edits)} segment edits)" if edits_path.exists() else " (PnC restored — no edits.json yet)"
    print(f"[Stage 4] Saved: {out_docx}{edits_note}")
    print(f"[Stage 4] Sections: {len(resolved_headings)} | Paragraphs: {total_paras}")


if __name__ == "__main__":
    main()
