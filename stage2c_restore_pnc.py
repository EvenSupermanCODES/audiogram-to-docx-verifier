import difflib
import json
import re
import sys
from pathlib import Path

ABBREV_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|Ph\.D|U\.S|U\.K)\.$", re.IGNORECASE)
I_FIX_RE = re.compile(r"^(i)(['\u2019](?:m|ve|ll|d))?([.,?!]*)$")


def match_key(tok: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", tok.lower())


def split_trailing_punct(tok: str) -> tuple[str, str]:
    m = re.match(r"^(.*?)([.,?!]+)$", tok)
    if m:
        return m.group(1), m.group(2)
    return tok, ""


def cap_first_alpha(tok: str) -> str:
    for idx, ch in enumerate(tok):
        if ch.isalpha():
            return tok[:idx] + ch.upper() + tok[idx + 1 :]
    return tok


def fix_pronoun_i(tok: str) -> str:
    m = I_FIX_RE.match(tok)
    if not m:
        return tok
    return "I" + (m.group(2) or "") + (m.group(3) or "")


def main():
    video_path = Path(sys.argv[1])
    work_dir = video_path.parent.parent / "Work" / video_path.stem

    w_data = json.loads((work_dir / "transcript_words.json").read_text(encoding="utf-8-sig"))
    p_data = json.loads((work_dir / "parakeet_recheck.json").read_text(encoding="utf-8-sig"))
    p_by_id = {s["id"]: s["parakeet_text"] for s in p_data["segments"]}

    segments = w_data["segments"]
    projected_punct = 0
    projected_caps = 0

    # Pass 1: Project Parakeet interior punctuation & casing onto Whisper words
    for s_idx, seg in enumerate(segments):
        w_words = seg.get("words", [])
        if not w_words:
            continue

        p_text = p_by_id.get(seg["id"], "").strip()
        p_toks = p_text.split() if p_text else []

        next_gap = (
            max(0.0, float(segments[s_idx + 1]["start"]) - float(seg["end"]))
            if s_idx + 1 < len(segments)
            else 5.0
        )

        w_keys = [match_key(w["word"]) for w in w_words]
        p_keys = [match_key(t) for t in p_toks]

        if p_keys:
            sm = difflib.SequenceMatcher(None, w_keys, p_keys)
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag != "equal":
                    continue
                for offset in range(i2 - i1):
                    wi = i1 + offset
                    pj = j1 + offset
                    if not w_keys[wi]:
                        continue

                    w_raw = w_words[wi]["word"].strip()
                    p_raw = p_toks[pj].strip()
                    w_core, w_punct = split_trailing_punct(w_raw)
                    p_core, p_punct = split_trailing_punct(p_raw)

                    # 1. Casing transfer (skip Parakeet's automatic chunk-start cap at pj==0; handled in Pass 2)
                    new_core = w_core
                    if pj > 0 and p_core:
                        if p_core.isupper() and len(p_core) >= 2 and p_core.isalpha():
                            # Acronyms like API, SQL, OK
                            if new_core != p_core:
                                new_core = p_core
                                projected_caps += 1
                        elif any(c.isupper() for c in p_core):
                            # Proper nouns / sentence starts inside the segment
                            if p_core[0].isupper() and new_core and new_core[0].islower():
                                new_core = cap_first_alpha(new_core)
                                projected_caps += 1
                            elif len(p_core) == len(new_core) and p_core.lower() == new_core.lower():
                                new_core = p_core
                                projected_caps += 1

                    # 2. Trailing punctuation transfer (guard against Parakeet's clipped right-edge period)
                    new_punct = w_punct
                    if not w_punct and p_punct:
                        last_char = p_punct[-1]
                        is_p_last = (pj == len(p_toks) - 1)
                        is_w_last = (wi == len(w_words) - 1)
                        if not is_p_last:
                            # Interior punctuation from Parakeet is high-precision
                            new_punct = last_char
                            projected_punct += 1
                        elif is_w_last:
                            # Right edge: keep ?/! always, keep . only on an actual pause >= 0.35s
                            if last_char in ("?", "!") or (last_char == "." and next_gap >= 0.35):
                                new_punct = last_char
                                projected_punct += 1

                    w_words[wi]["word"] = " " + fix_pronoun_i(new_core + new_punct)

    # Pass 2: Global pronoun-I fix, acoustic-pause sentence breaks, and sentence-start capitalization
    flat_refs = []
    for seg in segments:
        for w in seg.get("words", []):
            flat_refs.append(w)

    pause_periods = 0
    for idx, w in enumerate(flat_refs):
        txt = fix_pronoun_i(w["word"].strip())
        if idx + 1 < len(flat_refs):
            gap_after = max(0.0, float(flat_refs[idx + 1]["start"]) - float(w["end"]))
            if gap_after >= 0.85 and not txt.endswith((".", "?", "!", ",")):
                txt = txt + "."
                pause_periods += 1
        w["word"] = " " + txt

    # Capitalize start of transcript and word immediately following any terminal punctuation
    need_cap = True
    for w in flat_refs:
        txt = w["word"].strip()
        if not txt:
            continue
        if need_cap:
            txt = cap_first_alpha(txt)
            need_cap = False
        w["word"] = " " + txt
        if txt.endswith((".", "?", "!")) and not ABBREV_RE.search(txt):
            need_cap = True

    # Rebuild each segment's text field from its restored words
    punct_segs = 0
    caps_segs = 0
    for seg in segments:
        seg["text"] = " ".join(w["word"].strip() for w in seg.get("words", []) if w["word"].strip())
        if re.search(r"[.?!]", seg["text"]):
            punct_segs += 1
        if re.search(r"[A-Z]", seg["text"]):
            caps_segs += 1

    out_path = work_dir / "transcript_words_pnc.json"
    out_path.write_text(json.dumps(w_data, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[Stage 2c] Saved: {out_path}")
    print(f"[Stage 2c] Restored PnC: punct_segs={punct_segs}/{len(segments)} | caps_segs={caps_segs}/{len(segments)}")
    print(f"[Stage 2c] Projected: +{projected_punct} punct, +{projected_caps} caps, +{pause_periods} pause periods")
    print("[Stage 2c] Sample restored segments:")
    for idx in [0, 5, 250, 450]:
        if idx < len(segments):
            print(f"  Seg #{segments[idx]['id']}: {segments[idx]['text'][:140]}")


if __name__ == "__main__":
    main()
