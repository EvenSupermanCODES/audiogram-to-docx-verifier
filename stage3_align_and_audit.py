import difflib
import html
import json
import re
import sys
import wave
from pathlib import Path

NEGATIONS = {"no", "not", "never", "none", "nothing", "nobody", "neither", "nor", "without"}
FILLERS = {"uh", "um", "uhh", "umm", "hm", "hmm", "mm", "mhm", "ah", "oh"}
DISCOURSE_NOISE = FILLERS | {
    "a", "an", "the", "and", "or", "but", "so", "like", "just", "well",
    "yeah", "yes", "ok", "okay", "right", "bro", "man", "dude",
    "literally", "basically", "actually", "really"
}
EDGE_STOPWORDS = DISCOURSE_NOISE | {
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
    "is", "are", "was", "were", "be", "been", "to", "of", "in", "on", "at", "for",
    "that", "this", "with", "as", "if", "do", "does", "did", "have", "has", "had"
}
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
HARMLESS_PAIRS = {
    frozenset({"alright", "all right"}), frozenset({"til", "until"}),
    frozenset({"till", "until"}), frozenset({"em", "them"}),
    frozenset({"ok", "okay"}), frozenset({"yeah", "yes"}),
    frozenset({"cuz", "because"}), frozenset({"cos", "because"}),
    frozenset({"goalpost", "goal post"}),
}


def fmt_ts(sec: float) -> str:
    sec = max(0, int(round(sec)))
    m, s = divmod(sec, 60)
    return f"{m:02d}:{s:02d}"


def simple_tokens(text: str) -> list[str]:
    t = text.lower().replace("\u2019", "'").replace("'", "")
    t = re.sub(r"[^a-z0-9\s]+", " ", t)
    return [tok for tok in t.split() if tok]


def norm_tokens_for_diff(text: str) -> list[str]:
    out = []
    for tok in simple_tokens(text):
        if tok in FILLERS:
            continue
        out.extend(NORMALIZE_MAP.get(tok, tok).split())
    return out


def parse_anchor(anchor_text: str) -> tuple[list[str], list[str]]:
    if not anchor_text or not anchor_text.strip():
        return [], []
    m = re.search(r"^(.*?[.!?])\s+([A-Za-z0-9].+)$", anchor_text.strip())
    if m:
        return simple_tokens(m.group(1)), simple_tokens(m.group(2))
    return [], simple_tokens(anchor_text)


def anchor_similarity(anchor_toks: list[str], window_toks: list[str]) -> float:
    if not anchor_toks or not window_toks:
        return 0.0
    n = len(anchor_toks)
    best = 0.0
    max_offset = min(2, max(0, len(window_toks) - 1))
    for off in range(max_offset + 1):
        slice_toks = window_toks[off : off + n + 1]
        if not slice_toks:
            continue
        sm_ratio = difflib.SequenceMatcher(None, anchor_toks, slice_toks[:n]).ratio()
        overlap = len(set(anchor_toks) & set(slice_toks)) / float(len(set(anchor_toks)))
        score = 0.65 * sm_ratio + 0.35 * overlap
        if off > 0:
            score *= (1.0 - 0.08 * off)
        if score > best:
            best = score
    return best


def is_harmless_diff(w_span: str, p_span: str) -> bool:
    ws = w_span.strip().lower()
    ps = p_span.strip().lower()
    if ws == ps or ws.replace(" ", "") == ps.replace(" ", ""):
        return True
    if frozenset({ws, ps}) in HARMLESS_PAIRS:
        return True
    if (ws.endswith("in") and ps == ws + "g") or (ps.endswith("in") and ws == ps + "g"):
        return True
    # Common compound word split (e.g. "the goal post" vs "goalpost")
    w_no_art = re.sub(r"^(?:a|an|the)\s+", "", ws).replace(" ", "")
    p_no_art = re.sub(r"^(?:a|an|the)\s+", "", ps).replace(" ", "")
    if w_no_art and w_no_art == p_no_art:
        return True
    return False


def classify_segment_diffs(seg_whisper: dict, seg_recheck: dict) -> tuple[str, list[dict]]:
    w_toks = norm_tokens_for_diff(seg_whisper.get("text", ""))
    p_toks = norm_tokens_for_diff(seg_recheck.get("parakeet_text", ""))
    if w_toks == p_toks:
        return "none", []

    w_words = seg_whisper.get("words", [])
    low_conf_toks = {
        tok
        for w in w_words
        if w.get("prob", 1.0) < 0.55
        for tok in norm_tokens_for_diff(w.get("word", ""))
    }

    sm = difflib.SequenceMatcher(None, w_toks, p_toks)
    tier1_ops = []

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue

        w_span_toks = w_toks[i1:i2]
        p_span_toks = p_toks[j1:j2]
        ws = " ".join(w_span_toks)
        ps = " ".join(p_span_toks)
        if is_harmless_diff(ws, ps):
            continue

        is_left_edge = (i1 == 0 and j1 == 0)
        is_right_edge = (i2 == len(w_toks) and j2 == len(p_toks))
        is_edge = is_left_edge or is_right_edge

        w_set, p_set = set(w_span_toks), set(p_span_toks)
        touches_low_conf = bool(w_set & low_conf_toks)

        # Filter out Parakeet slice-edge clips/bleeds (1-3 tokens dropped/added right at segment boundary)
        if tag == "delete" and is_edge and len(w_span_toks) <= 3 and not touches_low_conf:
            continue
        if tag == "insert" and is_edge and len(p_span_toks) <= 3:
            continue
        # Filter truncated 1-2 char edge token artifact (e.g., "what" -> "w")
        if tag == "replace" and len(w_span_toks) == 1 and len(p_span_toks) == 1:
            a, b = w_span_toks[0], p_span_toks[0]
            if (len(b) <= 2 and a.startswith(b)) or (len(a) <= 2 and b.startswith(a)):
                continue

        # Filter repeated-word stutter deletions (e.g., "when when it" -> "")
        if tag in ("delete", "insert"):
            toks = w_span_toks if tag == "delete" else p_span_toks
            ref = w_toks if tag == "delete" else p_toks
            if toks and all(t in DISCOURSE_NOISE or ref.count(t) >= 2 for t in toks):
                continue

        # Always Priority A on interior negation flip
        if bool(w_set & NEGATIONS) != bool(p_set & NEGATIONS):
            tier1_ops.append({"op": tag, "whisper": ws, "parakeet": ps, "reason": "negation_flip"})
            continue

        # Always Priority A if touching a low-confidence Whisper word
        if touches_low_conf:
            tier1_ops.append({"op": tag, "whisper": ws, "parakeet": ps, "reason": "low_conf_match"})
            continue

        if tag == "replace":
            if w_span_toks and p_span_toks and all(t in DISCOURSE_NOISE for t in w_span_toks) and all(t in DISCOURSE_NOISE for t in p_span_toks):
                continue
            if len(w_span_toks) == 1 and len(p_span_toks) == 1:
                a, b = w_span_toks[0], p_span_toks[0]
                if (a + "s" == b) or (b + "s" == a) or (a + "ed" == b) or (b + "ed" == a):
                    continue
                if a in EDGE_STOPWORDS and b in EDGE_STOPWORDS:
                    continue
            sim = difflib.SequenceMatcher(None, ws, ps).ratio()
            if sim < 0.78 or len(w_span_toks) >= 2 or len(p_span_toks) >= 2:
                tier1_ops.append({"op": tag, "whisper": ws, "parakeet": ps, "reason": "substantive_replace"})
        else:
            toks = w_span_toks if tag == "delete" else p_span_toks
            non_stop = [t for t in toks if t not in EDGE_STOPWORDS]
            if len(non_stop) >= 1:
                tier1_ops.append({"op": tag, "whisper": ws, "parakeet": ps, "reason": f"interior_{tag}"})

    if tier1_ops:
        return "tier1", tier1_ops
    return "tier2", []


class WavSlicer:
    def __init__(self, wav_path: Path):
        with wave.open(str(wav_path), "rb") as wf:
            self.nchannels = wf.getnchannels()
            self.sampwidth = wf.getsampwidth()
            self.sr = wf.getframerate()
            self.nframes = wf.getnframes()
            self.raw = wf.readframes(self.nframes)
        self.frame_size = self.nchannels * self.sampwidth

    def save_clip(self, start_sec: float, end_sec: float, out_path: Path):
        s_f = max(0, int(round(start_sec * self.sr)))
        e_f = min(self.nframes, int(round(end_sec * self.sr)))
        if e_f <= s_f:
            e_f = min(self.nframes, s_f + self.sr)
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(self.nchannels)
            wf.setsampwidth(self.sampwidth)
            wf.setframerate(self.sr)
            wf.writeframes(self.raw[s_f * self.frame_size : e_f * self.frame_size])


def build_review_html(manifest: dict, tier1_items: list[dict], out_html: Path):
    data_blob = json.dumps(
        {
            "video_title": manifest["video_title"],
            "headings": manifest["headings"],
            "tier1_diffs": tier1_items,
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Review Dashboard — {html.escape(manifest['video_title'])}</title>
<style>
  :root {{ --bg:#111317; --card:#1b1f27; --border:#2c3340; --text:#e8ecf2; --muted:#9aa5b4; --gold:#FCC934; --cyan:#38bdf8; --green:#4ade80; --warn:#fb923c; --red:#f87171; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background:var(--bg); color:var(--text); line-height:1.5; }}
  header {{ position:sticky; top:0; z-index:20; background:#161920; border-bottom:1px solid var(--border); padding:14px 22px; display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; }}
  h1 {{ margin:0; font-size:18px; color:var(--gold); }}
  .stats {{ font-size:13px; color:var(--muted); }}
  .controls {{ display:flex; gap:8px; flex-wrap:wrap; }}
  button {{ background:#262c38; color:var(--text); border:1px solid var(--border); padding:7px 13px; border-radius:6px; cursor:pointer; font-size:13px; font-weight:600; }}
  button:hover {{ border-color:var(--gold); }}
  button.primary {{ background:var(--gold); color:#111; border-color:var(--gold); }}
  button.active {{ background:var(--cyan); color:#111; border-color:var(--cyan); }}
  main {{ max-width:1100px; margin:20px auto; padding:0 18px 80px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; margin-bottom:12px; }}
  .card.flagged {{ border-left:4px solid var(--warn); }}
  .card.edited {{ border-left:4px solid var(--green); }}
  .row {{ display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:10px; margin-bottom:8px; }}
  .badge {{ font-size:11px; font-weight:700; padding:2px 8px; border-radius:99px; background:#2a3140; color:var(--muted); }}
  .badge.warn {{ background:rgba(251,146,60,0.18); color:var(--warn); }}
  .badge.ok {{ background:rgba(74,222,128,0.18); color:var(--green); }}
  .badge.cyan {{ background:rgba(56,189,248,0.18); color:var(--cyan); }}
  .ctx {{ font-size:14px; background:#12151b; padding:10px 12px; border-radius:6px; margin:8px 0; border:1px solid #242a35; }}
  .before {{ color:var(--muted); }}
  .cut {{ color:var(--gold); font-weight:800; padding:0 6px; }}
  .after {{ color:var(--text); font-weight:500; }}
  .diff-pill {{ display:inline-block; background:#232836; border:1px solid #353d50; padding:2px 8px; border-radius:5px; margin:2px 4px 2px 0; font-size:12px; }}
  .diff-w {{ color:var(--gold); }}
  .diff-p {{ color:var(--cyan); }}
  textarea, input[type=text] {{ width:100%; background:#0f1217; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:8px 10px; font-family:inherit; font-size:14px; }}
  textarea {{ min-height:64px; resize:vertical; }}
  audio {{ height:34px; width:300px; max-width:100%; }}
  .small-btns {{ display:flex; gap:6px; flex-wrap:wrap; margin-top:8px; align-items:center; }}
  .hidden {{ display:none; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Audit &amp; Review — {html.escape(manifest['video_title'])}</h1>
    <div class="stats" id="statsBar"></div>
  </div>
  <div class="controls">
    <button id="tabHeadings" class="active" onclick="setTab('headings')">Headings ({len(manifest['headings'])})</button>
    <button id="tabDiffs" onclick="setTab('diffs')">Priority A Diffs ({len(tier1_items)})</button>
    <button id="btnFlagOnly" onclick="toggleFlagOnly()">Flagged Headings Only</button>
    <button id="btnHighRiskOnly" class="hidden active" onclick="toggleHighRisk()">High-Risk Only</button>
    <a href="headings_sheet.png" target="_blank"><button type="button">Open headings_sheet.png</button></a>
    <button class="primary" onclick="downloadEdits()">Download edits.json</button>
  </div>
</header>
<main>
  <div id="headingsPane"></div>
  <div id="diffsPane" class="hidden"></div>
</main>
<script>
const DATA = {data_blob};
const STORAGE_KEY = "a2dv_edits_v2_" + DATA.video_title;
let state = {{ heading_edits: {{}}, segment_edits: {{}} }};
try {{
  const saved = localStorage.getItem(STORAGE_KEY);
  if (saved) state = Object.assign(state, JSON.parse(saved));
}} catch (e) {{}}

let activeTab = "headings";
let flagOnly = false;
let highRiskOnly = true;

function saveState() {{
  try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); }} catch (e) {{}}
  updateStats();
}}

function updateStats() {{
  const hEdits = Object.keys(state.heading_edits).length;
  const sEdits = Object.keys(state.segment_edits).length;
  const flaggedH = DATA.headings.filter(h => h.needs_review).length;
  document.getElementById("statsBar").textContent =
    `Headings: ${{DATA.headings.length}} (flagged: ${{flaggedH}}) | Priority A Diffs: ${{DATA.tier1_diffs.length}} | Saved Edits: ${{hEdits}} heading(s), ${{sEdits}} segment(s)`;
}}

function setTab(tab) {{
  activeTab = tab;
  document.getElementById("headingsPane").classList.toggle("hidden", tab !== "headings");
  document.getElementById("diffsPane").classList.toggle("hidden", tab !== "diffs");
  document.getElementById("tabHeadings").classList.toggle("active", tab === "headings");
  document.getElementById("tabDiffs").classList.toggle("active", tab === "diffs");
  document.getElementById("btnFlagOnly").classList.toggle("hidden", tab !== "headings");
  document.getElementById("btnHighRiskOnly").classList.toggle("hidden", tab !== "diffs");
}}

function toggleFlagOnly() {{
  flagOnly = !flagOnly;
  document.getElementById("btnFlagOnly").classList.toggle("active", flagOnly);
  renderHeadings();
}}

function renderHeadings() {{
  const pane = document.getElementById("headingsPane");
  pane.innerHTML = "";
  const list = flagOnly ? DATA.headings.filter(h => h.needs_review) : DATA.headings;
  if (!list.length) {{
    pane.innerHTML = '<div class="card">No flagged headings to review. Click "Flagged Headings Only" again to inspect all headings.</div>';
    return;
  }}
  list.forEach(h => {{
    const key = String(h.index);
    const ed = state.heading_edits[key] || {{}};
    const curHeading = ed.heading !== undefined ? ed.heading : h.heading;
    const curOffset = ed.word_offset || 0;
    const isEdited = ed.heading !== undefined || (ed.word_offset && ed.word_offset !== 0);

    const card = document.createElement("div");
    card.className = "card" + (isEdited ? " edited" : (h.needs_review ? " flagged" : ""));
    card.innerHTML = `
      <div class="row">
        <div>
          <span class="badge">#${{String(h.index).padStart(2,'0')}}</span>
          <span class="badge cyan">video ${{h.timestamp}} → split ${{h.split_timestamp}}</span>
          <span class="badge ${{h.needs_review ? 'warn' : 'ok'}}">${{h.needs_review ? 'REVIEW: ' + h.review_reasons.join(', ') : 'OK (anchor=' + h.anchor_match_score.toFixed(2) + ')'}}</span>
        </div>
        <audio controls preload="none" src="${{h.clip_rel}}"></audio>
      </div>
      <input type="text" value="${{curHeading.replace(/"/g,'&quot;')}}" onchange="setHeadingText(${{h.index}}, this.value)">
      <div class="ctx">
        <div style="font-size:12px;color:var(--cyan);margin-bottom:4px;">On-screen anchor: ${{h.visual_anchor_text || '(blank silent cut)'}}</div>
        <span class="before">${{h.context_before}}</span>
        <span class="cut">║ HEADING CUT (offset: ${{curOffset >= 0 ? '+'+curOffset : curOffset}} words) ║</span>
        <span class="after">${{h.context_after}}</span>
      </div>
      <div class="small-btns">
        <span style="font-size:12px;color:var(--muted);">Shift split word:</span>
        <button onclick="shiftHeading(${{h.index}}, -3)">-3</button>
        <button onclick="shiftHeading(${{h.index}}, -1)">-1</button>
        <button onclick="shiftHeading(${{h.index}}, 0, true)">Reset</button>
        <button onclick="shiftHeading(${{h.index}}, 1)">+1</button>
        <button onclick="shiftHeading(${{h.index}}, 3)">+3</button>
      </div>
    `;
    pane.appendChild(card);
  }});
}}

function setHeadingText(idx, val) {{
  const key = String(idx);
  const orig = DATA.headings.find(h => h.index === idx);
  if (!state.heading_edits[key]) state.heading_edits[key] = {{}};
  if (val.trim() === orig.heading) {{
    delete state.heading_edits[key].heading;
  }} else {{
    state.heading_edits[key].heading = val.trim();
  }}
  if (!Object.keys(state.heading_edits[key]).length) delete state.heading_edits[key];
  saveState();
  renderHeadings();
}}

function shiftHeading(idx, delta, reset=false) {{
  const key = String(idx);
  if (!state.heading_edits[key]) state.heading_edits[key] = {{}};
  const nextOff = reset ? 0 : (state.heading_edits[key].word_offset || 0) + delta;
  if (nextOff === 0) {{
    delete state.heading_edits[key].word_offset;
  }} else {{
    state.heading_edits[key].word_offset = nextOff;
  }}
  if (!Object.keys(state.heading_edits[key]).length) delete state.heading_edits[key];
  saveState();
  renderHeadings();
}}

function toggleHighRisk() {{
  highRiskOnly = !highRiskOnly;
  document.getElementById("btnHighRiskOnly").classList.toggle("active", highRiskOnly);
  renderDiffs();
}}

function renderDiffs() {{
  const pane = document.getElementById("diffsPane");
  pane.innerHTML = "";
  const items = highRiskOnly
    ? DATA.tier1_diffs.filter(x => x.tier1_ops.some(o => o.reason === "low_conf_match" || o.reason === "negation_flip"))
    : DATA.tier1_diffs;
  items.forEach(item => {{
    const key = String(item.seg_id);
    const curVal = state.segment_edits[key] !== undefined ? state.segment_edits[key] : item.whisper_text;
    const isEdited = state.segment_edits[key] !== undefined;
    const pills = item.tier1_ops.map(op =>
      `<span class="diff-pill">[${{op.reason}}] <span class="diff-w">${{op.whisper || '∅'}}</span> → <span class="diff-p">${{op.parakeet || '∅'}}</span></span>`
    ).join("");

    const card = document.createElement("div");
    card.className = "card" + (isEdited ? " edited" : " flagged");
    card.innerHTML = `
      <div class="row">
        <div>
          <span class="badge">Seg #${{item.seg_id}}</span>
          <span class="badge cyan">${{item.timestamp}}</span>
          <span class="badge">${{item.section_heading}}</span>
          ${{isEdited ? '<span class="badge ok">EDITED</span>' : ''}}
        </div>
        <audio controls preload="none" src="${{item.clip_rel}}"></audio>
      </div>
      <div style="margin-bottom:6px;">${{pills}}</div>
      <div class="ctx">
        <div><strong style="color:var(--gold);">Whisper (PnC):</strong> ${{item.whisper_text}}</div>
        <div style="margin-top:4px;"><strong style="color:var(--cyan);">Parakeet:</strong> ${{item.parakeet_text}}</div>
      </div>
      <textarea id="ta_${{item.seg_id}}" onchange="setSegEdit(${{item.seg_id}}, this.value)">${{curVal}}</textarea>
      <div class="small-btns">
        <button onclick="useCandidate(${{item.seg_id}}, 'whisper')">Keep Whisper</button>
        <button onclick="useCandidate(${{item.seg_id}}, 'parakeet')">Use Parakeet</button>
      </div>
    `;
    pane.appendChild(card);
  }});
}}

function setSegEdit(segId, val) {{
  const key = String(segId);
  const orig = DATA.tier1_diffs.find(x => x.seg_id === segId);
  if (val.trim() === orig.whisper_text.trim()) {{
    delete state.segment_edits[key];
  }} else {{
    state.segment_edits[key] = val.trim();
  }}
  saveState();
  renderDiffs();
}}

function useCandidate(segId, which) {{
  const orig = DATA.tier1_diffs.find(x => x.seg_id === segId);
  if (which === "whisper") {{
    delete state.segment_edits[String(segId)];
  }} else {{
    state.segment_edits[String(segId)] = orig.parakeet_text.trim();
  }}
  saveState();
  renderDiffs();
}}

function downloadEdits() {{
  const payload = {{
    video_title: DATA.video_title,
    heading_edits: state.heading_edits,
    segment_edits: state.segment_edits
  }};
  const blob = new Blob([JSON.stringify(payload, null, 2)], {{ type: "application/json" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "edits.json";
  a.click();
}}

updateStats();
renderHeadings();
renderDiffs();
</script>
</body>
</html>
"""
    out_html.write_text(html_doc, encoding="utf-8")


def main():
    video_path = Path(sys.argv[1])
    work_dir = video_path.parent.parent / "Work" / video_path.stem

    headings = json.loads((work_dir / "headings_raw.json").read_text(encoding="utf-8-sig"))
    pnc_path = work_dir / "transcript_words_pnc.json"
    src_transcript = pnc_path if pnc_path.exists() else (work_dir / "transcript_words.json")
    w_data = json.loads(src_transcript.read_text(encoding="utf-8-sig"))
    recheck_path = work_dir / "parakeet_recheck.json"
    p_data = json.loads(recheck_path.read_text(encoding="utf-8-sig")) if recheck_path.exists() else {"segments": []}
    wav_path = work_dir / "audio_16k_norm.wav"

    segments = w_data["segments"]
    recheck_by_id = {s["id"]: s for s in p_data["segments"]}

    flat_words = []
    prev_end = 0.0
    for seg in segments:
        for local_i, w in enumerate(seg.get("words", [])):
            gap = max(0.0, float(w["start"]) - prev_end) if flat_words else 0.0
            flat_words.append({
                "idx": len(flat_words),
                "seg_id": seg["id"],
                "local_idx": local_i,
                "is_seg_start": (local_i == 0),
                "word": w["word"],
                "clean": simple_tokens(w["word"]),
                "start": float(w["start"]),
                "end": float(w["end"]),
                "prob": float(w["prob"]),
                "prev_gap": gap,
            })
            prev_end = float(w["end"])

    n_words = len(flat_words)
    clips_dir = work_dir / "review_clips"
    clips_dir.mkdir(exist_ok=True)
    slicer = WavSlicer(wav_path)

    aligned_headings = []
    prev_split_idx = -1

    for h in headings:
        t_start = float(h["t_start"])
        before_toks, after_toks = parse_anchor(h.get("visual_anchor_text", ""))

        if h["index"] == 1 and t_start <= 3.0:
            best_idx = 0
            best_anchor_sim = 1.0
        else:
            cands = [
                i for i in range(prev_split_idx + 1, n_words)
                if (t_start - 4.0) <= flat_words[i]["start"] <= (t_start + 5.5)
            ]
            if not cands:
                cands = [min(n_words - 1, prev_split_idx + 1)]
                for i in range(prev_split_idx + 1, n_words):
                    if flat_words[i]["start"] >= t_start:
                        cands = [i]
                        break

            best_score = -1e9
            best_idx = cands[0]
            best_anchor_sim = 0.0

            for i in cands:
                w_cur = flat_words[i]
                w_prev = flat_words[i - 1] if i > 0 else None

                gap_score = min(w_cur["prev_gap"], 2.0) * 3.0
                seg_bonus = 2.2 if w_cur["is_seg_start"] else 0.0
                sent_end = bool(w_prev and w_prev["word"].strip().endswith((".", "?", "!", '"', "\u201d")))
                sent_bonus = 3.2 if sent_end else 0.0
                time_pen = 0.55 * abs(w_cur["start"] - t_start)

                win_after = [tok for fw in flat_words[i : min(n_words, i + 7)] for tok in fw["clean"]]
                a_sim = anchor_similarity(after_toks, win_after) if after_toks else 0.0

                b_bonus = 0.0
                if before_toks and i > 0:
                    win_before = [tok for fw in flat_words[max(0, i - 4) : i] for tok in fw["clean"]]
                    if win_before and before_toks[-1] in win_before[-2:]:
                        b_bonus = 3.2

                total = gap_score + seg_bonus + sent_bonus + (5.5 * a_sim) + b_bonus - time_pen
                if total > best_score:
                    best_score = total
                    best_idx = i
                    best_anchor_sim = a_sim

        prev_split_idx = best_idx
        split_t = flat_words[best_idx]["start"]
        w_prev = flat_words[best_idx - 1] if best_idx > 0 else None
        is_sent_end = (best_idx == 0) or bool(w_prev and w_prev["word"].strip().endswith((".", "?", "!")))
        prev_gap = flat_words[best_idx]["prev_gap"]

        reasons = []
        if h["ocr_confidence"] < 0.92:
            reasons.append("low_ocr")
        if best_idx > 0 and not is_sent_end and prev_gap < 0.30 and best_anchor_sim < 0.55:
            reasons.append("mid_sentence_cut")
        if abs(split_t - t_start) > 3.0:
            reasons.append("large_time_shift")

        ctx_before = " ".join(w["word"].strip() for w in flat_words[max(0, best_idx - 12) : best_idx])
        ctx_after = " ".join(w["word"].strip() for w in flat_words[best_idx : min(n_words, best_idx + 14)])

        clip_name = f"h_{h['index']:02d}.wav"
        slicer.save_clip(max(0.0, split_t - 2.5), split_t + 3.5, clips_dir / clip_name)

        aligned_headings.append({
            "index": h["index"],
            "heading": h["heading"],
            "ocr_confidence": h["ocr_confidence"],
            "t_start": t_start,
            "timestamp": h["timestamp"],
            "split_word_idx": best_idx,
            "split_timestamp": fmt_ts(split_t),
            "split_sec": round(split_t, 3),
            "prev_gap_sec": round(prev_gap, 3),
            "anchor_match_score": round(best_anchor_sim, 3),
            "visual_anchor_text": h.get("visual_anchor_text", ""),
            "context_before": ctx_before,
            "context_after": ctx_after,
            "needs_review": bool(reasons),
            "review_reasons": reasons,
            "clip_rel": f"review_clips/{clip_name}",
        })

    def heading_for_time(t: float) -> str:
        if not aligned_headings:
            return "Transcript"
        cur = aligned_headings[0]["heading"]
        for ah in aligned_headings:
            if ah["split_sec"] <= t + 0.05:
                cur = f"#{ah['index']:02d} {ah['heading']}"
            else:
                break
        return cur

    tier1_items = []
    tier2_count = 0
    total_tier1_ops = 0

    for seg in segments:
        rec = recheck_by_id.get(seg["id"])
        if not rec:
            continue
        tier, t1_ops = classify_segment_diffs(seg, rec)
        if tier == "tier1":
            total_tier1_ops += len(t1_ops)
            clip_name = f"seg_{seg['id']:04d}.wav"
            clip_path = clips_dir / clip_name
            if not clip_path.exists():
                slicer.save_clip(max(0.0, seg["start"] - 0.5), seg["end"] + 0.5, clip_path)
            tier1_items.append({
                "seg_id": seg["id"],
                "start": seg["start"],
                "end": seg["end"],
                "timestamp": fmt_ts(seg["start"]),
                "section_heading": heading_for_time(seg["start"]),
                "whisper_text": seg["text"],
                "parakeet_text": rec["parakeet_text"],
                "tier1_ops": t1_ops,
                "clip_rel": f"review_clips/{clip_name}",
            })
        elif tier == "tier2":
            tier2_count += 1

    manifest = {
        "video_title": video_path.stem,
        "video_path": str(video_path),
        "transcript_source": src_transcript.name,
        "total_words": n_words,
        "heading_count": len(aligned_headings),
        "flagged_heading_count": sum(1 for h in aligned_headings if h["needs_review"]),
        "tier1_diff_segment_count": len(tier1_items),
        "tier1_diff_op_count": total_tier1_ops,
        "tier2_filtered_segment_count": tier2_count,
        "headings": aligned_headings,
    }
    (work_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    build_review_html(manifest, tier1_items, work_dir / "review.html")

    print(f"[Stage 3] Source: {src_transcript.name} | Aligned {len(aligned_headings)} headings | Flagged: {manifest['flagged_heading_count']}")
    for h in aligned_headings:
        if h["needs_review"]:
            print(f"  ! #{h['index']:02d} [{h['split_timestamp']}] {h['heading']} ({', '.join(h['review_reasons'])})")
            print(f"      ...{h['context_before'][-45:]}  ||  {h['context_after'][:50]}...")

    print(f"[Stage 3] Parakeet triage: Priority A = {len(tier1_items)} segs ({total_tier1_ops} ops) | Filtered out = {tier2_count} segs")
    print("[Stage 3] Sample Priority A diffs (first 8):")
    for item in tier1_items[:8]:
        ops_str = "; ".join(f"[{o['reason']}] '{o['whisper']}' -> '{o['parakeet']}'" for o in item["tier1_ops"])
        print(f"  Seg #{item['seg_id']:03d} [{item['timestamp']}] {ops_str}")


if __name__ == "__main__":
    main()
