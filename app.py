# app.py — Smart Task Generator (fully functional, robust SDK handling)
# - Requirements: pip install -U google-genai streamlit
# - Run: python -m streamlit run app.py
# - Ensure GEMINI_API_KEY is set in env or .streamlit/secrets.toml

import os
import re
import time
import json
from datetime import datetime
from pathlib import Path

import streamlit as st

# Try import of google genai (Gemini SDK)
try:
    from google import genai  # type: ignore
except Exception:
    genai = None

# ---------- Config ----------
st.set_page_config(page_title="Smart Task Generator", layout="wide")
TASKS_FILE = Path("tasks.json")
if not TASKS_FILE.exists():
    TASKS_FILE.write_text(json.dumps({"tasks": []}, indent=2))

DEFAULT_MODEL_ID = "gemini-2.5-flash"

MODE_COLORS = {
    "mindful": {"main": "#00CCFF", "subtle": "rgba(0, 204, 255, 0.2)"},
    "balanced": {"main": "#FFAA00", "subtle": "rgba(255, 170, 0, 0.2)"},
    "aggressive": {"main": "#FF4B4B", "subtle": "rgba(255, 75, 75, 0.2)"},
}

GLOBAL_CSS = """
<style>
div.stTextArea > div > textarea { border-radius:8px !important; }
.app-card { background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01)); border-radius:12px; padding:18px; border:1px solid rgba(255,255,255,0.03); }
.sidebar-task { background: rgba(255,255,255,0.02); padding:10px; border-radius:8px; margin-bottom:8px; }
.hr-small { height:1px; background: rgba(255,255,255,0.04); border:none; margin:10px 0; }
.diff-badge { padding:4px 8px; border-radius:8px; font-size:0.85rem; }
.diff-hard { background:#FF4B4B; color:white; }
.diff-medium { background:#FFAA00; color:white; }
.diff-easy { background:#00CCFF; color:white; }
</style>
"""
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

# ---------- Strict plain-text prompts ----------
PROMPTS = {
    "mindful": (
        "You are a calm, supportive study coach. RETURN PLAIN TEXT ONLY (no JSON, no code fences).\n"
        "Required OUTPUT format EXACTLY like this:\n\n"
        "Summary: <one concise sentence>\n\n"
        "Tasks:\n"
        "- Hard: <task title>\n"
        "   • Step 1: <verb + concrete action>\n"
        "   • Step 2: <verb + concrete action>\n"
        "   • Step 3: <verb + concrete action>\n\n"
        "- Medium: <task title>\n"
        "   • Step 1: ...\n"
        "   • Step 2: ...\n"
        "   • Step 3: ...\n\n"
        "- Easy: <task title>\n"
        "   • Step 1: ...\n"
        "   • Step 2: ...\n"
        "   • Step 3: ...\n\n"
        "Rules:\n"
        " - MUST produce exactly three tasks labeled Hard, Medium, Easy (case-insensitive).\n"
        " - Each task MUST include at least 3 steps. Use imperative verbs.\n"
        " - Do NOT include any extra explanation, only the blocks shown above.\n\n"
        "INPUT:\n<<INPUT>>"
    ),
    "balanced": (
        "You are a concise productivity coach. RETURN PLAIN TEXT ONLY (no JSON/code blocks).\n"
        "Format:\nSummary: <one short sentence>\n\nTasks:\n- Hard: <task title>\n   • Step 1: ...\n   • Step 2: ...\n   • Step 3: ...\n\n- Medium: <task title>\n   • Step 1: ...\n   • Step 2: ...\n   • Step 3: ...\n\n- Easy: <task title>\n   • Step 1: ...\n   • Step 2: ...\n   • Step 3: ...\n\nINPUT:\n<<INPUT>>"
    ),
    "aggressive": (
        "You are a results-focused action coach. RETURN PLAIN TEXT ONLY.\n"
        "One punchy summary + 3 tasks (Hard/Medium/Easy) with 3 concrete imperative steps each.\n\nFormat MUST be:\nSummary: <one sentence>\n\nTasks:\n- Hard: <title>\n   • Step 1: ...\n   • Step 2: ...\n   • Step 3: ...\n\n- Medium: <title>\n   • Step 1: ...\n   • Step 2: ...\n   • Step 3: ...\n\n- Easy: <title>\n   • Step 1: ...\n   • Step 2: ...\n   • Step 3: ...\n\nINPUT:\n<<INPUT>>"
    )
}

# ---------- Client init ----------
API_KEY = os.getenv("GEMINI_API_KEY") or (st.secrets.get(
    "GEMINI_API_KEY") if hasattr(st, "secrets") else None)
USE_REAL_GEMINI = False
client = None
if API_KEY and genai is not None:
    try:
        client = genai.Client(api_key=API_KEY)
        USE_REAL_GEMINI = True
    except Exception:
        USE_REAL_GEMINI = False

# ---------- Robust recursive extractor ----------


def _recursive_extract_from_obj(obj):
    if obj is None:
        return None
    if isinstance(obj, str):
        return obj if obj.strip() else None
    if isinstance(obj, dict):
        for k in ("text", "content", "message", "output_text", "utterance", "body", "response", "candidates"):
            if k in obj:
                val = obj[k]
                res = _recursive_extract_from_obj(val)
                if res:
                    return res
        for v in obj.values():
            res = _recursive_extract_from_obj(v)
            if res:
                return res
        return None
    if isinstance(obj, (list, tuple)):
        for item in obj:
            res = _recursive_extract_from_obj(item)
            if res:
                return res
        return None
    # SDK object attributes
    try:
        if hasattr(obj, "text"):
            t = getattr(obj, "text")
            res = _recursive_extract_from_obj(t)
            if res:
                return res
    except Exception:
        pass
    try:
        if hasattr(obj, "candidates"):
            res = _recursive_extract_from_obj(getattr(obj, "candidates"))
            if res:
                return res
    except Exception:
        pass
    try:
        if hasattr(obj, "output"):
            res = _recursive_extract_from_obj(getattr(obj, "output"))
            if res:
                return res
    except Exception:
        pass
    try:
        if hasattr(obj, "content"):
            res = _recursive_extract_from_obj(getattr(obj, "content"))
            if res:
                return res
    except Exception:
        pass
    try:
        if hasattr(obj, "message"):
            res = _recursive_extract_from_obj(getattr(obj, "message"))
            if res:
                return res
    except Exception:
        pass
    try:
        s = str(obj)
        if isinstance(s, str) and len(s) > 30 and "HttpResponse" not in s:
            return s
    except Exception:
        pass
    return None


def extract_text_from_response(response_obj):
    if response_obj is None:
        return ""
    text = _recursive_extract_from_obj(response_obj)
    if text:
        return text
    try:
        s = str(response_obj)
        if "HttpResponse" in s and len(s) < 400:
            return ""
        return s
    except Exception:
        return ""

# ---------- Gemini call (tries modern and fallback methods) ----------


def call_gemini_real_text(prompt_text: str, model_id: str = None, temperature: float = 0.0, max_output_tokens: int = 2000):
    if not client:
        raise RuntimeError("Gemini client not initialized.")
    model_id = model_id or DEFAULT_MODEL_ID

    # Try client.text.generate (new API)
    try:
        if hasattr(client, "text") and hasattr(client.text, "generate"):
            resp = client.text.generate(model=model_id, prompt=prompt_text,
                                        temperature=temperature, max_output_tokens=max_output_tokens)
            txt = extract_text_from_response(resp)
            if txt and txt.strip():
                return txt
    except Exception:
        pass

    # Try client.responses.generate
    try:
        if hasattr(client, "responses") and hasattr(client.responses, "generate"):
            resp = client.responses.generate(
                model=model_id, input=prompt_text, temperature=temperature, max_output_tokens=max_output_tokens)
            txt = extract_text_from_response(resp)
            if txt and txt.strip():
                return txt
    except Exception:
        pass

    # Try older client.models.generate_content
    try:
        if hasattr(client, "models") and hasattr(client.models, "generate_content"):
            resp = client.models.generate_content(model=model_id, contents=prompt_text, config={
                                                  "temperature": temperature, "max_output_tokens": max_output_tokens, "response_mime_type": "text/plain"})
            txt = extract_text_from_response(resp)
            if txt and txt.strip():
                return txt
    except Exception:
        pass

    raise RuntimeError(
        "No extractable text found in Gemini response. Try enabling raw debug or increasing max_output_tokens.")


def call_gemini_plain(prompt_text: str, model_id: str = None):
    if USE_REAL_GEMINI:
        return call_gemini_real_text(prompt_text, model_id=model_id)
    else:
        time.sleep(0.2)
        return (
            "Summary: Focus on applying the angles to your shooting practice.\n\n"
            "Tasks:\n"
            "- Hard: Deep-dive into camera angles\n"
            "   • Step 1: Review workshop notes and definitions\n"
            "   • Step 2: Watch 3 example clips demonstrating each angle\n"
            "   • Step 3: Recreate one scene using three different angles and note effects\n\n"
            "- Medium: Practice applying 3 angles\n"
            "   • Step 1: Pick 3 short scenes to film\n"
            "   • Step 2: Film each scene using a different primary angle\n"
            "   • Step 3: Compare footage and write 3 observations\n\n"
            "- Easy: Create a quick reference\n"
            "   • Step 1: Write a one-line description for 5 angles\n"
            "   • Step 2: Add one example image or timestamp per angle\n"
            "   • Step 3: Review the cheat-sheet for 5 minutes daily\n"
        )

# ---------- Robust parser ----------


def parse_plain_output(text: str):
    if not text:
        return {"summary": "", "actions": []}

    lines = [ln.rstrip() for ln in text.replace("\r\n", "\n").split("\n")]

    summary = ""
    for ln in lines:
        m = re.match(r"^\s*Summary\s*:\s*(.+)", ln, flags=re.I)
        if m:
            summary = m.group(1).strip()
            break
    if not summary:
        for ln in lines:
            if ln.strip():
                summary = ln.strip()
                break

    task_header_re = re.compile(
        r"^\s*[-\*\d\.\)]*\s*(Hard|Medium|Easy)\s*[:\-]\s*(.+)$", flags=re.I)
    headers = []
    for idx, ln in enumerate(lines):
        m = task_header_re.match(ln)
        if m:
            headers.append({"idx": idx, "level": m.group(
                1).strip().lower(), "title": m.group(2).strip()})

    if not headers:
        loose = re.compile(
            r"^\s*(Hard|Medium|Easy)\s*[:\-]\s*(.+)$", flags=re.I)
        for idx, ln in enumerate(lines):
            m = loose.match(ln)
            if m:
                headers.append({"idx": idx, "level": m.group(
                    1).strip().lower(), "title": m.group(2).strip()})

    if not headers:
        alt = re.compile(r"^\s*-\s*(Hard|Medium|Easy)\b\s*(.*)$", flags=re.I)
        for idx, ln in enumerate(lines):
            m = alt.match(ln)
            if m:
                lvl = m.group(1).strip().lower()
                title = m.group(2).strip() or f"{lvl.capitalize()} task"
                headers.append({"idx": idx, "level": lvl, "title": title})

    actions = []
    for i, h in enumerate(headers):
        start = h["idx"] + 1
        end = headers[i + 1]["idx"] if i + 1 < len(headers) else len(lines)
        block = lines[start:end]
        steps = []
        bullet_re = re.compile(r"^\s*(?:[•\-\*\u2022]|\d+\)|\d+\.)\s*(.+)")
        for bl in block:
            bm = bullet_re.match(bl)
            if bm:
                s = bm.group(1).strip()
                if s:
                    steps.append(s)
            else:
                if re.match(r"^\s{2,}\S", bl):
                    s = bl.strip()
                    if s:
                        steps.append(s)
                else:
                    if re.match(r"^\s*(Review|Watch|Film|Practice|Create|Write|List|Plan|Identify|Note|Sketch|Compare|Check|Try|Make|Record|Study)\b", bl, flags=re.I):
                        steps.append(bl.strip())

        header_extra = lines[h["idx"]]
        if len(steps) < 3:
            extra_parts = re.split(r"—|--| - | — |;|\|", header_extra)
            if len(extra_parts) > 1:
                candidates = [p.strip() for p in extra_parts[1:] if p.strip()]
                for c in candidates:
                    sub = re.split(r",| and ", c)
                    for s in sub:
                        ss = s.strip()
                        if ss:
                            steps.append(ss)

        clean_steps = []
        for s in steps:
            s = re.sub(r"^\s*Step\s*\d+\s*[:\-]?\s*", "", s, flags=re.I)
            s = s.strip()
            if s and s not in clean_steps:
                clean_steps.append(s)
            if len(clean_steps) >= 6:
                break

        if len(clean_steps) < 3:
            title_short = h["title"] if h["title"] else summary[:30]
            fallback_steps = [
                f"Review the material about {title_short}",
                f"Practice/apply one specific technique from {title_short}",
                f"Summarize what worked and what to change next time"
            ]
            for fs in fallback_steps:
                if fs not in clean_steps:
                    clean_steps.append(fs)
                if len(clean_steps) >= 3:
                    break

        level = h["level"]
        priority = "high" if level == "hard" else (
            "medium" if level == "medium" else "low")
        est = 50 if level == "hard" else (30 if level == "medium" else 15)
        actions.append({
            "title": h["title"] or f"{level.capitalize()} task",
            "priority": priority,
            "difficulty": level,
            "estimated_minutes": est,
            "steps": clean_steps[:6]
        })

    desired_levels = ["hard", "medium", "easy"]
    final_actions = []
    found_levels = {a["difficulty"]: a for a in actions}
    for lvl in desired_levels:
        if lvl in found_levels:
            final_actions.append(found_levels[lvl])
        else:
            title = f"{lvl.capitalize()}: {summary[:40].strip() or 'topic'}"
            priority = "high" if lvl == "hard" else (
                "medium" if lvl == "medium" else "low")
            est = 50 if lvl == "hard" else (30 if lvl == "medium" else 15)
            final_actions.append({
                "title": title,
                "priority": priority,
                "difficulty": lvl,
                "estimated_minutes": est,
                "steps": [
                    f"Review notes on {summary[:30].strip() or 'the topic'}",
                    f"Practice one specific technique related to {summary.split()[0] if summary else 'this'}",
                    "Summarize your results and next actions"
                ]
            })

    return {"summary": summary, "actions": final_actions[:3]}


# ---------- UI ----------
col_left, col_right = st.columns([2.5, 1])
with col_left:
    st.markdown("<h1 style='margin:0;'>✨ Smart Task Generator</h1>",
                unsafe_allow_html=True)
    st.markdown("<p style='color:gray; margin-top:6px;'>Paste notes, get a short summary and 3 practical tasks (Hard / Medium / Easy).</p>", unsafe_allow_html=True)

with col_right:
    mode_status = "Real Gemini" if USE_REAL_GEMINI else "Mock mode"
    st.markdown(
        f"<div style='text-align:right; color:gray;'>{mode_status}</div>", unsafe_allow_html=True)

st.markdown("<hr class='hr-small'/>", unsafe_allow_html=True)

with st.container():
    st.markdown("<div class='app-card'>", unsafe_allow_html=True)
    controls_col, results_col = st.columns([1, 1.1])

    with controls_col:
        mode_col, caption_col = st.columns([1, 1.2])
        with mode_col:
            mode = st.selectbox("AI Coach Mode", options=["mindful", "balanced", "aggressive"], index=1,
                                format_func=lambda k: {"mindful": "Mindful 🧘", "balanced": "Balanced ⚖️", "aggressive": "Aggressive ⚡"}[k])
        with caption_col:
            st.caption(
                "Choose the style/tone (summary remains a single short sentence).")

        raw_input = st.text_area("✍️ Paste notes or tasks here", height=220,
                                 placeholder="Paste workshop notes, meeting notes, or a quick idea...")

        bcol1, bcol2 = st.columns([2, 1])
        with bcol1:
            submit = st.button(
                "🚀 Summarise & Generate Actions", use_container_width=True)
        with bcol2:
            clear = st.button("🗑️ Clear Input", use_container_width=True)
        if clear:
            st.experimental_rerun()

        debug_raw = st.checkbox("Show raw Gemini output", value=False)
        show_env_debug = st.checkbox(
            "Show env debug (sys.executable etc.)", value=False)

    st.markdown(
        f"<style>div[data-testid='stHorizontalBlock'] > div:nth-child(2) div[data-testid='stMarkdownContainer'] strong {{ color: {MODE_COLORS.get(mode)['main']} !important; }}</style>", unsafe_allow_html=True)

    with results_col:
        if show_env_debug:
            sys = __import__("sys")
            st.write("sys.executable:", sys.executable)
            st.write("python version:", sys.version.splitlines()[0])
            st.write("genai importable:", genai is not None)
            st.write("GEMINI_API_KEY present:", bool(API_KEY))

        if submit:
            if not raw_input or len(raw_input.strip()) < 8:
                st.warning(
                    "Please paste some notes (at least a short paragraph or idea).")
            else:
                prompt = PROMPTS[mode].replace("<<INPUT>>", raw_input.strip())
                with st.spinner("Contacting AI..."):
                    try:
                        raw_text = call_gemini_plain(
                            prompt, model_id=DEFAULT_MODEL_ID)
                    except Exception as e:
                        st.error(f"AI call failed: {e}")
                        raw_text = ""

                if debug_raw:
                    st.subheader("RAW MODEL OUTPUT")
                    st.code(raw_text or "<no text>")

                parsed = parse_plain_output(raw_text)
                summary = parsed["summary"]
                actions = parsed["actions"]

                st.subheader("💡 Summary")
                st.info(summary)

                st.markdown("<hr class='hr-small'/>", unsafe_allow_html=True)
                total_time = sum([a.get("estimated_minutes", 0)
                                 for a in actions])
                st.metric(label="Total Estimated Time",
                          value=f"{total_time} min")

                for i, act in enumerate(actions, start=1):
                    diff = act.get("difficulty", "medium")
                    diff_class = "diff-hard" if diff == "hard" else (
                        "diff-medium" if diff == "medium" else "diff-easy")
                    prio_emoji = {"high": "🔴", "medium": "🟠",
                                  "low": "🔵"}.get(act.get("priority"), "")
                    prio_color = {"high": "#FF4B4B", "medium": "#FFAA00", "low": "#00CCFF"}.get(
                        act.get("priority"), "white")

                    st.markdown(
                        f"<div style='padding:10px; border-radius:8px; background: rgba(255,255,255,0.01); margin-bottom:6px;'>", unsafe_allow_html=True)
                    st.markdown(
                        f"**{i}. {act.get('title')}**  <span style='opacity:0.85; color:{prio_color}'>{prio_emoji} {act.get('priority','').capitalize()} • ⏱ {act.get('estimated_minutes')} min</span>  <span class='diff-badge {diff_class}' style='margin-left:8px'>{diff.capitalize()}</span>",
                        unsafe_allow_html=True
                    )
                    st.markdown("<ul>", unsafe_allow_html=True)
                    for step in act.get("steps", []):
                        st.markdown(f"<li>{step}</li>", unsafe_allow_html=True)
                    st.markdown("</ul>", unsafe_allow_html=True)

                    if st.button(f"➕ Add Action {i} to My Tasks", key=f"add_{i}_{int(time.time())}"):
                        tasks = json.loads(TASKS_FILE.read_text())
                        tasks["tasks"].append({
                            "title": act.get("title"),
                            "priority": act.get("priority"),
                            "difficulty": act.get("difficulty"),
                            "estimated_minutes": act.get("estimated_minutes"),
                            "steps": act.get("steps"),
                            "created_at": datetime.utcnow().isoformat() + "Z"
                        })
                        TASKS_FILE.write_text(json.dumps(tasks, indent=2))
                        st.balloons()
                        st.success("Added to My Tasks.")
                    st.markdown("</div>", unsafe_allow_html=True)

        else:
            st.markdown(
                f"<div style='padding:14px; border-radius:8px; background: rgba(255,255,255,0.01); border: 1px solid {MODE_COLORS.get(mode)['subtle']};'>", unsafe_allow_html=True)
            st.markdown("**How to use**")
            st.markdown("- Paste your notes or an idea in the left panel.")
            st.markdown("- Choose a coach mode to change tone.")
            st.markdown(
                "- Click *Summarise & Generate Actions* to get a one-line summary and 3 actionable tasks with steps.")
            st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

# Sidebar tasks
st.sidebar.markdown("<h3>📥 My Tasks</h3>", unsafe_allow_html=True)
st.sidebar.caption("Saved locally in tasks.json")
tasks_data = json.loads(TASKS_FILE.read_text())
if tasks_data.get("tasks"):
    for t in tasks_data.get("tasks", []):
        st.sidebar.markdown(
            f"<div class='sidebar-task'><strong>{t['title']}</strong><br><small>{t.get('estimated_minutes')} min • {t.get('priority','').capitalize()} • {t.get('difficulty','').capitalize()}</small></div>", unsafe_allow_html=True)
    if st.sidebar.button("Clear all tasks"):
        TASKS_FILE.write_text(json.dumps({"tasks": []}, indent=2))
        st.experimental_rerun()
else:
    st.sidebar.info("No tasks saved yet. Use 'Add Action' to populate.")

# Footer
st.markdown("""
<div style='text-align:center; padding-top:20px; border-top: 1px solid rgba(255,255,255,0.04);'>
<span style='font-size:0.85rem; color:gray;'>Built with Streamlit • Smart Task Generator</span><br>
<span style='font-size:0.85rem; color:#00CCFF;'>Made by Ary-Plasmid</span>
</div>
""", unsafe_allow_html=True)
