# app.py — Smart Task Generator (Final Dynamic Version)
import os
import json
import time
from datetime import datetime
from pathlib import Path

import streamlit as st
from jsonschema import validate, ValidationError

# Try import of the Google Generative AI SDK
try:
    import google.generativeai as genai
except Exception:
    genai = None

# ---------- Config ----------
st.set_page_config(page_title="Smart Task Generator",
                   layout="wide", initial_sidebar_state="expanded")

# Local task storage
TASKS_FILE = Path("tasks.json")
if not TASKS_FILE.exists():
    TASKS_FILE.write_text(json.dumps({"tasks": []}, indent=2))

# ---------- JSON Schema ----------
SCHEMA = {
    "type": "object",
    "required": ["summary", "actions", "metadata"],
    "properties": {
        "summary": {"type": "string", "maxLength": 1000},
        "actions": {
            "type": "array",
            "minItems": 1,
            "maxItems": 3,
            "items": {
                "type": "object",
                "required": ["title", "priority", "estimated_minutes", "steps"],
                "properties": {
                    "title": {"type": "string", "maxLength": 150},
                    "priority": {"type": "string", "enum": ["high", "medium", "low"]},
                    "estimated_minutes": {"type": "integer", "minimum": 1, "maximum": 1440},
                    "steps": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 8,
                        "items": {"type": "string", "maxLength": 300}
                    }
                }
            }
        },
        "metadata": {
            "type": "object",
            "required": ["source_type", "confidence", "generated_at"],
            "properties": {
                "source_type": {"type": "string"},
                "confidence": {"type": "string"},
                "generated_at": {"type": "string", "format": "date-time"}
            }
        }
    }
}

# ---------- Prompt templates ----------
PROMPTS = {
    "mindful": (
        "You are a calm, supportive study coach. Read the user's input and output a JSON object ONLY "
        "with keys: summary, actions, metadata. Do NOT include any explanatory text.\n\n"
        "- summary: 1-3 concise sentences.\n"
        "- actions: 1-3 tasks. Each must include title, priority (high|medium|low), estimated_minutes (integer), steps (3-6 short imperative steps).\n"
        "- metadata: include source_type (workshop_notes|study_notes|meeting_notes|other), confidence (low|medium|high), generated_at (ISO-8601 UTC).\n\n"
        "INPUT:\n<<INPUT>>\n"
    ),
    "balanced": (
        "You are a concise productivity coach. Output ONLY a JSON object with keys: summary, actions, metadata.\n\n"
        "- summary: short 2-3 sentence recap.\n"
        "- actions: 1-3 pragmatic tasks with realistic estimated_minutes and 3-6 concrete steps.\n"
        "- metadata: source_type, confidence, generated_at (ISO-8601 UTC).\n\n"
        "INPUT:\n<<INPUT>>\n"
    ),
    "aggressive": (
        "You are a results-focused action coach. Output ONLY a JSON object with keys: summary, actions, metadata.\n\n"
        "- summary: one crisp sentence stating the immediate goal.\n"
        "- actions: exactly 3 prioritized tasks with title, priority (high|medium|low), estimated_minutes, steps (3-6 imperative steps).\n"
        "- metadata: include source_type, confidence, generated_at.\n\n"
        "INPUT:\n<<INPUT>>\n"
    )
}

# ---------- Mode Colors ----------
MODE_COLORS = {
    # Calming Blue
    "mindful": {"main": "#00CCFF", "subtle": "rgba(0, 204, 255, 0.2)"},
    # Neutral Orange
    "balanced": {"main": "#FFAA00", "subtle": "rgba(255, 170, 0, 0.2)"},
    # Energetic Red
    "aggressive": {"main": "#FF4B4B", "subtle": "rgba(255, 75, 75, 0.2)"},
}

# ---------- Styles ----------
GLOBAL_CSS = """
<style>
.reportview-container .main .block-container{ padding-top:20px; padding-bottom:20px; }
div.stTextArea > div > textarea { border-radius:8px !important; }
.app-card { background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01)); border-radius:12px; padding:18px; border:1px solid rgba(255,255,255,0.03); }
.sidebar-task { background: rgba(255,255,255,0.02); padding:10px; border-radius:8px; margin-bottom:8px; }
.hr-small { height:1px; background: rgba(255,255,255,0.04); border:none; margin:10px 0; }
</style>
"""
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

# ---------- API key loading and Client initialization ----------
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    try:
        API_KEY = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        API_KEY = None

USE_REAL_GEMINI = bool(API_KEY and genai is not None)
client = None
DEFAULT_MODEL_ID = "gemini-2.5-flash"

if USE_REAL_GEMINI:
    try:
        # Modern Client initialization
        client = genai.Client(api_key=API_KEY)
    except Exception:
        USE_REAL_GEMINI = False

# ---------- Helpers ----------


def parse_json_from_text(text_output: str):
    # Try strict parse then substring extraction
    try:
        return json.loads(text_output)
    except Exception:
        s = text_output.find("{")
        e = text_output.rfind("}")
        if s != -1 and e != -1 and e > s:
            try:
                return json.loads(text_output[s:e+1])
            except Exception:
                pass
    return None

# ---------- Mock fallback ----------


def call_gemini_mock(prompt_text: str):
    time.sleep(0.25)
    return {
        "summary": "Mock: focus on building the core feature and validating with users.",
        "actions": [
            {"title": "Finish UI skeleton", "priority": "high", "estimated_minutes": 45,
                "steps": ["Check layout", "Verify inputs", "Test add-to-tasks"]},
            {"title": "Integrate backend", "priority": "medium", "estimated_minutes": 30,
                "steps": ["Wire Gemini call", "Validate JSON output"]},
        ],
        "metadata": {"source_type": "ui_test", "confidence": "high", "generated_at": datetime.utcnow().isoformat() + "Z"}
    }

# ---------- Real Gemini call (modern client) ----------


def call_gemini_real(prompt_text: str, model_id: str = None, temperature: float = 0.1, max_output_tokens: int = 800):
    if not client:
        raise RuntimeError(
            "Gemini Client not initialized. Check API key configuration.")

    model_id = model_id or DEFAULT_MODEL_ID

    # Remove "models/" prefix if present, as the Client takes the name directly
    if model_id.startswith("models/"):
        model_id = model_id[7:]

    try:
        # Use generate_content with a config to request JSON output
        response = client.models.generate_content(
            model=model_id,
            contents=prompt_text,
            config={
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
                # Explicitly request JSON output
                "response_mime_type": "application/json",
            }
        )
    except Exception as e:
        # Re-raise the exception to show the error clearly
        raise RuntimeError(f"Gemini call failed: {e}")

    text_output = response.text
    parsed = parse_json_from_text(text_output)

    if parsed:
        return parsed

    # Fallback to returning raw text in summary if JSON parse fails
    return {"summary": text_output[:2000], "actions": [], "metadata": {"source_type": "other", "confidence": "low", "generated_at": datetime.utcnow().isoformat() + "Z"}}


# Wrapper
def call_gemini(prompt_text: str, model_id: str = None):
    if USE_REAL_GEMINI:
        return call_gemini_real(prompt_text, model_id=model_id)
    else:
        return call_gemini_mock(prompt_text)


# ---------- Simple UI ----------
col_left, col_right = st.columns([2.5, 1])
with col_left:
    st.markdown("<h1 style='margin:0;'>✨ Smart Task Generator</h1>",
                unsafe_allow_html=True)
    st.markdown("<p style='color:gray; margin-top:6px;'>Paste notes, get a concise summary and 1–3 actionable tasks — Gemini-powered.</p>", unsafe_allow_html=True)

with col_right:
    # Set a default mode color for the status text before the selectbox runs
    default_color = MODE_COLORS["balanced"]
    status = f"Using: {DEFAULT_MODEL_ID}" if USE_REAL_GEMINI else "UI Test Mode (mock)"
    st.markdown(
        f"<div style='text-align:right; color:{default_color['main']};'>Running in: <strong>{'Real Gemini' if USE_REAL_GEMINI else 'Mock mode'}</strong></div>",
        unsafe_allow_html=True)
st.markdown("<hr class='hr-small'/>", unsafe_allow_html=True)

with st.container():
    st.markdown("<div class='app-card'>", unsafe_allow_html=True)
    controls_col, results_col = st.columns([1, 1.1])

    with controls_col:
        # Layout refinement: Group Mode Selector and Caption
        with st.container():
            # Adjusted column ratio for better alignment
            mode_col, caption_col = st.columns([1, 1.2])
            with mode_col:
                mode = st.selectbox("AI Coach Mode", options=["mindful", "balanced", "aggressive"], index=0,
                                    format_func=lambda k: {"mindful": "Mindful 🧘", "balanced": "Balanced ⚖️", "aggressive": "Aggressive ⚡"}[k])
            with caption_col:
                # Add custom CSS to adjust the caption height for alignment
                st.markdown(
                    "<div style='margin-top:20px;'>", unsafe_allow_html=True
                )
                st.caption("Choose the style/tone for the returned actions.")
                st.markdown("</div>", unsafe_allow_html=True)

        # Get the selected mode's color
        current_color = MODE_COLORS.get(mode, default_color)

        raw_input = st.text_area("✍️ Paste notes or tasks here", height=220,
                                 placeholder="Paste workshop notes, meeting notes, or study text...")

        # --- Removed: Estimated Tokens Counter, Auto-truncate Checkbox, Max Input Slider ---

        # Adjusted columns for button removal
        bcol1, bcol2 = st.columns([2, 1])
        with bcol1:
            submit = st.button(
                "🚀 Summarise & Generate Actions", use_container_width=True)
        with bcol2:
            clear = st.button("🗑️ Clear Input", use_container_width=True)
        # --- Removed: Download button ---

        if clear:
            st.experimental_rerun()

    # Dynamic CSS to update the header status text color based on mode
    st.markdown(
        f"<style>div[data-testid='stHorizontalBlock'] > div:nth-child(2) div[data-testid='stMarkdownContainer'] strong {{ color: {current_color['main']} !important; }}</style>",
        unsafe_allow_html=True
    )

    with results_col:

        if submit:
            if not raw_input or len(raw_input.strip()) < 10:
                st.warning(
                    "Please paste some notes (at least a short paragraph).")
            else:
                # --- Simplified logic: No token checking/truncation ---
                input_text = raw_input

                prompt_template = PROMPTS[mode]
                prompt = prompt_template.replace(
                    "<<INPUT>>", input_text.strip())
                model_to_use = DEFAULT_MODEL_ID

                with st.spinner("Contacting AI..."):
                    try:
                        result = call_gemini(prompt, model_id=model_to_use)
                        try:
                            validate(result, SCHEMA)
                        except ValidationError as e:
                            st.warning(
                                f"AI output did not fully validate the schema: {e.message} (showing result anyway)")
                    except Exception as e:
                        st.error(f"AI call failed: {e}")
                        result = None

                if result:
                    st.subheader("💡 Summary")
                    st.info(result.get("summary"))

                    # Use st.tabs for clean output structure
                    actions_tab, json_tab = st.tabs(
                        ["✅ Actions", "{} Raw Data (Debug)"])

                    with actions_tab:
                        st.markdown("<hr class='hr-small'/>",
                                    unsafe_allow_html=True)
                        actions = result.get("actions", []) or []
                        total_time = sum(
                            [a.get("estimated_minutes", 0) for a in actions])
                        st.metric(label="Total Estimated Time",
                                  value=f"{total_time} min")

                        for i, act in enumerate(actions, start=1):
                            # Enhanced Priority Color Coding
                            prio_emoji = {"high": "🔴", "medium": "🟠", "low": "🔵"}.get(
                                act.get("priority"), "")
                            prio_color = {"high": "#FF4B4B", "medium": "#FFAA00", "low": "#00CCFF"}.get(
                                act.get("priority"), "white")

                            st.markdown(
                                f"<div style='padding:10px; border-radius:8px; background: rgba(255,255,255,0.01); margin-bottom:6px;'>", unsafe_allow_html=True)

                            st.markdown(
                                f"**{i}. {act.get('title')}**  <span style='opacity:0.85; color:{prio_color}'>{prio_emoji} {act.get('priority').capitalize()} • ⏱ {act.get('estimated_minutes')} min</span>", unsafe_allow_html=True)

                            st.markdown("<ul>", unsafe_allow_html=True)
                            for step in act.get("steps", []):
                                st.markdown(f"<li>{step}</li>",
                                            unsafe_allow_html=True)
                            st.markdown("</ul>", unsafe_allow_html=True)
                            if st.button(f"➕ Add Action {i} to My Tasks", key=f"add_{i}_{int(time.time())}"):
                                tasks = json.loads(TASKS_FILE.read_text())
                                tasks["tasks"].append({
                                    "title": act.get("title"),
                                    "priority": act.get("priority"),
                                    "estimated_minutes": act.get("estimated_minutes"),
                                    "steps": act.get("steps"),
                                    "created_at": datetime.utcnow().isoformat() + "Z"
                                })
                                TASKS_FILE.write_text(
                                    json.dumps(tasks, indent=2))
                                st.balloons()
                                st.success("Added to My Tasks.")
                            st.markdown("</div>", unsafe_allow_html=True)

                    with json_tab:
                        st.code(json.dumps(result, indent=2), language="json")
        else:
            # Dynamic border on the "How to Use" box
            st.markdown(
                f"<div style='padding:14px; border-radius:8px; background: rgba(255,255,255,0.01); border: 1px solid {current_color['subtle']};'>",
                unsafe_allow_html=True)
            st.markdown("**How to use**")
            st.markdown("- Paste your notes in the left panel.")
            st.markdown("- Choose a coach mode to change tone.")
            st.markdown(
                f"- Click *Summarise & Generate Actions* to see suggested tasks. Current mode: <span style='color:{current_color['main']};'>{mode.capitalize()}</span>",
                unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

# Sidebar
st.sidebar.markdown("<h3>📥 My Tasks</h3>", unsafe_allow_html=True)
st.sidebar.caption("Saved locally in tasks.json")
tasks_data = json.loads(TASKS_FILE.read_text())
if tasks_data.get("tasks"):
    for t in tasks_data.get("tasks", []):
        st.sidebar.markdown(
            f"<div class='sidebar-task'><strong>{t['title']}</strong><br><small>{t['estimated_minutes']} min • {t['priority'].capitalize()}</small></div>", unsafe_allow_html=True)
    if st.sidebar.button("Clear all tasks"):
        TASKS_FILE.write_text(json.dumps({"tasks": []}, indent=2))
        st.experimental_rerun()
else:
    st.sidebar.info("No tasks saved yet. Use 'Add Action' to populate.")

# Enhanced Footer
st.markdown(
    """
    <div style='text-align:center; padding-top:20px; border-top: 1px solid rgba(255,255,255,0.04);'>
    <span style='font-size:0.85rem; color:gray;'>Built with Streamlit • Smart Task Generator</span>
    </div>
    """,
    unsafe_allow_html=True
)
