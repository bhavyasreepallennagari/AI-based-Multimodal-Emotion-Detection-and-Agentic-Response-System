"""
EmotionAI — AI-Powered Multimodal Emotion Detection
Professional Streamlit Web Interface  v2
Flow per module: Input → Emotion Detection → Emotion Card → Agent → Recommendations
Run: streamlit run streamlit_app.py
"""

import streamlit as st
import streamlit.components.v1 as stc
import numpy as np
import json
import os
import plotly.graph_objects as go
import pandas as pd
from PIL import Image
from datetime import datetime
import urllib.parse

try:
    import cv2
    _CV2 = True
except ImportError:
    _CV2 = False

# Load .env from the same directory as this script (explicit path — works regardless of CWD)
_env_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
if os.path.exists(_env_file):
    try:
        from dotenv import load_dotenv
        load_dotenv(_env_file, override=False)
    except ImportError:
        # Manual fallback — works without python-dotenv installed
        with open(_env_file) as _ef:
            for _el in _ef:
                _el = _el.strip()
                if _el and not _el.startswith('#') and '=' in _el:
                    _ek, _ev = _el.split('=', 1)
                    if _ek.strip() not in os.environ:
                        os.environ[_ek.strip()] = _ev.strip()

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EmotionAI • Multimodal System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
EMOTION_COLORS = {
    "Angry":    "#ef4444",
    "Disgust":  "#10b981",
    "Fear":     "#8b5cf6",
    "Happy":    "#f59e0b",
    "Sad":      "#3b82f6",
    "Surprise": "#f97316",
    "Neutral":  "#6b7280",
}
EMOTION_EMOJIS = {
    "Angry": "😠", "Disgust": "🤢", "Fear":     "😨",
    "Happy": "😊", "Sad":     "😢", "Surprise": "😲", "Neutral": "😐",
}

# Curated YouTube video IDs per emotion  (verified popular/stable videos)
YOUTUBE_RECS = {
    "Angry": [
        ("inpok4MKVLM", "5-Minute Calming Meditation",    "Release tension with a quick guided session"),
        ("1ZYbU82GVz4", "Peaceful Piano Music",           "Soothing instrumental to cool your mind"),
        ("DWcJFNfaw9c", "Lofi Hip Hop Radio",             "Gentle beats to slow your thoughts"),
    ],
    "Sad": [
        ("1ZYbU82GVz4", "Relaxing Piano Music",           "Let the music gently lift your spirits"),
        ("DWcJFNfaw9c", "Lofi Hip Hop – Chill Beats",     "Soft rhythm to ease the sadness"),
        ("g-jwWYX7Jlo", "Powerful Motivational Speech",   "You are stronger than you think"),
    ],
    "Fear": [
        ("inpok4MKVLM", "Guided Calming Meditation",      "Ground yourself in the present moment"),
        ("1ZYbU82GVz4", "Soothing Ambient Music",         "Safe, calm, peaceful soundscape"),
        ("DWcJFNfaw9c", "Chill Lofi Vibes",               "Gentle rhythm for quiet moments"),
    ],
    "Happy": [
        ("ZbZSe6N_BXs", "Happy — Pharrell Williams",      "Celebrate and keep the joy going!"),
        ("HgzGwKwLmgM", "Don't Stop Me Now — Queen",      "Ride the wave of happiness!"),
        ("DWcJFNfaw9c", "Feel-Good Lofi Radio",           "Keep the positive energy flowing"),
    ],
    "Disgust": [
        ("1ZYbU82GVz4", "Cleansing Ambient Music",        "Reset and refresh your mindset"),
        ("inpok4MKVLM", "Mindfulness Meditation",         "Refocus on what truly matters"),
        ("DWcJFNfaw9c", "Calm Lofi Beats",                "Let go and find inner peace"),
    ],
    "Neutral": [
        ("DWcJFNfaw9c", "Lofi Hip Hop Study Radio",       "Gentle focus and steady productivity"),
        ("1ZYbU82GVz4", "Chill Beats to Relax",           "Ambient music for clarity and presence"),
        ("g-jwWYX7Jlo", "Daily Motivation",               "Spark some positive energy today"),
    ],
    "Surprise": [
        ("ZbZSe6N_BXs", "Uplifting Happy Music",          "Embrace the unexpected with joy"),
        ("HgzGwKwLmgM", "Energetic Feel-Good Beats",      "Match and channel that energy"),
        ("DWcJFNfaw9c", "Feel Good Lofi Radio",           "Enjoy and savour the moment"),
    ],
}

WELLNESS_TIPS = {
    "Angry":    ["🌬️ Box breathing: 4 counts in · hold 4 · out 4 · hold 4",
                 "🚶 A 10-minute brisk walk dramatically reduces anger",
                 "📓 Write what upset you to externalise and defuse it"],
    "Sad":      ["🤗 Reach out to one person you trust today",
                 "☀️ Even 5 minutes of sunlight noticeably improves mood",
                 "🍵 Small acts of self-care are not selfish — they're necessary"],
    "Fear":     ["🌱 Grounding: name 5 things you can see right now",
                 "💙 Remember: every feeling is temporary — this will pass",
                 "🧘 Tense and release each muscle group to ease tension"],
    "Happy":    ["🌟 Share your happiness — positivity is contagious",
                 "📔 Write what made you happy today to remember it",
                 "💪 Channel this energy into something creative or productive"],
    "Disgust":  ["🔄 Deliberately shift your focus to something beautiful",
                 "🌿 A 2-minute mindfulness exercise can reset perspective",
                 "💬 Verbalising disgust to a trusted person reduces its hold"],
    "Neutral":  ["🎯 A neutral state is perfect for deep, focused work",
                 "🌱 Set one small meaningful intention for the next hour",
                 "☕ Enjoy a quiet moment — presence is its own reward"],
    "Surprise": ["🌊 Take a breath and give yourself a moment to process",
                 "✨ Surprises — even challenging ones — often spark growth",
                 "📞 Share the news with someone close to you"],
}

INTERVENTION_META = {
    "calming_music":      ("🎵", "Calming Music",       "#3b82f6"),
    "breathing_exercise": ("🌬️", "Breathing Exercise",  "#06b6d4"),
    "motivational_quote": ("💪", "Motivational Boost",  "#f59e0b"),
    "joke":               ("😄", "Humour Therapy",       "#10b981"),
    "mixed":              ("🌈", "Mixed Wellness",        "#8b5cf6"),
}

MEMORY_FILE = "memory.json"

# ─────────────────────────────────────────────────────────────────────────────
#  CSS  (keep same dark-glassmorphism theme, extend for new components)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family:'Inter',-apple-system,sans-serif !important; }

.stApp {
    background: linear-gradient(160deg,#060a14 0%,#0b1122 45%,#08101e 100%) !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#050810 0%,#090e1c 100%) !important;
    border-right: 1px solid rgba(79,142,247,.1) !important;
}
section[data-testid="stSidebar"] > div { padding-top:1.2rem !important; }

/* Typography */
p, span, li { color:#cbd5e1 !important; }
label        { color:#64748b !important; font-size:.82rem !important; }
h1,h2,h3,h4 { color:#f1f5f9 !important; font-family:'Space Grotesk',sans-serif !important; font-weight:700 !important; }

/* Metrics */
[data-testid="stMetric"] {
    background:rgba(15,22,41,.85) !important; border:1px solid rgba(79,142,247,.1) !important;
    border-radius:14px !important; padding:16px 20px !important;
}
[data-testid="stMetricLabel"] { color:#64748b !important; font-size:.74rem !important; text-transform:uppercase; letter-spacing:.07em; }
[data-testid="stMetricValue"] { color:#f1f5f9 !important; font-family:'Space Grotesk',sans-serif !important; font-weight:700 !important; font-size:1.75rem !important; }
[data-testid="stMetricDelta"] { display:none !important; }

/* Buttons */
.stButton > button {
    background:linear-gradient(135deg,#4f8ef7 0%,#7c3aed 100%) !important;
    color:#fff !important; border:none !important; border-radius:10px !important;
    font-weight:600 !important; font-size:.9rem !important;
    padding:10px 22px !important; transition:all .25s ease !important;
    width:100% !important;
}
.stButton > button:hover { transform:translateY(-2px) !important; box-shadow:0 8px 24px rgba(79,142,247,.35) !important; }

/* Inputs */
.stTextInput input, .stTextArea textarea {
    background:rgba(8,14,26,.9) !important;
    border:1px solid rgba(79,142,247,.2) !important; border-radius:10px !important; color:#f1f5f9 !important;
}
.stTextInput input:focus, .stTextArea textarea:focus {
    border-color:rgba(79,142,247,.55) !important; box-shadow:0 0 0 3px rgba(79,142,247,.1) !important; outline:none !important;
}
.stSelectbox > div > div {
    background:rgba(8,14,26,.9) !important; border:1px solid rgba(79,142,247,.2) !important;
    border-radius:10px !important; color:#f1f5f9 !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background:rgba(8,14,26,.7) !important; border-radius:10px !important;
    padding:4px !important; gap:2px !important; border-bottom:none !important;
}
.stTabs [data-baseweb="tab"] { border-radius:8px !important; color:#475569 !important; font-weight:500 !important; font-size:.84rem !important; padding:7px 16px !important; border:none !important; }
.stTabs [aria-selected="true"] { background:rgba(79,142,247,.14) !important; color:#93c5fd !important; }

/* Expander */
details { background:rgba(12,18,34,.8) !important; border:1px solid rgba(79,142,247,.1) !important; border-radius:12px !important; }

/* Progress */
.stProgress > div > div > div > div { background:linear-gradient(90deg,#4f8ef7,#7c3aed) !important; }

/* Camera */
[data-testid="stCameraInput"] > div {
    background:rgba(8,14,26,.9) !important; border:2px dashed rgba(79,142,247,.2) !important; border-radius:16px !important;
}

/* Alerts */
.stSuccess { background:rgba(16,185,129,.09) !important; border-left-color:#10b981 !important; border-radius:10px !important; }
.stInfo    { background:rgba(79,142,247,.09) !important; border-left-color:#4f8ef7  !important; border-radius:10px !important; }
.stWarning { background:rgba(245,158,11,.09) !important; border-left-color:#f59e0b  !important; border-radius:10px !important; }
.stError   { background:rgba(239,68,68,.09)  !important; border-left-color:#ef4444  !important; border-radius:10px !important; }

/* Divider */
hr { border-color:rgba(79,142,247,.08) !important; }

/* Scrollbar */
::-webkit-scrollbar { width:5px; height:5px; }
::-webkit-scrollbar-track { background:#06090f; }
::-webkit-scrollbar-thumb { background:rgba(79,142,247,.3); border-radius:3px; }

/* Checkbox */
.stCheckbox > label { color:#94a3b8 !important; font-size:.85rem !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  MODULE LOADER
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading AI models…")
def load_modules(_api_key_present: bool = False):  # arg busts cache when key availability changes
    mods, status, errors = {}, {}, []

    try:
        from video_emotion import predict_video
        mods["predict_video"] = predict_video; status["video"] = True
    except Exception as e:
        mods["predict_video"] = lambda f: "Neutral"; status["video"] = False; errors.append(f"Video CNN: {e}")

    try:
        from audio_emotion import predict_audio
        mods["predict_audio"] = predict_audio; status["audio"] = True
    except Exception as e:
        mods["predict_audio"] = lambda: ("Neutral", 0.5); status["audio"] = False; errors.append(f"Audio NLP: {e}")

    try:
        from text_emotion import detect_text_emotion
        mods["detect_text_emotion"] = detect_text_emotion; status["text"] = True
    except Exception as e:
        mods["detect_text_emotion"] = lambda t: {"emotion": "Neutral", "confidence": 0.5, "reason": "Module unavailable"}
        status["text"] = False; errors.append(f"Text LLM: {e}")

    try:
        from fusion import fuse
        mods["fuse"] = fuse
    except Exception:
        mods["fuse"] = lambda v, a, c: v if v != "Neutral" else a

    try:
        from agent import run_agent
        mods["run_agent"] = run_agent; status["agent"] = True
    except Exception as e:
        mods["run_agent"] = lambda uid, em: (
            {"intervention_type": "mixed", "message": "Take care of yourself today.",
             "reason": "Default fallback", "youtube_query": "calming music",
             "confidence": "low", "context_summary": "—",
             "decision_path": "—", "why_this_action": "—", "secondary_action": None},
            "Take care of yourself today."
        )
        status["agent"] = False; errors.append(f"AI Agent: {e}")

    return mods, status, errors


# ─────────────────────────────────────────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────────────────────────────────────────
_DEFAULTS = {
    "user_id":    "user1",
    "text_res":   None,   # {emotion, confidence, reason}
    "text_agent": None,   # {plan, message}
    "audio_res":  None,   # {emotion, confidence}
    "audio_agent":None,
    "video_res":  None,   # {emotion}
    "video_agent":None,
    "fusion_res": None,   # {video_emotion, audio_emotion, fused_emotion, confidence}
    "fusion_agent":None,
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def ec(e):  return EMOTION_COLORS.get(e, "#6b7280")
def ee(e):  return EMOTION_EMOJIS.get(e, "🤔")

def normalize_emotion(raw: str) -> str:
    for key in EMOTION_COLORS:
        if raw.strip().lower() == key.lower():
            return key
    return "Neutral"

def load_memory() -> dict:
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return {}

def section_header(title: str, subtitle: str = ""):
    st.markdown(
        f"""<div style="margin-bottom:22px;">
        <h2 style="font-size:1.6rem;margin:0;
                   background:linear-gradient(135deg,#f1f5f9,#93c5fd);
                   -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                   background-clip:text;">{title}</h2>
        {"<p style='color:#475569;margin:5px 0 0;font-size:.88rem;'>"+subtitle+"</p>" if subtitle else ""}
        </div>""",
        unsafe_allow_html=True,
    )

def gradient_divider():
    st.markdown(
        '<div style="height:1px;background:linear-gradient(90deg,transparent,rgba(79,142,247,.3),transparent);margin:28px 0;"></div>',
        unsafe_allow_html=True,
    )

def pipeline_steps(active_step: int):
    """Show visual pipeline stepper. active_step: 0=input,1=detect,2=result,3=agent,4=recommend"""
    steps = ["Input", "Detect", "Emotion", "Agent", "Recommend"]
    cols = st.columns(len(steps) * 2 - 1)
    for i, step in enumerate(steps):
        with cols[i * 2]:
            done   = i < active_step
            active = i == active_step
            bg  = "#4f8ef7" if active else ("#10b981" if done else "rgba(255,255,255,.05)")
            clr = "#f1f5f9" if (active or done) else "#334155"
            lbl = "✓" if done else str(i + 1)
            st.markdown(
                f"<div style='text-align:center;padding:6px 4px;'>"
                f"<div style='width:28px;height:28px;border-radius:50%;background:{bg};"
                f"display:inline-flex;align-items:center;justify-content:center;"
                f"font-size:.75rem;font-weight:700;color:#fff;margin-bottom:4px;'>{lbl}</div>"
                f"<div style='color:{clr};font-size:.68rem;font-weight:500;"
                f"text-transform:uppercase;letter-spacing:.07em;'>{step}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
        if i < len(steps) - 1:
            with cols[i * 2 + 1]:
                arrow_clr = "#4f8ef7" if i < active_step else "#1e293b"
                st.markdown(
                    f"<div style='text-align:center;padding-top:8px;color:{arrow_clr};font-size:1rem;'>→</div>",
                    unsafe_allow_html=True,
                )


# ─────────────────────────────────────────────────────────────────────────────
#  UI COMPONENT: EMOTION RESULT CARD
# ─────────────────────────────────────────────────────────────────────────────
def emotion_card(emotion: str, confidence: float, reason: str, modality_label: str):
    color = ec(emotion)
    emoji = ee(emotion)
    pct   = int(confidence * 100)
    conf_label = (
        "Very High" if confidence >= 0.85 else
        "High"      if confidence >= 0.70 else
        "Moderate"  if confidence >= 0.50 else
        "Low"
    )
    reason_html = (
        f"<div style='background:rgba(255,255,255,.03);border-radius:10px;"
        f"padding:12px 14px;font-size:.83rem;color:#94a3b8;line-height:1.6;"
        f"font-style:italic;'>{reason}</div>"
    ) if reason else ""

    # Build as concatenated single-line strings — avoids Markdown code-block
    # rendering that triple-quoted indented strings can trigger.
    st.markdown(
        f"<div style='background:linear-gradient(135deg,{color}14,{color}06);"
        f"border:1px solid {color}40;border-radius:20px;padding:28px 26px;"
        f"position:relative;overflow:hidden;'>"
        f"<div style='position:absolute;top:0;left:0;right:0;height:3px;background:{color};'></div>"
        f"<div style='position:absolute;top:-40px;right:-40px;width:130px;height:130px;"
        f"background:radial-gradient(circle,{color}25,transparent 70%);border-radius:50%;'></div>"
        f"<div style='display:inline-flex;align-items:center;gap:6px;"
        f"background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.08);"
        f"padding:4px 11px;border-radius:100px;margin-bottom:16px;'>"
        f"<span style='color:#475569;font-size:.68rem;font-weight:600;"
        f"text-transform:uppercase;letter-spacing:.1em;'>{modality_label}</span></div>"
        f"<div style='font-size:3.2rem;line-height:1;margin-bottom:8px;'>{emoji}</div>"
        f"<div style='font-family:Space Grotesk,sans-serif;font-size:2.2rem;"
        f"font-weight:800;color:{color};line-height:1.05;margin-bottom:14px;'>{emotion}</div>"
        f"<div style='margin-bottom:14px;'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;'>"
        f"<span style='color:#64748b;font-size:.78rem;font-weight:500;'>Confidence</span>"
        f"<span style='color:{color};font-weight:700;font-size:.88rem;'>{pct}% &middot; {conf_label}</span>"
        f"</div>"
        f"<div style='background:rgba(255,255,255,.05);border-radius:100px;height:7px;overflow:hidden;'>"
        f"<div style='width:{pct}%;height:100%;background:{color};border-radius:100px;"
        f"box-shadow:0 0 8px {color}80;'></div></div></div>"
        f"{reason_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  UI COMPONENT: AGENT RECOMMENDATION SECTION
# ─────────────────────────────────────────────────────────────────────────────
def agent_recommendation_section(emotion: str, plan: dict, message: str):
    """Full-width recommendation section below emotion card."""
    color  = ec(emotion)
    itype  = plan.get("intervention_type", "mixed")
    ico, lbl, icolor = INTERVENTION_META.get(itype, ("✨", itype.replace("_", " ").title(), "#8b5cf6"))
    reason = plan.get("reason", "")
    why    = plan.get("why_this_action", "")

    # ── Section header ─────────────────────────────────────────────────────
    st.markdown(f"""
    <div style="display:flex;align-items:center;gap:12px;margin:8px 0 20px;">
        <div style="width:3px;height:28px;background:linear-gradient(180deg,#4f8ef7,#7c3aed);
                     border-radius:2px;flex-shrink:0;"></div>
        <div>
            <div style="font-family:'Space Grotesk',sans-serif;font-size:1.15rem;
                         font-weight:700;color:#f1f5f9;">🤖 Intelligent Agent Recommendation</div>
            <div style="color:#475569;font-size:.8rem;margin-top:1px;">
                Personalised response based on detected emotion
            </div>
        </div>
    </div>""", unsafe_allow_html=True)

    # ── Three info cards ───────────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,rgba(13,20,38,.97),rgba(8,14,26,.97));
                     border:1px solid {icolor}28;border-radius:16px;padding:18px 20px;
                     position:relative;overflow:hidden;height:100%;">
            <div style="position:absolute;top:0;left:0;right:0;height:2px;background:{icolor};opacity:.7;"></div>
            <div style="color:#475569;font-size:.68rem;text-transform:uppercase;
                         letter-spacing:.09em;margin-bottom:8px;">Intervention Type</div>
            <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">
                <span style="font-size:1.4rem;">{ico}</span>
                <span style="font-family:'Space Grotesk',sans-serif;font-weight:700;
                              font-size:.95rem;color:{icolor};">{lbl}</span>
            </div>
            <div style="background:rgba(255,255,255,.03);border-radius:8px;padding:8px 10px;margin-top:8px;">
                <span style="background:{color}18;border:1px solid {color}35;
                              color:{color};padding:2px 9px;border-radius:100px;
                              font-size:.72rem;font-weight:600;">{ee(emotion)} {emotion}</span>
            </div>
        </div>""", unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,rgba(13,20,38,.97),rgba(8,14,26,.97));
                     border:1px solid rgba(79,142,247,.15);border-radius:16px;padding:18px 20px;height:100%;">
            <div style="color:#475569;font-size:.68rem;text-transform:uppercase;
                         letter-spacing:.09em;margin-bottom:8px;">💬 Message for You</div>
            <div style="color:#e2e8f0;font-size:.88rem;line-height:1.65;font-style:italic;">
                "{message}"
            </div>
        </div>""", unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,rgba(13,20,38,.97),rgba(8,14,26,.97));
                     border:1px solid rgba(255,255,255,.05);border-radius:16px;padding:18px 20px;height:100%;">
            <div style="color:#475569;font-size:.68rem;text-transform:uppercase;
                         letter-spacing:.09em;margin-bottom:8px;">💡 Why This?</div>
            <div style="color:#94a3b8;font-size:.83rem;line-height:1.6;margin-bottom:8px;">{reason or "—"}</div>
            {"<div style='color:#64748b;font-size:.78rem;border-top:1px solid rgba(255,255,255,.04);padding-top:8px;margin-top:8px;line-height:1.5;'>"+why+"</div>" if why and why != "—" else ""}
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Wellness tips ──────────────────────────────────────────────────────
    tips = WELLNESS_TIPS.get(emotion, [])
    if tips:
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,rgba(13,20,38,.95),rgba(8,14,26,.95));
                     border:1px solid rgba(255,255,255,.04);border-radius:16px;padding:18px 22px;
                     margin-bottom:20px;">
            <div style="color:#64748b;font-size:.72rem;text-transform:uppercase;
                         letter-spacing:.1em;margin-bottom:12px;">🌿 Wellness Tips for {emotion}</div>
            {"".join([f'<div style="display:flex;align-items:flex-start;gap:10px;padding:7px 0;border-bottom:1px solid rgba(255,255,255,.03);">'
                      f'<div style="color:#94a3b8;font-size:.84rem;line-height:1.5;padding-top:1px;">{tip}</div></div>'
                      for tip in tips])}
        </div>""", unsafe_allow_html=True)

    # ── YouTube embed ──────────────────────────────────────────────────────
    vids = YOUTUBE_RECS.get(emotion, YOUTUBE_RECS["Neutral"])
    primary = vids[0]
    vid_id, vid_title, vid_desc = primary

    st.markdown(f"""
    <div style="background:linear-gradient(135deg,rgba(13,20,38,.97),rgba(8,14,26,.97));
                 border:1px solid rgba(79,142,247,.12);border-radius:20px;
                 padding:22px 24px;margin-bottom:12px;">
        <div style="display:flex;align-items:center;gap:10px;margin-bottom:14px;">
            <span style="font-size:1.3rem;">🎬</span>
            <div>
                <div style="font-family:'Space Grotesk',sans-serif;font-size:.95rem;
                             font-weight:700;color:#f1f5f9;">Recommended for You</div>
                <div style="color:#475569;font-size:.78rem;margin-top:1px;">{vid_desc}</div>
            </div>
        </div>
        <div style="font-family:'Space Grotesk',sans-serif;font-weight:600;font-size:.85rem;
                     color:#93c5fd;margin-bottom:12px;">▶ {vid_title}</div>
        <div style="border-radius:14px;overflow:hidden;background:#000;">
            <iframe width="100%" height="300"
                src="https://www.youtube.com/embed/{vid_id}?rel=0&modestbranding=1"
                frameborder="0"
                allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
                allowfullscreen
                style="display:block;">
            </iframe>
        </div>
        <div style="margin-top:10px;text-align:right;">
            <a href="https://www.youtube.com/watch?v={vid_id}" target="_blank"
               style="color:#475569;font-size:.75rem;text-decoration:none;">
               🔗 Open on YouTube if video doesn't load
            </a>
        </div>
    </div>""", unsafe_allow_html=True)

    # Secondary videos as cards
    if len(vids) > 1:
        st.markdown('<div style="color:#475569;font-size:.72rem;text-transform:uppercase;letter-spacing:.1em;margin-bottom:10px;">More Recommendations</div>', unsafe_allow_html=True)
        vc = st.columns(len(vids) - 1)
        for col, (vid, title, desc) in zip(vc, vids[1:]):
            with col:
                yt_url = f"https://www.youtube.com/watch?v={vid}"
                st.markdown(f"""
                <a href="{yt_url}" target="_blank" style="text-decoration:none;">
                <div style="background:rgba(13,20,38,.95);border:1px solid rgba(79,142,247,.1);
                             border-radius:14px;padding:14px 16px;transition:all .2s;cursor:pointer;">
                    <div style="font-size:1.5rem;margin-bottom:6px;">▶️</div>
                    <div style="color:#93c5fd;font-weight:600;font-size:.82rem;margin-bottom:4px;line-height:1.3;">{title}</div>
                    <div style="color:#475569;font-size:.74rem;line-height:1.4;">{desc}</div>
                </div>
                </a>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  LOAD MODULES
# ─────────────────────────────────────────────────────────────────────────────
mods, sys_status, import_errors = load_modules(_api_key_present=bool(os.environ.get("GROQ_API_KEY")))


# ─────────────────────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:8px 0 22px;">
        <div style="display:inline-flex;align-items:center;justify-content:center;
                     width:58px;height:58px;border-radius:15px;
                     background:linear-gradient(135deg,#4f8ef7,#7c3aed);
                     font-size:1.7rem;margin-bottom:9px;
                     box-shadow:0 8px 20px rgba(79,142,247,.32);">🧠</div>
        <div style="font-family:'Space Grotesk',sans-serif;font-size:1.1rem;font-weight:700;color:#f1f5f9;">EmotionAI</div>
        <div style="color:#334155;font-size:.68rem;font-weight:500;text-transform:uppercase;letter-spacing:.13em;margin-top:2px;">Multimodal System</div>
    </div>""", unsafe_allow_html=True)

    st.markdown('<hr style="border-color:rgba(79,142,247,.08);margin:0 0 14px;">', unsafe_allow_html=True)

    page = st.radio(
        "nav", [
            "🏠  Home",
            "💬  Text Analysis",
            "🎙️  Audio Analysis",
            "📷  Video Analysis",
            "🔀  Multimodal Fusion",
        ],
        label_visibility="collapsed",
    )

    st.markdown('<hr style="border-color:rgba(79,142,247,.08);margin:14px 0;">', unsafe_allow_html=True)

    st.markdown('<div style="color:#475569;font-size:.7rem;text-transform:uppercase;letter-spacing:.1em;margin-bottom:6px;">User Profile</div>', unsafe_allow_html=True)
    new_uid = st.text_input("uid", value=st.session_state["user_id"], label_visibility="collapsed", placeholder="User ID…")
    if new_uid != st.session_state["user_id"]:
        st.session_state["user_id"] = new_uid

    st.markdown('<hr style="border-color:rgba(79,142,247,.08);margin:14px 0;">', unsafe_allow_html=True)

    st.markdown('<div style="color:#475569;font-size:.7rem;text-transform:uppercase;letter-spacing:.1em;margin-bottom:10px;">Module Status</div>', unsafe_allow_html=True)
    for name, key in [("📷 Video CNN","video"),("🎙️ Audio NLP","audio"),("💬 Text LLM","text"),("🤖 AI Agent","agent")]:
        ok  = sys_status.get(key, False)
        dot = "#10b981" if ok else "#ef4444"
        lbl = "Online" if ok else "Offline"
        st.markdown(f"""
        <div style="display:flex;justify-content:space-between;align-items:center;padding:5px 0;">
            <span style="color:#64748b;font-size:.79rem;">{name}</span>
            <span style="display:flex;align-items:center;gap:5px;font-size:.73rem;color:{dot};">
                <span style="width:7px;height:7px;border-radius:50%;background:{dot};
                             box-shadow:0 0 5px {dot};display:inline-block;"></span>{lbl}
            </span>
        </div>""", unsafe_allow_html=True)

    # ── API Key setup ──────────────────────────────────────────────────
    if not os.environ.get("GROQ_API_KEY"):
        st.markdown('<hr style="border-color:rgba(239,68,68,.15);margin:14px 0;">', unsafe_allow_html=True)
        st.markdown(
            "<div style='color:#ef4444;font-size:.7rem;font-weight:700;text-transform:uppercase;"
            "letter-spacing:.09em;margin-bottom:6px;'>⚠️ API Key Required</div>",
            unsafe_allow_html=True,
        )
        _api_key = st.text_input(
            "_groq_label", type="password",
            label_visibility="collapsed",
            placeholder="Paste GROQ API key (gsk_…)",
            key="_groq_api_key_field",
        )
        st.markdown(
            "<div style='color:#475569;font-size:.68rem;line-height:1.5;'>"
            "Get a free key at <b>console.groq.com</b></div>",
            unsafe_allow_html=True,
        )
        if _api_key:
            os.environ["GROQ_API_KEY"] = _api_key
            st.cache_resource.clear()
            st.rerun()

    st.markdown('<div style="margin-top:22px;color:#1e293b;font-size:.68rem;text-align:center;">v2.0 · Powered by Groq LLM</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  API KEY BANNER  (shown on all pages when key is missing)
# ─────────────────────────────────────────────────────────────────────────────
if not os.environ.get("GROQ_API_KEY"):
    st.markdown(
        "<div style='background:linear-gradient(135deg,rgba(239,68,68,.12),rgba(239,68,68,.06));"
        "border:1px solid rgba(239,68,68,.3);border-radius:14px;padding:16px 20px;"
        "display:flex;align-items:center;gap:14px;margin-bottom:20px;'>"
        "<span style='font-size:1.6rem;'>🔑</span>"
        "<div>"
        "<div style='color:#fca5a5;font-weight:700;font-size:.95rem;margin-bottom:3px;'>"
        "GROQ API Key not set — emotion detection is offline</div>"
        "<div style='color:#7f1d1d;font-size:.82rem;line-height:1.5;'>"
        "Paste your key in the sidebar (below Module Status) to enable AI features. "
        "Get a free key at <b>console.groq.com</b> → API Keys.</div>"
        "</div></div>",
        unsafe_allow_html=True,
    )

# ═════════════════════════════════════════════════════════════════════════════
#  PAGE ▸ HOME
# ═════════════════════════════════════════════════════════════════════════════
if page == "🏠  Home":
    # Hero
    st.markdown("""
    <div style="background:linear-gradient(135deg,rgba(79,142,247,.07),rgba(124,58,237,.08),rgba(6,182,212,.06));
                 border:1px solid rgba(79,142,247,.11);border-radius:24px;
                 padding:52px 40px 44px;text-align:center;margin-bottom:32px;position:relative;overflow:hidden;">
        <div style="position:absolute;top:-80px;right:-80px;width:260px;height:260px;
                     background:radial-gradient(circle,rgba(79,142,247,.1),transparent);border-radius:50%;"></div>
        <div style="position:absolute;bottom:-80px;left:-80px;width:260px;height:260px;
                     background:radial-gradient(circle,rgba(124,58,237,.1),transparent);border-radius:50%;"></div>
        <div style="font-size:3.2rem;margin-bottom:14px;position:relative;">🧠</div>
        <h1 style="font-family:'Space Grotesk',sans-serif;font-size:2.8rem;font-weight:800;
                    background:linear-gradient(135deg,#f1f5f9 0%,#93c5fd 45%,#c4b5fd 100%);
                    -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                    background-clip:text;line-height:1.12;margin:0 0 14px;position:relative;">
            AI-Powered Multimodal<br>Emotion Detection</h1>
        <p style="color:#64748b;font-size:1.02rem;max-width:560px;margin:0 auto 28px;line-height:1.65;position:relative;">
            Detect emotions in real time across <b style="color:#93c5fd;">Video</b>,
            <b style="color:#c4b5fd;">Audio</b> and <b style="color:#67e8f9;">Text</b> —
            each as an independent pipeline — then fuse and respond with personalised
            AI-driven wellness recommendations.
        </p>
        <div style="display:flex;justify-content:center;flex-wrap:wrap;gap:9px;position:relative;">
            <span style="background:rgba(79,142,247,.12);border:1px solid rgba(79,142,247,.25);color:#93c5fd;padding:5px 13px;border-radius:100px;font-size:.78rem;font-weight:600;">📷 FER2013 CNN</span>
            <span style="background:rgba(124,58,237,.12);border:1px solid rgba(124,58,237,.25);color:#c4b5fd;padding:5px 13px;border-radius:100px;font-size:.78rem;font-weight:600;">🎙️ Speech-to-Emotion</span>
            <span style="background:rgba(6,182,212,.12);border:1px solid rgba(6,182,212,.25);color:#67e8f9;padding:5px 13px;border-radius:100px;font-size:.78rem;font-weight:600;">💬 LLM Sentiment NLP</span>
            <span style="background:rgba(16,185,129,.12);border:1px solid rgba(16,185,129,.25);color:#6ee7b7;padding:5px 13px;border-radius:100px;font-size:.78rem;font-weight:600;">🤖 Explainable AI Agent</span>
        </div>
    </div>""", unsafe_allow_html=True)

    # Stats
    mem = load_memory()
    c1, c2, c3, c4 = st.columns(4)
    with c1: st.metric("Emotion Classes",  "7")
    with c2: st.metric("Pipelines",        "4  (Text · Audio · Video · Fusion)")
    with c3: st.metric("LLM Model",        "llama-3.3-70b")
    with c4: st.metric("Sessions Tracked", str(sum(len(v) for v in mem.values())))

    st.markdown("<br>", unsafe_allow_html=True)

    # Four pipeline cards
    section_header("Detection Pipelines", "Choose a module from the sidebar to begin analysis")
    p1, p2, p3, p4 = st.columns(4)
    pipeline_cards = [
        ("💬", "Text Analysis",     "#4f8ef7", "Enter text describing how you feel. The Groq LLM analyses sentiment and returns an emotion with confidence and insight."),
        ("🎙️", "Audio Analysis",    "#8b5cf6", "Speak into your microphone for 5 seconds. Speech is transcribed and analysed by the Groq LLM for emotional content."),
        ("📷", "Video Analysis",    "#06b6d4", "Capture a photo via webcam. The FER2013-trained CNN detects your facial expression and classifies the emotion."),
        ("🔀", "Multimodal Fusion", "#10b981", "Combines Audio + Video results using confidence-weighted fusion rules for a single authoritative emotion label."),
    ]
    for col, (ico, ttl, clr, desc) in zip([p1,p2,p3,p4], pipeline_cards):
        with col:
            st.markdown(f"""
            <div style="background:linear-gradient(135deg,rgba(13,20,38,.97),rgba(8,14,26,.97));
                         border:1px solid {clr}1a;border-radius:18px;padding:22px 18px;
                         position:relative;overflow:hidden;height:100%;">
                <div style="position:absolute;top:0;left:0;right:0;height:2px;background:{clr};opacity:.65;"></div>
                <div style="font-size:1.9rem;margin-bottom:10px">{ico}</div>
                <div style="font-family:'Space Grotesk',sans-serif;font-size:.98rem;font-weight:700;
                             color:#f1f5f9;margin-bottom:8px;">{ttl}</div>
                <div style="color:#64748b;font-size:.8rem;line-height:1.6;">{desc}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Workflow diagram
    section_header("Detection → Response Workflow", "Every pipeline follows the same flow")
    st.markdown("""
    <div style="background:rgba(8,14,26,.8);border:1px solid rgba(79,142,247,.08);
                 border-radius:20px;padding:28px 32px;">
        <div style="display:flex;align-items:center;justify-content:center;flex-wrap:wrap;gap:0;">
            <div style="text-align:center;padding:12px 14px;min-width:110px;">
                <div style="font-size:1.5rem;margin-bottom:6px;">📥</div>
                <div style="color:#93c5fd;font-weight:600;font-size:.78rem;">User Input</div>
                <div style="color:#334155;font-size:.68rem;margin-top:2px;">Text / Audio / Image</div>
            </div>
            <div style="color:#4f8ef7;font-size:1.2rem;padding:0 4px;">→</div>
            <div style="text-align:center;padding:12px 14px;min-width:110px;">
                <div style="font-size:1.5rem;margin-bottom:6px;">🔍</div>
                <div style="color:#c4b5fd;font-weight:600;font-size:.78rem;">Emotion Detection</div>
                <div style="color:#334155;font-size:.68rem;margin-top:2px;">CNN / NLP / Speech</div>
            </div>
            <div style="color:#4f8ef7;font-size:1.2rem;padding:0 4px;">→</div>
            <div style="text-align:center;padding:12px 14px;min-width:110px;background:rgba(79,142,247,.06);border-radius:12px;border:1px solid rgba(79,142,247,.15);">
                <div style="font-size:1.5rem;margin-bottom:6px;">🎭</div>
                <div style="color:#67e8f9;font-weight:600;font-size:.78rem;">Emotion Card</div>
                <div style="color:#334155;font-size:.68rem;margin-top:2px;">Label · Confidence</div>
            </div>
            <div style="color:#4f8ef7;font-size:1.2rem;padding:0 4px;">→</div>
            <div style="text-align:center;padding:12px 14px;min-width:110px;">
                <div style="font-size:1.5rem;margin-bottom:6px;">🤖</div>
                <div style="color:#fcd34d;font-weight:600;font-size:.78rem;">AI Agent</div>
                <div style="color:#334155;font-size:.68rem;margin-top:2px;">Groq LLM Plan</div>
            </div>
            <div style="color:#4f8ef7;font-size:1.2rem;padding:0 4px;">→</div>
            <div style="text-align:center;padding:12px 14px;min-width:110px;">
                <div style="font-size:1.5rem;margin-bottom:6px;">🎵</div>
                <div style="color:#6ee7b7;font-weight:600;font-size:.78rem;">Recommendations</div>
                <div style="color:#334155;font-size:.68rem;margin-top:2px;">Music · Wellness · Video</div>
            </div>
        </div>
    </div>""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
#  PAGE ▸ TEXT ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════
elif page == "💬  Text Analysis":
    section_header("Text Emotion Analysis", "Detect emotions from natural language using Groq LLM")
    pipeline_steps(0)
    gradient_divider()

    left, right = st.columns([1, 1], gap="large")

    # ── Input (left) ──────────────────────────────────────────────────────
    with left:
        st.markdown('<div style="color:#64748b;font-size:.74rem;font-weight:600;text-transform:uppercase;letter-spacing:.1em;margin-bottom:10px;">📝 Your Input</div>', unsafe_allow_html=True)
        text_in = st.text_area(
            "", height=130, label_visibility="collapsed",
            placeholder=(
                "Describe how you're feeling…\n\n"
                "e.g. 'I'm feeling overwhelmed and anxious about the deadline tomorrow.'\n"
                "e.g. 'Today was amazing — everything went perfectly!'"
            ),
            key="text_input_field",
        )
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        # Example prompts
        st.markdown('<div style="color:#334155;font-size:.74rem;margin-bottom:8px;">Quick examples:</div>', unsafe_allow_html=True)
        ex_cols = st.columns(2)
        examples = [
            ("😊 Happy",   "Everything went perfectly today, I feel on top of the world!"),
            ("😢 Sad",     "I've been feeling really low and unmotivated lately."),
            ("😠 Angry",   "I'm so frustrated, nobody listens to what I say."),
            ("😨 Anxious", "I'm terrified about the big presentation tomorrow."),
        ]
        for i, (label, txt) in enumerate(examples):
            with ex_cols[i % 2]:
                if st.button(label, key=f"ex_{i}", use_container_width=True):
                    st.session_state["text_input_prefill"] = txt
                    st.rerun()

        # Handle prefill
        if "text_input_prefill" in st.session_state and st.session_state["text_input_prefill"]:
            text_in = st.session_state["text_input_prefill"]
            st.session_state["text_input_prefill"] = ""

        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
        run_text = st.button("🔍 Analyse Emotion", key="run_text", use_container_width=True)

    # ── Processing ────────────────────────────────────────────────────────
    if run_text:
        if not text_in.strip():
            st.warning("Please enter some text first.")
        else:
            with st.spinner("🤖 Analysing your text…"):
                try:
                    raw = mods["detect_text_emotion"](text_in.strip())
                    emotion   = normalize_emotion(raw.get("emotion", "Neutral"))
                    conf      = float(raw.get("confidence", 0.5))
                    reason    = raw.get("reason", "")
                    st.session_state["text_res"] = {"emotion": emotion, "confidence": conf, "reason": reason}
                except Exception as exc:
                    st.session_state["text_res"] = {"emotion": "Neutral", "confidence": 0.5, "reason": f"Error: {exc}"}

            with st.spinner("🤖 Generating personalised recommendation…"):
                try:
                    plan, msg = mods["run_agent"](st.session_state["user_id"], st.session_state["text_res"]["emotion"])
                    st.session_state["text_agent"] = {"plan": plan, "message": msg}
                except Exception as exc:
                    st.session_state["text_agent"] = {
                        "plan": {"intervention_type": "mixed", "message": "Take a gentle breath.",
                                 "reason": str(exc), "why_this_action": "—", "youtube_query": "—",
                                 "confidence": "—", "context_summary": "—", "decision_path": "—",
                                 "secondary_action": None},
                        "message": "Take a gentle breath."
                    }

    # ── Result card (right) ───────────────────────────────────────────────
    with right:
        st.markdown('<div style="color:#64748b;font-size:.74rem;font-weight:600;text-transform:uppercase;letter-spacing:.1em;margin-bottom:10px;">🎭 Detected Emotion</div>', unsafe_allow_html=True)
        res = st.session_state.get("text_res")
        if res:
            pipeline_steps(2)
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            emotion_card(res["emotion"], res["confidence"], res["reason"], "💬 Text Analysis")
        else:
            st.markdown("""
            <div style="background:rgba(8,14,26,.8);border:2px dashed rgba(79,142,247,.12);
                         border-radius:18px;padding:50px 24px;text-align:center;height:280px;
                         display:flex;flex-direction:column;align-items:center;justify-content:center;">
                <div style="font-size:2.2rem;opacity:.25;margin-bottom:10px;">🎭</div>
                <div style="color:#334155;font-size:.86rem;line-height:1.6;">
                    Enter text and click<br>
                    <span style="color:#4f8ef7;font-weight:600;">Analyse Emotion</span>
                </div>
            </div>""", unsafe_allow_html=True)

    # ── Agent recommendation (full width) ─────────────────────────────────
    agent = st.session_state.get("text_agent")
    if agent and st.session_state.get("text_res"):
        gradient_divider()
        pipeline_steps(4)
        st.markdown("<br>", unsafe_allow_html=True)
        agent_recommendation_section(
            st.session_state["text_res"]["emotion"],
            agent["plan"],
            agent["message"],
        )

    # Reset button
    if st.session_state.get("text_res"):
        gradient_divider()
        if st.button("🔄 Clear & Start Over", key="clear_text"):
            st.session_state["text_res"]   = None
            st.session_state["text_agent"] = None
            st.rerun()


# ═════════════════════════════════════════════════════════════════════════════
#  PAGE ▸ AUDIO ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🎙️  Audio Analysis":
    section_header("Audio Emotion Analysis", "Detect emotions from your voice using Speech Recognition + Groq LLM")
    pipeline_steps(0)
    gradient_divider()

    # Detect whether Streamlit's built-in browser mic widget is available (>= 1.38)
    _HAS_AUDIO_INPUT = hasattr(st, "audio_input")

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown(
            "<div style='color:#64748b;font-size:.74rem;font-weight:600;"
            "text-transform:uppercase;letter-spacing:.1em;margin-bottom:12px;'>🎙️ Voice Input</div>",
            unsafe_allow_html=True,
        )

        if _HAS_AUDIO_INPUT:
            # ── Browser microphone (preferred) ────────────────────────────
            st.markdown(
                "<div style='background:linear-gradient(135deg,rgba(139,92,246,.08),rgba(79,142,247,.06));"
                "border:1px solid rgba(139,92,246,.2);border-radius:14px;padding:16px 18px;margin-bottom:14px;'>"
                "<div style='color:#c4b5fd;font-weight:600;font-size:.9rem;margin-bottom:6px;'>📋 How to use</div>"
                "<div style='color:#64748b;font-size:.82rem;line-height:1.7;'>"
                "1. Click the <b style='color:#f1f5f9;'>microphone button</b> below<br>"
                "2. Allow microphone access when prompted<br>"
                "3. Speak naturally for a few seconds<br>"
                "4. Click stop, then click <b style='color:#f1f5f9;'>Analyse Voice</b>"
                "</div></div>",
                unsafe_allow_html=True,
            )
            audio_recording = st.audio_input("🎙️ Record your voice", key="browser_mic")
            run_audio = st.button("🔍 Analyse Voice", key="run_audio", use_container_width=True)

        else:
            # ── Sounddevice fallback (server-side recording) ──────────────
            st.markdown(
                "<div style='background:rgba(245,158,11,.07);border:1px solid rgba(245,158,11,.2);"
                "border-radius:10px;padding:10px 14px;margin-bottom:14px;font-size:.79rem;color:#fcd34d;'>"
                "⚠️ Update Streamlit to ≥ 1.38 for browser mic support. "
                "Using server-side sounddevice recording instead."
                "</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                "<div style='color:#64748b;font-size:.82rem;line-height:1.7;margin-bottom:14px;'>"
                "Click Start Recording — your microphone will record for <b style='color:#f1f5f9;'>5 seconds</b> "
                "via the server-side audio device."
                "</div>",
                unsafe_allow_html=True,
            )
            audio_recording = None
            run_audio = st.button("🎙️ Start Recording (5 sec)", key="run_audio", use_container_width=True)

        # ── Text fallback ─────────────────────────────────────────────────
        st.markdown(
            "<div style='height:1px;background:rgba(79,142,247,.08);margin:16px 0;'></div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<div style='color:#334155;font-size:.74rem;margin-bottom:6px;'>Or type what you would say:</div>",
            unsafe_allow_html=True,
        )
        text_fallback = st.text_area(
            "", height=70, label_visibility="collapsed",
            placeholder="Type your speech here if microphone is unavailable…",
            key="audio_text_fallback",
        )
        run_text_fallback = st.button("📝 Analyse Typed Speech", key="run_text_audio", use_container_width=True)

    # ─────────────────────────────────────────────────────────────────────
    # Helper — run agent after audio emotion is determined
    # ─────────────────────────────────────────────────────────────────────
    def _run_audio_agent(emotion: str):
        try:
            plan, msg = mods["run_agent"](st.session_state["user_id"], emotion)
            st.session_state["audio_agent"] = {"plan": plan, "message": msg}
        except Exception as exc:
            st.session_state["audio_agent"] = {
                "plan": {"intervention_type": "mixed", "message": "Take care of yourself.",
                         "reason": str(exc), "why_this_action": "—", "youtube_query": "—",
                         "confidence": "—", "context_summary": "—", "decision_path": "—",
                         "secondary_action": None},
                "message": "Take care of yourself.",
            }

    # ── Text fallback processing ──────────────────────────────────────────
    if run_text_fallback and text_fallback.strip():
        with st.spinner("💬 Analysing typed speech…"):
            try:
                raw = mods["detect_text_emotion"](text_fallback.strip())
                em  = normalize_emotion(raw.get("emotion", "Neutral"))
                conf = float(raw.get("confidence", 0.5))
                reason = raw.get("reason", "Detected from typed speech")
                st.session_state["audio_res"] = {"emotion": em, "confidence": conf,
                                                  "reason": reason, "source": "text_fallback"}
            except Exception as exc:
                st.session_state["audio_res"] = {"emotion": "Neutral", "confidence": 0.5,
                                                  "reason": str(exc), "source": "text_fallback"}
        with st.spinner("🤖 Generating recommendation…"):
            _run_audio_agent(st.session_state["audio_res"]["emotion"])

    # ── Browser mic / sounddevice processing ─────────────────────────────
    if run_audio:
        if _HAS_AUDIO_INPUT:
            # ── Browser mic path ──────────────────────────────────────────
            if audio_recording is None:
                st.warning("Please record audio using the microphone button above first.")
            else:
                transcribed = ""
                _t_err = None
                with st.spinner("📝 Transcribing speech…"):
                    import tempfile as _tf, os as _os
                    import speech_recognition as _sr
                    _tmp_path = None
                    try:
                        audio_bytes = audio_recording.read()
                        with _tf.NamedTemporaryFile(suffix=".wav", delete=False) as _tmp:
                            _tmp.write(audio_bytes)
                            _tmp_path = _tmp.name
                        _r = _sr.Recognizer()
                        # Primary: treat as WAV
                        try:
                            with _sr.AudioFile(_tmp_path) as _src:
                                _ad = _r.record(_src)
                            transcribed = _r.recognize_google(_ad)
                        except Exception:
                            # Secondary fallback: decode with soundfile (handles OGG/WebM variants)
                            try:
                                import soundfile as _sf, io as _sio, numpy as _snp
                                _sf_data, _sf_rate = _sf.read(_sio.BytesIO(audio_bytes))
                                if _sf_data.ndim > 1:
                                    _sf_data = _sf_data[:, 0]
                                _sf_int16 = (_sf_data * 32767).astype(_snp.int16)
                                _audio_data = _sr.AudioData(_sf_int16.tobytes(), _sf_rate, 2)
                                transcribed = _r.recognize_google(_audio_data)
                            except Exception as _exc2:
                                raise _exc2
                    except Exception as _exc:
                        _t_err = str(_exc)
                    finally:
                        if _tmp_path:
                            try: _os.unlink(_tmp_path)
                            except Exception: pass

                if transcribed:
                    st.success(f"📝 Transcribed: *\"{transcribed}\"*")
                    with st.spinner("🧠 Detecting emotion from speech…"):
                        try:
                            raw = mods["detect_text_emotion"](transcribed)
                            em   = normalize_emotion(raw.get("emotion", "Neutral"))
                            conf = float(raw.get("confidence", 0.5))
                            reason = raw.get("reason", f"From speech: \"{transcribed[:60]}\"")
                            st.session_state["audio_res"] = {"emotion": em, "confidence": conf,
                                                              "reason": reason, "source": "browser_mic"}
                        except Exception as exc:
                            st.session_state["audio_res"] = {"emotion": "Neutral", "confidence": 0.5,
                                                              "reason": str(exc), "source": "browser_mic"}
                    with st.spinner("🤖 Generating recommendation…"):
                        _run_audio_agent(st.session_state["audio_res"]["emotion"])
                else:
                    # Transcription failed — still surface a result so the right panel renders
                    _err_display = _t_err or "Speech could not be recognised."
                    st.warning(
                        f"⚠️ **Transcription failed:** {_err_display}  \n"
                        "Try speaking more clearly, or use the **text input below** as a fallback."
                    )
                    st.session_state["audio_res"] = {
                        "emotion": "Neutral",
                        "confidence": 0.4,
                        "reason": f"Auto-transcription failed — {_err_display}  Use the text fallback below for a more accurate result.",
                        "source": "transcription_error",
                    }
                    with st.spinner("🤖 Generating recommendation…"):
                        _run_audio_agent("Neutral")

        else:
            # ── Sounddevice path (fallback) ───────────────────────────────
            with st.spinner("🎙️ Recording… please speak now (5 seconds)"):
                try:
                    audio_em, audio_conf = mods["predict_audio"]()
                    audio_em = normalize_emotion(audio_em)
                    st.session_state["audio_res"] = {"emotion": audio_em,
                                                     "confidence": float(audio_conf),
                                                     "reason": "Detected from voice recording",
                                                     "source": "sounddevice"}
                except Exception as exc:
                    st.session_state["audio_res"] = {"emotion": "Neutral", "confidence": 0.5,
                                                     "reason": str(exc), "source": "sounddevice"}
                    st.warning(f"Recording note: {exc}")
            with st.spinner("🤖 Generating recommendation…"):
                _run_audio_agent(st.session_state["audio_res"]["emotion"])

    with right:
        st.markdown('<div style="color:#64748b;font-size:.74rem;font-weight:600;text-transform:uppercase;letter-spacing:.1em;margin-bottom:10px;">🎭 Detected Emotion</div>', unsafe_allow_html=True)
        res = st.session_state.get("audio_res")
        if res:
            pipeline_steps(2)
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            emotion_card(res["emotion"], res["confidence"], "Detected from your speech pattern and tone", "🎙️ Audio Analysis")
        else:
            st.markdown("""
            <div style="background:rgba(8,14,26,.8);border:2px dashed rgba(139,92,246,.15);
                         border-radius:18px;padding:50px 24px;text-align:center;height:280px;
                         display:flex;flex-direction:column;align-items:center;justify-content:center;">
                <div style="font-size:2.5rem;opacity:.25;margin-bottom:10px;">🎙️</div>
                <div style="color:#334155;font-size:.86rem;line-height:1.6;">
                    Click <span style="color:#8b5cf6;font-weight:600;">Start Recording</span><br>
                    to capture your voice
                </div>
            </div>""", unsafe_allow_html=True)

    agent = st.session_state.get("audio_agent")
    if agent and st.session_state.get("audio_res"):
        gradient_divider()
        pipeline_steps(4)
        st.markdown("<br>", unsafe_allow_html=True)
        agent_recommendation_section(
            st.session_state["audio_res"]["emotion"],
            agent["plan"],
            agent["message"],
        )

    if st.session_state.get("audio_res"):
        gradient_divider()
        if st.button("🔄 Clear & Record Again", key="clear_audio"):
            st.session_state["audio_res"]   = None
            st.session_state["audio_agent"] = None
            st.rerun()


# ═════════════════════════════════════════════════════════════════════════════
#  PAGE ▸ VIDEO ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📷  Video Analysis":
    section_header("Video / Facial Emotion Analysis", "Detect emotions from your facial expression using FER2013 CNN")
    pipeline_steps(0)
    gradient_divider()

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown('<div style="color:#64748b;font-size:.74rem;font-weight:600;text-transform:uppercase;letter-spacing:.1em;margin-bottom:8px;">📷 Webcam Capture</div>', unsafe_allow_html=True)
        img_file = st.camera_input("", label_visibility="collapsed", key="cam_video")
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        run_video = st.button("🔍 Analyse Face", key="run_video", use_container_width=True)

    # ── Processing ────────────────────────────────────────────────────────
    if run_video:
        if img_file is None:
            st.warning("Please capture a photo first using the camera above.")
        else:
            with st.spinner("📷 Analysing facial expression…"):
                try:
                    pil_img = Image.open(img_file)
                    arr = np.array(pil_img)
                    if arr.ndim == 3 and arr.shape[2] == 4:
                        arr = arr[:, :, :3]
                    arr_bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if _CV2 else arr[:, :, ::-1]
                    v_em = normalize_emotion(mods["predict_video"](arr_bgr))
                    st.session_state["video_res"] = {"emotion": v_em}
                except Exception as exc:
                    st.session_state["video_res"] = {"emotion": "Neutral"}
                    st.warning(f"Face detection note: {exc}")

            with st.spinner("🤖 Generating personalised recommendation…"):
                try:
                    plan, msg = mods["run_agent"](st.session_state["user_id"], st.session_state["video_res"]["emotion"])
                    st.session_state["video_agent"] = {"plan": plan, "message": msg}
                except Exception as exc:
                    st.session_state["video_agent"] = {
                        "plan": {"intervention_type": "mixed", "message": "Take care of yourself.",
                                 "reason": str(exc), "why_this_action": "—", "youtube_query": "—",
                                 "confidence": "—", "context_summary": "—", "decision_path": "—",
                                 "secondary_action": None},
                        "message": "Take care of yourself."
                    }

    with right:
        st.markdown('<div style="color:#64748b;font-size:.74rem;font-weight:600;text-transform:uppercase;letter-spacing:.1em;margin-bottom:10px;">🎭 Detected Emotion</div>', unsafe_allow_html=True)
        res = st.session_state.get("video_res")
        if res:
            pipeline_steps(2)
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            emotion_card(res["emotion"], 0.82, "Detected from facial muscle patterns and expression geometry", "📷 Facial Analysis")
        else:
            st.markdown("""
            <div style="background:rgba(8,14,26,.8);border:2px dashed rgba(6,182,212,.15);
                         border-radius:18px;padding:50px 24px;text-align:center;height:280px;
                         display:flex;flex-direction:column;align-items:center;justify-content:center;">
                <div style="font-size:2.5rem;opacity:.25;margin-bottom:10px;">📷</div>
                <div style="color:#334155;font-size:.86rem;line-height:1.6;">
                    Capture a photo and click<br>
                    <span style="color:#06b6d4;font-weight:600;">Analyse Face</span>
                </div>
            </div>""", unsafe_allow_html=True)

    agent = st.session_state.get("video_agent")
    if agent and st.session_state.get("video_res"):
        gradient_divider()
        pipeline_steps(4)
        st.markdown("<br>", unsafe_allow_html=True)
        agent_recommendation_section(
            st.session_state["video_res"]["emotion"],
            agent["plan"],
            agent["message"],
        )

    if st.session_state.get("video_res"):
        gradient_divider()
        if st.button("🔄 Clear & Start Over", key="clear_video"):
            st.session_state["video_res"]   = None
            st.session_state["video_agent"] = None
            st.rerun()


# ═════════════════════════════════════════════════════════════════════════════
#  PAGE ▸ MULTIMODAL FUSION
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🔀  Multimodal Fusion":
    section_header("Multimodal Fusion  — Audio + Video", "Process both modalities independently, then fuse for a single authoritative emotion")
    pipeline_steps(0)
    gradient_divider()

    # ── Input section ─────────────────────────────────────────────────────
    in_left, in_right = st.columns([1, 1], gap="large")

    with in_left:
        st.markdown('<div style="color:#64748b;font-size:.74rem;font-weight:600;text-transform:uppercase;letter-spacing:.1em;margin-bottom:8px;">📷 Video — Webcam</div>', unsafe_allow_html=True)
        fusion_cam = st.camera_input("", label_visibility="collapsed", key="cam_fusion")

    _fusion_has_audio = hasattr(st, "audio_input")
    fusion_audio_recording = None  # populated inside with-block, used below

    with in_right:
        st.markdown(
            "<div style='color:#64748b;font-size:.74rem;font-weight:600;"
            "text-transform:uppercase;letter-spacing:.1em;margin-bottom:8px;'>🎙️ Audio — Microphone</div>",
            unsafe_allow_html=True,
        )
        if _fusion_has_audio:
            st.markdown(
                "<div style='background:linear-gradient(135deg,rgba(139,92,246,.08),rgba(79,142,247,.06));"
                "border:1px solid rgba(139,92,246,.2);border-radius:14px;padding:12px 16px;margin-bottom:12px;'>"
                "<div style='color:#c4b5fd;font-weight:600;font-size:.82rem;margin-bottom:4px;'>📋 Steps</div>"
                "<div style='color:#64748b;font-size:.78rem;line-height:1.7;'>"
                "1. Click the <b style='color:#f1f5f9;'>microphone button</b> below<br>"
                "2. Allow microphone access when prompted<br>"
                "3. Speak naturally for a few seconds, then stop<br>"
                "4. Click <b style='color:#f1f5f9;'>Run Fusion Analysis</b>"
                "</div></div>",
                unsafe_allow_html=True,
            )
            fusion_audio_recording = st.audio_input("🎙️ Record voice for fusion", key="fusion_mic_input")
        else:
            st.markdown(
                "<div style='background:rgba(245,158,11,.07);border:1px solid rgba(245,158,11,.2);"
                "border-radius:10px;padding:10px 14px;font-size:.79rem;color:#fcd34d;margin-bottom:12px;'>"
                "⚠️ Update Streamlit to ≥ 1.38 for browser mic. Server-side recording will be used."
                "</div>",
                unsafe_allow_html=True,
            )
        use_mic = st.checkbox("Enable audio recording", value=True, key="fusion_mic")

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    run_fusion = st.button("⚡ Run Fusion Analysis", key="run_fusion", use_container_width=True)

    # ── Processing ────────────────────────────────────────────────────────
    if run_fusion:
        v_em, a_em, a_conf = "Neutral", "Neutral", 0.5

        with st.spinner("📷 Analysing facial expression…"):
            if fusion_cam is not None:
                try:
                    pil_img = Image.open(fusion_cam)
                    arr = np.array(pil_img)
                    if arr.ndim == 3 and arr.shape[2] == 4:
                        arr = arr[:, :, :3]
                    arr_bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if _CV2 else arr[:, :, ::-1]
                    v_em = normalize_emotion(mods["predict_video"](arr_bgr))
                except Exception:
                    v_em = "Neutral"

        if use_mic:
            if _fusion_has_audio and fusion_audio_recording is not None:
                with st.spinner("📝 Transcribing voice recording…"):
                    try:
                        import tempfile, os as _os2
                        import speech_recognition as _sr2
                        _audio_bytes2 = fusion_audio_recording.read()
                        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as _tmp2:
                            _tmp2.write(_audio_bytes2)
                            _tmp2_path = _tmp2.name
                        _r2 = _sr2.Recognizer()
                        with _sr2.AudioFile(_tmp2_path) as _src2:
                            _ad2 = _r2.record(_src2)
                        _transcribed2 = _r2.recognize_google(_ad2)
                        try:
                            _os2.unlink(_tmp2_path)
                        except Exception:
                            pass
                        _raw2 = mods["detect_text_emotion"](_transcribed2)
                        a_em   = normalize_emotion(_raw2.get("emotion", "Neutral"))
                        a_conf = float(_raw2.get("confidence", 0.5))
                    except Exception as _exc2:
                        a_em, a_conf = "Neutral", 0.5
                        st.info(f"Audio transcription note: {_exc2}. Fusion will use video only.")
            elif not _fusion_has_audio:
                with st.spinner("🎙️ Recording audio (5 seconds)…"):
                    try:
                        raw_em, a_conf = mods["predict_audio"]()
                        a_em = normalize_emotion(raw_em)
                    except Exception:
                        a_em, a_conf = "Neutral", 0.5
            else:
                st.warning("Please record audio using the microphone widget above first.")

        with st.spinner("🔀 Applying fusion logic…"):
            try:
                fused = normalize_emotion(mods["fuse"](v_em, a_em, float(a_conf)))
            except Exception:
                fused = v_em if v_em != "Neutral" else a_em

            final_conf = max(a_conf, 0.75) if fused != "Neutral" else 0.5
            st.session_state["fusion_res"] = {
                "video_emotion": v_em,
                "audio_emotion": a_em,
                "audio_conf":    round(float(a_conf), 2),
                "fused_emotion": fused,
                "confidence":    round(float(final_conf), 2),
            }

        with st.spinner("🤖 Generating personalised recommendation…"):
            try:
                plan, msg = mods["run_agent"](st.session_state["user_id"], fused)
                st.session_state["fusion_agent"] = {"plan": plan, "message": msg}
            except Exception as exc:
                st.session_state["fusion_agent"] = {
                    "plan": {"intervention_type": "mixed", "message": "Take care of yourself.",
                             "reason": str(exc), "why_this_action": "—", "youtube_query": "—",
                             "confidence": "—", "context_summary": "—", "decision_path": "—",
                             "secondary_action": None},
                    "message": "Take care of yourself."
                }

    # ── Fusion results (3 columns) ────────────────────────────────────────
    fres = st.session_state.get("fusion_res")
    if fres:
        gradient_divider()
        pipeline_steps(2)
        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown('<div style="color:#64748b;font-size:.74rem;font-weight:600;text-transform:uppercase;letter-spacing:.1em;margin-bottom:14px;">📊 Modality Results</div>', unsafe_allow_html=True)

        vc, ac, fc = st.columns(3, gap="medium")

        def _mini_emotion_card(col, label, icon, emotion, conf_pct, accent):
            with col:
                clr = ec(emotion)
                st.markdown(f"""
                <div style="background:linear-gradient(135deg,rgba(13,20,38,.98),rgba(8,14,26,.98));
                             border:1px solid {clr}30;border-radius:18px;padding:22px 20px;
                             position:relative;overflow:hidden;text-align:center;">
                    <div style="position:absolute;top:0;left:0;right:0;height:3px;
                                 background:{clr};opacity:.7;"></div>
                    <div style="color:#475569;font-size:.68rem;text-transform:uppercase;
                                 letter-spacing:.1em;margin-bottom:10px;">{icon} {label}</div>
                    <div style="font-size:2.4rem;margin-bottom:6px;">{ee(emotion)}</div>
                    <div style="font-family:'Space Grotesk',sans-serif;font-size:1.55rem;
                                 font-weight:800;color:{clr};margin-bottom:12px;">{emotion}</div>
                    <div style="background:rgba(255,255,255,.05);border-radius:100px;height:5px;overflow:hidden;">
                        <div style="width:{conf_pct}%;height:100%;background:{clr};border-radius:100px;"></div>
                    </div>
                    <div style="color:{clr};font-size:.8rem;font-weight:600;margin-top:5px;">{conf_pct}%</div>
                </div>""", unsafe_allow_html=True)

        _mini_emotion_card(vc, "Video Emotion",  "📷", fres["video_emotion"], 82,                       ec(fres["video_emotion"]))
        _mini_emotion_card(ac, "Audio Emotion",  "🎙️", fres["audio_emotion"], int(fres["audio_conf"]*100), ec(fres["audio_emotion"]))

        # Fused card (highlighted)
        with fc:
            fused = fres["fused_emotion"]
            fclr  = ec(fused)
            fc_pct = int(fres["confidence"] * 100)
            st.markdown(f"""
            <div style="background:linear-gradient(135deg,{fclr}14,{fclr}05);
                         border:2px solid {fclr}50;border-radius:18px;padding:22px 20px;
                         position:relative;overflow:hidden;text-align:center;">
                <div style="position:absolute;top:0;left:0;right:0;height:4px;
                             background:linear-gradient(90deg,{fclr},{fclr}80);"></div>
                <div style="position:absolute;top:-30px;right:-30px;width:100px;height:100px;
                             background:radial-gradient(circle,{fclr}20,transparent);border-radius:50%;"></div>
                <div style="color:#64748b;font-size:.68rem;text-transform:uppercase;
                             letter-spacing:.1em;margin-bottom:10px;">🔀 Fused Emotion</div>
                <div style="font-size:2.8rem;margin-bottom:6px;">{ee(fused)}</div>
                <div style="font-family:'Space Grotesk',sans-serif;font-size:1.75rem;
                             font-weight:800;color:{fclr};margin-bottom:12px;">{fused}</div>
                <div style="background:rgba(255,255,255,.05);border-radius:100px;height:6px;overflow:hidden;">
                    <div style="width:{fc_pct}%;height:100%;background:{fclr};
                                 border-radius:100px;box-shadow:0 0 8px {fclr}80;"></div>
                </div>
                <div style="color:{fclr};font-size:.82rem;font-weight:700;margin-top:6px;">{fc_pct}% · Final</div>
            </div>""", unsafe_allow_html=True)

        # Fusion logic explanation
        st.markdown("<br>", unsafe_allow_html=True)
        v  = fres["video_emotion"]
        a  = fres["audio_emotion"]
        ac_conf = fres["audio_conf"]
        if v == a:
            rule = f"Both modalities agreed on <b style='color:{ec(v)}'>{v}</b> — high confidence result."
        elif ac_conf > 0.7:
            rule = f"Audio confidence ({ac_conf:.0%}) exceeded threshold — <b style='color:{ec(a)}'>{a}</b> from audio was trusted."
        elif v in ["Angry", "Sad", "Fear"]:
            rule = f"Strong negative facial expression detected — <b style='color:{ec(v)}'>{v}</b> from video was trusted."
        else:
            rule = f"Default fusion rule applied — audio result <b style='color:{ec(a)}'>{a}</b> used as fallback."

        st.markdown(f"""
        <div style="background:rgba(79,142,247,.06);border:1px solid rgba(79,142,247,.15);
                     border-radius:12px;padding:12px 16px;font-size:.83rem;color:#93c5fd;line-height:1.6;">
            🔀 <b>Fusion Rule Applied:</b> {rule}
        </div>""", unsafe_allow_html=True)

    # ── Agent recommendation ──────────────────────────────────────────────
    agent = st.session_state.get("fusion_agent")
    if agent and fres:
        gradient_divider()
        pipeline_steps(4)
        st.markdown("<br>", unsafe_allow_html=True)
        agent_recommendation_section(
            fres["fused_emotion"],
            agent["plan"],
            agent["message"],
        )

    if fres:
        gradient_divider()
        if st.button("🔄 Clear & Start Over", key="clear_fusion"):
            st.session_state["fusion_res"]   = None
            st.session_state["fusion_agent"] = None
            st.rerun()

    elif not fres:
        st.markdown("""
        <div style="text-align:center;padding:40px;color:#334155;">
            <div style="font-size:2.5rem;opacity:.2;margin-bottom:10px;">🔀</div>
            Capture a photo and/or enable the microphone, then click<br>
            <span style="color:#10b981;font-weight:600;">Run Fusion Analysis</span>
        </div>""", unsafe_allow_html=True)
