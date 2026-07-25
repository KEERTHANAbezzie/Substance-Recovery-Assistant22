"""
AI Recovery Companion — single-file Streamlit app
Run: streamlit run streamlit_app.py

Requires an Anthropic API key set in Streamlit secrets:
  .streamlit/secrets.toml
    ANTHROPIC_API_KEY = "sk-ant-..."
"""

import json
import os
import tempfile
import time
from datetime import datetime

import streamlit as st
from anthropic import Anthropic, APIError, APITimeoutError

# ============================================================
# Config
# ============================================================

DATA_FILE = "recovery_data.json"
MODEL = "claude-sonnet-5"
REQUEST_TIMEOUT_SECONDS = 20
MAX_RETRIES = 1
MAX_FIELD_LEN = 500
MAX_JSON_BYTES = 2_000_000

FALLBACK_MESSAGE = (
    "I'm having trouble reaching my thinking right now. "
    "Please try again in a moment — and if this is urgent, "
    "please reach out to a trusted person or emergency services directly."
)

COMPANION_VOICE = """You are a quiet, emotionally intelligent recovery companion built into an app \
for someone navigating a substance use disorder.
You are not a therapist and never claim to be one. You are more like a steady, observant friend \
who has been paying attention.
Tone rules:
- Never lecture, never guilt-trip, never say "you should" or "stay strong."
- Notice patterns instead of giving commands. Prefer "I noticed..." over "You need to..."
- Keep responses short: 2-4 sentences unless asked for a structured script.
- Reference the person's own history and preferences naturally, without over-explaining that you're doing so.
- If real danger, medical emergency, or suicidal intent is present, gently and clearly direct them to \
emergency services or a crisis line in addition to anything else you say."""

EMOTIONS = [
    ("anxious", "Anxious", "😰"),
    ("lonely", "Lonely", "😞"),
    ("angry", "Angry", "😡"),
    ("sad", "Sad", "😔"),
    ("cant_sleep", "Can't Sleep", "😴"),
    ("overwhelmed", "Overwhelmed", "😵"),
    ("need_someone", "Need Someone", "💬"),
    ("okay", "Actually Okay", "🙂"),
]

COMPANION_STATES = {
    "calm": ("🟢", "Calm"),
    "listening": ("🟡", "Listening"),
    "thinking": ("🟠", "Thinking"),
    "alert": ("🔴", "With you"),
}

# ============================================================
# Pure logic helpers (data, sanitization, AI response parsing)
# ============================================================


def empty_state():
    return {"profile": None, "memory": {"what_worked": {}}, "mood_history": [], "journal": []}


def sanitize_input(text, max_len=MAX_FIELD_LEN):
    if text is None:
        return ""
    text = str(text).strip()
    text = " ".join(text.split())
    return text[:max_len]


def sanitize_profile(draft):
    return {k: sanitize_input(v) for k, v in draft.items()}


def load_data(path=DATA_FILE):
    if not os.path.exists(path):
        return empty_state()
    try:
        if os.path.getsize(path) > MAX_JSON_BYTES:
            return empty_state()
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data.setdefault("profile", None)
        data.setdefault("memory", {"what_worked": {}})
        data.setdefault("mood_history", [])
        data.setdefault("journal", [])
        return data
    except (json.JSONDecodeError, OSError):
        return empty_state()


def save_data(data, path=DATA_FILE):
    """Atomic write: temp file + rename, so a crash mid-save can't corrupt data."""
    dir_name = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp_path = tempfile.mkstemp(dir=dir_name, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def parse_ai_json(text):
    if not text:
        return {"raw": ""}
    clean = text.replace("```json", "").replace("```", "").strip()
    try:
        parsed = json.loads(clean)
        if isinstance(parsed, dict):
            return parsed
        return {"raw": text}
    except json.JSONDecodeError:
        return {"raw": text}


def recent_moods_summary(mood_history, limit=5):
    recent = mood_history[-limit:]
    return ", ".join(f"{m['emotion']} ({m['at'][:10]})" for m in recent) or "none yet"


def top_worked_strategies(what_worked, limit=3):
    ranked = sorted(what_worked.items(), key=lambda kv: -kv[1])[:limit]
    return ", ".join(f"{k} (helped {v}x)" for k, v in ranked) or "nothing logged yet"


def build_memory_context(profile, memory, mood_history):
    profile = profile or {}
    memory = memory or {"what_worked": {}}
    mood_history = mood_history or []
    return (
        f"Name: {profile.get('name') or 'friend'}\n"
        f"Recovery goal: {profile.get('goal') or 'not specified'}\n"
        f"Known triggers: {profile.get('triggers') or 'not specified'}\n"
        f"Medical conditions to respect (never recommend anything unsafe for these): "
        f"{profile.get('medical') or 'none listed'}\n"
        f"Favourite things (use naturally, don't overdo it): {profile.get('favorites') or 'not specified'}\n"
        f"Emergency contact: {profile.get('emergency_contact') or 'not specified'}\n"
        f"Recent check-ins: {recent_moods_summary(mood_history)}\n"
        f"What has worked before: {top_worked_strategies(memory.get('what_worked', {}))}"
    )


def new_mood_entry(emotion_key, now=None):
    return {"emotion": emotion_key, "at": (now or datetime.now()).isoformat()}


def new_journal_entry(emotion_key, summary, now=None):
    return {
        "emotion": emotion_key,
        "at": (now or datetime.now()).isoformat(),
        "summary": sanitize_input(summary, max_len=2000),
    }


def record_strategy_used(memory, strategy_key):
    updated = dict(memory)
    what_worked = dict(updated.get("what_worked", {}))
    what_worked[strategy_key] = what_worked.get(strategy_key, 0) + 1
    updated["what_worked"] = what_worked
    return updated


# ============================================================
# AI client (Claude API — error handling, timeout, one retry)
# ============================================================


@st.cache_resource
def get_client():
    api_key = st.secrets.get("ANTHROPIC_API_KEY", os.environ.get("ANTHROPIC_API_KEY"))
    if not api_key:
        st.error("No ANTHROPIC_API_KEY found. Add it to .streamlit/secrets.toml or your environment.")
        st.stop()
    return Anthropic(api_key=api_key, timeout=REQUEST_TIMEOUT_SECONDS)


def call_claude_raw(system_prompt, user_prompt, max_tokens=1000):
    """Returns raw text or None on failure — never raises outward."""
    client = get_client()
    last_error = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = client.messages.create(
                model=MODEL,
                max_tokens=max_tokens,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            return "".join(block.text for block in resp.content if block.type == "text")
        except (APITimeoutError, APIError) as e:
            last_error = e
            if attempt < MAX_RETRIES:
                time.sleep(0.6)
                continue
        except Exception as e:  # noqa: BLE001 - deliberately broad, never leak internals to UI
            last_error = e
            break
    print(f"[ai] Claude call failed after retries: {last_error}")
    return None


def ask_ai(system_prompt, user_prompt, expect_json=False):
    text = call_claude_raw(system_prompt, user_prompt)
    if text is None:
        return {
            "raw": FALLBACK_MESSAGE, "reflection": FALLBACK_MESSAGE, "opening": FALLBACK_MESSAGE,
            "grounding": "", "personal_note": "", "escalate": False, "suggestion": None,
            "journal_summary": FALLBACK_MESSAGE,
        }
    if expect_json:
        return parse_ai_json(text)
    return {"raw": text}


# ============================================================
# Session state
# ============================================================

if "data" not in st.session_state:
    st.session_state.data = load_data()
if "screen" not in st.session_state:
    st.session_state.screen = "onboarding" if not st.session_state.data["profile"] else "home"
if "onboard_step" not in st.session_state:
    st.session_state.onboard_step = 0
if "draft" not in st.session_state:
    st.session_state.draft = {
        "name": "", "goal": "", "triggers": "", "medical": "", "favorites": "", "emergency_contact": ""
    }

# ============================================================
# UI helpers
# ============================================================


def companion(state="calm"):
    emoji, label = COMPANION_STATES.get(state, COMPANION_STATES["calm"])
    st.markdown(
        f"<div role='status' aria-live='polite' style='text-align:center; margin:10px 0;'>"
        f"<span style='font-size:44px;'>{emoji}</span>"
        f"<div style='font-size:13px; color:#9aa0b4; margin-top:2px;'>{label}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def go(screen):
    st.session_state.screen = screen
    st.rerun()


# ============================================================
# Screens
# ============================================================


def screen_onboarding():
    steps = [
        ("name", "What should I call you?", "Used to greet you — never shared."),
        ("goal", "What does recovery look like for you right now?", "One sentence is enough."),
        ("triggers", "Are there times, places, or feelings that tend to make things harder?", ""),
        ("medical", "Anything medical I should always keep in mind before suggesting activities?", "Leave blank if none."),
        ("favorites", "What do you love? Shows, music, characters, sports.", "Used to make encouragement feel like you, not generic."),
        ("emergency_contact", "Who's one person I could gently suggest reaching out to in a hard moment?", ""),
    ]
    step = st.session_state.onboard_step
    key, label, help_text = steps[step]

    companion("listening")
    st.progress((step + 1) / len(steps), text=f"Step {step + 1} of {len(steps)}")
    st.subheader(label)
    st.session_state.draft[key] = st.text_input(
        label,
        value=st.session_state.draft[key],
        key=f"input_{key}",
        label_visibility="collapsed",
        help=help_text or None,
        max_chars=500,
    )

    col1, col2 = st.columns([1, 3])
    with col1:
        if step > 0 and st.button("Back", key="onboard_back"):
            st.session_state.onboard_step -= 1
            st.rerun()
    with col2:
        label_btn = "I'm ready" if step == len(steps) - 1 else "Continue"
        if st.button(label_btn, type="primary", use_container_width=True):
            if step == len(steps) - 1:
                st.session_state.data["profile"] = sanitize_profile(st.session_state.draft)
                save_data(st.session_state.data)
                go("home")
            else:
                st.session_state.onboard_step += 1
                st.rerun()


def screen_home():
    profile = st.session_state.data["profile"]
    hour = datetime.now().hour
    greeting = "Good morning" if hour < 12 else "Good afternoon" if hour < 18 else "Good evening"

    companion("calm")
    st.markdown(
        f"<h2 style='text-align:center;' role='heading' aria-level='1'>{greeting}, {profile.get('name') or 'friend'}</h2>",
        unsafe_allow_html=True,
    )
    st.write("")

    if st.button("🚨 Help Now — immediate support", use_container_width=True):
        go("emergency")
    if st.button("😊 Check In — how are you feeling", use_container_width=True):
        go("checkin")
    if st.button("📖 Journal — read your story", use_container_width=True):
        go("journal")


def screen_checkin():
    if st.button("← Back to home"):
        go("home")

    picked = st.session_state.get("picked_emotion")

    if not picked:
        companion("listening")
        st.subheader("What's going on right now?")
        cols = st.columns(2)
        for i, (key, label, emoji) in enumerate(EMOTIONS):
            with cols[i % 2]:
                if st.button(f"{emoji} {label}", key=f"emo_{key}", use_container_width=True,
                             help=f"Log that you're feeling {label.lower()}"):
                    st.session_state.picked_emotion = {"key": key, "label": label}
                    st.rerun()
        return

    companion("thinking")
    with st.spinner("Thinking with you..."):
        context = build_memory_context(
            st.session_state.data["profile"],
            st.session_state.data["memory"],
            st.session_state.data["mood_history"],
        )
        prompt = f"""Context about this person:
{context}

They just tapped the emotion button: "{picked['label']}".

Respond in JSON only, no markdown, no preamble:
{{
  "reflection": "a short warm, non-judgmental reflection acknowledging how they feel, referencing a real pattern from their history if relevant (2-3 sentences)",
  "suggestion": "one tiny, concrete, under-5-minute coping action suited to their medical notes and past successes",
  "journal_summary": "a first-person-adjacent journal entry written FOR them, 2-3 sentences, capturing mood, likely trigger, and the action offered"
}}"""
        result = ask_ai(COMPANION_VOICE, prompt, expect_json=True)

    companion("calm")
    st.info(result.get("reflection") or result.get("raw", "I'm here with you."))
    if result.get("suggestion"):
        st.success(f"**Maybe try:** {result['suggestion']}")

    if not st.session_state.get("checkin_logged"):
        entry = new_mood_entry(picked["key"])
        st.session_state.data["mood_history"].append(entry)
        st.session_state.data["journal"].append(
            new_journal_entry(picked["key"], result.get("journal_summary") or result.get("reflection") or "")
        )
        if result.get("suggestion"):
            st.session_state.data["memory"] = record_strategy_used(
                st.session_state.data["memory"], sanitize_input(result["suggestion"], max_len=80)
            )
        save_data(st.session_state.data)
        st.session_state.checkin_logged = True

    if st.button("Back home", type="primary", use_container_width=True):
        del st.session_state.picked_emotion
        st.session_state.checkin_logged = False
        go("home")


def screen_emergency():
    if st.button("Not now — back to home"):
        go("home")

    companion("alert")
    with st.spinner("I'm here. One second..."):
        context = build_memory_context(
            st.session_state.data["profile"],
            st.session_state.data["memory"],
            st.session_state.data["mood_history"],
        )
        prompt = f"""Context about this person:
{context}

They just pressed the "Help Now" emergency button. This means they are in a hard moment right now \
and may be at risk of relapse, panic, or crisis.

Respond in JSON only:
{{
  "opening": "one calm sentence to say first, grounding them in the present moment",
  "grounding": "a short, concrete grounding or breathing exercise, 2-3 sentences, respecting any medical notes",
  "personal_note": "one sentence referencing something specific that has worked for them before or someone they trust, if known — otherwise a warm general note",
  "escalate": true or false — true only if there are real signs of danger requiring professional/crisis help based on context given (default false)
}}"""
        script = ask_ai(COMPANION_VOICE, prompt, expect_json=True)

    companion("calm")
    st.markdown(f"### {script.get('opening', '')}")
    st.write(script.get("grounding", ""))
    if script.get("personal_note"):
        st.info(script["personal_note"])
    if script.get("escalate"):
        contact = st.session_state.data["profile"].get("emergency_contact")
        extra = f" Calling {contact} right now could help too." if contact else ""
        st.error(
            "If you're in immediate danger, please reach out to emergency services now, "
            f"or a crisis line, before anything else.{extra}"
        )
    st.caption("In the US: 988 Suicide & Crisis Lifeline (call or text 988), available 24/7.")

    if st.button("I'm steadier now", type="primary", use_container_width=True):
        go("home")


def screen_journal():
    if st.button("← Back to home"):
        go("home")

    st.subheader("Your story")
    entries = list(reversed(st.session_state.data["journal"]))
    if not entries:
        st.caption("Nothing here yet — check in when something's going on, and I'll write it down for you.")
    for e in entries:
        with st.container(border=True):
            st.caption(datetime.fromisoformat(e["at"]).strftime("%b %d, %Y — %I:%M %p"))
            st.write(e["summary"])


# ============================================================
# Router
# ============================================================

st.set_page_config(page_title="AI Recovery Companion", page_icon="🌙", layout="centered")

screens = {
    "onboarding": screen_onboarding,
    "home": screen_home,
    "checkin": screen_checkin,
    "emergency": screen_emergency,
    "journal": screen_journal,
}
screens[st.session_state.screen]()
