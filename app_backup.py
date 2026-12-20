import os
import json
import time
import uuid
from datetime import date

import streamlit as st
from google import genai
from google.genai import types
from dotenv import load_dotenv


# ---------------- CONFIGURATION ----------------

st.set_page_config(
    page_title="CodeMentor AI",
    page_icon="💻",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(dotenv_path=os.path.join(BASE_DIR, ".env"))

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    st.error("Gemini API key not found. Check your .env file.")
    st.stop()

client = genai.Client(api_key=API_KEY)

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
# Optional: set GEMINI_FALLBACK_MODEL in .env to a model enabled for your API key.
FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "").strip()

HISTORY_FILE = os.path.join(BASE_DIR, "chat_history.json")
USAGE_FILE = os.path.join(BASE_DIR, "usage_stats.json")


# ---------------- FONT SIZE AND THEME ----------------

st.markdown("""
<style>
html { font-size: 15px; }

h1 { font-size: 30px !important; }
h2 { font-size: 24px !important; }
h3 { font-size: 19px !important; }

p, li, label { font-size: 15px !important; }

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    font-size: 14px !important;
}

.main-title { font-size: 28px !important; }
.subtitle { font-size: 13px !important; }
.status { font-size: 13px !important; }

.feature-card h3 { font-size: 18px !important; }
.feature-card p { font-size: 14px !important; }

.stButton button p { font-size: 14px !important; }
.stChatInput textarea { font-size: 15px !important; }

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li {
    font-size: 15px !important;
}

[data-testid="stCaptionContainer"] p { font-size: 13px !important; }
pre, code { font-size: 14px !important; }
</style>
""", unsafe_allow_html=True)


# ---------------- LOCAL DATA HELPERS ----------------

def load_json(path, default):
    try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as file:
                data = json.load(file)
                return data
    except (json.JSONDecodeError, OSError):
        st.warning(f"Could not read {os.path.basename(path)}. Starting with fresh data.")
    return default


def save_json(path, data):
    try:
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
    except OSError:
        st.warning(f"Could not save {os.path.basename(path)}. Check folder permissions.")


def save_active_chat():
    chat_id = st.session_state.active_chat_id
    if chat_id in st.session_state.conversations:
        st.session_state.conversations[chat_id]["messages"] = (
            st.session_state.messages.copy()
        )
        save_json(HISTORY_FILE, st.session_state.conversations)


def create_new_chat():
    chat_id = uuid.uuid4().hex
    st.session_state.conversations[chat_id] = {
        "title": "New chat",
        "messages": []
    }
    st.session_state.active_chat_id = chat_id
    st.session_state.messages = []
    st.session_state.pending_prompt = None
    save_json(HISTORY_FILE, st.session_state.conversations)


# ---------------- SESSION STATE ----------------

if "conversations" not in st.session_state:
    saved = load_json(HISTORY_FILE, {})
    st.session_state.conversations = saved if isinstance(saved, dict) else {}

if "active_chat_id" not in st.session_state:
    if st.session_state.conversations:
        st.session_state.active_chat_id = next(
            reversed(st.session_state.conversations)
        )
    else:
        st.session_state.active_chat_id = None

if st.session_state.active_chat_id is None:
    create_new_chat()

if "messages" not in st.session_state:
    active = st.session_state.conversations.get(
        st.session_state.active_chat_id, {}
    )
    st.session_state.messages = active.get("messages", [])

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None
if "dsa_mode" not in st.session_state:
    st.session_state.dsa_mode = False

if "usage_stats" not in st.session_state:
    stats = load_json(USAGE_FILE, {"total_requests": 0, "daily": {}})
    if not isinstance(stats, dict):
        stats = {"total_requests": 0, "daily": {}}
    stats.setdefault("total_requests", 0)
    stats.setdefault("daily", {})
    st.session_state.usage_stats = stats


# ---------------- API USAGE MONITORING ----------------

def record_api_request():
    """Count each API request attempt made by this app."""
    stats = st.session_state.usage_stats
    today = date.today().isoformat()
    stats["total_requests"] = stats.get("total_requests", 0) + 1
    stats.setdefault("daily", {})
    stats["daily"][today] = stats["daily"].get(today, 0) + 1
    save_json(USAGE_FILE, stats)


# ---------------- SYSTEM INSTRUCTION ----------------

SYSTEM_INSTRUCTION = """
You are CodeMentor AI, an expert programming tutor.

Your responsibilities:
1. Explain programming concepts simply.
2. Explain code line by line.
3. Debug programming errors.
4. Suggest optimized solutions.
5. Explain time and space complexity.
6. Teach Data Structures and Algorithms.
7. Generate coding practice questions.
8. Help students develop problem-solving skills.

Teaching guidelines:
- Focus on helping beginners understand.
- Use examples wherever possible.
- Format code using Markdown code blocks.
- Explain the logic before presenting complex solutions.
- Explain time and space complexity when relevant.
- Do not simply provide answers without explanations.
"""


# ---------------- API ERROR HELPERS ----------------

def is_temporary_server_error(error_message):
    return any(code in error_message for code in ("500", "502", "503", "504"))


def generate_with_model(contents, language, model_name):
    """Call Gemini with retries for temporary server-side errors."""
    max_retries = 3

    for attempt in range(max_retries):
        try:
            record_api_request()
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=(
                        SYSTEM_INSTRUCTION
                        + f"\\nThe selected programming language is {language}."
                    ),
                    temperature=0.7
                )
            )
            if not response.text:
                raise RuntimeError("The model returned an empty response.")
            return response.text

        except Exception as error:
            message = str(error)

            # Quota/rate-limit errors should be shown clearly, not repeatedly retried.
            if "429" in message or "quota" in message.lower() or "resource_exhausted" in message.lower():
                raise RuntimeError(
                    "The Gemini API rate limit or quota has been reached. "
                    "Please wait and try again, or check your Google AI Studio usage."
                ) from error

            if is_temporary_server_error(message) and attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue

            raise


def generate_response(contents, language):
    """Try the primary model, then an optional configured fallback model."""
    try:
        return generate_with_model(contents, language, MODEL)
    except Exception as primary_error:
        primary_message = str(primary_error)

        # Only switch models for service/server failures, not invalid keys or quota limits.
        can_fallback = (
            FALLBACK_MODEL
            and FALLBACK_MODEL != MODEL
            and is_temporary_server_error(primary_message)
        )

        if can_fallback:
            try:
                return generate_with_model(contents, language, FALLBACK_MODEL)
            except Exception as fallback_error:
                raise RuntimeError(
                    "The primary and fallback Gemini models are unavailable. "
                    f"Fallback details: {fallback_error}"
                ) from fallback_error

        raise


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("## 💻 CodeMentor AI")
    st.caption("YOUR PERSONAL CODING ASSISTANT")
    st.divider()

    st.markdown("### ◈ WORKSPACE")

    if st.button("+ New Chat", use_container_width=True):
        create_new_chat()
        st.rerun()

    if st.session_state.conversations:
        st.markdown("#### RECENT CHATS")
        recent_items = list(st.session_state.conversations.items())[::-1]

        for chat_id, chat_data in recent_items:
            title = chat_data.get("title", "New chat")
            label = title[:25] + ("..." if len(title) > 25 else "")
            if st.button(
                f"▸ {label}",
                key=f"recent_{chat_id}",
                use_container_width=True
            ):
                st.session_state.active_chat_id = chat_id
                st.session_state.messages = chat_data.get("messages", [])
                st.session_state.pending_prompt = None
                st.rerun()

    st.divider()
    st.markdown("### ⚙ SETTINGS")

    language = st.selectbox(
        "Programming Language",
        ["C++", "Python", "Java", "C", "JavaScript", "SQL"]
    )

    st.divider()
    st.markdown("### ◉ API USAGE")

    today_key = date.today().isoformat()
    today_requests = st.session_state.usage_stats.get("daily", {}).get(today_key, 0)
    total_requests = st.session_state.usage_stats.get("total_requests", 0)

    st.metric("Requests today", today_requests)
    st.metric("Total requests", total_requests)
    st.caption("Counts requests attempted by this app; it does not show Google's remaining quota.")

    st.divider()
    st.markdown("### ◉ ABOUT")
    st.caption("AI-powered programming tutor")
    st.caption("Powered by Google Gemini")
    st.caption(f"Primary model: {MODEL}")
    if FALLBACK_MODEL:
        st.caption(f"Fallback model: {FALLBACK_MODEL}")
    else:
        st.caption("Fallback model: not configured")


# ---------------- HEADER ----------------

header_col1, header_col2 = st.columns([4, 1])

with header_col1:
    st.markdown(
        '<div class="main-title">CODEMENTOR AI</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="subtitle">AI-POWERED PROGRAMMING ASSISTANT</div>',
        unsafe_allow_html=True
    )

with header_col2:
    st.markdown(
        '<div style="text-align:right; padding-top:15px;">'
        '<span class="status">● GEMINI CONNECTED</span>'
        '</div>',
        unsafe_allow_html=True
    )

st.divider()


# ---------------- WELCOME SCREEN ----------------

if not st.session_state.messages:
    st.markdown("""
    <div class="welcome">
        <h1>YOUR AI CODING PARTNER</h1>
        <p>Master coding. Understand concepts. Build better solutions.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### What would you like to work on?")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3>&lt;/&gt; Debug Code</h3>
            <p>Find errors and understand how to fix them.</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Debug my code →", use_container_width=True):
            st.session_state.pending_prompt = f"Help me debug my {language} code."
            st.rerun()

        st.markdown("""
        <div class="feature-card">
            <h3>{ } DSA Practice</h3>
            <p>Improve your problem-solving skills.</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Practice DSA →", use_container_width=True):
            st.session_state.dsa_mode = True
            st.rerun()

    with col2:
        st.markdown("""
        <div class="feature-card">
            <h3>◈ Code Explanation</h3>
            <p>Understand programming concepts line by line.</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Explain a concept →", use_container_width=True):
            st.session_state.pending_prompt = (
                f"Teach me an important {language} programming concept."
            )
            st.rerun()

        st.markdown("""
        <div class="feature-card">
            <h3>⌁ Complexity Analysis</h3>
            <p>Understand time and space complexity.</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Analyse complexity →", use_container_width=True):
            st.session_state.pending_prompt = (
                "Explain time and space complexity with examples."
            )
            st.rerun()


# ---------------- DSA LEARNING MODE ----------------

if st.session_state.dsa_mode:

    st.markdown("## 🎯 Let's Learn DSA!")
    st.write("What would you like to learn today?")

    dsa_choice = st.radio(
        "Choose your learning path:",
        [
            "Learn DSA Concepts",
            "Practice Coding Problems",
            "Solve LeetCode Problems",
            "Understand Algorithms",
            "Debug My DSA Code",
            "Prepare for Coding Interviews"
        ],
        key="dsa_learning_choice"
    )

    if st.button("Continue →", key="dsa_continue"):

        st.session_state.messages.append({
            "role": "user",
            "content": f"I want to: {dsa_choice}"
        })

        st.session_state.dsa_mode = False

        st.session_state.pending_prompt = (
            f"The user selected: {dsa_choice}. "
            f"Act as an interactive DSA tutor. "
            f"Ask the user the next relevant question before "
            f"starting the lesson or generating a problem. "
            f"The selected programming language is {language}."
        )

        st.rerun()

# ---------------- DISPLAY CHAT HISTORY ----------------

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ---------------- CHAT INPUT ----------------

prompt = st.chat_input("Ask CodeMentor anything about programming...")

if st.session_state.pending_prompt:
    prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None


# ---------------- GENERATE RESPONSE ----------------

if prompt:
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    active_chat = st.session_state.conversations[st.session_state.active_chat_id]
    if not active_chat.get("messages"):
        active_chat["title"] = " ".join(prompt.split())[:35] or "New chat"
    save_active_chat()

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("CodeMentor is analysing your question..."):
            try:
                contents = []

                for message in st.session_state.messages:
                    role = "user" if message["role"] == "user" else "model"
                    contents.append({
                        "role": role,
                        "parts": [{"text": message["content"]}]
                    })

                answer = generate_response(contents, language)
                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })
                save_active_chat()

            except Exception as error:
                error_text = str(error)
                st.error("CodeMentor couldn't generate a response.")

                if "429" in error_text or "quota" in error_text.lower():
                    st.warning(
                        "Gemini usage limit reached. Check Google AI Studio "
                        "for your current quota and try again later."
                    )
                elif "API key" in error_text or "401" in error_text or "403" in error_text:
                    st.warning(
                        "There may be an API-key or permission issue. "
                        "Check the GEMINI_API_KEY in your .env file."
                    )
                elif is_temporary_server_error(error_text):
                    st.warning(
                        "Gemini is temporarily unavailable. Please try again shortly."
                    )
                else:
                    st.warning("Check your internet connection and API configuration.")

                with st.expander("Technical details"):
                    st.code(error_text)

                # Remove the failed user prompt so it is not sent again as history.
                if st.session_state.messages:
                    st.session_state.messages.pop()
                save_active_chat()
