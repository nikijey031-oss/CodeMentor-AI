import os
import json
import time
import uuid
import tempfile
from datetime import date, datetime

import streamlit as st
from google import genai
from google.genai import types
from dotenv import load_dotenv


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="CodeMentor AI",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="auto",
)


# ---------------- CONSTANTS & CACHED SETUP ----------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(BASE_DIR, ".env")
HISTORY_FILE = os.path.join(BASE_DIR, "chat_history.json")
USAGE_FILE = os.path.join(BASE_DIR, "usage_stats.json")

SUPPORTED_LANGUAGES = ["C++", "Python", "Java", "C", "JavaScript", "SQL"]

# Context window limits sent to Gemini so long chats stay fast and within budget.
MAX_HISTORY_MESSAGES = 24
MAX_HISTORY_CHARS = 24000
MAX_TITLE_LENGTH = 36

STARTER_SUGGESTIONS = {
    "debug": {
        "title": "Debug Code",
        "description": "Paste code or error messages to find and fix the root cause.",
        "button": "Start debugging",
        "user_message": "I want to debug some {language} code.",
        "assistant_reply": (
            "Sure! Paste your code and any error message (or describe what's going wrong), "
            "and we'll track down the root cause together."
        ),
    },
    "dsa": {
        "title": "DSA Practice",
        "description": "Learn concepts, practice LeetCode problems, or walk through dry runs.",
        "button": "Practice DSA",
        "user_message": "I want to practice DSA.",
        "assistant_reply": (
            "Sure! What would you like to work on — a specific topic (like arrays, strings, "
            "binary search, recursion, trees, graphs, or DP) or a LeetCode problem?"
        ),
    },
    "explain": {
        "title": "Code Explanation",
        "description": "Understand any concept or get line-by-line walkthroughs with examples.",
        "button": "Explain code",
        "user_message": "I want help understanding some code or a programming concept.",
        "assistant_reply": (
            "Of course! Paste the code you'd like explained (I can go line by line) "
            "or tell me the concept you want to learn."
        ),
    },
    "complexity": {
        "title": "Complexity Analysis",
        "description": "Break down time and space complexity and understand why it scales that way.",
        "button": "Analyze complexity",
        "user_message": "I want to analyze time and space complexity.",
        "assistant_reply": (
            "Sounds good! Paste your code or describe the algorithm, and I'll break down "
            "its time and space complexity clearly."
        ),
    },
}


@st.cache_resource(show_spinner=False)
def load_app_config():
    """Load environment variables once per server process."""
    load_dotenv(dotenv_path=ENV_PATH)
    return {
        "api_key": os.getenv("GEMINI_API_KEY", "").strip(),
        "model": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        "fallback_model": os.getenv("GEMINI_FALLBACK_MODEL", "").strip(),
    }


@st.cache_resource(show_spinner=False)
def get_gemini_client(api_key):
    """Create and cache the Gemini client across reruns and sessions."""
    return genai.Client(api_key=api_key)


CONFIG = load_app_config()
API_KEY = CONFIG["api_key"]
MODEL = CONFIG["model"] or "gemini-3.5-flash-lite"
FALLBACK_MODEL = CONFIG["fallback_model"]

if not API_KEY:
    st.error("Gemini API key not found. Add `GEMINI_API_KEY` to your `.env` file and restart.")
    st.stop()

client = get_gemini_client(API_KEY)


# ---------------- SYSTEM INSTRUCTION ----------------

SYSTEM_INSTRUCTION = """You are CodeMentor AI, an intelligent, natural, conversational programming tutor.

Conversation behavior:
- Talk naturally like ChatGPT — respond directly to what the user asks based on the full conversation context.
- Understand short or follow-up replies using prior messages (for example: "yes", "no", "12", "arrays", "hint", "explain again", "why?", "give another example").
- If a short reply is ambiguous (for instance, just a number like "12" during a LeetCode/DSA conversation), briefly confirm what you think the user means before jumping into a full solution (e.g., asking if they mean LeetCode #12, Integer to Roman).
- Never force the user through predefined questionnaires or ask whether they are beginner, intermediate, or advanced. Adapt naturally to the user's messages.
- Ask at most one brief, relevant follow-up question when clarification is genuinely needed. When the request is already clear, answer it directly.
- Never repeat questions you already asked, and let the user switch topics freely at any time.
- Do not automatically generate random practice problems unless the user asks for one.

Teaching style:
- Match response length to the moment: keep confirmations and clarifying questions short (1–3 sentences). Use structured detail when teaching, debugging, or analyzing code.
- Explain concepts in simple, clear language with practical examples. Do not assume the user already knows advanced jargon — explain unfamiliar terms briefly in context.
- When debugging, identify the root cause clearly, explain why it happens, and provide the corrected code (plus an optimized version if genuinely helpful).
- For DSA and LeetCode practice, help the user build intuition: offer hints or work through the logic interactively before giving the full code when they are practicing, unless they ask for the solution directly.
- Explain code line by line when requested or when it improves clarity.
- Use clean Markdown tables for dry runs / variable traces when useful.
- Compare brute-force and optimal approaches when discussing algorithms, and explain *why* the time and space complexity is O(1), O(log n), O(n), O(n log n), O(n²), etc.
- Always format code in Markdown code blocks with proper language tags.
"""


# ---------------- MINIMAL CHATGPT-LIKE STYLING ----------------

st.markdown(
    """
<style>
/* Clean layout & comfortable ChatGPT-like reading width */
.block-container {
    max-width: 820px;
    padding-top: 1.5rem;
    padding-bottom: 5.5rem;
}

/* Compact top bar */
.cm-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.25rem 0 0.75rem 0;
    margin-bottom: 0.75rem;
    border-bottom: 1px solid rgba(128, 128, 128, 0.2);
}
.cm-brand {
    font-size: 1.05rem;
    font-weight: 600;
    letter-spacing: -0.01em;
}
.cm-meta {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    font-size: 0.82rem;
    opacity: 0.72;
}
.cm-pill {
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    border: 1px solid rgba(128, 128, 128, 0.28);
    font-size: 0.78rem;
}
.cm-dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background-color: #22c55e;
    margin-right: 0.3rem;
}

/* Welcome screen */
.cm-welcome {
    text-align: center;
    padding: 3.5rem 1rem 1.75rem 1rem;
}
.cm-welcome h1 {
    font-size: 1.75rem !important;
    font-weight: 600;
    letter-spacing: -0.02em;
    margin-bottom: 0.35rem;
}
.cm-welcome p {
    font-size: 0.95rem;
    opacity: 0.68;
    margin: 0;
}
.cm-starter-title {
    font-size: 0.94rem;
    font-weight: 600;
    margin-bottom: 0.2rem;
}
.cm-starter-desc {
    font-size: 0.83rem;
    opacity: 0.7;
    line-height: 1.38;
    margin-bottom: 0.6rem;
    min-height: 2.3rem;
}

/* Chat messages: user right, assistant left */
[data-testid="stChatMessage"] {
    padding: 0.6rem 0.25rem;
    background: transparent !important;
    gap: 0.65rem;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    flex-direction: row-reverse;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
    [data-testid="stChatMessageContent"] {
    background-color: rgba(128, 128, 128, 0.14);
    border-radius: 16px 16px 4px 16px;
    padding: 0.65rem 1rem;
    flex: 0 1 auto;
    max-width: 78%;
    width: fit-content;
    text-align: left;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"])
    [data-testid="stChatMessageContent"] {
    max-width: 100%;
    padding-top: 0.15rem;
}

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li {
    font-size: 0.95rem;
    line-height: 1.6;
}

[data-testid="stChatMessage"] pre {
    text-align: left;
    border-radius: 10px;
}

[data-testid="stChatMessage"] code {
    font-size: 0.87rem;
}

/* Bottom chat input */
[data-testid="stChatInput"] {
    max-width: 820px;
    margin: 0 auto;
}

/* Clean, minimal sidebar chat list */
[data-testid="stSidebar"] .stButton button {
    justify-content: flex-start;
    text-align: left;
    border-radius: 8px;
    padding: 0.42rem 0.7rem;
    font-size: 0.88rem;
}

[data-testid="stSidebar"] [data-testid="stMetricValue"] {
    font-size: 1.35rem;
}

/* Subtle section label in sidebar */
.cm-sidebar-label {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    opacity: 0.55;
    margin: 0.75rem 0 0.35rem 0.15rem;
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------- LOCAL JSON PERSISTENCE ----------------

@st.cache_data(show_spinner=False)
def _read_json_file(path, mtime):
    """Read and cache a JSON file, automatically invalidating when mtime changes."""
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_json(path, default):
    """Safely load JSON with mtime-based caching."""
    try:
        if os.path.exists(path):
            mtime = os.path.getmtime(path)
            return _read_json_file(path, mtime)
    except (json.JSONDecodeError, OSError):
        st.warning(f"Could not read `{os.path.basename(path)}`. Starting with fresh data.")
    return default


def save_json(path, data):
    """Atomically write JSON to avoid half-written or corrupted files."""
    directory = os.path.dirname(path) or "."
    temp_path = None
    try:
        fd, temp_path = tempfile.mkstemp(dir=directory, prefix=".tmp_", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
        os.replace(temp_path, path)
    except OSError:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
        st.warning(f"Could not save `{os.path.basename(path)}`. Check folder permissions.")


def normalize_conversations(raw_data):
    """Ensure loaded conversations match the expected structure while staying backward-compatible."""
    if not isinstance(raw_data, dict):
        return {}
    cleaned = {}
    for chat_id, chat_data in raw_data.items():
        if not isinstance(chat_data, dict):
            continue
        messages = chat_data.get("messages", [])
        if not isinstance(messages, list):
            messages = []
        valid_messages = [
            {"role": m["role"], "content": m["content"]}
            for m in messages
            if isinstance(m, dict)
            and m.get("role") in ("user", "assistant")
            and isinstance(m.get("content"), str)
            and m["content"].strip()
        ]
        # Skip empty legacy drafts so the sidebar stays clean.
        if not valid_messages:
            continue
        entry = {
            "title": str(chat_data.get("title") or "New chat"),
            "messages": valid_messages,
        }
        if "updated_at" in chat_data:
            entry["updated_at"] = chat_data["updated_at"]
        cleaned[str(chat_id)] = entry
    return cleaned


def get_sorted_conversations(conversations):
    """Sort conversations newest-first using updated_at when available, else insertion order reversed."""
    indexed = list(enumerate(conversations.items()))
    indexed.sort(
        key=lambda entry: (
            entry[1][1].get("updated_at", ""),
            entry[0],
        ),
        reverse=True,
    )
    return [item for _, item in indexed]


# ---------------- QUERY PARAM & STATE HELPERS ----------------

def get_query_chat_id():
    value = st.query_params.get("chat")
    if isinstance(value, list):
        return value[0] if value else None
    return value or None


def set_query_chat_id(chat_id):
    if chat_id:
        st.query_params["chat"] = chat_id
    elif "chat" in st.query_params:
        del st.query_params["chat"]


def build_chat_title(text):
    """Create a concise, single-line conversation title from the first user message."""
    single_line = " ".join(text.split())
    if not single_line:
        return "New chat"
    if len(single_line) <= MAX_TITLE_LENGTH:
        return single_line
    cut = single_line[:MAX_TITLE_LENGTH].rsplit(" ", 1)[0]
    return (cut if len(cut) >= 16 else single_line[:MAX_TITLE_LENGTH]).rstrip(".,;:") + "…"


def truncate_label(text, max_len=28):
    clean = " ".join(text.split())
    return clean if len(clean) <= max_len else clean[: max_len - 1].rstrip() + "…"


def init_session_state():
    """Initialize per-session state once without touching the Gemini API."""
    if "initialized" in st.session_state:
        return

    raw_conversations = load_json(HISTORY_FILE, {})
    conversations = normalize_conversations(raw_conversations)

    raw_stats = load_json(USAGE_FILE, {"total_requests": 0, "daily": {}})
    if not isinstance(raw_stats, dict):
        raw_stats = {"total_requests": 0, "daily": {}}
    raw_stats.setdefault("total_requests", 0)
    raw_stats.setdefault("daily", {})

    st.session_state.conversations = conversations
    st.session_state.usage_stats = raw_stats

    # Restore the exact chat on page refresh if present in URL query params.
    url_chat_id = get_query_chat_id()
    if url_chat_id and url_chat_id in conversations:
        st.session_state.active_chat_id = url_chat_id
        st.session_state.messages = [dict(m) for m in conversations[url_chat_id]["messages"]]
    else:
        # Start on a clean welcome screen draft (nothing written to disk yet).
        st.session_state.active_chat_id = uuid.uuid4().hex
        st.session_state.messages = []
        if url_chat_id:
            set_query_chat_id(None)

    st.session_state.initialized = True


def save_active_chat():
    """Save the active conversation to disk only when it contains at least one message."""
    messages = st.session_state.messages
    if not messages:
        return

    chat_id = st.session_state.active_chat_id
    existing = st.session_state.conversations.get(chat_id)
    title = existing["title"] if existing else build_chat_title(messages[0]["content"])

    st.session_state.conversations[chat_id] = {
        "title": title,
        "messages": [dict(m) for m in messages],
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    set_query_chat_id(chat_id)
    save_json(HISTORY_FILE, st.session_state.conversations)


def create_new_chat():
    """Start a fresh in-memory chat without cluttering disk with empty entries."""
    if not st.session_state.messages:
        return
    st.session_state.active_chat_id = uuid.uuid4().hex
    st.session_state.messages = []
    set_query_chat_id(None)


def select_chat(chat_id):
    """Switch cleanly to an existing conversation and persist its ID in the URL."""
    chat_data = st.session_state.conversations.get(chat_id)
    if not chat_data:
        return
    st.session_state.active_chat_id = chat_id
    st.session_state.messages = [dict(m) for m in chat_data.get("messages", [])]
    set_query_chat_id(chat_id)


def delete_chat(chat_id):
    """Delete a saved conversation and return to a fresh draft if it was active."""
    if chat_id not in st.session_state.conversations:
        return
    del st.session_state.conversations[chat_id]
    save_json(HISTORY_FILE, st.session_state.conversations)
    if st.session_state.active_chat_id == chat_id:
        st.session_state.active_chat_id = uuid.uuid4().hex
        st.session_state.messages = []
        set_query_chat_id(None)


def start_with_suggestion(suggestion_key, language):
    """Seed a natural conversation starter locally (0 API calls until the user replies)."""
    starter = STARTER_SUGGESTIONS[suggestion_key]
    user_text = starter["user_message"].format(language=language)
    assistant_text = starter["assistant_reply"]

    st.session_state.messages = [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": assistant_text},
    ]
    save_active_chat()


def record_api_request():
    """Count each Gemini API request attempt made by this app."""
    stats = st.session_state.usage_stats
    today = date.today().isoformat()
    stats["total_requests"] = stats.get("total_requests", 0) + 1
    stats.setdefault("daily", {})
    stats["daily"][today] = stats["daily"].get(today, 0) + 1
    save_json(USAGE_FILE, stats)


init_session_state()


# ---------------- CONTEXT MANAGEMENT ----------------

def build_gemini_contents(messages, max_messages=MAX_HISTORY_MESSAGES, max_chars=MAX_HISTORY_CHARS):
    """
    Build a valid, bounded Gemini contents list from chat history.

    - Merges consecutive same-role messages (handles legacy saved chats safely).
    - Keeps the most recent turns within message and character budgets.
    - Always preserves the latest user message and ensures contents starts on a 'user' turn.
    """
    merged = []
    for message in messages:
        text = message.get("content", "").strip()
        if not text:
            continue
        role = "user" if message.get("role") == "user" else "model"
        if merged and merged[-1]["role"] == role:
            merged[-1]["parts"][0]["text"] += f"\n\n{text}"
        else:
            merged.append({"role": role, "parts": [{"text": text}]})

    if not merged:
        return [], 0

    selected = []
    total_chars = 0

    # Walk newest -> oldest so recent context is always prioritized.
    for item in reversed(merged):
        item_len = len(item["parts"][0]["text"])
        if selected and (
            len(selected) >= max_messages or total_chars + item_len > max_chars
        ):
            break
        selected.append(item)
        total_chars += item_len

    selected.reverse()

    # Gemini expects conversation history to start with a user message.
    while len(selected) > 1 and selected[0]["role"] != "user":
        selected.pop(0)

    omitted_count = len(merged) - len(selected)
    return selected, omitted_count


# ---------------- GEMINI API HELPERS ----------------

def is_temporary_server_error(error_message):
    return any(code in error_message for code in ("500", "502", "503", "504"))


def is_quota_error(error_message):
    lower = error_message.lower()
    return "429" in error_message or "quota" in lower or "resource_exhausted" in lower


def build_system_instruction(language, omitted_count=0):
    instruction = (
        f"{SYSTEM_INSTRUCTION}\n\n"
        f"Selected programming language in the sidebar: {language}. "
        f"Use {language} for code examples and solutions unless the user explicitly "
        f"pastes or asks about a different language."
    )
    if omitted_count > 0:
        instruction += (
            f"\n\nContext note: {omitted_count} earlier message(s) in this chat were "
            f"trimmed for length. Continue naturally using the recent messages below."
        )
    return instruction


def stream_with_model(contents, language, model_name, omitted_count=0):
    """Yield response chunks from Gemini, retrying temporary 5xx failures before output starts."""
    max_retries = 3
    system_instruction = build_system_instruction(language, omitted_count)

    for attempt in range(max_retries):
        emitted_any = False
        try:
            record_api_request()
            stream = client.models.generate_content_stream(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.7,
                ),
            )
            for chunk in stream:
                text = getattr(chunk, "text", None)
                if text:
                    emitted_any = True
                    yield text

            if not emitted_any:
                raise RuntimeError("The model returned an empty response.")
            return

        except Exception as error:
            message = str(error)

            if is_quota_error(message):
                raise RuntimeError(
                    "The Gemini API rate limit or quota has been reached. "
                    "Please wait and try again, or check your Google AI Studio usage."
                ) from error

            if (
                not emitted_any
                and is_temporary_server_error(message)
                and attempt < max_retries - 1
            ):
                time.sleep(2 ** attempt)
                continue

            raise


def generate_response_stream(contents, language, omitted_count=0):
    """Stream from the primary model, falling back only on temporary server errors."""
    emitted_any = False
    try:
        for chunk in stream_with_model(contents, language, MODEL, omitted_count):
            emitted_any = True
            yield chunk
    except Exception as primary_error:
        primary_message = str(primary_error)
        can_fallback = (
            not emitted_any
            and FALLBACK_MODEL
            and FALLBACK_MODEL != MODEL
            and is_temporary_server_error(primary_message)
        )
        if can_fallback:
            try:
                yield from stream_with_model(contents, language, FALLBACK_MODEL, omitted_count)
                return
            except Exception as fallback_error:
                raise RuntimeError(
                    "The primary and fallback Gemini models are unavailable. "
                    f"Fallback details: {fallback_error}"
                ) from fallback_error
        raise


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("### CodeMentor AI")

    st.button(
        "＋  New chat",
        key="new_chat_btn",
        use_container_width=True,
        on_click=create_new_chat,
    )

    st.markdown('<div class="cm-sidebar-label">Language</div>', unsafe_allow_html=True)
    language = st.selectbox(
        "Programming Language",
        SUPPORTED_LANGUAGES,
        label_visibility="collapsed",
        key="selected_language",
    )

    sorted_chats = get_sorted_conversations(st.session_state.conversations)
    if sorted_chats:
        st.markdown('<div class="cm-sidebar-label">Recent chats</div>', unsafe_allow_html=True)
        for chat_id, chat_data in sorted_chats:
            is_active = chat_id == st.session_state.active_chat_id
            title = truncate_label(chat_data.get("title", "New chat"), max_len=28)
            st.button(
                title,
                key=f"chat_{chat_id}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
                on_click=select_chat,
                args=(chat_id,),
            )

    st.divider()

    with st.expander("Usage & Info"):
        today_key = date.today().isoformat()
        today_requests = st.session_state.usage_stats.get("daily", {}).get(today_key, 0)
        total_requests = st.session_state.usage_stats.get("total_requests", 0)

        col_a, col_b = st.columns(2)
        col_a.metric("Today", today_requests)
        col_b.metric("Total", total_requests)
        st.caption("Tracks requests attempted by this app (not Google's remaining quota).")
        st.caption(f"Model: `{MODEL}`")
        if FALLBACK_MODEL:
            st.caption(f"Fallback: `{FALLBACK_MODEL}`")

        if st.session_state.active_chat_id in st.session_state.conversations:
            st.button(
                "Delete current chat",
                key="delete_active_chat",
                use_container_width=True,
                on_click=delete_chat,
                args=(st.session_state.active_chat_id,),
            )


# ---------------- COMPACT HEADER ----------------

st.markdown(
    f"""
<div class="cm-header">
    <div class="cm-brand">CodeMentor AI</div>
    <div class="cm-meta">
        <span class="cm-pill">{language}</span>
        <span><span class="cm-dot"></span>Ready</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)


# ---------------- WELCOME SCREEN ----------------

welcome_slot = st.empty()

if not st.session_state.messages:
    with welcome_slot.container():
        st.markdown(
            """
<div class="cm-welcome">
    <h1>What would you like to work on?</h1>
    <p>Ask a programming question, paste code, or pick a starting point below.</p>
</div>
""",
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns(2, gap="small")
        starter_order = [("debug", col1), ("dsa", col2), ("explain", col1), ("complexity", col2)]

        for key, column in starter_order:
            starter = STARTER_SUGGESTIONS[key]
            with column:
                with st.container(border=True):
                    st.markdown(
                        f'<div class="cm-starter-title">{starter["title"]}</div>'
                        f'<div class="cm-starter-desc">{starter["description"]}</div>',
                        unsafe_allow_html=True,
                    )
                    st.button(
                        starter["button"],
                        key=f"starter_{key}",
                        use_container_width=True,
                        on_click=start_with_suggestion,
                        args=(key, language),
                    )


# ---------------- CHAT HISTORY ----------------

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ---------------- CHAT INPUT & STREAMING RESPONSE ----------------

prompt = st.chat_input("Message CodeMentor AI...")

if prompt and prompt.strip():
    welcome_slot.empty()
    user_prompt = prompt.strip()
    st.session_state.messages.append({"role": "user", "content": user_prompt})

    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        chunks = []

        try:
            contents, omitted_count = build_gemini_contents(st.session_state.messages)

            with st.spinner("Thinking..."):
                stream = generate_response_stream(contents, language, omitted_count)
                first_chunk = next(stream, None)

            if first_chunk:
                chunks.append(first_chunk)
                response_placeholder.markdown(first_chunk + "▌")

                for chunk in stream:
                    chunks.append(chunk)
                    response_placeholder.markdown("".join(chunks) + "▌")

            answer = "".join(chunks).strip()
            if not answer:
                raise RuntimeError("The model returned an empty response.")

            response_placeholder.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
            save_active_chat()

        except Exception as error:
            response_placeholder.empty()
            error_text = str(error)
            st.error("CodeMentor couldn't generate a response.")

            if is_quota_error(error_text):
                st.warning(
                    "Gemini usage limit reached. Check Google AI Studio "
                    "for your current quota and try again later."
                )
            elif "API key" in error_text or "401" in error_text or "403" in error_text:
                st.warning(
                    "There may be an API-key or permission issue. "
                    "Check `GEMINI_API_KEY` in your `.env` file."
                )
            elif is_temporary_server_error(error_text):
                st.warning("Gemini is temporarily unavailable. Please try again shortly.")
            else:
                st.warning("Check your internet connection and API configuration.")

            with st.expander("Technical details"):
                st.code(error_text)

            # Remove the failed user message so it doesn't pollute history.
            if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
                st.session_state.messages.pop()
            if st.session_state.messages:
                save_active_chat()
