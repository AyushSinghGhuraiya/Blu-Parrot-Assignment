"""
frontend/app.py
===============
Streamlit chat UI for the Smart Query Assistant.

Run:
    conda activate bluParrot
    streamlit run frontend/app.py

Requires the FastAPI backend to be running separately:
    uvicorn api:app --port 8000
"""

import uuid
import streamlit as st

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from db import init_db, create_session, get_sessions, save_message, get_messages, delete_session
from api_client import query as api_query

# ── Source badge colours ───────────────────────────────────────────────────────
SOURCE_BADGE = {
    "youtube":  ("🎬", "#FF0000", "YouTube"),
    "wiki":     ("📖", "#3366CC", "Wikipedia"),
    "hybrid":   ("🔀", "#7B2FBE", "YouTube + Wiki"),
    "fallback": ("⚠️",  "#888888", "Fallback"),
}

# ─── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Smart Query Assistant",
    page_icon="🤖",
    layout="wide",
)

# ─── Init ─────────────────────────────────────────────────────────────────────

init_db()

if "user_id"   not in st.session_state:
    st.session_state.user_id   = ""
if "thread_id" not in st.session_state:
    st.session_state.thread_id = ""
if "messages"  not in st.session_state:
    st.session_state.messages  = []    # list of {role, content, source}


# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🤖 Smart Query Assistant")
    st.caption("LangChain + LangGraph playlist Q&A")

    st.markdown("---")

    # ── User identity ─────────────────────────────────────────────────────────
    user_id_input = st.text_input(
        "Your name",
        value=st.session_state.user_id,
        placeholder="e.g. RAM",
    )
    if user_id_input:
        st.session_state.user_id = user_id_input.strip().lower()

    st.markdown("---")

    # ── New chat button ───────────────────────────────────────────────────────
    if st.button("➕  New Chat", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages  = []
        st.rerun()

    st.markdown("---")

    # ── Past sessions ─────────────────────────────────────────────────────────
    if st.session_state.user_id:
        sessions = get_sessions(st.session_state.user_id)

        if sessions:
            st.subheader("🕘 Past Sessions")
            for session in sessions:
                label     = session["title"][:32] + ("…" if len(session["title"]) > 32 else "")
                is_active = session["thread_id"] == st.session_state.thread_id
                tid       = session["thread_id"]

                col_title, col_del = st.columns([5, 1])

                with col_title:
                    if st.button(
                        f"{'▶ ' if is_active else ''}{label}",
                        key=f"session-{tid}",
                        use_container_width=True,
                        type="primary" if is_active else "secondary",
                    ):
                        st.session_state.thread_id = tid
                        st.session_state.messages  = get_messages(tid)
                        st.rerun()

                with col_del:
                    if st.button("🗑", key=f"del-{tid}", help="Delete this chat"):
                        delete_session(tid)
                        # If the deleted chat was open, clear the view
                        if st.session_state.thread_id == tid:
                            st.session_state.thread_id = ""
                            st.session_state.messages  = []
                        st.rerun()
        else:
            st.caption("No past sessions yet.")


# ─── Main chat area ───────────────────────────────────────────────────────────

st.title("Smart Query Assistant")
st.caption("Ask anything about LangChain or LangGraph — answers come from CampusX course videos.")

# ── Gate: ask for name before chatting ────────────────────────────────────────
if not st.session_state.user_id:
    st.info("Enter your name in the sidebar to start chatting.")
    st.stop()

# ── Display chat history ──────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # Show source badge under assistant messages
        if msg["role"] == "assistant" and msg.get("source"):
            icon, colour, label = SOURCE_BADGE.get(msg["source"], ("", "#888", msg["source"]))
            st.markdown(
                f'<span style="font-size:0.75rem; color:{colour};">{icon} Answered from <b>{label}</b></span>',
                unsafe_allow_html=True,
            )

# ── Chat input ────────────────────────────────────────────────────────────────
user_input = st.chat_input("Ask about RAG, LangGraph nodes, memory, agents…")

if user_input:
    user_input = user_input.strip()

    # Create a new thread on the very first message of a session
    if not st.session_state.thread_id:
        st.session_state.thread_id = str(uuid.uuid4())

    thread_id = st.session_state.thread_id
    user_id   = st.session_state.user_id

    # Create the DB session row using the first message as the title
    create_session(user_id, thread_id, title=user_input)

    # Save and display user message
    save_message(thread_id, role="user", content=user_input)
    st.session_state.messages.append({"role": "user", "content": user_input, "source": ""})

    with st.chat_message("user"):
        st.markdown(user_input)

    # Call backend and display assistant reply
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                result  = api_query(user_input, user_id, thread_id)
                answer  = result["answer"]
                source  = result["selected_source"]

                st.markdown(answer)

                icon, colour, label = SOURCE_BADGE.get(source, ("", "#888", source))
                st.markdown(
                    f'<span style="font-size:0.75rem; color:{colour};">{icon} Answered from <b>{label}</b></span>',
                    unsafe_allow_html=True,
                )

            except ConnectionError as e:
                answer = str(e)
                source = ""
                st.error(answer)

            except Exception as e:
                answer = f"Something went wrong: {e}"
                source = ""
                st.error(answer)

    # Persist and update state
    save_message(thread_id, role="assistant", content=answer, source=source)
    st.session_state.messages.append({"role": "assistant", "content": answer, "source": source})
