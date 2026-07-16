import os

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

# Streamlit Cloud provides secrets via st.secrets, not a .env file — mirror
# them into os.environ so config.py/src/db.py's os.getenv() calls still work.
for _key, _value in st.secrets.items():
    os.environ.setdefault(_key, str(_value))

from config import GROQ_MODEL
from src.agent import extract_tickers, extract_tool_calls, graph
from src.auth import authenticate_user, register_user
from src.db import log_turn, new_session_id

AGENT_NAME = "StockBot"

st.set_page_config(page_title="Stock Agent", page_icon="📈")

if "user" not in st.session_state:
    st.session_state.user = None

if st.session_state.user is None:
    st.title("📈 Stock Investment Analysis Agent")
    mode = st.radio("New or existing user?", ["Existing user", "New user"], horizontal=True)

    with st.form("auth_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        name = st.text_input("Your name") if mode == "New user" else None
        if mode == "New user":
            st.caption(
                "Username: 8-20 characters. "
                "Password: 8+ characters with at least one lowercase letter, "
                "one uppercase letter, one digit, and one symbol. "
                "Name: 2-20 characters."
            )
        submitted = st.form_submit_button("Register" if mode == "New user" else "Login")

    if submitted:
        if mode == "New user":
            if not username or not password or not name:
                st.error("Username, password, and name are all required.")
            else:
                try:
                    st.session_state.user = register_user(username, password, name)
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))
        else:
            user = authenticate_user(username, password)
            if user is None:
                st.error("Invalid username or password.")
            else:
                st.session_state.user = user
                st.rerun()

    st.stop()

with st.sidebar:
    st.markdown(f"Logged in as **{st.session_state.user.name}**")
    if st.button("Log out"):
        st.session_state.user = None
        st.session_state.messages = []
        st.rerun()

def render_message(text: str) -> None:
    # st.markdown treats $...$ as LaTeX math, which garbles dollar amounts
    # and any **bold** markers caught between them — escape literal "$".
    st.markdown(text.replace("$", "\\$"))


st.title("📈 Stock Investment Analysis Agent")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = new_session_id()

if not st.session_state.messages:
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": f"Hello {st.session_state.user.name}, I am {AGENT_NAME}. How can I help you?",
        }
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        render_message(message["content"])

if query := st.chat_input("Ask about a stock..."):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        render_message(query)

    history = [
        HumanMessage(content=m["content"])
        if m["role"] == "user"
        else AIMessage(content=m["content"])
        for m in st.session_state.messages
    ]

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = graph.invoke({"messages": history})
            new_messages = result["messages"][len(history):]
            answer = new_messages[-1].content
            render_message(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})

    tool_calls = extract_tool_calls(new_messages)
    log_turn(
        session_id=st.session_state.session_id,
        question=query,
        answer=answer,
        tickers=extract_tickers(tool_calls),
        tool_calls=tool_calls,
        model=GROQ_MODEL,
        user_id=st.session_state.user.id,
    )
