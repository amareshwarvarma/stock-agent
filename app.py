import json
import os

import pandas as pd
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

# Streamlit Cloud provides secrets via st.secrets, not a .env file — mirror
# them into os.environ so config.py/src/db.py's os.getenv() calls still work.
# Locally there's no secrets.toml at all, which makes st.secrets raise rather
# than behave like an empty mapping, so guard the lookup.
try:
    for _key, _value in st.secrets.items():
        os.environ.setdefault(_key, str(_value))
except st.errors.StreamlitSecretNotFoundError:
    pass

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

CHART_TOOLS = {
    "get_historical_prices": "Historical close price",
}


def extract_charts(new_messages: list) -> list[dict]:
    """Build a line-chart series for each historical/forecast tool call in this turn."""
    tool_calls = {
        tc["id"]: (tc["name"], tc["args"].get("ticker", "").upper())
        for m in new_messages
        for tc in getattr(m, "tool_calls", None) or []
        if tc["name"] in CHART_TOOLS
    }

    charts = []
    for m in new_messages:
        if not isinstance(m, ToolMessage) or m.tool_call_id not in tool_calls:
            continue
        tool_name, ticker = tool_calls[m.tool_call_id]
        try:
            payload = json.loads(m.content)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(payload, dict) or not payload or "error" in payload:
            continue

        label = CHART_TOOLS[tool_name]
        if tool_name == "get_historical_prices":
            values = {date: v["close"] for date, v in payload.items()}
        else:
            values = payload

        series = pd.Series(values, name=label)
        series.index = pd.to_datetime(series.index)
        charts.append({"caption": f"{ticker} — {label.lower()}", "data": series.sort_index()})

    return charts


def render_message(message: dict) -> None:
    # st.markdown treats $...$ as LaTeX math, which garbles dollar amounts
    # and any **bold** markers caught between them — escape literal "$".
    st.markdown(message["content"].replace("$", "\\$"))
    for chart in message.get("charts", []):
        st.caption(chart["caption"])
        st.line_chart(chart["data"])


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
        render_message(message)

if query := st.chat_input("Ask about a stock..."):
    user_message = {"role": "user", "content": query}
    st.session_state.messages.append(user_message)
    with st.chat_message("user"):
        render_message(user_message)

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
            assistant_message = {
                "role": "assistant",
                "content": answer,
                "charts": extract_charts(new_messages),
            }
            render_message(assistant_message)

    st.session_state.messages.append(assistant_message)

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
