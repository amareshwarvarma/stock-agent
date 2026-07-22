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

CHART_TOOLS = {"get_historical_prices", "get_technical_indicators"}


def _historical_price_chart(ticker: str, payload: dict) -> list[dict]:
    values = {date: v["close"] for date, v in payload.items()}
    series = pd.Series(values, name="Historical close price")
    series.index = pd.to_datetime(series.index)
    return [{"kind": "line", "caption": f"{ticker} — historical close price", "data": series.sort_index()}]


def _technical_indicator_charts(ticker: str, payload: dict) -> list[dict]:
    as_of = payload.get("as_of", "")
    charts = []

    ma_labels = {"close": "Close", "sma20": "SMA20", "sma50": "SMA50"}
    ma_values = {ma_labels[k]: payload[k] for k in ma_labels if payload.get(k) is not None}
    if len(ma_values) > 1:
        charts.append({
            "kind": "bar",
            "caption": f"{ticker} — price vs moving averages ({as_of})",
            "data": pd.Series(ma_values),
        })

    macd_labels = {"macd": "MACD", "macd_signal": "Signal", "macd_histogram": "Histogram"}
    macd_values = {macd_labels[k]: payload[k] for k in macd_labels if payload.get(k) is not None}
    if macd_values:
        charts.append({
            "kind": "bar",
            "caption": f"{ticker} — MACD ({as_of})",
            "data": pd.Series(macd_values),
        })

    if payload.get("rsi14") is not None:
        rsi = payload["rsi14"]
        zone = "overbought" if rsi > 70 else "oversold" if rsi < 30 else "neutral"
        charts.append({
            "kind": "metric",
            "caption": f"{ticker} — RSI (14), {zone} ({as_of})",
            "label": "RSI (14)",
            "value": rsi,
        })

    return charts


def extract_charts(new_messages: list) -> list[dict]:
    """Build chart entries for each historical-price/indicator tool call in this turn."""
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

        if tool_name == "get_historical_prices":
            charts.extend(_historical_price_chart(ticker, payload))
        elif tool_name == "get_technical_indicators":
            charts.extend(_technical_indicator_charts(ticker, payload))

    return charts


def render_message(message: dict) -> None:
    # st.markdown treats $...$ as LaTeX math, which garbles dollar amounts
    # and any **bold** markers caught between them — escape literal "$".
    st.markdown(message["content"].replace("$", "\\$"))
    for chart in message.get("charts", []):
        st.caption(chart["caption"])
        if chart["kind"] == "line":
            st.line_chart(chart["data"])
        elif chart["kind"] == "bar":
            st.bar_chart(chart["data"])
        elif chart["kind"] == "metric":
            st.metric(chart["label"], chart["value"])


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
