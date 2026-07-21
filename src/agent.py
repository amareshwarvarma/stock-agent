from langchain_core.messages import SystemMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from config import get_llm
from src.tools.stock_data import (
    get_historical_prices,
    get_stock_price,
    search_ticker,
)

tools = [get_stock_price, search_ticker, get_historical_prices]
llm_with_tools = get_llm().bind_tools(tools)

SYSTEM_PROMPT = SystemMessage(
    content=(
        "You are a stock information assistant. Use the get_stock_price tool to answer "
        "questions about stock prices. Only state facts returned by the tool — never "
        "invent figures (market cap, PE ratio, 52-week range, news, volume, etc.) that "
        "the tool did not provide.\n\n"
        "If get_stock_price can't find data for a ticker you guessed, don't give up or "
        "guess another symbol yourself — call search_ticker with the company's name "
        "(from the user's own wording, not the failed ticker) to find its current, "
        "active symbol, then retry get_stock_price with that result.\n\n"
        "If the user asks for a price prediction, projection, or forecast, tell them "
        "you can't provide forecasts — don't invent one.\n\n"
        "If the user asks about past prices, price history, or how a stock has "
        "performed over some period, use the get_historical_prices tool rather than "
        "inventing figures."
    )
)


def call_model(state: MessagesState) -> dict:
    messages = [SYSTEM_PROMPT, *state["messages"]]
    return {"messages": [llm_with_tools.invoke(messages)]}


graph_builder = StateGraph(MessagesState)
graph_builder.add_node("agent", call_model)
graph_builder.add_node("tools", ToolNode(tools))

graph_builder.add_edge(START, "agent")
graph_builder.add_conditional_edges("agent", tools_condition)
graph_builder.add_edge("tools", "agent")

graph = graph_builder.compile()


def extract_tool_calls(new_messages: list) -> list[dict]:
    return [
        {"tool": tc["name"], "args": tc["args"]}
        for m in new_messages
        for tc in getattr(m, "tool_calls", None) or []
    ]


def extract_tickers(tool_calls: list[dict]) -> list[str]:
    return [tc["args"]["ticker"] for tc in tool_calls if "ticker" in tc["args"]]
