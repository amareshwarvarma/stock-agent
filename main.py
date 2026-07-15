from langchain_core.messages import HumanMessage

from config import GROQ_MODEL
from src.agent import extract_tickers, extract_tool_calls, graph
from src.db import log_turn, new_session_id


def main():
    print("Stock Investment Analysis Agent (Stage 1). Type 'quit' to exit.")
    session_id = new_session_id()
    while True:
        query = input("\nAsk about a stock: ").strip()
        if query.lower() in {"quit", "exit"}:
            break
        if not query:
            continue

        input_messages = [HumanMessage(content=query)]
        result = graph.invoke({"messages": input_messages})
        new_messages = result["messages"][len(input_messages):]
        answer = new_messages[-1].content
        print(answer)

        tool_calls = extract_tool_calls(new_messages)
        log_turn(
            session_id=session_id,
            question=query,
            answer=answer,
            tickers=extract_tickers(tool_calls),
            tool_calls=tool_calls,
            model=GROQ_MODEL,
        )


if __name__ == "__main__":
    main()
