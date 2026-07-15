import requests
import yfinance as yf
from langchain_core.tools import tool

SEARCH_URL = "https://query1.finance.yahoo.com/v1/finance/search"
PREFERRED_EXCHANGES = {"NMS", "NYQ", "NGM", "NCM", "ASE", "PCX", "BTS"}
NOT_FOUND = "Could not find price data for ticker '{ticker}'. Is it a valid symbol?"


@tool
def get_stock_price(ticker: str) -> str:
    """Get the current price and basic trading info for a stock ticker.

    Args:
        ticker: The stock ticker symbol, e.g. "AAPL" for Apple, "TSLA" for Tesla.
    """
    info = yf.Ticker(ticker).info
    price = info.get("currentPrice") or info.get("regularMarketPrice")
    if price is None:
        return (
            f"{NOT_FOUND.format(ticker=ticker)} "
            "If you know the company name, try the search_ticker tool to find its current symbol."
        )

    name = info.get("shortName", ticker)
    currency = info.get("currency", "")
    day_high = info.get("dayHigh")
    day_low = info.get("dayLow")
    prev_close = info.get("previousClose")

    return (
        f"{name} ({ticker.upper()}): {price} {currency}\n"
        f"Previous close: {prev_close}\n"
        f"Day range: {day_low} - {day_high}"
    )


@tool
def search_ticker(company_name: str) -> str:
    """Look up the current stock ticker symbol for a company name.

    Use this when get_stock_price fails to find data for a ticker you guessed —
    search by the company's name instead (e.g. "Gap" not "GPS") to find its
    current, active symbol.

    Args:
        company_name: The company's name, e.g. "Gap" or "Apple".
    """
    try:
        response = requests.get(
            SEARCH_URL,
            params={"q": company_name},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=5,
        )
        response.raise_for_status()
        quotes = response.json().get("quotes", [])
    except requests.RequestException:
        return f"Ticker search failed for '{company_name}' due to a network error."

    equities = [q for q in quotes if q.get("quoteType") == "EQUITY"]
    preferred = [q for q in equities if q.get("exchange") in PREFERRED_EXCHANGES]
    if not preferred:
        return f"No confident ticker match found for '{company_name}' on a major exchange."

    best = preferred[0]
    name = best.get("longname") or best.get("shortname") or company_name
    return f"{name} trades under the ticker '{best['symbol']}' on {best.get('exchange')}."
