import json
import requests
import yfinance as yf
from langchain_core.tools import tool

SEARCH_URL = "https://query1.finance.yahoo.com/v1/finance/search"
PREFERRED_EXCHANGES = {"NMS", "NYQ", "NGM", "NCM", "ASE", "PCX", "BTS"}
NOT_FOUND = "Could not find price data for ticker '{ticker}'. Is it a valid symbol?"
FORECAST_SERVER_URL = "http://127.0.0.1:8000"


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
    preferred = [q for q in equities if q.get(
        "exchange") in PREFERRED_EXCHANGES]
    if not preferred:
        return f"No confident ticker match found for '{company_name}' on a major exchange."

    best = preferred[0]
    name = best.get("longname") or best.get("shortname") or company_name
    return f"{name} trades under the ticker '{best['symbol']}' on {best.get('exchange')}."


@tool
def get_historical_prices(ticker: str, period: str = "1mo", interval: str = "1d") -> str:
    """Get historical OHLCV price data for a stock ticker from Yahoo Finance.

    Args:
        ticker: The stock ticker symbol, e.g. "AAPL" for Apple, "TSLA" for Tesla.
        period: How far back to fetch data. One of "1d", "5d", "1mo", "3mo",
            "6mo", "1y", "2y", "5y", "10y", "ytd", "max". Defaults to "1mo".
        interval: Bar size, e.g. "1d", "1wk", "1mo". Intraday intervals like
            "1m" or "5m" only work with short periods (yfinance limitation).
            Defaults to "1d".

    Returns:
        JSON string mapping ISO date strings to {open, high, low, close, volume},
        or an error message if no data was found.
    """
    history = yf.Ticker(ticker).history(period=period, interval=interval)
    if history.empty:
        return (
            f"{NOT_FOUND.format(ticker=ticker)} "
            "If you know the company name, try the search_ticker tool to find its current symbol."
        )

    data = {
        index.strftime("%Y-%m-%d"): {
            "open": round(row["Open"], 2),
            "high": round(row["High"], 2),
            "low": round(row["Low"], 2),
            "close": round(row["Close"], 2),
            "volume": int(row["Volume"]),
        }
        for index, row in history.iterrows()
    }
    return json.dumps(data)


@tool
def forecast_stock(ticker: str, horizon: int = 30) -> str:
    """
    Forecast a stock's closing price for the next `horizon` trading days by
    calling the stock forecast server.

    Args:
        ticker: Stock ticker symbol, e.g. "AAPL".
        horizon: Number of trading days ahead to forecast (default 30).

    Returns:
        JSON string mapping ISO date strings to forecasted closing prices,
        or an error message if the request failed.
    """
    try:
        resp = requests.get(
            f"{FORECAST_SERVER_URL}/forecast",
            params={"ticker": ticker.upper(), "horizon": horizon},
            timeout=30,
        )
        resp.raise_for_status()
    except requests.RequestException as e:
        return json.dumps({"error": str(e)})

    return json.dumps(resp.json()["forecast"])
