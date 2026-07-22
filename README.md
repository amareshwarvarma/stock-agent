# Stock Investment Analysis Agent

**Live app:** [sav-stock-agent.streamlit.app](https://sav-stock-agent.streamlit.app)

An AI agent that takes a stock ticker or company name in plain English, fetches its live price via a tool call, and answers — without any hardcoded ticker mapping or parsing. Built as a hands-on learning project to explore agentic tool-use with LangGraph, growing from a single-tool agent toward a routed multi-agent pipeline.

The core idea: ticker extraction ("Apple" → `AAPL`) is delegated entirely to the LLM's own knowledge via tool calling, not regex or a lookup table. The interesting engineering problems that came out of that: picking a model that's actually reliable at tool calling, keeping answers grounded in real tool output instead of hallucinated figures, and handling stale/renamed tickers without silently returning wrong data.

---

## What's implemented

- **Single-tool agent** (Stage 1) — a 2-node LangGraph graph (`agent` ⇄ `tools`) around one Groq-hosted model, with:
  - `get_stock_price(ticker)` — live price via `yfinance`
  - `search_ticker(company_name)` — recovery tool for stale/renamed tickers (e.g. Gap Inc.'s old symbol `GPS` → current `GAP`), backed by Yahoo's search API with a confidence guard that refuses to guess rather than return an unrelated match
- **Multi-tool router** (Stage 2) — three more tools on the same graph, each grounded via the system prompt so the model reports only what the tool returned:
  - `get_historical_prices(ticker, period, interval)` — OHLCV history via `yfinance`, charted as a line chart in the UI
  - `get_technical_indicators(ticker, period)` — SMA20/SMA50, RSI14, and MACD via `pandas-ta`, rendered as bar charts + an RSI metric
  - `get_stock_news(ticker, max_results)` — recent headlines via `ddgs`, distinguishing "no results" from actual search-provider failures
- **Chat UI** — Streamlit app with login/register (bcrypt-hashed passwords), multi-turn conversation memory, and a personalized greeting
- **Conversation logging** — every question/answer/tool-call/user is persisted to Postgres for later analysis
- **Tracing** — full LLM + tool call traces via LangSmith

---

## Stack

- **Python 3.12+**, **[uv](https://docs.astral.sh/uv/)** for dependency management
- **LangGraph** — agent orchestration as an explicit state graph
- **LangChain** — tool definitions, message types, model wrapper
- **Groq** (`openai/gpt-oss-20b`) — chosen after testing several Groq models for tool-calling reliability (see `Notes` below)
- **yfinance** — live stock price + historical/technical data
- **pandas-ta** — SMA/RSI/MACD calculations
- **ddgs** — news search
- **Streamlit** — chat UI
- **PostgreSQL + SQLAlchemy**, **bcrypt** — conversation logging and auth
- **LangSmith** — tracing/observability

---

## Setup

### Requirements
- macOS, Linux, or Windows (via Git Bash or WSL)
- [Docker](https://www.docker.com/) (for local Postgres)
- No pre-installed Python package manager needed — `uv` handles Python 3.12 + all dependencies

### 1. Install dependencies

```bash
uv sync
```

### 2. Add your API keys

Copy `.env` and fill in:

```
GROQ_API_KEY=            # free tier at console.groq.com
GOOGLE_API_KEY=          # reserved for a future stage (not used yet)
DATABASE_URL=             # postgresql+psycopg://<user>:<password>@localhost:5432/<db> — use the credentials defined in docker-compose.yml
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=       # free account at smith.langchain.com
LANGCHAIN_PROJECT=stock-agent
```

### 3. Start Postgres

```bash
docker compose up -d
```

### 4. Run it

CLI:
```bash
uv run main.py
```

Chat UI:
```bash
uv run streamlit run app.py
```

---

## Deployment

The Streamlit UI is deployed to [Streamlit Community Cloud](https://share.streamlit.io), pointed at this repo, with Postgres hosted on [Neon](https://neon.tech) (free tier). Two things differ from local dev:

- **Secrets** — Streamlit Cloud has no `.env` file. Secrets are set in the app's dashboard (Settings → Secrets) in TOML form, e.g.:
  ```toml
  GROQ_API_KEY = "..."
  DATABASE_URL = "postgresql+psycopg://<user>:<password>@<neon-host>/<db>?sslmode=require"
  LANGCHAIN_TRACING_V2 = "true"
  LANGCHAIN_API_KEY = "..."
  LANGCHAIN_PROJECT = "stock-agent"
  ```
  `app.py` mirrors `st.secrets` into `os.environ` on startup so the existing `os.getenv()`-based `config.py`/`src/db.py` code works unchanged in both environments.
- **Dependencies** — Streamlit Cloud installs from `requirements.txt`, not `pyproject.toml`/`uv.lock`. It's a deliberately minimal, hand-picked list (only what's actually imported today) rather than the full locked dependency set, since `pyproject.toml` also carries heavy unused packages (`torch`, `sentence-transformers`, `chromadb`) reserved for future stages — installing those would slow the build and bloat the free-tier container for no benefit yet.

Postgres tables auto-create on first run (`Base.metadata.create_all` in `src/db.py`), so a fresh Neon database needs no manual migration.

---

## Project structure

```
.
├── src/
│   ├── agent.py           # LangGraph graph definition + tool-call extraction helpers
│   ├── auth.py             # registration/login validation + bcrypt hashing
│   ├── db.py                # SQLAlchemy models (users, conversations) + logging
│   └── tools/
│       └── stock_data.py    # get_stock_price, search_ticker, get_historical_prices,
│                             # get_technical_indicators, get_stock_news tools
├── config.py               # env var loading, LLM client
├── main.py                 # CLI entrypoint
├── app.py                  # Streamlit chat UI
├── docker-compose.yml      # local Postgres
├── pyproject.toml / uv.lock
└── .env                    # API keys + DB URL (gitignored, not committed)
```

---

## Roadmap

| Stage | What it adds | Status |
|---|---|---|
| 1 | Single-tool agent — fetches live stock price for any ticker | ✅ Done |
| 2 | Multi-tool router — adds news search + technical indicators | ✅ Done |
| 3 | ReAct loop — chains multiple tool calls for multi-step questions | Planned |
| 4 | RAG on SEC 10-K filings — grounds answers in actual filing text | Planned |
| 5 | Multi-agent pipeline — Researcher gathers data, Writer produces a memo | Planned |
| 6 | Model routing — cheap sub-tasks to Groq, synthesis to Gemini | Planned |

---

## Notes

- **Model selection was empirical, not assumed.** Tested three Groq models for tool-calling: one failed tool-call formatting outright, one called tools correctly but hallucinated fabricated figures (market cap, PE ratio, news) in its final answer, and `openai/gpt-oss-20b` did both reliably — that's what's used.
- **Grounding is enforced via the system prompt** — the model is explicitly told to only state facts the tools returned, after early testing caught it inventing data.
- **The ticker-resolution fallback was redesigned after a real bug**: an earlier version searched Yahoo by the *failed ticker itself*, which for `GPS` silently returned an unrelated Indonesian penny stock instead of Gap Inc. The fix exposes `search_ticker` as a tool the LLM calls with the *company name* (from the user's own wording, not the broken symbol), with a confidence guard that reports "no match" rather than substitute a guess.
- This is a learning project — API costs during local development are minimal (Groq's free tier is sufficient for Stage 1).
