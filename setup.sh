#!/usr/bin/env bash
# =====================================================================
# Stock Investment Analysis Agent — One-time environment setup (uv)
#
# Usage:
#   chmod +x setup.sh
#   ./setup.sh
#
# What this does:
#   1. Installs uv if it's not already on your machine
#   2. Installs Python 3.12 via uv if not already available
#   3. Initializes a uv-managed project (pyproject.toml + .venv)
#   4. Creates the project folder structure
#   5. Adds all dependencies (Stages 1-6) and locks them (uv.lock)
#   6. Creates a .env template for your API keys
#   7. Creates a .gitignore
# =====================================================================

set -e  # stop on first error

PROJECT_NAME="stock-agent"

echo "Setting up '$PROJECT_NAME' with uv..."

# ---------------------------------------------------------------------
# 1. Install uv if missing
# ---------------------------------------------------------------------
if ! command -v uv &> /dev/null; then
    echo "uv not found — installing..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # make uv available in this shell session without restarting it
    export PATH="$HOME/.local/bin:$PATH"
else
    echo "Found uv: $(uv --version)"
fi

# ---------------------------------------------------------------------
# 2. Ensure Python 3.12 is available (uv installs it if missing —
#    does not touch your system Python)
# ---------------------------------------------------------------------
uv python install 3.12

# ---------------------------------------------------------------------
# 3. Initialize the project (creates pyproject.toml, .venv, etc.)
#    Skips cleanly if it already exists.
# ---------------------------------------------------------------------
if [ ! -d "$PROJECT_NAME" ]; then
    uv init "$PROJECT_NAME" --python 3.12
    echo "Initialized uv project."
else
    echo "Project folder already exists, skipping uv init."
fi

cd "$PROJECT_NAME"

# ---------------------------------------------------------------------
# 4. Create folder structure
# ---------------------------------------------------------------------
mkdir -p src/tools
mkdir -p src/agents
mkdir -p data          # local chunk/vector store, downloaded filings, etc.

touch src/__init__.py
touch src/tools/__init__.py
touch src/agents/__init__.py
touch src/agent.py
touch src/router.py
touch config.py

echo "Created folder structure."

# ---------------------------------------------------------------------
# 5. Add dependencies (covers all 6 stages) — this updates
#    pyproject.toml AND generates/updates uv.lock automatically
# ---------------------------------------------------------------------
uv add \
    langgraph \
    langchain \
    langchain-groq \
    langchain-google-genai \
    yfinance \
    pandas-ta \
    requests \
    ddgs \
    chromadb \
    sentence-transformers \
    fastapi \
    uvicorn \
    python-dotenv \
    pydantic

echo "Added and locked all dependencies (see pyproject.toml + uv.lock)."

# ---------------------------------------------------------------------
# 6. Create .env template (only if it doesn't already exist,
#    so re-running setup never wipes your real keys)
# ---------------------------------------------------------------------
if [ ! -f ".env" ]; then
    cat > .env << 'EOF'
# Fill these in before running the agent.
GROQ_API_KEY=
GOOGLE_API_KEY=
EOF
    echo "Created .env template — fill in your API keys before running."
else
    echo ".env already exists, leaving it untouched."
fi

# ---------------------------------------------------------------------
# 7. Create .gitignore
# ---------------------------------------------------------------------
cat > .gitignore << 'EOF'
.venv/
__pycache__/
*.pyc
.env
data/
EOF

echo "Created .gitignore"

# ---------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------
echo ""
echo "Setup complete."
echo ""
echo "Next steps:"
echo "  1. cd $PROJECT_NAME"
echo "  2. Add your API keys to .env"
echo "  3. Run any script with:   uv run main.py"
echo "     (no manual venv activation needed — uv handles it)"
echo "  4. Start building Stage 1 in src/tools/stock_data.py and src/agent.py"
