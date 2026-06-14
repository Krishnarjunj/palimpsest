#!/usr/bin/env bash
# Set up the local model path so the weight-backed paths (real embeddings, NLI, LLM extraction) can run
# for real. Everything in CI uses injected fakes; this is the one-command bridge to a live local stack.
# Idempotent: safe to re-run. Needs `uv` and (on macOS) `brew install ollama`.
set -euo pipefail

echo "==> Installing the heavy extras (torch · transformers · sentence-transformers · mcp)…"
uv pip install -e ".[nli,mcp]"

if ! command -v ollama >/dev/null 2>&1; then
  echo "ERROR: ollama not found. Install it first — on macOS: brew install ollama" >&2
  exit 1
fi

echo "==> Ensuring the Ollama server is up on :11434…"
if ! curl -sf -m 2 http://localhost:11434/api/tags >/dev/null 2>&1; then
  ollama serve >/tmp/ollama.log 2>&1 &
  for _ in $(seq 1 15); do
    curl -sf -m 2 http://localhost:11434/api/tags >/dev/null 2>&1 && break
    sleep 1
  done
fi

echo "==> Pulling models…"
ollama pull nomic-embed-text   # 768-dim embeddings (~275 MB) — embedder
ollama pull qwen3:8b           # extraction + LLM judge/answerer (~5 GB)

echo "==> Health check:"
curl -sf http://localhost:11434/api/tags | head -c 400; echo

cat <<'NEXT'

==> Ready. Run the real stack:

  # weight-backed end-to-end smoke (skips automatically if Ollama is down):
  uv run pytest tests/integration/test_ollama_e2e.py -v

  # a real LongMemEval slice with the conflict-aware provider:
  uv run python -m eval.scripts.download_longmemeval
  uv run python -m eval.run --dataset longmemeval --provider palimpsest \
      --embedder nomic --answerer ollama --limit 5

  # serve the memory layer over MCP:
  uv run palimpsest --db memory.db
NEXT
