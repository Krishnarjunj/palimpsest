#!/usr/bin/env bash
# Run the LongMemEval benchmark for the conflict-aware provider on a GPU box (your 3050 laptop, a Kaggle
# T4 terminal, or Lightning). Idempotent and self-contained: ensures Ollama + the models are up, then
# runs a slice you choose. See docs/NEXT_STEPS.md for the full rationale and the hardware decision table.
#
# Usage:
#   scripts/run_longmemeval.sh                 # 10-question smoke slice (confirm the chain answers)
#   LIMIT=50  scripts/run_longmemeval.sh       # a 50-question slice
#   LIMIT=0   scripts/run_longmemeval.sh       # the full 500-question run (T4: well within free quota)
#
# Env knobs (all optional):
#   LIMIT          number of questions (0 = all). default 10
#   INGEST_BATCH   turns per extraction call. default 16
#   ANSWERER       extractive | ollama. default ollama (the realistic config for a headline number)
#   ABSTAIN        override the abstention threshold for tuning (e.g. 0.30). default = code default
set -euo pipefail

LIMIT="${LIMIT:-10}"
INGEST_BATCH="${INGEST_BATCH:-16}"
ANSWERER="${ANSWERER:-ollama}"
OUT="${OUT:-out/lme_run}"

PY="python"
command -v uv >/dev/null 2>&1 && PY="uv run python"

echo "==> Ensuring the heavy extras are installed (nli + eval) …"
if command -v uv >/dev/null 2>&1; then uv pip install -e ".[dev,eval,nli,mcp]" >/dev/null
else pip install -e ".[eval,nli,mcp]" >/dev/null; fi

if ! command -v ollama >/dev/null 2>&1; then
  echo "==> Installing Ollama …"
  curl -fsSL https://ollama.com/install.sh | sh
fi

echo "==> Ensuring the Ollama server is up on :11434 …"
if ! curl -sf -m 2 http://localhost:11434/api/tags >/dev/null 2>&1; then
  ollama serve >/tmp/ollama.log 2>&1 &
  for _ in $(seq 1 20); do
    curl -sf -m 2 http://localhost:11434/api/tags >/dev/null 2>&1 && break
    sleep 1
  done
fi

echo "==> Pulling models (idempotent) …"
ollama pull qwen2.5:3b
ollama pull nomic-embed-text

echo "==> Downloading LongMemEval_S (gitignored; ~265 MB) …"
$PY -m eval.scripts.download_longmemeval

echo "==> Running palimpsest on LongMemEval (limit=$LIMIT, ingest-batch=$INGEST_BATCH, answerer=$ANSWERER) …"
[ -n "${ABSTAIN:-}" ] && echo "    (abstention override requested: $ABSTAIN — set RecallConfig in code to apply; see docs/NEXT_STEPS.md §4)"
$PY -m eval.run --dataset longmemeval --provider palimpsest \
    --embedder nomic --answerer "$ANSWERER" --ingest-batch "$INGEST_BATCH" --vocab open \
    --limit "$LIMIT" --out "$OUT"

echo ""
echo "==> Done. Summary: $OUT/palimpsest_nomic_${ANSWERER}.summary.json"
echo "    Watch 'abstention_rate' — if high, lower the abstention threshold and re-run (see NEXT_STEPS §4)."
echo "    For the lift story, also run --provider naive-rag and --provider full-context with the same flags."
