#!/bin/zsh
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export HOME="$PROJECT_ROOT/.cache/ollama_home"
export OLLAMA_MODELS="$PROJECT_ROOT/.cache/ollama_models"
export OLLAMA_HOST="127.0.0.1:11434"

mkdir -p "$HOME" "$OLLAMA_MODELS"

exec /opt/homebrew/opt/ollama/bin/ollama serve
