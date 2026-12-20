#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/models/smollm2-135m-instruct-q4_k_m.gguf"
URL="https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf"

mkdir -p "$ROOT/models"
curl -4 -L --retry 5 --retry-delay 3 -C - -o "$DEST" "$URL"
ls -lh "$DEST"
