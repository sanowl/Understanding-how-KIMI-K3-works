#!/bin/bash
# Tiny Shakespeare (~1 MB, public domain), used by train.py.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
curl -fsSL -o data/tinyshakespeare.txt \
  https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
echo "saved data/tinyshakespeare.txt ($(wc -c < data/tinyshakespeare.txt) bytes)"
