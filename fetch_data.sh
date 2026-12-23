#!/usr/bin/env bash
# Shakespeare corpus used by this project (public domain, 1,115,394 bytes).
set -e
mkdir -p data
curl -sL -o data/shakespeare.txt \
  https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
wc -c data/shakespeare.txt
