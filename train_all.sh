#!/bin/bash
# Train the guards one after the other (fanless Mac: never two at once). Re-run to resume.
# ./train_all.sh [url|injection]   (default: both)
set -uo pipefail
cd "$(dirname "$0")" && source env.sh
run() { local log=$1; shift; python train.py "$@" --resume 2>&1 | tr '\r' '\n' | grep --line-buffered -vE 'it/s\]|s/it\]' > "logs/$log.log"; }
if [ "${1:-all}" != injection ]; then
  run train_url32 --task url --model jhu-clsp/ettin-encoder-32m --max-length 128 --epochs 1 --out runs/url32
  run train_url17 --task url --model jhu-clsp/ettin-encoder-17m --max-length 128 --epochs 1 --out runs/url17
fi
if [ "${1:-all}" != url ]; then
  run train_injection --task injection --model jhu-clsp/ettin-encoder-17m --max-length 512 --batch 8 --grad-accum 4 --epochs 2 --out runs/injection
fi
