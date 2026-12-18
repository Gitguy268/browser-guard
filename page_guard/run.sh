#!/bin/bash
# Page Guard, one stage per step; every stage can be re-run (training resumes from its last checkpoint).
#   page_guard/run.sh data|baseline|train|export|eval|shots|bench|publish
# data      PhreshPhish → extracted text and features (raw HTML is deleted), Tranco crawl, splits, training files
# baseline  the gate with the hand-made features only (no models)
# train     DOM model, then URL model, on the M4 (never two at once)
# export    ONNX FP32 + INT8, OpenVINO, GGUF and MLX into models/page_guard, each checked against PyTorch
#           (DOM=<checkpoint> URL=<checkpoint> to export a checkpoint other than runs/page_*/best)
# eval      fusion fit on dev, gate on test (FP32 and INT8)
# shots     the screenshot ablation (inert offline rendering)
# bench     latency inside Electron (onnxruntime-node), extraction included
# publish   HF model revision + dataset (only when you run it; nothing else uploads)
set -euo pipefail
cd "$(dirname "$0")/.." && source env.sh
export TMPDIR="${TMPDIR:-/private/tmp}" PYTHONUNBUFFERED=1
M=models/page_guard
train() { local log=$1; shift; /usr/bin/time -l python train.py "$@" --resume > "logs/$log.log" 2>&1; }

case "${1:-}" in
  data)
    python page_guard/prep_phreshphish.py
    ~/.venvs/scrapefire/bin/python page_guard/crawl_safe.py --top 20000 --concurrency 32
    python page_guard/build.py
    python page_guard/sample.py --train 160000 --val 8000 ;;
  baseline)
    python page_guard/evaluate.py --baseline ;;
  train)
    train train_page_dom --task page_dom --data data/page_dom_s.jsonl --model jhu-clsp/ettin-encoder-17m --max-length 512 \
      --epochs 1 --batch 32 --grad-accum 1 --save-steps 1000 --out runs/page_dom
    train train_page_url --task page_url --data data/page_url_s.jsonl --model jhu-clsp/ettin-encoder-32m --max-length 128 \
      --epochs 2 --batch 32 --grad-accum 1 --save-steps 1000 --out runs/page_url ;;
  export)
    python page_guard/export_formats.py --model "${DOM:-runs/page_dom/best}" --name page_dom --seq 512 --out $M
    python page_guard/export_formats.py --model "${URL:-runs/page_url/best}" --name page_url --seq 128 --out $M ;;
  eval)
    python page_guard/evaluate.py --models $M
    python page_guard/evaluate.py --models $M --int8 ;;
  shots)
    python page_guard/shots.py prep
    (cd js && node render_shots.mjs ../data/raw/shots_in.jsonl ../data/raw/shots 4 8000)
    python page_guard/shots.py eval ;;
  bench)
    python page_guard/parity_fixture.py --real 300 --bench 300
    (cd js && npm run parity && npx electron bench_electron.mjs "$PWD/../models" ../data/raw/bench_pages.json 300) ;;
  publish)
    python page_guard/publish.py stage && python page_guard/publish.py upload ;;
  *) sed -n 2,13p "$0"; exit 1 ;;
esac
