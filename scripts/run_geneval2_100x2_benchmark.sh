#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

OUT="${OUT:-outputs/geneval2_benchmark_100x2_seed42}"
CONDA="${CONDA:-/home/smahmud/anaconda3/bin/conda}"
ENV_NAME="${ENV_NAME:-nlp}"
PYTHONPATH="${PYTHONPATH:-.}"
HF_HOME="${HF_HOME:-/data/huggingface}"
HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"
HF_HUB_DISABLE_PROGRESS_BARS="${HF_HUB_DISABLE_PROGRESS_BARS:-1}"
TRANSFORMERS_VERBOSITY="${TRANSFORMERS_VERBOSITY:-error}"
DIFFUSERS_VERBOSITY="${DIFFUSERS_VERBOSITY:-error}"
export PYTHONPATH HF_HOME HF_XET_HIGH_PERFORMANCE HF_HUB_DISABLE_PROGRESS_BARS TRANSFORMERS_VERBOSITY DIFFUSERS_VERBOSITY

LOG_DIR="$OUT/logs"
mkdir -p "$LOG_DIR"

MODELS=(
  flux2_klein_4b
  z_image_turbo_6b
  sd35_large
  qwen_image_2512_fp8
  hidream_o1_8b
)

run_python() {
  "$CONDA" run --no-capture-output -n "$ENV_NAME" python "$@"
}

prepare() {
  run_python geneval2_pilot.py \
    --out-dir "$OUT" \
    --num-prompts 100 \
    --images-per-prompt 2 \
    --sampling-strategy atom-balanced \
    --sample-seed 42 \
    --prepare-only \
    2>&1 | tee "$LOG_DIR/prepare.log"
}

generate_model() {
  local model="$1"
  run_python geneval2_pilot.py \
    --worker-model "$model" \
    --prompts-file "$OUT/prompts.jsonl" \
    --out-dir "$OUT" \
    --qwen-batch-size 2 \
    --hidream-batch-size 1 \
    2>&1 | tee "$LOG_DIR/generate_${model}.log"
}

generate_all() {
  if [[ ! -s "$OUT/prompts.jsonl" ]]; then
    prepare
  fi
  for model in "${MODELS[@]}"; do
    echo "=== generating ${model} ==="
    generate_model "$model"
  done
}

evaluate() {
  run_python geneval2_pilot.py \
    --out-dir "$OUT" \
    --num-prompts 100 \
    --images-per-prompt 2 \
    --sampling-strategy atom-balanced \
    --sample-seed 42 \
    --skip-generation \
    --qwen-batch-size 2 \
    --hidream-batch-size 1 \
    2>&1 | tee "$LOG_DIR/eval.log"
}

verify() {
  echo "expected PNG files: 1000"
  echo -n "actual PNG files: "
  find "$OUT/generations" -name '*.png' | wc -l
  wc -l \
    "$OUT/prompts.jsonl" \
    "$OUT/generation_times.jsonl" \
    "$OUT/image_scores.jsonl" \
    "$OUT/eval_atom_scores.jsonl"
  if [[ -f "$OUT/model_summary.md" ]]; then
    cat "$OUT/model_summary.md"
  fi
}

usage() {
  cat <<'EOF'
Usage: scripts/run_geneval2_100x2_benchmark.sh STEP [MODEL]

Steps:
  prepare                 sample 100 atom-balanced prompts and expand to 2 images each
  generate                generate all five models, one after another, with per-model logs
  generate-model MODEL    generate one model only, useful for resuming
  eval                    evaluate existing generations with Qwen3-VL in vLLM
  verify                  print output counts and model_summary.md
  all                     run prepare, generate, eval, and verify

Environment overrides:
  OUT=outputs/geneval2_benchmark_100x2_seed42
  CONDA=/home/smahmud/anaconda3/bin/conda
  ENV_NAME=nlp
EOF
}

step="${1:-}"
case "$step" in
  prepare)
    prepare
    ;;
  generate)
    generate_all
    ;;
  generate-model)
    if [[ $# -ne 2 ]]; then
      usage
      exit 2
    fi
    if [[ ! -s "$OUT/prompts.jsonl" ]]; then
      prepare
    fi
    generate_model "$2"
    ;;
  eval)
    evaluate
    ;;
  verify)
    verify
    ;;
  all)
    prepare
    generate_all
    evaluate
    verify
    ;;
  *)
    usage
    exit 2
    ;;
esac
