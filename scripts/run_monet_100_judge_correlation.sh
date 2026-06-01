#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

OUT="${OUT:-outputs/monet_100_judge_correlation_seed42}"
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
  run_python monet_benchmark.py prepare \
    --out-dir "$OUT" \
    --num-prompts 100 \
    --sample-seed 42 \
    2>&1 | tee "$LOG_DIR/prepare.log"
}

generate_model() {
  local model="$1"
  run_python monet_benchmark.py generate-model "$model" \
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

score_qwen() {
  run_python monet_benchmark.py score-qwen \
    --out-dir "$OUT" \
    --resume \
    "$@" \
    2>&1 | tee "$LOG_DIR/score_qwen_image_bench.log"
}

score_qwen_vllm() {
  run_python monet_benchmark.py score-qwen-vllm \
    --out-dir "$OUT" \
    --resume \
    "$@" \
    2>&1 | tee "$LOG_DIR/score_qwen_image_bench_vllm.log"
}

score_hps() {
  run_python monet_benchmark.py score-hps \
    --out-dir "$OUT" \
    --resume \
    "$@" \
    2>&1 | tee "$LOG_DIR/score_hpsv3.log"
}

correlate() {
  run_python monet_benchmark.py correlate \
    --out-dir "$OUT" \
    "$@" \
    2>&1 | tee "$LOG_DIR/correlate.log"
}

correlate_vllm() {
  run_python monet_benchmark.py correlate \
    --out-dir "$OUT" \
    --qwen-scores-file qwen_image_bench_vllm_scores.jsonl \
    "$@" \
    2>&1 | tee "$LOG_DIR/correlate_vllm.log"
}

verify() {
  run_python monet_benchmark.py verify \
    --out-dir "$OUT" \
    2>&1 | tee "$LOG_DIR/verify.log"
}

usage() {
  cat <<'EOF'
Usage: scripts/run_monet_100_judge_correlation.sh STEP [MODEL]

Steps:
  prepare                 sample 100 diverse MONET prompts
  generate                generate all five models, one after another
  generate-model MODEL    generate one model only, useful for resuming
  score-qwen              score generations with Qwen-Image-Bench 4-bit Transformers
  score-qwen-vllm         score generations with Qwen-Image-Bench through vLLM
  score-hps               score generations with HPSv3
  correlate               compute correlation using Transformers Qwen scores
  correlate-vllm          compute correlation using vLLM Qwen scores
  verify                  print artifact counts and summary
  all                     run prepare, generate, score-qwen, score-hps, correlate, verify

Extra args after score-qwen, score-qwen-vllm, score-hps, correlate, or correlate-vllm
are passed through to monet_benchmark.py.

Environment overrides:
  OUT=outputs/monet_100_judge_correlation_seed42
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
  score-qwen)
    shift
    score_qwen "$@"
    ;;
  score-qwen-vllm)
    shift
    score_qwen_vllm "$@"
    ;;
  score-hps)
    shift
    score_hps "$@"
    ;;
  correlate)
    shift
    correlate "$@"
    ;;
  correlate-vllm)
    shift
    correlate_vllm "$@"
    ;;
  verify)
    verify
    ;;
  all)
    prepare
    generate_all
    score_qwen
    score_hps
    correlate
    verify
    ;;
  *)
    usage
    exit 2
    ;;
esac
