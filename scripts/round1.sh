#!/usr/bin/env bash
# Manual entry points. No command starts another experiment family or test split.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"
CFG="${MMASC_CONFIG:-configs/round1.json}"
RUNS="${RUNS_ROOT:-runs/round1}"
CACHE="${FEATURE_ROOT:-cache/features/round1}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8
usage() {
  echo 'Optional prefix: --dry-run (print resolved commands without experiments)'
  echo 'qwen DATASET CONDITION SPLIT'
  echo 'probe-train DATASET CONDITION SEED'
  echo 'probe-export DATASET CONDITION SEED pilot|dev (saved predictions; no inference)'
  echo 'probe-predict DATASET CONDITION SEED test (pilot/dev redirect to export)'
  echo 'compare DATASET qwen|probe SPLIT [SEED]'
  echo 'DATASET=twitter2015|twitter2017 CONDITION=target|text|image SPLIT=pilot|dev|test'
}
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
DRY_RUN=0
if [[ ${1:-} == --dry-run ]]; then DRY_RUN=1; shift; fi
run() {
  if [[ "$DRY_RUN" == 1 ]]; then printf '%q ' "$@"; printf '\n'; else "$@"; fi
}
[[ $# -ge 4 ]] || { usage; exit 2; }
MODE=$1 DATASET=$2 CONDITION=$3
case "$DATASET" in twitter2015|twitter2017) ;; *) usage; exit 2;; esac
case "$MODE" in
  qwen) [[ $# == 4 ]] || { usage; exit 2; }; SPLIT=$4 ;;
  probe-train) [[ $# == 4 ]] || { usage; exit 2; }; SEED=$4; SPLIT=dev ;;
  probe-export|probe-predict) [[ $# == 5 ]] || { usage; exit 2; }; SEED=$4; SPLIT=$5 ;;
  compare) [[ $# == 4 || $# == 5 ]] || { usage; exit 2; }; SPLIT=$4; SEED=${5:-42} ;;
  *) usage; exit 2 ;;
esac
case "$SPLIT" in pilot|dev|test) ;; *) usage; exit 2;; esac
if [[ "$MODE" != compare ]]; then
  case "$CONDITION" in target|text|image) ;; *) usage; exit 2;; esac
fi
if [[ -n ${SEED:-} && ! "$SEED" =~ ^[0-9]+$ ]]; then echo 'SEED must be an integer.' >&2; exit 2; fi
if [[ "$MODE" == probe-predict && "$SPLIT" != test ]]; then
  echo 'Using saved dev predictions; no repeated inference.'
  MODE=probe-export
fi
if [[ "$MODE" == probe-export && "$SPLIT" == test ]]; then
  echo 'Test requires probe-predict; dev predictions cannot supply test results.' >&2
  exit 2
fi
INPUTS=$("$PY" -c 'import sys; from mmasc.common import config,prepared; print(prepared(config(sys.argv[1]),sys.argv[2],sys.argv[3]))' "$CFG" "$DATASET" "$SPLIT")
LABELS=${INPUTS/.inputs.jsonl/.labels.jsonl}
feature() {
  run "$PY" -m mmasc.features --config "$CFG" --dataset "$DATASET" --condition "$CONDITION" --split "$1" --output "$CACHE/$DATASET/$CONDITION/$1"
}
score() {
  run "$PY" -m mmasc.evaluate --inputs "$INPUTS" --labels "$LABELS" --predictions "$1/predictions.jsonl" --output "$1/metrics.json"
}
case "$MODE" in
  qwen)
    OUT="$RUNS/qwen/$DATASET/$CONDITION/$SPLIT"
    run "$PY" -m mmasc.observe --config "$CFG" --dataset "$DATASET" --condition "$CONDITION" --split "$SPLIT" --output "$OUT"
    score "$OUT"
    ;;
  probe-train)
    feature train
    feature dev
    OUT="$RUNS/probe/$DATASET/$CONDITION/s$SEED/train"
    run "$PY" -m mmasc.preserved_entry mmasc.probe train --config "$CFG" --train-features "$CACHE/$DATASET/$CONDITION/train" --dev-features "$CACHE/$DATASET/$CONDITION/dev" --seed "$SEED" --output "$OUT"
    run "$PY" -m mmasc.evaluate --inputs "$INPUTS" --labels "$LABELS" --predictions "$OUT/dev_predictions.jsonl" --output "$OUT/dev_metrics.json"
    ;;
  probe-export)
    CKPT="$RUNS/probe/$DATASET/$CONDITION/s$SEED/train"
    OUT="$RUNS/probe/$DATASET/$CONDITION/s$SEED/$SPLIT"
    run "$PY" -m mmasc.export_predictions --config "$CFG" --dataset "$DATASET" --condition "$CONDITION" --seed "$SEED" --checkpoint "$CKPT" --dev-features "$CACHE/$DATASET/$CONDITION/dev" --split "$SPLIT" --output "$OUT"
    score "$OUT"
    ;;
  probe-predict)
    CKPT="$RUNS/probe/$DATASET/$CONDITION/s$SEED/train"
    [[ "$DRY_RUN" == 1 || -f "$CKPT/head.safetensors" ]] || { echo "Missing checkpoint: $CKPT" >&2; exit 1; }
    feature "$SPLIT"
    OUT="$RUNS/probe/$DATASET/$CONDITION/s$SEED/$SPLIT"
    run "$PY" -m mmasc.probe predict --features "$CACHE/$DATASET/$CONDITION/$SPLIT" --checkpoint "$CKPT" --output "$OUT"
    score "$OUT"
    ;;
  compare)
    case "$CONDITION" in qwen|probe) ;; *) usage; exit 2;; esac
    ARGS=()
    for c in target text image; do
      if [[ "$CONDITION" == qwen ]]; then
        P="$RUNS/qwen/$DATASET/$c/$SPLIT/predictions.jsonl"
      elif [[ "$SPLIT" == dev ]]; then
        P="$RUNS/probe/$DATASET/$c/s$SEED/train/dev_predictions.jsonl"
      else
        P="$RUNS/probe/$DATASET/$c/s$SEED/$SPLIT/predictions.jsonl"
      fi
      ARGS+=(--prediction "$c=$P")
    done
    run "$PY" -m mmasc.compare --inputs "$INPUTS" --labels "$LABELS" "${ARGS[@]}" --output "$RUNS/comparisons/${CONDITION}_${DATASET}_${SPLIT}_s${SEED}.jsonl"
    ;;
esac
