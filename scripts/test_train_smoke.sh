#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "${ROOT_DIR}"

CACHE_DIR="${DATASET_CACHE_DIR:-${STABLEWM_HOME:-}}"

if [[ -z "${CACHE_DIR}" ]]; then
  echo "Missing dataset cache dir."
  echo "Set DATASET_CACHE_DIR or STABLEWM_HOME before running this script."
  exit 1
fi

uv run python train.py \
  training_hyperparam.num_epochs=1 \
  training_hyperparam.max_steps_per_epoch=150 \
  "training_hyperparam.dataset.cache_dir=${CACHE_DIR}"
