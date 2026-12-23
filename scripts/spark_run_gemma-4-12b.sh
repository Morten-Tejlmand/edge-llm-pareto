#!/usr/bin/env bash
# The full Spark setup for Gemma 4 12B only: setup, downloads of its pinned
# artifacts, preflight (each of its configurations once at c=1, with the
# tokenizer and answer checks), then the study at the configured settings:
#   llama.cpp: Unsloth GGUF BF16 / UD-Q8_K_XL / UD-Q4_K_XL
#   vLLM:      Unsloth BF16 / NVFP4
#   5 artifacts x 5 concurrency levels = 25 configurations x 30 trials (750).
#
# Usage (from the repository root, inside tmux):
#   scripts/spark_run_gemma-4-12b.sh            # = full: preflight + study, results/full-gemma-4-12b/
#   scripts/spark_run_gemma-4-12b.sh pilot      # every artifact once (c=1, 1 trial)
#   scripts/spark_run_gemma-4-12b.sh estimate   # 2 trials per configuration + run-time estimate
#   scripts/spark_run_gemma-4-12b.sh vllm-check # vLLM rows only
# Re-running `full` resumes in results/full-gemma-4-12b/. Every environment
# variable of scripts/spark_run.sh (ENGINES, SKIP_PREFLIGHT, VLLM, ...) applies.
set -euo pipefail
MODELS=gemma-4-12b exec "$(dirname "${BASH_SOURCE[0]}")/spark_run.sh" "${1:-full}"
