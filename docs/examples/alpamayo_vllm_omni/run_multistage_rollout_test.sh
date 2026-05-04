#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${ROOT_DIR}"

pytest -v -s \
  tests/workers/rollout/rollout_vllm/test_vllm_omni_multistage_generate.py
