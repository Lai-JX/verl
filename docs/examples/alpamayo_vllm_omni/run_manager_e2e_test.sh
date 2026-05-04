#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${ROOT_DIR}"

export RUN_ALPAMAYO_MANAGER_E2E=1

pytest -v -s \
  tests/experimental/agent_loop/test_alpamayo_agent_loop_e2e.py \
  -k test_alpamayo_agent_loop_manager_generate_sequences_e2e
