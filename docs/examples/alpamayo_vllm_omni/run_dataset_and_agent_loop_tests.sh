#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${ROOT_DIR}"

pytest -v \
  tests/experimental/agent_loop/test_alpamayo_demo_dataset.py \
  tests/experimental/agent_loop/test_alpamayo_single_turn_agent_loop.py
