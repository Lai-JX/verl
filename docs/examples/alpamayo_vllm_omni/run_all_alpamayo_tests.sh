#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

"${SCRIPT_DIR}/run_dataset_and_agent_loop_tests.sh"
"${SCRIPT_DIR}/run_multistage_rollout_test.sh"
"${SCRIPT_DIR}/run_manager_e2e_test.sh"
