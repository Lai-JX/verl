# Testing Guide

## Test Matrix

### 1. Dataset unit test

File:
`tests/experimental/agent_loop/test_alpamayo_demo_dataset.py`

Purpose:

- validate local reference loader wiring
- validate structured prompt construction
- ensure the dataset no longer depends on `vllm-omni/tests/...`

### 2. Single-turn agent-loop unit test

File:
`tests/experimental/agent_loop/test_alpamayo_single_turn_agent_loop.py`

Purpose:

- validate structured prompt ingestion
- validate two-stage sampling param construction
- validate `cot_text` and `minADE_m`

### 3. Rollout server E2E test

File:
`tests/workers/rollout/rollout_vllm/test_vllm_omni_multistage_generate.py`

Purpose:

- validate `vLLMOmniMultiStageHttpServer`
- validate stage-config bootstrapping
- validate custom-output extraction from multi-stage generation

### 4. Agent-loop manager E2E test

File:
`tests/experimental/agent_loop/test_alpamayo_agent_loop_e2e.py`

Purpose:

- validate dataset -> agent loop -> server chain
- validate `AgentLoopManager.generate_sequences(...)`
- validate `DataProto.batch` vs `DataProto.non_tensor_batch` placement

## Important Runtime Notes

- The manager E2E test is intentionally heavy and gated by
  `RUN_ALPAMAYO_MANAGER_E2E=1`.
- If Ray actors appear to reuse stale code, stop Ray fully and rerun:

```bash
ray stop -f
```

- Tensor-valued extra fields are expected in `result.batch`, not
  `result.non_tensor_batch`.

## Paths Assumed by Current Tests

- model:
  `/share/models/Alpamayo-1.5-10B`
- dataset:
  `/share/datasets/ncore_10clips/train.jsonl`

If these locations change, update the constants in the corresponding test files.
