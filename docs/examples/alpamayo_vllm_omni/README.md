# Alpamayo + vLLM-Omni in verl

This folder documents the Alpamayo adaptation that connects `verl` agent-loop
execution to the multi-stage `vllm-omni` rollout path.

## Scope

The adaptation covers four areas:

1. Dataset decoupling inside `examples/alpamayo/`
2. Alpamayo-specific single-turn agent-loop input/output handling
3. `vllm_omni_multistage` rollout registration and server implementation
4. End-to-end tests from dataset loading to Ray-managed manager execution

## Folder Layout

- `README.md`
  High-level entrypoint for the adaptation.
- `FILE_ADAPTATION.md`
  Git-oriented file inventory for all newly added or modified files.
- `FLOW_AND_CONTRACTS.md`
  Runtime flow, prompt contract, and output contract.
- `TESTING.md`
  Test matrix and execution notes.
- `run_dataset_and_agent_loop_tests.sh`
  Fast local validation for dataset and single-turn agent-loop behavior.
- `run_multistage_rollout_test.sh`
  Multi-stage rollout server validation.
- `run_manager_e2e_test.sh`
  Heavy manager-level E2E validation.
- `run_all_alpamayo_tests.sh`
  Convenience wrapper to run the whole verification sequence.

## Main Runtime Path

1. `examples/alpamayo/dataset.py`
   loads clip metadata and builds a structured Omni prompt.
2. `verl/experimental/agent_loop/single_turn_agent_loop.py`
   converts the structured prompt into a request compatible with
   `vllm_omni_multistage`.
3. `verl/workers/rollout/vllm_rollout/vllm_omni_multistage_server.py`
   launches `AsyncOmni` with `stage_configs_path` and forwards multi-stage
   sampling params.
4. `verl/experimental/agent_loop/diffusion_agent_loop.py`
   batches outputs back into `DataProto`, splitting tensor and non-tensor
   fields.

## Preconditions

- `vllm_omni` is installed and importable in the same environment as `verl`
- Model path exists:
  `/share/models/Alpamayo-1.5-10B`
- Dataset file exists:
  `/share/datasets/ncore_10clips/train.jsonl`
- Ray can launch local actors on at least one visible GPU

## Notes

- This documentation is based on the current git change set in `verl`.
- `verl/trainer/main_ppo.py` is included in the file inventory for completeness,
  but the current diff there is only a comment-level change.
