# File Adaptation Inventory

This inventory is derived from the current `git status` and `git diff` of the
`verl` repository, focusing on the Alpamayo adaptation.

## Newly Added Files

### Dataset and local references

- `examples/alpamayo/__init__.py`
  Creates the example package namespace.
- `examples/alpamayo/dataset.py`
  Adds `AlpamayoDemoDataset`, which converts a clip record into a structured
  Omni prompt and avoids depending on `vllm-omni/tests/...`.
- `examples/alpamayo/ref/__init__.py`
  Reference package namespace.
- `examples/alpamayo/ref/common.py`
  Local prompt-building helpers copied into `verl` for decoupling.
- `examples/alpamayo/ref/alpamayo1_5/__init__.py`
  Local reference subpackage namespace.
- `examples/alpamayo/ref/alpamayo1_5/load_physical_aiavdataset_local.py`
  Local loader for Alpamayo physical AIAV dataset samples.

### Rollout server

- `verl/workers/rollout/vllm_rollout/vllm_omni_multistage_server.py`
  Adds a dedicated server for `vllm_omni_multistage`, including:
  - stage-config bootstrapping
  - lightweight model config fallback
  - structured Omni prompt forwarding
  - multi-stage sampling parameter handling

### Tests

- `tests/experimental/agent_loop/test_alpamayo_demo_dataset.py`
  Verifies the dataset builds a structured prompt and calls the local loader
  with the expected clip arguments.
- `tests/experimental/agent_loop/test_alpamayo_single_turn_agent_loop.py`
  Verifies `AlpamayoSingleTurnAgentLoop` accepts structured prompts, builds the
  two-stage sampling params, and produces `minADE_m`.
- `tests/experimental/agent_loop/test_alpamayo_agent_loop_e2e.py`
  Covers:
  - dataset -> single-turn loop -> server path
  - manager-level `generate_sequences()` path
- `tests/workers/rollout/rollout_vllm/test_vllm_omni_multistage_generate.py`
  Dedicated rollout server E2E test for the Alpamayo two-stage flow.

## Modified Files

### Agent-loop runtime

- `verl/experimental/agent_loop/diffusion_agent_loop.py`
  Adds a lightweight `_OmniMultiStageAgentModelConfig` and special-cases
  `vllm_omni_multistage` so `verl` does not require a top-level HF/diffusers
  config for Alpamayo.

- `verl/experimental/agent_loop/single_turn_agent_loop.py`
  Extends Alpamayo handling so the loop can:
  - consume structured Omni prompts
  - build stage-0 + stage-1 sampling params
  - decode `cot_token_ids`
  - compute `minADE_m`
  - accept `ego_future_xyz` in both tensor and numpy/object forms

### Rollout registration and model-config fallback

- `verl/workers/rollout/base.py`
  Adds `_OmniMultiStageRolloutModelConfig` and registers
  `("vllm_omni_multistage", "async")` in the rollout registry.

- `verl/workers/rollout/replica.py`
  Registers `vllm_omni_multistage` in `RolloutReplicaRegistry`.

### Minor tracked change

- `verl/trainer/main_ppo.py`
  Current diff is a comment-only clarification around `ray_worker_group_cls`.
  No Alpamayo-specific runtime dependency is introduced here.

## Compatibility Decisions

- LoRA defaults for the lightweight multistage configs are set to disabled
  (`lora_rank = 0`) to avoid accidentally opening adapter-only code paths.
- Tokenizer loading prefers
  `build_alpamayo_stage0_tokenizer(...)` before falling back to generic
  HuggingFace tokenizers.
- Custom dataset loading in config uses `pkg://examples.alpamayo.dataset`
  rather than a bare module path string.
