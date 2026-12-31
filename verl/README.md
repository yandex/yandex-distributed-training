# YDT for VERL

[VERL](https://github.com/verl-project/verl) handles rollout and rewards.
YDT trains the actor and runs the reference model.

[Run three steps of GRPO](examples/grpo/README.md) with Qwen3-0.6B,
GSM8K and vLLM on two GPUs.

## Installation

Start with a dedicated YDT environment on Linux x86-64 with Python 3.12,
`ydt-core` and its CUDA dependencies installed. Activate that environment
and run this from the repository root. Keep the full checkout so uv can
find [ydt-rl](../rl/).

```bash
uv sync --project verl --active --locked --inexact --no-dev --no-editable
```

Install VERL last. The plugin has its own [lockfile](uv.lock).
`--inexact` keeps packages installed by Core, but uv can still change
versions of shared dependencies. VERL discovers `ydt` through the
`verl.plugins` entry point.

## Use YDT in your experiment

Include [ydt_backend](ydt_verl/config/ydt_backend.yaml) after `ppo_trainer`.
Keep `_self_` last so your experiment settings take precedence.

```yaml
defaults:
  - ppo_trainer
  - ydt_backend
  - _self_

hydra:
  searchpath:
    - pkg://verl.trainer.config
    - pkg://ydt_verl.config
```

Set `actor_rollout_ref.model.path` and a positive `trainer.total_training_steps`.
Start with `actor_rollout_ref.actor.engine.runtime` from
[grpo.yaml](examples/grpo/grpo.yaml). Choose precision, parallelism, offload,
optimizer and scheduler there. The reference inherits the actor's model,
optimizations and microbatch settings.

- For fixed batches, set `runtime.actor.microbatch.max_samples`.
- For a token budget, replace `max_samples` with `max_tokens`. Under
  `actor_rollout_ref.actor`, set `use_dynamic_bsz: true` and set
  `ppo_max_token_len_per_gpu` to the same budget.

## Engine notes

- The engine accepts packed TensorDict inputs (`NO_PADDING`) and returns
  per-token log probabilities. VERL selects the response tokens.
- Weights and AdamW state stay in FP32. The FSDP policy sets compute and
  reduction precision. YaFSDP with YCCL needs BF16 for both.
- YDT trains input embeddings and the LM head separately. Keep the vLLM
  override `tie_word_embeddings: false`. VLMs with tied text embeddings
  are unsupported.
- Match `model.enable_gradient_checkpointing` to YDT's activation
  checkpointing. Use `runtime.fused_lm_head_impl` for fused log probabilities.
  The adapter rejects VERL fused kernels, LoRA, MTP training and activation offload.
- With the pinned VERL, equal-length VLM sequences in a worker batch can
  [break MRoPE packing](https://github.com/verl-project/verl/pull/8583)
  before the engine runs.

### Rollout router replay (R3)

For single-turn MoE training with vLLM, set
`actor_rollout_ref.actor.engine.runtime.actor.router_replay=true`.
The actor reuses vLLM's expert choices during log probability computation
and training. The reference routes independently.

Use vLLM Model Runner V2 and enable prefix caching as in the GRPO example.
For AllGatherEP, set `permute_impl: transformer-engine` and
`parallelism.ep.token_drop_capacity_factor: null` under
`runtime.actor.optimizations` so every token keeps its experts.

## Checkpoints

Save after an optimizer step. Resume with the same topology, model source
and scheduler horizon. YDT saves weights, optimizer, scheduler and per-rank
RNG state. VERL saves the step and dataloader position. Sampling can change
after a restart.

By default, all workers need access to the same directory. With
`engine.checkpoint_storage: node_local`, each node writes its own files.
Make them available to the same ranks when you resume.

Add `hf_model` to the checkpoint contents for a separate BF16 export.
Workers exchange shards with all-to-all. With `node_local`, workers on
the first node write the complete export.
