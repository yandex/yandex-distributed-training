# GRPO on two GPUs

After [installation](../../README.md#installation), run this once from `verl/`
to download [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) and
[GSM8K](https://huggingface.co/datasets/openai/gsm8k).

```bash
python examples/grpo/prepare_gsm8k.py "$HOME/ydt-gsm8k"
```

Pick two free GPUs. Use a short output path for Ray's sockets.

```bash
output=$(mktemp -d /tmp/grpo.XXXXXX)
CUDA_VISIBLE_DEVICES=0,1 python -m verl.trainer.main_ppo \
  --config-path "$PWD/examples/grpo" --config-name grpo \
  input_dir="$HOME/ydt-gsm8k" run_dir="$output"
```

[grpo.yaml](grpo.yaml) runs three steps with FSDP2, BF16 and vLLM.
Each step samples four answers per question. VERL gives one point for a
correct number after `#### ` and zero otherwise. See `$output/rollouts/`
for the answers and scores.

Check `$output/metrics.jsonl` for `critic/rewards/mean`, `actor/grad_norm`
and `rollout_corr/k3_kl` (estimated per-token KL from vLLM to the actor
before each update). The example doesn't save checkpoints.
