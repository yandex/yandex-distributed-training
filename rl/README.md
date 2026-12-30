# YDT RL

`ydt-rl` runs actor and reference policies with `ydt-core`. It handles
microbatching, gradient updates, checkpoints and weight streaming.
The caller supplies the training loop, packed batches and a loss function.

Use `ActorPolicy.forward` for a single training microbatch and
`compute_log_probs` for inference. Supply sequence offsets in `PolicyBatch`
and use the output lengths to split the flat results back into samples.
