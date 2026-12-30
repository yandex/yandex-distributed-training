# YDT for VERL

`ydt-verl` registers the `ydt` backend through the `verl.plugins` entry point.
VERL handles rollout and rewards. YDT trains the actor and runs the reference model.

Install the plugin in the same environment as `ydt-core` and `ydt-rl`.
To load the backend, include the packaged Hydra config after `ppo_trainer`.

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

Set `actor_rollout_ref.model.path` to the model checkpoint and configure
the actor under `actor_rollout_ref.actor.engine.runtime`.
