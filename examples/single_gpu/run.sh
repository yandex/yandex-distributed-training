#!/usr/bin/env bash
set -euo pipefail

workdir=$(mktemp -d)
cp "$(dirname "$0")/train.yaml" "$workdir/"
cd "$workdir"

python - <<'PY' > samples.jsonl
import json
import random

rng = random.Random(42)
for _ in range(32):
    start = rng.randrange(256)
    tokens = [100 + (start + i) % 256 for i in range(1025)]
    print(json.dumps({"tokens": tokens, "loss_mask": [0] + [1] * 1024}))
PY

exec torchrun --master-addr=127.0.0.1 --master-port=29500 --nproc-per-node=1 \
    --no-python ydt-lm train run --fqn-to-config-path "" train.yaml
