# Yandex Distributed Training

**We’ll publish the technical report in January after the holidays.**

Yandex Distributed Training (YDT) is a PyTorch framework for distributed
training of language and vision-language models. The core library
(`ydt-core`) provides the `ydt-lm` and `ydt-vlm` training commands.

[YCCL](yccl/README.md) handles collective communication between GPUs.
Fake FSDP simulates communication costs for profiling. For reinforcement
learning, [ydt-rl](rl/README.md) provides actor and reference policies
and integrates with VERL through an [optional plugin](verl/README.md).

## Docker example

Run five steps of [Qwen3.5-MoE-debug](examples/single_gpu/train.yaml)
on one GPU using synthetic data.

Pull the prebuilt image from [GitHub Container Registry](https://github.com/orgs/yandex/packages/container/package/ydt).
The package is private. Sign in with an account that has read access.

```bash
docker login ghcr.io
docker pull ghcr.io/yandex/ydt:0.79
docker run --rm --gpus device=0 ghcr.io/yandex/ydt:0.79 examples/single_gpu/run.sh
```

Use `ghcr.io/yandex/ydt:latest` for the latest published image.

Alternatively, build and run the image locally from the repository root.

```bash
docker build -t ydt .
docker run --rm --gpus device=0 ydt examples/single_gpu/run.sh
```

## Qwen3.5 BF16 pretraining benchmarks

These text-only runs used pretrained weights, FineWeb-Edu, AdamW and
8,192-token sequences. Vision and multi-token prediction were disabled.

Throughput is measured in **tokens/s/GPU**. Bold marks the fastest framework
in each row. YDT gain compares YDT with the faster of Megatron and TorchTitan.
Each YDT result links to its training configuration.

| Qwen3.5 | GPUs | Batch per GPU | Megatron | TorchTitan | YDT | YDT MFU | YDT gain |
|:---|:---|---:|---:|---:|---:|---:|---:|
| 35B-A3B | 32×H100 | 8K | 7,603 | 5,794 | **[8,841](benches/YDT_Qwen3.5-35B-A3B_32xH100_batch-8K_8841TPS.yaml)** | 17.85% | +16.3% |
| 35B-A3B | 32×H100 | 16K | 9,140 | 8,065 | **[11,442](benches/YDT_Qwen3.5-35B-A3B_32xH100_batch-16K_11442TPS.yaml)** | 23.10% | +25.2% |
| 35B-A3B | 32×H100 | 32K | 9,434 | 9,166 | **[12,881](benches/YDT_Qwen3.5-35B-A3B_32xH100_batch-32K_12881TPS.yaml)** | 26.01% | +36.5% |
| 35B-A3B | 32×H100 | 64K | 9,561 | 9,882 | **[13,690](benches/YDT_Qwen3.5-35B-A3B_32xH100_batch-64K_13690TPS.yaml)** | 27.64% | +38.5% |
| 35B-A3B | 32×B300 | 8K | 12,932 | 9,413 | **[13,619](benches/YDT_Qwen3.5-35B-A3B_32xB300_batch-8K_13619TPS.yaml)** | 12.09% | +5.3% |
| 35B-A3B | 32×B300 | 16K | 18,984 | 16,902 | **[22,971](benches/YDT_Qwen3.5-35B-A3B_32xB300_batch-16K_22971TPS.yaml)** | 20.39% | +21.0% |
| 35B-A3B | 32×B300 | 32K | 19,192 | 18,800 | **[26,538](benches/YDT_Qwen3.5-35B-A3B_32xB300_batch-32K_26538TPS.yaml)** | 23.55% | +38.3% |
| 35B-A3B | 32×B300 | 64K | 20,300 | 20,606 | **[26,790](benches/YDT_Qwen3.5-35B-A3B_32xB300_batch-64K_26790TPS.yaml)** | 23.78% | +30.0% |
| 122B-A10B | 64×B300 | 8K | **6,975** | 4,161 | [5,087](benches/YDT_Qwen3.5-122B-A10B_64xB300_batch-8K_5087TPS.yaml) | 13.46% | −27.1% |
| 122B-A10B | 64×B300 | 16K | 6,059 | 6,128 | **[8,663](benches/YDT_Qwen3.5-122B-A10B_64xB300_batch-16K_8663TPS.yaml)** | 22.93% | +41.4% |
| 122B-A10B | 64×B300 | 32K | 5,760 | 7,971 | **[9,743](benches/YDT_Qwen3.5-122B-A10B_64xB300_batch-32K_9743TPS.yaml)** | 25.79% | +22.2% |
| 122B-A10B | 64×B300 | 64K | 7,043 | 8,607 | **[10,108](benches/YDT_Qwen3.5-122B-A10B_64xB300_batch-64K_10108TPS.yaml)** | 26.75% | +17.4% |
| 397B-A17B | 64×B300 | 8K | 2,121 | **2,454** | [2,362](benches/YDT_Qwen3.5-397B-A17B_64xB300_batch-8K_2362TPS.yaml) | 11.01% | −3.8% |
| 397B-A17B | 64×B300 | 16K | 2,990 | 3,085 | **[3,453](benches/YDT_Qwen3.5-397B-A17B_64xB300_batch-16K_3453TPS.yaml)** | 16.10% | +11.9% |

Batch size counts tokens per GPU per optimizer step, including gradient
accumulation (1K = 1,024 tokens). MFU stands for model FLOPs utilization.

Each framework's result is its best observed median throughput over steps
1–100. Megatron uses the Bridge iteration timer. TorchTitan and YDT use
the slowest rank's step time.

## Long-context training on 32 H100 GPUs

We trained Qwen3.5-35B-A3B and Qwen4-35B-A3B with BF16, YaFSDP, YCCL and
AdamW. Each step processed 32,768 tokens per GPU. CP is the context
parallelism degree.

Each result links to its training configuration and reports median
**tokens/s/GPU** over steps 1–100, using the slowest rank at each step.

| Context | CP | Qwen3.5 FLA | Qwen4 Ulysses | Qwen4 Prefix (our implementation) |
|:---|---:|---:|---:|---:|
| 64K | 2 | [7,095](benches/long-context/YDT_Qwen3.5-35B-A3B_32xH100_ctx-64K_CP2_FLA_7095TPS.yaml) | [7,229](benches/long-context/YDT_Qwen4-35B-A3B_32xH100_ctx-64K_CP2_Ulysses_7229TPS.yaml) | **[7,265](benches/long-context/YDT_Qwen4-35B-A3B_32xH100_ctx-64K_CP2_Prefix_7265TPS.yaml)** |
| 128K | 4 | [5,328](benches/long-context/YDT_Qwen3.5-35B-A3B_32xH100_ctx-128K_CP4_FLA_5328TPS.yaml) | [6,253](benches/long-context/YDT_Qwen4-35B-A3B_32xH100_ctx-128K_CP4_Ulysses_6253TPS.yaml) | **[6,956](benches/long-context/YDT_Qwen4-35B-A3B_32xH100_ctx-128K_CP4_Prefix_6956TPS.yaml)** |
| 256K | 8 | [3,613](benches/long-context/YDT_Qwen3.5-35B-A3B_32xH100_ctx-256K_CP8_FLA_3613TPS.yaml) | [4,761](benches/long-context/YDT_Qwen4-35B-A3B_32xH100_ctx-256K_CP8_Ulysses_4761TPS.yaml) | **[6,510](benches/long-context/YDT_Qwen4-35B-A3B_32xH100_ctx-256K_CP8_Prefix_6510TPS.yaml)** |

Each row uses the same [SWE-rebench OpenHands](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories)
input windows. Compare the two Qwen4 columns to isolate the effect of the
sparse attention exchange. Prefix uses prefix all-to-all (`gqsa_cp_impl: a2a`).
The Qwen4 configurations use the model type `Qwen3.8` and load Qwen4 weights.

## License and contributions

YDT is licensed under the [Apache License, Version 2.0](LICENSE).
See [NOTICES](NOTICES) for third-party licenses and export control information.
Before submitting a pull request, read [CONTRIBUTING](CONTRIBUTING).
