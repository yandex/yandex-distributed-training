# Third-party sources in the Sonic MoE backend

The backend includes code from [QuACK](https://github.com/Dao-AILab/quack)
and [Sonic-MoE](https://github.com/Dao-AILab/sonic-moe). Both use the
[Apache License, Version 2.0](QuACK-LICENSE). The source files retain their
original copyright headers.

## QuACK primitives

`primitives/` derives from a modified snapshot that identifies itself as
QuACK 0.5.3. Its exact upstream commit is unknown. YDT uses package-local
imports and JIT argument protocols, omitting the snapshot's process-wide
CuTe FFI, tensor indexing and compiler patches. CuTe/CUTLASS DSL remains
an external dependency.

## Sonic-MoE kernels and runtime

`kernels/` and `runtime/` include code from forks of QuACK 0.6.1
(`8f96dfdc6e303d3d6734046282dd4bf90cd937de`) and Sonic-MoE
(`d5632e672861c4f791a61692fc1e42b4ced82202`). YDT narrows the SM90
interface and uses explicit tensor and argument helpers to avoid global
CuTe patches.

Sonic's backend-local scheduler, fast division and operand-layout overrides
restore the contracts from QuACK commit
`5b257c60f5462127090d7601beb3216c6c01c6d1`, pinned with Sonic-MoE commit
`afed9a02f7891063cacb3f7d26bd2e997f12e523` by YDT revision
`5e2c258c264ce559686e316084b6566291e14612`. Shared-expert overlap in
expert parallelism follows the same YDT revision.

The autotuner adapts the [Triton runtime autotuner](https://github.com/triton-lang/triton/blob/main/python/triton/runtime/autotuner.py)
under the [MIT License](Triton-LICENSE).

YDT packages these sources with its FP8 MoE layer and uses its own Torch
operator namespace, autotuning cache, and tiled weight transpose. The padded scale
gather uses the dQaccum padding idea from QuACK.
