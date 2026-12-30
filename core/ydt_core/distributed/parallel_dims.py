# adopted from https://github.com/pytorch/torchtitan/blob/main/torchtitan/distributed/parallel_dims.py
import logging
import time
from datetime import timedelta

import attrs
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.distributed_c10d import _world

from ydt_core.device import device_type

from .init import set_pg_timeouts

logger = logging.getLogger(__name__)


@attrs.define(slots=False)
class ParallelDims:
    dp: int = attrs.field(
        validator=attrs.validators.or_(
            attrs.validators.ge(1), attrs.validators.in_((-1,))
        )
    )
    dp_workers: int = attrs.field(
        validator=attrs.validators.or_(
            attrs.validators.ge(1), attrs.validators.in_((-1,))
        )
    )
    cp: int = attrs.field(validator=attrs.validators.ge(1))
    ep: int = attrs.field(validator=attrs.validators.ge(1))
    pp: int = attrs.field(validator=attrs.validators.ge(1))
    world_size: int = attrs.field(validator=attrs.validators.ge(1))
    local_world_size: int = attrs.field(validator=attrs.validators.ge(1))

    @property
    def fsdp(self) -> int:
        return self.dp * self.cp

    @property
    def efsdp(self) -> int:
        return self.fsdp // self.ep

    def __attrs_post_init__(self) -> None:
        if self.dp == -1:
            self.dp = self.world_size // (self.cp * self.pp)
        if self.dp_workers == -1:
            self.dp_workers = min(self.world_size // self.local_world_size, self.dp)
        if self.dp % self.dp_workers != 0:
            raise ValueError(
                f"dp_workers({self.dp_workers}) must be a divisor of dp({self.dp})."
            )
        if self.fsdp % self.ep != 0:
            raise ValueError(f"ep({self.ep}) must be a divisor of fsdp({self.fsdp}).")
        if self.dp * self.cp * self.pp != self.world_size:
            raise ValueError(
                f"Invalid parallel dims: dp({self.dp}) * cp({self.cp}) != world_size({self.world_size})"
            )
        self._build_mesh()

    def _build_mesh(self) -> None:
        """Build the device mesh with the required mesh dimensions.

        The following mesh dimensions will be created:

            dp:      Used by data loading to determine the global batch size and which
                     part of the data each rank should read.
            fsdp:    For FSDP dimension. This includes ``dp`` and ``cp``. Note that
                     we always assume that when ``cp`` is used, FSDP is also applied to
                     utilize its weight all-gather and gradients reduce_scatter even if
                     there may be no data parallelism (e.g., global batch size is 1).
            cp:      Context Parallelism (CP).
            ep:      Expert Parallelism (EP).
            pp:      Pipeline Parallelism (PP).
            efsdp:   FSDP in the EP region.
            embp:    Embedding row parallelism over all FSDP ranks.
            embfsdp: Singleton FSDP ownership of vocab-parallel embedding shards.
        """
        logger.info(
            f"Building device mesh with parallelism: "
            f"dp={self.dp}, cp={self.cp}, ep={self.ep}, pp={self.pp}."
        )
        build_start = time.perf_counter()
        pgs_before = len(_world.pg_map)

        intra_node = self.local_world_size
        inter_node = self.world_size // self.local_world_size

        intra_dp_worker = self.dp // self.dp_workers
        inter_dp_worker = self.dp_workers

        intra_node_fsdp = min(self.fsdp, intra_node)
        inter_node_fsdp = self.fsdp // intra_node_fsdp

        intra_node_efsdp = min(self.efsdp, max(intra_node // self.ep, 1))
        inter_node_efsdp = self.efsdp // intra_node_efsdp

        self.world_mesh = world_mesh = init_device_mesh(
            device_type, (self.world_size,), mesh_dim_names=("world",)
        )
        node_mesh = unflatten_mesh(
            world_mesh,
            mesh_sizes=(inter_node, intra_node),
            mesh_dim_names=("inter", "intra"),
        )
        combined_mesh = unflatten_mesh(
            world_mesh,
            mesh_sizes=(self.pp, self.fsdp),
            mesh_dim_names=("pp", "non_pp"),
        )
        pp_mesh = combined_mesh["pp"]
        non_pp_mesh = combined_mesh["non_pp"]
        dataloading_mesh = unflatten_mesh(
            non_pp_mesh,
            mesh_sizes=(self.dp, self.cp),
            mesh_dim_names=("dp", "cp"),
        )
        dp_worker_mesh = unflatten_mesh(
            dataloading_mesh,
            mesh_sizes=(inter_dp_worker, intra_dp_worker),
            mesh_dim_names=("inter", "intra"),
            dim="dp",
        )
        dense_mesh = unflatten_mesh(
            non_pp_mesh,
            mesh_sizes=(self.fsdp,),
            mesh_dim_names=("fsdp",),
        )
        dense_fsdp_mesh = unflatten_mesh(
            dense_mesh,
            mesh_sizes=(inter_node_fsdp, intra_node_fsdp),
            mesh_dim_names=("inter_node", "intra_node"),
            dim="fsdp",
        )
        sparse_mesh = unflatten_mesh(
            non_pp_mesh,
            mesh_sizes=(self.efsdp, self.ep),
            mesh_dim_names=("fsdp", "ep"),
        )
        sparse_fsdp_mesh = unflatten_mesh(
            sparse_mesh,
            mesh_sizes=(inter_node_efsdp, intra_node_efsdp),
            mesh_dim_names=("inter_node", "intra_node"),
            dim="fsdp",
        )
        embedding_mesh = unflatten_mesh(
            non_pp_mesh,
            mesh_sizes=(1, self.fsdp),
            mesh_dim_names=("embfsdp", "embp"),
        )

        self.global_meshes: dict[str, DeviceMesh] = {
            "world": world_mesh,
            "node": node_mesh,
            "dataloading": dataloading_mesh,
            "dp_worker": dp_worker_mesh,
            "dense": dense_mesh,
            "dense_fsdp": dense_fsdp_mesh,
            "sparse": sparse_mesh,
            "sparse_fsdp": sparse_fsdp_mesh,
            "embedding": embedding_mesh,
            "pp": pp_mesh,
            "non_pp": non_pp_mesh,
        }

        self.meshes = {
            "world": world_mesh["world"],
            "intra_node": node_mesh["intra"],
            "inter_node": node_mesh["inter"],
            **({"dp": dataloading_mesh["dp"]} if self.dp_enabled else {}),
            **(
                {"intra_dp_worker": dp_worker_mesh["intra"]}
                if self.dp_worker_enabled
                else {}
            ),
            **(
                {"inter_dp_worker": dp_worker_mesh["inter"]}
                if self.dp_worker_enabled
                else {}
            ),
            **({"cp": dataloading_mesh["cp"]} if self.cp_enabled else {}),
            **({"fsdp": dense_mesh["fsdp"]} if self.fsdp_enabled else {}),
            **(
                {"embp": embedding_mesh["embp"], "embfsdp": embedding_mesh["embfsdp"]}
                if self.fsdp_enabled
                else {}
            ),
            **(
                {"ep": sparse_mesh["ep"], "efsdp": sparse_mesh["fsdp"]}
                if self.ep_enabled
                else {}
            ),
            **({"pp": pp_mesh} if self.pp_enabled else {}),
        }

        # Validate mesh sizes
        self._validate_meshes()

        logger.info(
            f"Successfully created meshes with active dimensions: "
            f"{', '.join(f'{k}={v.size()}' for k, v in self.meshes.items())}."
        )
        logger.info(
            f"Device mesh construction took "
            f"{time.perf_counter() - build_start:.2f}s and created "
            f"{len(_world.pg_map) - pgs_before} process groups."
        )

    def _validate_meshes(self) -> None:
        """Validate that created meshes have the expected sizes."""
        expected_sizes = {
            "dp": self.dp,
            "fsdp": self.dp * self.cp,
            "cp": self.cp,
            "ep": self.ep,
            "pp": self.pp,
            "embp": self.fsdp,
            "embfsdp": 1,
            **({"efsdp": self.dp * self.cp // self.ep} if self.ep_enabled else {}),
        }
        for mesh_name, expected_size in expected_sizes.items():
            if mesh_name in self.meshes:
                actual_size = self.meshes[mesh_name].size()
            else:
                actual_size = 1
            assert actual_size == expected_size, (
                f"Mesh '{mesh_name}' has unexpected size: "
                f"expected {expected_size}, got {actual_size}."
            )

    @property
    def dp_enabled(self) -> bool:
        return self.dp > 1

    @property
    def dp_worker_enabled(self) -> bool:
        return self.dp_workers < self.dp

    @property
    def cp_enabled(self) -> bool:
        return self.cp > 1

    @property
    def fsdp_enabled(self) -> bool:
        return self.dp_enabled or self.cp_enabled

    @property
    def ep_enabled(self) -> bool:
        return self.ep > 1

    @property
    def pp_enabled(self) -> bool:
        return self.pp > 1

    @property
    def fsdp_gradient_divide_factor(self) -> int:
        # This is needed for FSDP-sharded experts when Expert Parallel is enabled.
        # Although the FSDP sharding of experts is done on a mesh of a different size than
        # other parameters, the gradient division factor should be consistent with data.
        return self.fsdp

    @property
    def non_data_parallel_size(self) -> int:
        return self.cp * self.pp

    def set_pg_timeouts(self, timeout: timedelta) -> None:
        set_pg_timeouts(timeout=timeout, meshes=self.meshes.values())


def unflatten_mesh(
    world_mesh: DeviceMesh,
    mesh_sizes: tuple[int, ...],
    mesh_dim_names: tuple[str, ...],
    dim: int | str = 0,
) -> DeviceMesh:
    """Unflatten the world mesh to create the required mesh dimensions.

    Do not pass ``backend_override`` here. Any override makes
    ``_init_one_process_group`` fall back to one ``new_group`` per subgroup,
    and a degree-1 dimension has one subgroup per rank. Each of those is a
    world-wide collective, so marking degree-1 dimensions ``"fake"`` cost a
    dense 2k config ~6150 of them against 11 now.
    """
    if isinstance(dim, str):
        assert world_mesh.mesh_dim_names is not None
        dim = world_mesh.mesh_dim_names.index(dim)
    return world_mesh._unflatten(dim, mesh_sizes, mesh_dim_names)
