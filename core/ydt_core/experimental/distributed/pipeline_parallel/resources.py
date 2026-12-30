from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

ResourceInput = str | Sequence[str] | None
NETWORK_RESOURCES = ("InfiniBandIn", "InfiniBandOut", "NVLinkIn", "NVLinkOut")
# CPU is a metadata-only label; StreamManager rejects it for CUDA stages.
RESOURCES = frozenset(("CPU", "GPU", *NETWORK_RESOURCES))
LEGACY_RESOURCES = {
    "NVLink": ("NVLinkIn", "NVLinkOut"),
    "InfiniBand": ("InfiniBandIn", "InfiniBandOut"),
    "InfiniBandSend": ("InfiniBandOut",),
    "InfiniBandRecv": ("InfiniBandIn",),
}


def normalize_resources(
    physical_resource: ResourceInput = None,
    *,
    physical_resources: Sequence[str] | None = None,
) -> tuple[str, ...]:
    if physical_resource is not None and physical_resources is not None:
        raise ValueError("Specify physical_resource or physical_resources, not both")
    value = physical_resources if physical_resources is not None else physical_resource
    if value is None:
        return ("GPU",)
    values = (value,) if isinstance(value, str) else tuple(value)
    if not values:
        raise ValueError("A stage must consume at least one resource")
    for resource in values:
        if resource not in RESOURCES:
            raise ValueError(f"Unknown physical resource {resource!r}")
    return tuple(dict.fromkeys(values))


def migrate_resources(value: ResourceInput) -> tuple[str, ...]:
    if value is None:
        return normalize_resources()
    values = (value,) if isinstance(value, str) else value
    return normalize_resources(
        tuple(name for item in values for name in LEGACY_RESOURCES.get(item, (item,)))
    )


@dataclass(frozen=True)
class MeshTopology:
    intra_size: int
    inter_size: int

    def __post_init__(self) -> None:
        if self.intra_size < 1 or self.inter_size < 1:
            raise ValueError("Mesh intra_size and inter_size must be positive")

    @property
    def physical_resources(self) -> tuple[str, ...]:
        resources = (
            *(NETWORK_RESOURCES[:2] if self.inter_size > 1 else ()),
            *(NETWORK_RESOURCES[2:] if self.intra_size > 1 else ()),
        )
        return resources or ("GPU",)

    def validate_mesh(self, mesh: Any, local_world_size: int | None = None) -> None:
        if mesh is None or mesh.size() != self.intra_size * self.inter_size:
            raise ValueError(
                "Collective topology does not match the selected mesh size"
            )
        if local_world_size is not None:
            actual = mesh_topology(mesh, local_world_size)
            if actual != self:
                raise ValueError(
                    f"Collective topology {self} does not match mesh rank layout {actual}"
                )


def mesh_topology(mesh: Any, local_world_size: int | None) -> MeshTopology | None:
    if mesh is None:
        return None
    ranks = mesh.mesh.reshape(-1).tolist()
    if not ranks or len(set(ranks)) != len(ranks) or any(rank < 0 for rank in ranks):
        raise ValueError("Mesh must contain unique nonnegative ranks")
    if local_world_size is not None and local_world_size < 1:
        raise ValueError("local_world_size must be positive")
    if len(ranks) == 1:
        return MeshTopology(1, 1)
    if local_world_size is None:
        return None
    counts = Counter(rank // local_world_size for rank in ranks)
    sizes = set(counts.values())
    if len(sizes) != 1:
        raise ValueError(f"Unsupported nonuniform mesh layout: {dict(counts)}")
    return MeshTopology(sizes.pop(), len(counts))


def collective_resources(topology: MeshTopology | None) -> tuple[str, ...]:
    return NETWORK_RESOURCES if topology is None else topology.physical_resources


def provider_topology(
    mesh: Any,
    intra_size: int | None,
    inter_size: int | None,
    local_world_size: int | None,
) -> MeshTopology | None:
    if intra_size is None and inter_size is None:
        return mesh_topology(mesh, local_world_size)
    if intra_size is None or inter_size is None:
        raise ValueError("Specify both intra_size and inter_size")
    topology = MeshTopology(intra_size, inter_size)
    topology.validate_mesh(mesh, local_world_size)
    return topology


def fsdp_mesh_topology(parallel_dims: Any, mesh: Any, *, expert: bool) -> MeshTopology:
    mesh_name = "sparse_fsdp" if expert else "dense_fsdp"
    global_mesh = parallel_dims.global_meshes[mesh_name]
    topology = MeshTopology(
        global_mesh.size(global_mesh.mesh_dim_names.index("intra_node")),
        global_mesh.size(global_mesh.mesh_dim_names.index("inter_node")),
    )
    topology.validate_mesh(mesh, parallel_dims.local_world_size)
    return topology


class ResourceAssignment:
    physical_resources: tuple[str, ...]

    @property
    def physical_resource(self) -> str:
        return self.physical_resources[0]

    @physical_resource.setter
    def physical_resource(self, value: ResourceInput) -> None:
        self.physical_resources = normalize_resources(value)


def parallelism_metadata(parallel_dims: Any) -> dict[str, Any]:
    result = {
        name: getattr(parallel_dims, name)
        for name in ("world_size", "local_world_size", "dp", "cp", "ep", "pp")
    }
    result["fsdp"] = {}
    for kind, key in (("dense", "dense_fsdp"), ("expert", "sparse_fsdp")):
        mesh = parallel_dims.global_meshes[key]
        topology = MeshTopology(
            mesh.size(mesh.mesh_dim_names.index("intra_node")),
            mesh.size(mesh.mesh_dim_names.index("inter_node")),
        )
        result["fsdp"][kind] = {
            "intra_size": topology.intra_size,
            "inter_size": topology.inter_size,
        }
    return result
